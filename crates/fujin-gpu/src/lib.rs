use anyhow::{anyhow, Result};
use bytemuck::{Pod, Zeroable};
use fujin_core::backend::Backend;
use fujin_core::node::{Node, OpType, TensorId};
use fujin_core::shape_inference::{
    compute_max_pool_output_size, parse_conv_attrs, resolve_conv_dim,
};
use fujin_core::tensor::Tensor;
use fujin_core::types::Attr;
use std::collections::HashMap;
use wgpu::util::DeviceExt;

const RELU_SHADER: &str = r#"
struct Params { count: u32, }
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<storage, read> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) { return; }
    let v = input[i];
    output[i] = select(0.0, v, v > 0.0);
}
"#;

const ERF_SHADER: &str = r#"
struct Params { count: u32, }
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<storage, read> params: Params;
fn erf_approx(x: f32) -> f32 {
    let sign = select(1.0, -1.0, x < 0.0);
    let ax = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let p = (((((1.0614054 * t - 1.4531521) * t) + 1.4214138) * t
        - 0.28449672) * t + 0.2548296) * t;
    return sign * (1.0 - p * exp(-ax * ax));
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < params.count) { output[gid.x] = erf_approx(input[gid.x]); }
}
"#;

const GELU_SHADER: &str = r#"
struct Params { count: u32, approximate_tanh: u32, }
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<storage, read> params: Params;
fn erf_approx(x: f32) -> f32 {
    let sign = select(1.0, -1.0, x < 0.0); let ax = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let p = (((((1.0614054 * t - 1.4531521) * t) + 1.4214138) * t
        - 0.28449672) * t + 0.2548296) * t;
    return sign * (1.0 - p * exp(-ax * ax));
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.count) { return; }
    let x = input[gid.x]; var gate: f32;
    if (params.approximate_tanh != 0u) {
        gate = 0.5 * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x)));
    } else { gate = 0.5 * (1.0 + erf_approx(x * 0.7071067812)); }
    output[gid.x] = x * gate;
}
"#;

const SOFTMAX_SHADER: &str = r#"
struct Params { outer: u32, axis: u32, inner: u32, }
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<storage, read> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x; if (row >= params.outer * params.inner) { return; }
    let outer_index = row / params.inner; let inner_index = row % params.inner;
    let base = outer_index * params.axis * params.inner + inner_index;
    var max_value = -3.402823466e+38;
    for (var k = 0u; k < params.axis; k = k + 1u) {
        max_value = max(max_value, input[base + k * params.inner]);
    }
    var sum = 0.0;
    for (var k = 0u; k < params.axis; k = k + 1u) {
        let value = exp(input[base + k * params.inner] - max_value);
        output[base + k * params.inner] = value; sum = sum + value;
    }
    for (var k = 0u; k < params.axis; k = k + 1u) {
        output[base + k * params.inner] = output[base + k * params.inner] / sum;
    }
}
"#;

const ADD_SHADER: &str = r#"
struct Params {
    count: u32,
    rank: u32,
    out_dims: array<u32, 8>,
    lhs_strides: array<u32, 8>,
    rhs_strides: array<u32, 8>,
};
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) { return; }
    var rem = i;
    var li: u32 = 0u;
    var ri: u32 = 0u;
    for (var d = 0u; d < params.rank; d = d + 1u) {
        let dim = params.rank - 1u - d;
        let pos = rem % params.out_dims[dim];
        rem = rem / params.out_dims[dim];
        li += pos * params.lhs_strides[dim];
        ri += pos * params.rhs_strides[dim];
    }
    output[i] = a[li] + b[ri];
}
"#;

const MAXPOOL_SHADER: &str = r#"
struct Params {
    batch: u32, channels: u32, in_h: u32, in_w: u32,
    k_h: u32, k_w: u32, stride_h: u32, stride_w: u32,
    pad_top: u32, pad_left: u32, dil_h: u32, dil_w: u32,
    out_h: u32, out_w: u32,
};
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<storage, read> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch * params.channels * params.out_h * params.out_w;
    if (idx >= total) { return; }
    let ox = idx % params.out_w;
    let oy = (idx / params.out_w) % params.out_h;
    let c = (idx / (params.out_w * params.out_h)) % params.channels;
    let b = idx / (params.out_w * params.out_h * params.channels);
    var maxv = -3.4028234663852886e38;
    for (var ky = 0u; ky < params.k_h; ky = ky + 1u) {
        for (var kx = 0u; kx < params.k_w; kx = kx + 1u) {
            let iy = i32(oy * params.stride_h + ky * params.dil_h) - i32(params.pad_top);
            let ix = i32(ox * params.stride_w + kx * params.dil_w) - i32(params.pad_left);
            if (iy >= 0 && iy < i32(params.in_h) && ix >= 0 && ix < i32(params.in_w)) {
                let in_idx = b * params.channels * params.in_h * params.in_w
                           + c * params.in_h * params.in_w
                           + u32(iy) * params.in_w + u32(ix);
                maxv = max(maxv, input[in_idx]);
            }
        }
    }
    output[idx] = maxv;
}
"#;

const CONV2D_SHADER: &str = r#"
struct Params {
    batch: u32, in_c: u32, in_h: u32, in_w: u32,
    out_c: u32, k_h: u32, k_w: u32,
    stride_h: u32, stride_w: u32, pad_top: u32, pad_left: u32,
    dil_h: u32, dil_w: u32, out_h: u32, out_w: u32,
    has_bias: u32,
};
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<storage, read> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch * params.out_c * params.out_h * params.out_w;
    if (idx >= total) { return; }
    let ox = idx % params.out_w;
    let oy = (idx / params.out_w) % params.out_h;
    let oc = (idx / (params.out_w * params.out_h)) % params.out_c;
    let b = idx / (params.out_w * params.out_h * params.out_c);
    var acc = 0.0;
    for (var ic = 0u; ic < params.in_c; ic = ic + 1u) {
        for (var ky = 0u; ky < params.k_h; ky = ky + 1u) {
            for (var kx = 0u; kx < params.k_w; kx = kx + 1u) {
                let iy = i32(oy * params.stride_h + ky * params.dil_h) - i32(params.pad_top);
                let ix = i32(ox * params.stride_w + kx * params.dil_w) - i32(params.pad_left);
                if (iy >= 0 && iy < i32(params.in_h) && ix >= 0 && ix < i32(params.in_w)) {
                    let in_idx = b * params.in_c * params.in_h * params.in_w
                               + ic * params.in_h * params.in_w
                               + u32(iy) * params.in_w + u32(ix);
                    let w_idx = oc * params.in_c * params.k_h * params.k_w
                              + ic * params.k_h * params.k_w
                              + ky * params.k_w + kx;
                    acc += input[in_idx] * weights[w_idx];
                }
            }
        }
    }
    if (params.has_bias != 0u) {
        acc += bias[oc];
    }
    output[idx] = acc;
}
"#;

const CONV_RELU_SHADER: &str = r#"
struct Params {
    batch: u32, in_c: u32, in_h: u32, in_w: u32,
    out_c: u32, k_h: u32, k_w: u32,
    stride_h: u32, stride_w: u32, pad_top: u32, pad_left: u32,
    dil_h: u32, dil_w: u32, out_h: u32, out_w: u32,
    has_bias: u32,
};
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<storage, read> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch * params.out_c * params.out_h * params.out_w;
    if (idx >= total) { return; }
    let ox = idx % params.out_w;
    let oy = (idx / params.out_w) % params.out_h;
    let oc = (idx / (params.out_w * params.out_h)) % params.out_c;
    let b = idx / (params.out_w * params.out_h * params.out_c);
    var acc = 0.0;
    for (var ic = 0u; ic < params.in_c; ic = ic + 1u) {
        for (var ky = 0u; ky < params.k_h; ky = ky + 1u) {
            for (var kx = 0u; kx < params.k_w; kx = kx + 1u) {
                let iy = i32(oy * params.stride_h + ky * params.dil_h) - i32(params.pad_top);
                let ix = i32(ox * params.stride_w + kx * params.dil_w) - i32(params.pad_left);
                if (iy >= 0 && iy < i32(params.in_h) && ix >= 0 && ix < i32(params.in_w)) {
                    let in_idx = b * params.in_c * params.in_h * params.in_w
                               + ic * params.in_h * params.in_w
                               + u32(iy) * params.in_w + u32(ix);
                    let w_idx = oc * params.in_c * params.k_h * params.k_w
                              + ic * params.k_h * params.k_w
                              + ky * params.k_w + kx;
                    acc += input[in_idx] * weights[w_idx];
                }
            }
        }
    }
    if (params.has_bias != 0u) {
        acc += bias[oc];
    }
    output[idx] = max(acc, 0.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ReluParams {
    count: u32,
}

/// Params for the GELU kernel: element count and the approximation mode
/// (0 = erf-based, 1 = tanh approximation), mirroring the CPU `activations::gelu`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GeluParams {
    count: u32,
    approximate_tanh: u32,
}

/// Params for the Softmax kernel: the tensor is viewed as `outer × axis ×
/// inner` (ONNX v13 flattening around `axis`); each `(outer, inner)` slice is
/// normalized across the `axis` dimension.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SoftmaxParams {
    outer: u32,
    axis: u32,
    inner: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AddParams {
    count: u32,
    rank: u32,
    out_dims: [u32; 8],
    lhs_strides: [u32; 8],
    rhs_strides: [u32; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaxPoolParams {
    batch: u32,
    channels: u32,
    in_h: u32,
    in_w: u32,
    k_h: u32,
    k_w: u32,
    stride_h: u32,
    stride_w: u32,
    pad_top: u32,
    pad_left: u32,
    dil_h: u32,
    dil_w: u32,
    out_h: u32,
    out_w: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Conv2DParams {
    batch: u32,
    in_c: u32,
    in_h: u32,
    in_w: u32,
    out_c: u32,
    k_h: u32,
    k_w: u32,
    stride_h: u32,
    stride_w: u32,
    pad_top: u32,
    pad_left: u32,
    dil_h: u32,
    dil_w: u32,
    out_h: u32,
    out_w: u32,
    has_bias: u32,
}

const MATMUL_SHADER: &str = r#"
struct Params {
    batch: u32, rows: u32, inner: u32, cols: u32,
};
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let total = params.batch * params.rows * params.cols;
    if (i >= total) { return; }
    let col = i % params.cols;
    let matrix = i / (params.rows * params.cols);
    let matrix_i = i % (params.rows * params.cols);
    let row = matrix_i / params.cols;
    var acc = 0.0;
    for (var k = 0u; k < params.inner; k = k + 1u) {
        acc += a[matrix * params.rows * params.inner + row * params.inner + k]
             * b[matrix * params.inner * params.cols + k * params.cols + col];
    }
    output[i] = acc;
}
"#;

/// Params for the batched MatMul kernel: each of the `batch` matrices is
/// `rows × inner` times `inner × cols` → `rows × cols` (one thread per
/// output element). All matrices in the batch share the same shape.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatMulParams {
    batch: u32,
    rows: u32,
    inner: u32,
    cols: u32,
}

struct Kernels {
    relu: Option<wgpu::ComputePipeline>,
    erf: Option<wgpu::ComputePipeline>,
    gelu: Option<wgpu::ComputePipeline>,
    softmax: Option<wgpu::ComputePipeline>,
    add: Option<wgpu::ComputePipeline>,
    maxpool: Option<wgpu::ComputePipeline>,
    conv2d: Option<wgpu::ComputePipeline>,
    conv_relu: Option<wgpu::ComputePipeline>,
    matmul: Option<wgpu::ComputePipeline>,
}

pub struct GpuBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    kernels: Kernels,
    /// Device buffers for tensors, keyed by tensor id. Allocated on first use.
    buffers: HashMap<TensorId, wgpu::Buffer>,
}
fn pad4(n: u64) -> u64 {
    (n + 3) & !3
}

impl GpuBackend {
    pub fn new() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .map_err(|_| anyhow!("GpuBackend: no compatible GPU adapter found"))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("fujin-gpu"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::default(),
        }))
        .map_err(|e| anyhow!("GpuBackend: request_device failed: {e}"))?;

        let mut backend = GpuBackend {
            device,
            queue,
            kernels: Kernels {
                relu: None,
                erf: None,
                gelu: None,
                softmax: None,
                add: None,
                maxpool: None,
                conv2d: None,
                conv_relu: None,
                matmul: None,
            },
            buffers: HashMap::new(),
        };
        backend.kernels.relu = Some(backend.compile(RELU_SHADER, "relu", &[true, false, true]));
        backend.kernels.erf = Some(backend.compile(ERF_SHADER, "erf", &[true, false, true]));
        backend.kernels.gelu = Some(backend.compile(GELU_SHADER, "gelu", &[true, false, true]));
        backend.kernels.softmax =
            Some(backend.compile(SOFTMAX_SHADER, "softmax", &[true, false, true]));
        backend.kernels.add = Some(backend.compile(ADD_SHADER, "add", &[true, true, false, true]));
        backend.kernels.maxpool =
            Some(backend.compile(MAXPOOL_SHADER, "maxpool", &[true, false, true]));
        backend.kernels.conv2d =
            Some(backend.compile(CONV2D_SHADER, "conv2d", &[true, true, true, false, true]));
        backend.kernels.conv_relu = Some(backend.compile(
            CONV_RELU_SHADER,
            "conv_relu",
            &[true, true, true, false, true],
        ));
        backend.kernels.matmul =
            Some(backend.compile(MATMUL_SHADER, "matmul", &[true, true, false, true]));
        Ok(backend)
    }

    fn compile(&self, source: &str, label: &str, readonly: &[bool]) -> wgpu::ComputePipeline {
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let entries: Vec<wgpu::BindGroupLayoutEntry> = readonly
            .iter()
            .enumerate()
            .map(|(binding, ro)| storage_entry(binding as u32, *ro))
            .collect();
        let bgl = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &entries,
            });
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
    }

    fn buffer_for(&mut self, tensor_id: TensorId, tensor: &Tensor) -> wgpu::Buffer {
        if let Some(buf) = self.buffers.get(&tensor_id) {
            return buf.clone();
        }
        let n = tensor.numel().max(1) as u64;
        let size = pad4(n * 4);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tensor"),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.buffers.insert(tensor_id, buffer.clone());
        buffer
    }

    /// Uploads host tensor data into its device buffer (creating it if needed).
    fn upload(&mut self, tensor_id: TensorId, tensor: &Tensor) -> Result<()> {
        let Some(data) = tensor.data_fp32() else {
            return Ok(());
        };
        if data.is_empty() {
            return Ok(());
        }
        let buffer = self.buffer_for(tensor_id, tensor);
        self.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(data));
        Ok(())
    }

    /// Downloads a device buffer back into the host tensor.
    fn download(&mut self, tensor_id: TensorId, tensor: &mut Tensor) -> Result<()> {
        let Some(data) = tensor.data_fp32_mut() else {
            return Ok(());
        };
        if data.is_empty() {
            return Ok(());
        }
        let Some(buffer) = self.buffers.get(&tensor_id) else {
            return Ok(());
        };
        let size = pad4(data.len() as u64 * 4);
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, size);
        self.queue.submit(Some(encoder.finish()));
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow!("GpuBackend: poll failed: {e}"))?;

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow!("GpuBackend: poll failed: {e}"))?;
        rx.recv()
            .map_err(|_| anyhow!("GpuBackend: map_async channel closed"))?
            .map_err(|e| anyhow!("GpuBackend: map_async failed: {e}"))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| anyhow!("GpuBackend: get_mapped_range failed: {e}"))?;
        let n = (mapped.len() / 4).min(data.len());
        data[..n].copy_from_slice(bytemuck::cast_slice(&mapped[..n * 4]));
        drop(mapped);
        readback.unmap();
        Ok(())
    }

    fn dispatch(
        &self,
        pipeline: &wgpu::ComputePipeline,
        entries: &[wgpu::BindGroupEntry<'_>],
        workgroups: u32,
    ) -> Result<()> {
        let layout = pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dispatch"),
            layout: &layout,
            entries,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow!("GpuBackend: poll failed: {e}"))?;
        Ok(())
    }

    fn uniform_buf(&self, bytes: &[u8]) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params"),
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            })
    }

    fn zero_buffer(&self) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("zero"),
                contents: bytemuck::cast_slice(&[0.0f32; 4]),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            })
    }

    /// Shared dispatch for the Conv2D and FusedConvRelu WGSL kernels
    /// (identical params layout; the shader differs only in the epilogue).
    #[allow(clippy::too_many_arguments)]
    fn dispatch_conv2d_kernel(
        &self,
        pipeline: &wgpu::ComputePipeline,
        tensors: &mut [Tensor],
        node: &Node,
        is: &[TensorId],
        out_id: TensorId,
    ) -> Result<()> {
        let input = &tensors[is[0]];
        let weights = &tensors[is[1]];
        let s = input.shape();
        let w = weights.shape();
        if s.len() != 4 || w.len() != 4 {
            return Err(anyhow!("GpuBackend: Conv2D requires 4D input/weights"));
        }
        let attrs = node.attrs();
        let p = parse_conv_attrs(attrs);
        let mut pt = p.pad_top;
        let mut pb = p.pad_bottom;
        let mut pl = p.pad_left;
        let mut pr = p.pad_right;
        let out_h = resolve_conv_dim(
            s[2],
            w[2],
            p.vertical_stride,
            &mut pt,
            &mut pb,
            p.vertical_dilation,
            &p.auto_pad,
        );
        let out_w = resolve_conv_dim(
            s[3],
            w[3],
            p.horizontal_stride,
            &mut pl,
            &mut pr,
            p.horizontal_dilation,
            &p.auto_pad,
        );
        let has_bias = is.len() > 2 && tensors[is[2]].numel() > 0;
        let params = self.uniform_buf(bytemuck::bytes_of(&Conv2DParams {
            batch: s[0] as u32,
            in_c: s[1] as u32,
            in_h: s[2] as u32,
            in_w: s[3] as u32,
            out_c: w[0] as u32,
            k_h: w[2] as u32,
            k_w: w[3] as u32,
            stride_h: p.vertical_stride as u32,
            stride_w: p.horizontal_stride as u32,
            pad_top: pt as u32,
            pad_left: pl as u32,
            dil_h: p.vertical_dilation as u32,
            dil_w: p.horizontal_dilation as u32,
            out_h: out_h as u32,
            out_w: out_w as u32,
            has_bias: has_bias as u32,
        }));
        let count = (s[0] * w[0] * out_h * out_w).max(1) as u32;
        let zero_buf = self.zero_buffer();
        let bias_buf = if has_bias {
            self.buffers[&is[2]].as_entire_binding()
        } else {
            zero_buf.as_entire_binding()
        };
        let entries = [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: self.buffers[&is[0]].as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: self.buffers[&is[1]].as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: bias_buf,
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: self.buffers[&out_id].as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: params.as_entire_binding(),
            },
        ];
        self.dispatch(pipeline, &entries, count.div_ceil(256))
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn broadcast_strides(shape: &[i64], output_rank: usize) -> Vec<u32> {
    let mut strides = vec![0u32; output_rank];
    let offset = output_rank - shape.len();
    let mut stride = 1u64;
    for (i, dim) in shape.iter().enumerate().rev() {
        let d = offset + i;
        strides[d] = if *dim > 1 { stride as u32 } else { 0 };
        stride *= *dim as u64;
    }
    strides
}

impl Backend for GpuBackend {
    fn name(&self) -> &'static str {
        "GPU"
    }

    fn supports(&self, node: &Node) -> bool {
        // Quantized graphs run on CPU only; reject them explicitly so the
        // Executor fails with a clear error instead of running an fp32 kernel
        // on int8 weights.
        if matches!(node.attrs().get("quantized"), Some(Attr::Bool(true))) {
            return false;
        }
        matches!(
            node.op_type(),
            OpType::Relu
                | OpType::Erf
                | OpType::Gelu
                | OpType::Softmax
                | OpType::Add
                | OpType::MaxPool
                | OpType::Conv2D
                | OpType::FusedConvRelu
                | OpType::Reshape
                | OpType::MatMul
        )
    }

    fn execute(&mut self, tensors: &mut [Tensor], node: &Node) -> Result<()> {
        let is = node.inputs().to_vec();
        let out_id = *node
            .outputs()
            .first()
            .ok_or_else(|| anyhow!("node has no output"))?;

        // Upload all inputs (weights/activations live in host tensors).
        for &i in &is {
            self.upload(i, &tensors[i])?;
        }
        // Ensure output buffer exists (zeroed is fine; kernels overwrite).
        self.buffer_for(out_id, &tensors[out_id]);

        match node.op_type() {
            OpType::Relu => {
                let count = tensors[is[0]].numel().max(1) as u32;
                let params = self.uniform_buf(bytemuck::bytes_of(&ReluParams { count }));
                let entries = [
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.buffers[&is[0]].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.buffers[&out_id].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: params.as_entire_binding(),
                    },
                ];
                self.dispatch(
                    self.kernels.relu.as_ref().unwrap(),
                    &entries,
                    count.div_ceil(256),
                )?;
            }
            OpType::Erf | OpType::Gelu => {
                let count = tensors[is[0]].numel().max(1) as u32;
                let approximate_tanh = match node.attrs().get("approximate") {
                    Some(Attr::Str(value)) if value == "tanh" => 1,
                    _ => 0,
                };
                let params = if node.op_type() == OpType::Erf {
                    self.uniform_buf(bytemuck::bytes_of(&ReluParams { count }))
                } else {
                    self.uniform_buf(bytemuck::bytes_of(&GeluParams {
                        count,
                        approximate_tanh,
                    }))
                };
                let entries = [
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.buffers[&is[0]].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.buffers[&out_id].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: params.as_entire_binding(),
                    },
                ];
                let pipeline = if node.op_type() == OpType::Erf {
                    self.kernels.erf.as_ref().unwrap()
                } else {
                    self.kernels.gelu.as_ref().unwrap()
                };
                self.dispatch(pipeline, &entries, count.div_ceil(256))?;
            }
            OpType::Softmax => {
                let shape = tensors[is[0]].shape();
                if shape.is_empty() {
                    return Err(anyhow!("GpuBackend: Softmax requires a non-empty shape"));
                }
                let rank = shape.len() as i64;
                let raw_axis = match node.attrs().get("axis") {
                    Some(Attr::Int(axis)) => *axis,
                    _ => -1,
                };
                let axis = if raw_axis < 0 {
                    raw_axis + rank
                } else {
                    raw_axis
                };
                if axis < 0 || axis >= rank {
                    return Err(anyhow!(
                        "GpuBackend: Softmax axis {raw_axis} is out of range"
                    ));
                }
                let axis = axis as usize;
                let outer = shape[..axis].iter().product::<i64>() as u32;
                let inner = shape[axis + 1..].iter().product::<i64>() as u32;
                let params = self.uniform_buf(bytemuck::bytes_of(&SoftmaxParams {
                    outer,
                    axis: shape[axis] as u32,
                    inner,
                }));
                let entries = [
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.buffers[&is[0]].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.buffers[&out_id].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: params.as_entire_binding(),
                    },
                ];
                self.dispatch(
                    self.kernels.softmax.as_ref().unwrap(),
                    &entries,
                    (outer * inner).div_ceil(256),
                )?;
            }
            OpType::Add => {
                let out_shape = tensors[out_id].shape().to_vec();
                let rank = out_shape.len().min(8);
                let count = tensors[out_id].numel().max(1) as u32;
                let mut out_dims = [0u32; 8];
                for (i, d) in out_shape.iter().take(rank).enumerate() {
                    out_dims[i] = (*d).max(0) as u32;
                }
                let lhs_strides = broadcast_strides(tensors[is[0]].shape(), rank);
                let rhs_strides = broadcast_strides(tensors[is[1]].shape(), rank);
                let params = self.uniform_buf(bytemuck::bytes_of(&AddParams {
                    count,
                    rank: rank as u32,
                    out_dims,
                    lhs_strides: into_arr8(lhs_strides),
                    rhs_strides: into_arr8(rhs_strides),
                }));
                let entries = [
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.buffers[&is[0]].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.buffers[&is[1]].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.buffers[&out_id].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: params.as_entire_binding(),
                    },
                ];
                self.dispatch(
                    self.kernels.add.as_ref().unwrap(),
                    &entries,
                    count.div_ceil(256),
                )?;
            }
            OpType::MaxPool => {
                let input = &tensors[is[0]];
                let s = input.shape();
                if s.len() != 4 {
                    return Err(anyhow!("GpuBackend: MaxPool requires 4D input"));
                }
                let attrs = node.attrs();
                let p = parse_conv_attrs(attrs);
                let (mut k_h, mut k_w) = (2i64, 2i64);
                if let Some(Attr::Ints(k)) = attrs.get("kernel") {
                    if let Some(&v) = k.first() {
                        k_h = v;
                    }
                    if let Some(&v) = k.get(1) {
                        k_w = v;
                    }
                }
                let ceil_mode = match attrs.get("ceil_mode") {
                    Some(Attr::Int(i)) => *i != 0,
                    Some(Attr::Bool(b)) => *b,
                    _ => false,
                };
                let out_h = compute_max_pool_output_size(
                    s[2],
                    k_h,
                    p.vertical_stride,
                    p.pad_top,
                    p.pad_bottom,
                    p.vertical_dilation,
                    ceil_mode,
                );
                let out_w = compute_max_pool_output_size(
                    s[3],
                    k_w,
                    p.horizontal_stride,
                    p.pad_left,
                    p.pad_right,
                    p.horizontal_dilation,
                    ceil_mode,
                );
                let params = self.uniform_buf(bytemuck::bytes_of(&MaxPoolParams {
                    batch: s[0] as u32,
                    channels: s[1] as u32,
                    in_h: s[2] as u32,
                    in_w: s[3] as u32,
                    k_h: k_h as u32,
                    k_w: k_w as u32,
                    stride_h: p.vertical_stride as u32,
                    stride_w: p.horizontal_stride as u32,
                    pad_top: p.pad_top as u32,
                    pad_left: p.pad_left as u32,
                    dil_h: p.vertical_dilation as u32,
                    dil_w: p.horizontal_dilation as u32,
                    out_h: out_h as u32,
                    out_w: out_w as u32,
                }));
                let count = (s[0] * s[1] * out_h * out_w).max(1) as u32;
                let entries = [
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.buffers[&is[0]].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.buffers[&out_id].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: params.as_entire_binding(),
                    },
                ];
                self.dispatch(
                    self.kernels.maxpool.as_ref().unwrap(),
                    &entries,
                    count.div_ceil(256),
                )?;
            }
            OpType::Conv2D => self.dispatch_conv2d_kernel(
                self.kernels.conv2d.as_ref().unwrap(),
                tensors,
                node,
                &is,
                out_id,
            )?,
            OpType::FusedConvRelu => self.dispatch_conv2d_kernel(
                self.kernels.conv_relu.as_ref().unwrap(),
                tensors,
                node,
                &is,
                out_id,
            )?,
            OpType::MatMul => {
                let lhs = &tensors[is[0]];
                let rhs = &tensors[is[1]];
                let l = lhs.shape();
                let r = rhs.shape();
                if l.len() < 2 || r.len() < 2 || l[..l.len() - 2] != r[..r.len() - 2] {
                    return Err(anyhow!(
                        "GpuBackend: batched matmul requires matching matrix batches"
                    ));
                }
                let batch = l[..l.len() - 2].iter().product::<i64>().max(1);
                let (rows, inner, cols) = (l[l.len() - 2], l[l.len() - 1], r[r.len() - 1]);
                let params = self.uniform_buf(bytemuck::bytes_of(&MatMulParams {
                    batch: batch as u32,
                    rows: rows as u32,
                    inner: inner as u32,
                    cols: cols as u32,
                }));
                let count = (batch * rows * cols).max(1) as u32;
                let entries = [
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.buffers[&is[0]].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.buffers[&is[1]].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.buffers[&out_id].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: params.as_entire_binding(),
                    },
                ];
                self.dispatch(
                    self.kernels.matmul.as_ref().unwrap(),
                    &entries,
                    count.div_ceil(256),
                )?;
            }
            OpType::Reshape => {
                // Reshape is a metadata change: copy the input buffer to the
                // output (same numel), then the shape was already inferred.
                let src = self.buffers[&is[0]].clone();
                let dst = self.buffers[&out_id].clone();
                let mut encoder = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                encoder.copy_buffer_to_buffer(&src, 0, &dst, 0, src.size());
                self.queue.submit(Some(encoder.finish()));
                self.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .map_err(|e| anyhow!("GpuBackend: poll failed: {e}"))?;
            }
            other => {
                return Err(anyhow!("GpuBackend: unsupported op {}", other.name()));
            }
        }

        // Copy the result back so the host graph stays consistent.
        self.download(out_id, &mut tensors[out_id])
    }
}

fn into_arr8(v: Vec<u32>) -> [u32; 8] {
    let mut arr = [0u32; 8];
    for (i, x) in v.iter().take(8).enumerate() {
        arr[i] = *x;
    }
    arr
}
