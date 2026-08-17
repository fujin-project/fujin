use super::types::{DataType, MemoryLayout, Shape, Strides};
use std::fmt;

#[derive(Debug, Clone)]
pub enum TensorData {
    Fp32(Vec<f32>),
    Fp16(Vec<u16>),
    Int8(Vec<i8>),
    Uint8(Vec<u8>),
}

#[derive(Debug, Clone)]
pub struct Tensor {
    shape: Shape,
    strides: Strides,
    dtype: DataType,
    layout: MemoryLayout,
    numel: i64,
    data: TensorData,
    /// Symmetric quantization scale (max|v|/127) associated with this tensor.
    /// Set by `QuantizeLinear` at runtime and by passes for statically
    /// quantized weights; consumed by `DequantizeLinear`.
    scale: Option<f32>,
}

impl Tensor {
    pub fn new(shape: Shape, dtype: DataType, layout: MemoryLayout) -> Self {
        let mut t = Tensor {
            shape,
            strides: Vec::new(),
            dtype,
            layout,
            numel: 0,
            data: TensorData::Fp32(Vec::new()),
            scale: None,
        };
        t.compute_strides();
        t.allocate();
        t
    }

    pub fn fp32(shape: Shape) -> Self {
        Tensor::new(shape, DataType::FP32, MemoryLayout::NCHW)
    }

    pub fn int8(shape: Shape) -> Self {
        Tensor::new(shape, DataType::INT8, MemoryLayout::NCHW)
    }

    fn compute_strides(&mut self) {
        self.strides = vec![0; self.shape.len()];
        if self.shape.is_empty() {
            self.numel = 0;
            return;
        }
        self.numel = 1;
        for d in &self.shape {
            self.numel *= *d;
        }
        let mut stride: i64 = 1;
        for i in (0..self.shape.len()).rev() {
            self.strides[i] = stride;
            stride *= self.shape[i];
        }
    }

    fn allocate(&mut self) {
        let n = self.numel.max(0) as usize;
        self.data = match self.dtype {
            DataType::FP32 => TensorData::Fp32(vec![0.0; n]),
            DataType::FP16 => TensorData::Fp16(vec![0; n]),
            DataType::INT8 => TensorData::Int8(vec![0; n]),
            DataType::UINT8 => TensorData::Uint8(vec![0; n]),
        };
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn strides(&self) -> &Strides {
        &self.strides
    }

    pub fn dtype(&self) -> DataType {
        self.dtype
    }

    pub fn layout(&self) -> MemoryLayout {
        self.layout
    }

    pub fn numel(&self) -> i64 {
        self.numel
    }

    pub fn bytes(&self) -> i64 {
        self.numel * self.dtype.size() as i64
    }

    pub fn is_contiguous(&self) -> bool {
        if self.shape.is_empty() {
            return true;
        }
        let mut expected: i64 = 1;
        for i in (0..self.shape.len()).rev() {
            if self.strides[i] != expected {
                return false;
            }
            expected *= self.shape[i];
        }
        true
    }

    pub fn reshape(&mut self, new_shape: Shape) {
        let old_bytes = self.bytes();
        self.shape = new_shape;
        self.compute_strides();
        if self.bytes() > old_bytes {
            self.allocate();
        }
    }

    pub fn fill(&mut self, value: f32) {
        if let TensorData::Fp32(buf) = &mut self.data {
            for x in buf.iter_mut() {
                *x = value;
            }
        }
    }

    pub fn data_fp32(&self) -> Option<&[f32]> {
        match &self.data {
            TensorData::Fp32(buf) => Some(buf),
            _ => None,
        }
    }

    pub fn data_fp32_mut(&mut self) -> Option<&mut [f32]> {
        match &mut self.data {
            TensorData::Fp32(buf) => Some(buf),
            _ => None,
        }
    }

    pub fn data_int8(&self) -> Option<&[i8]> {
        match &self.data {
            TensorData::Int8(buf) => Some(buf),
            _ => None,
        }
    }

    pub fn data_int8_mut(&mut self) -> Option<&mut [i8]> {
        match &mut self.data {
            TensorData::Int8(buf) => Some(buf),
            _ => None,
        }
    }

    pub fn scale(&self) -> Option<f32> {
        self.scale
    }

    pub fn set_scale(&mut self, scale: Option<f32>) {
        self.scale = scale;
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Tensor(shape=[{}], dtype={:?}, layout={:?}, numel={}, bytes={}, contiguous={})",
            self.shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(","),
            self.dtype,
            self.layout,
            self.numel,
            self.bytes(),
            self.is_contiguous()
        )
    }
}
