use anyhow::{anyhow, Result};
use clap::{Parser, Subcommand, ValueEnum};
use fujin_core::backend::Backend;
use fujin_core::cpu_backend::CpuBackend;
use fujin_core::executor::Executor;
use fujin_core::graph::Graph;
use fujin_core::types::Shape;
use fujin_core::unet2d::build_unet2d;

#[derive(Clone, Copy, ValueEnum)]
enum BackendKind {
    Cpu,
    Gpu,
}

#[derive(Parser)]
#[command(name = "fujin-cli", version = "0.0.1", about = "Fujin CLI")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Execute an ONNX model end-to-end on a backend
    Run {
        /// Path to the ONNX model
        model: String,
        /// Execution backend (cpu | gpu)
        #[arg(long, value_enum, default_value_t = BackendKind::Cpu)]
        backend: BackendKind,
        /// Input tensor shape, e.g. 1,1,28,28 or 1x1x28x28
        #[arg(long)]
        shape: Option<String>,
        /// Fill value for the input tensor (default 0)
        #[arg(long, default_value_t = 0.0)]
        fill: f32,
    },
    /// Build and visualize the complete built-in UNet2D graph
    Unet2d {
        #[arg(long, default_value_t = 3)]
        in_c: i64,
        #[arg(long, default_value_t = 2)]
        out_c: i64,
        #[arg(long, default_value_t = 64)]
        base_c: i64,
        #[arg(long, default_value_t = 256)]
        height: i64,
        #[arg(long, default_value_t = 256)]
        width: i64,
    },
}

fn parse_shape(s: &str) -> Result<Shape> {
    let mut shape = Shape::new();
    let mut cur = String::new();
    for c in s.chars() {
        if c == ',' || c == 'x' {
            if cur.is_empty() {
                return Err(anyhow!("empty dimension"));
            }
            shape.push(cur.parse()?);
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    if cur.is_empty() {
        return Err(anyhow!("empty dimension"));
    }
    shape.push(cur.parse()?);
    Ok(shape)
}

fn print_shape(shape: &Shape) -> String {
    let inner = shape
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(",");
    format!("[{inner}]")
}

fn run_model(
    path: &str,
    backend_kind: BackendKind,
    input_shape: Option<&Shape>,
    fill_value: f32,
) -> Result<i32> {
    let mut g: Graph = fujin_onnx::load(path)?;

    if !g.validate() {
        return Err(anyhow!("Graph validation failed"));
    }

    let inputs = g.inputs().to_vec();
    for input in inputs {
        if let Some(shape) = input_shape {
            g.tensor_mut(input).reshape(shape.clone());
        }
        g.tensor_mut(input).fill(fill_value);
    }

    match backend_kind {
        BackendKind::Cpu => run_with_backend(&mut g, CpuBackend::new()),
        BackendKind::Gpu => run_with_backend(&mut g, fujin_gpu::GpuBackend::new()?),
    }
}

fn run_with_backend<B: Backend>(g: &mut Graph, backend: B) -> Result<i32> {
    let mut exec = Executor::new(g, backend);
    exec.prepare()?;
    exec.run()?;

    println!("Outputs:");
    let outputs = g.outputs().to_vec();
    for out in outputs {
        let tensor = g.tensor(out);
        println!("  shape={}", print_shape(tensor.shape()));
        let n = tensor.numel();
        let data = tensor.data_fp32().unwrap();
        let mut scored: Vec<(f32, i64)> = (0..n).map(|i| (data[i as usize], i)).collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        print!("  top-5: ");
        for (k, (val, idx)) in scored.iter().take(5).enumerate() {
            if k > 0 {
                print!(", ");
            }
            print!("{idx}:{val}");
        }
        println!();
    }
    Ok(0)
}

fn show_unet2d(in_c: i64, out_c: i64, base_c: i64, height: i64, width: i64) -> Result<i32> {
    let g = build_unet2d(in_c, out_c, base_c, height, width)?;
    if !g.validate() {
        return Err(anyhow!("UNet2D graph validation failed"));
    }

    println!("UNet2D graph (in_c={in_c}, out_c={out_c}, base_c={base_c}, {height}x{width})");
    println!(
        "  nodes: {}  tensors: {}",
        g.nodes().len(),
        g.tensors().len()
    );

    println!("  inputs:");
    for t in g.inputs() {
        println!("    {}", print_shape(g.tensor(*t).shape()));
    }

    println!("  graph:");
    let order = g.topological_sort();
    for node_id in order {
        let node = g.node(node_id);
        let ins = node
            .inputs()
            .iter()
            .map(|t| print_shape(g.tensor(*t).shape()))
            .collect::<Vec<_>>()
            .join(", ");
        let outs = node
            .outputs()
            .iter()
            .map(|t| print_shape(g.tensor(*t).shape()))
            .collect::<Vec<_>>()
            .join(", ");
        let name = if node.name().is_empty() {
            String::new()
        } else {
            format!(" '{}'", node.name())
        };
        println!(
            "    {}: {}{} ({ins}) -> ({outs})",
            node.id(),
            node.op_type().name(),
            name
        );
    }

    println!("  outputs:");
    for t in g.outputs() {
        println!("    {}", print_shape(g.tensor(*t).shape()));
    }
    Ok(0)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let code = match cli.command {
        Commands::Run {
            model,
            backend,
            shape,
            fill,
        } => {
            let parsed = match shape.as_deref() {
                Some(s) => Some(parse_shape(s)?),
                None => None,
            };
            run_model(&model, backend, parsed.as_ref(), fill)?
        }
        Commands::Unet2d {
            in_c,
            out_c,
            base_c,
            height,
            width,
        } => show_unet2d(in_c, out_c, base_c, height, width)?,
    };
    std::process::exit(code)
}
