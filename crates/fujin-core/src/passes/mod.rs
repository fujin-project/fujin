//! Graph optimization passes. Each pass transforms the `Graph` in place and
//! is validated by numerical parity against the un-optimized graph (see the
//! CLI `optimize` command and the per-pass tests).
//!
//! Pipeline order (PLAN_MATH §3.4): Pruning -> Fusion -> Quantization ->
//! Int8Kernel -> Winograd.

pub mod fusion;
pub mod int8_kernel;
pub mod pruning;
pub mod quantization;
pub mod winograd;

use super::graph::Graph;
use anyhow::Result;
use std::any::Any;

pub trait Pass {
    fn name(&self) -> &'static str;

    fn run(&mut self, graph: &mut Graph) -> Result<()>;

    /// Downcast support for inspecting pass results (e.g. per-layer
    /// sparsity). Returns `None` for non-'static passes such as `FusionPass`.
    fn as_any(&self) -> Option<&dyn Any> {
        None
    }
}

/// Queued pipeline of passes. Runs each pass in insertion order.
pub struct PassManager {
    passes: Vec<Box<dyn Pass>>,
}

impl Default for PassManager {
    fn default() -> Self {
        Self::new()
    }
}

impl PassManager {
    pub fn new() -> Self {
        PassManager { passes: Vec::new() }
    }

    pub fn add_pass(&mut self, pass: Box<dyn Pass>) {
        self.passes.push(pass);
    }

    pub fn passes(&self) -> &[Box<dyn Pass>] {
        &self.passes
    }

    pub fn run_all(&mut self, graph: &mut Graph) -> Result<()> {
        for pass in &mut self.passes {
            pass.run(graph)?;
        }
        Ok(())
    }
}

pub fn run_pipeline(graph: &mut Graph, passes: &mut [Box<dyn Pass>]) -> Result<()> {
    for pass in passes {
        pass.run(graph)?;
    }
    Ok(())
}
