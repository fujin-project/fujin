use super::node::Node;
use super::tensor::Tensor;
use anyhow::Result;

/// Common interface for execution backends. The executor drives the graph
/// through this trait, so a backend only needs to implement dispatch.
pub trait Backend {
    fn name(&self) -> &'static str;

    fn supports(&self, node: &Node) -> bool;

    /// Executes a single node. `tensors` gives access to every tensor in the
    /// graph (allows backends to read inputs and write outputs).
    fn execute(&mut self, tensors: &mut [Tensor], node: &Node) -> Result<()>;
}
