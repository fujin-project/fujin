use super::backend::Backend;
use super::graph::Graph;
use anyhow::{anyhow, Result};

pub struct Executor<'a, B: Backend> {
    graph: &'a mut Graph,
    backend: B,
}

impl<'a, B: Backend> Executor<'a, B> {
    pub fn new(graph: &'a mut Graph, backend: B) -> Self {
        Executor { graph, backend }
    }

    pub fn prepare(&self) -> Result<()> {
        if !self.graph.validate() {
            return Err(anyhow!("Executor: graph validation failed"));
        }
        Ok(())
    }

    pub fn run(&mut self) -> Result<()> {
        let execution_order = self.graph.topological_sort();
        for node_id in execution_order {
            if !self.backend.supports(self.graph.node(node_id)) {
                return Err(anyhow!(
                    "Executor: node {} ({}) is not supported by backend {}",
                    node_id,
                    self.graph.node(node_id).op_type().name(),
                    self.backend.name()
                ));
            }
            let node = self.graph.node(node_id).clone();
            let tensors = self.graph.tensors_mut();
            self.backend.execute(tensors, &node)?;
        }
        Ok(())
    }
}
