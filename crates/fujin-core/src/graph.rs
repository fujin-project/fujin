use super::node::{Node, OpType, TensorId};
use super::tensor::Tensor;
use super::types::{AttrMap, DataType, MemoryLayout, Shape};
use std::collections::VecDeque;

pub type NodeId = usize;

pub struct Graph {
    nodes: Vec<Node>,
    tensors: Vec<Tensor>,
    inputs: Vec<TensorId>,
    outputs: Vec<TensorId>,
}

impl Graph {
    pub fn new() -> Self {
        Graph {
            nodes: Vec::new(),
            tensors: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
        }
    }

    pub fn add_node(&mut self, op: OpType, attrs: AttrMap) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(Node::new(id, op, attrs));
        id
    }

    pub fn add_tensor(&mut self, shape: Shape, dtype: DataType, layout: MemoryLayout) -> TensorId {
        let id = self.tensors.len();
        self.tensors.push(Tensor::new(shape, dtype, layout));
        id
    }

    pub fn add_tensor_fp32(&mut self, shape: Shape) -> TensorId {
        self.add_tensor(shape, DataType::FP32, MemoryLayout::NCHW)
    }

    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id]
    }

    pub fn node_mut(&mut self, id: NodeId) -> &mut Node {
        &mut self.nodes[id]
    }

    pub fn tensor(&self, id: TensorId) -> &Tensor {
        &self.tensors[id]
    }

    pub fn tensor_mut(&mut self, id: TensorId) -> &mut Tensor {
        &mut self.tensors[id]
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn tensors(&self) -> &[Tensor] {
        &self.tensors
    }

    pub fn tensors_mut(&mut self) -> &mut [Tensor] {
        &mut self.tensors
    }

    pub fn inputs(&self) -> &[TensorId] {
        &self.inputs
    }

    pub fn outputs(&self) -> &[TensorId] {
        &self.outputs
    }

    pub fn mark_input(&mut self, t: TensorId) {
        self.inputs.push(t);
    }

    pub fn mark_output(&mut self, t: TensorId) {
        self.outputs.push(t);
    }

    fn find_producer(&self, tensor: TensorId) -> Option<NodeId> {
        self.nodes
            .iter()
            .find(|n| n.outputs().contains(&tensor))
            .map(|n| n.id())
    }

    fn find_consumers(&self, tensor: TensorId) -> Vec<NodeId> {
        self.nodes
            .iter()
            .filter(|n| n.inputs().contains(&tensor))
            .map(|n| n.id())
            .collect()
    }

    pub fn topological_sort(&self) -> Vec<NodeId> {
        let mut in_degree = vec![0usize; self.nodes.len()];
        for (id, node) in self.nodes.iter().enumerate() {
            let mut deg = 0usize;
            for input in node.inputs() {
                if self.find_producer(*input).is_some() {
                    deg += 1;
                }
            }
            in_degree[id] = deg;
        }

        let mut ready: VecDeque<NodeId> = VecDeque::new();
        for (id, deg) in in_degree.iter().enumerate() {
            if *deg == 0 {
                ready.push_back(id);
            }
        }

        let mut order = Vec::with_capacity(self.nodes.len());
        while let Some(node_id) = ready.pop_front() {
            order.push(node_id);
            for output in self.node(node_id).outputs().to_vec() {
                for consumer in self.find_consumers(output) {
                    in_degree[consumer] -= 1;
                    if in_degree[consumer] == 0 {
                        ready.push_back(consumer);
                    }
                }
            }
        }
        order
    }

    pub fn dead_code_elimination(&mut self) {
        let order = self.topological_sort();
        let mut live: Vec<bool> = vec![false; self.tensors.len()];
        for node_id in &order {
            let node = self.node(*node_id);
            for t in node.inputs() {
                live[*t] = true;
            }
            for t in node.weights() {
                live[*t] = true;
            }
        }
        for t in &self.outputs {
            live[*t] = true;
        }
        self.nodes
            .retain(|node| node.outputs().is_empty() || node.outputs().iter().any(|t| live[*t]));
    }

    pub fn validate(&self) -> bool {
        !self.has_cycle()
    }

    pub fn has_cycle(&self) -> bool {
        self.topological_sort().len() != self.nodes.len()
    }
}

impl std::fmt::Display for Graph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(
            f,
            "Graph({} nodes, {} tensors)",
            self.nodes.len(),
            self.tensors.len()
        )?;
        for node in &self.nodes {
            writeln!(
                f,
                "  Node[{}] {}{}",
                node.id(),
                node.op_type().name(),
                if node.name().is_empty() {
                    String::new()
                } else {
                    format!(" '{}'", node.name())
                }
            )?;
        }
        Ok(())
    }
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}
