use super::types::AttrMap;

pub type TensorId = usize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpType {
    Input,
    Constant,
    Add,
    Mul,
    Relu,
    Sigmoid,
    Erf,
    Gelu,
    Softmax,
    LayerNorm,
    MatMul,
    Transpose,
    Split,
    Reshape,
    MaxPool,
    Conv2D,
    Conv3D,
    BatchNorm,
    Concat,
    ConvTranspose2D,
    GlobalAvgPool,
    Flatten,
    Linear,
    QuantizeLinear,
    DequantizeLinear,
    FusedConvRelu,
    WinogradConv2D,
    Unknown,
}

impl OpType {
    pub fn name(self) -> &'static str {
        match self {
            OpType::Input => "Input",
            OpType::Constant => "Constant",
            OpType::Add => "Add",
            OpType::Mul => "Mul",
            OpType::Relu => "Relu",
            OpType::Sigmoid => "Sigmoid",
            OpType::Erf => "Erf",
            OpType::Gelu => "Gelu",
            OpType::Softmax => "Softmax",
            OpType::LayerNorm => "LayerNorm",
            OpType::MatMul => "MatMul",
            OpType::Transpose => "Transpose",
            OpType::Split => "Split",
            OpType::Reshape => "Reshape",
            OpType::MaxPool => "MaxPool",
            OpType::Conv2D => "Conv2D",
            OpType::Conv3D => "Conv3D",
            OpType::BatchNorm => "BatchNorm",
            OpType::Concat => "Concat",
            OpType::ConvTranspose2D => "ConvTranspose2D",
            OpType::GlobalAvgPool => "GlobalAvgPool",
            OpType::Flatten => "Flatten",
            OpType::Linear => "Linear",
            OpType::QuantizeLinear => "QuantizeLinear",
            OpType::DequantizeLinear => "DequantizeLinear",
            OpType::FusedConvRelu => "FusedConvRelu",
            OpType::WinogradConv2D => "WinogradConv2D",
            OpType::Unknown => "Unknown",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Node {
    id: usize,
    name: String,
    op: OpType,
    attrs: AttrMap,
    inputs: Vec<TensorId>,
    outputs: Vec<TensorId>,
    weights: Vec<TensorId>,
}

impl Node {
    pub fn new(id: usize, op: OpType, attrs: AttrMap) -> Self {
        Node {
            id,
            name: String::new(),
            op,
            attrs,
            inputs: Vec::new(),
            outputs: Vec::new(),
            weights: Vec::new(),
        }
    }

    pub fn id(&self) -> usize {
        self.id
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn set_name(&mut self, name: String) {
        self.name = name;
    }

    pub fn op_type(&self) -> OpType {
        self.op
    }

    pub fn attrs(&self) -> &AttrMap {
        &self.attrs
    }

    pub fn inputs(&self) -> &[TensorId] {
        &self.inputs
    }

    pub fn outputs(&self) -> &[TensorId] {
        &self.outputs
    }

    pub fn weights(&self) -> &[TensorId] {
        &self.weights
    }

    pub fn add_input(&mut self, t: TensorId) {
        self.inputs.push(t);
    }

    pub fn add_output(&mut self, t: TensorId) {
        self.outputs.push(t);
    }

    pub fn add_weight(&mut self, t: TensorId) {
        self.weights.push(t);
    }

    pub fn set_op(&mut self, op: OpType) {
        self.op = op;
    }

    pub fn set_attrs(&mut self, attrs: AttrMap) {
        self.attrs = attrs;
    }

    pub fn set_input(&mut self, index: usize, t: TensorId) {
        self.inputs[index] = t;
    }

    pub fn set_outputs(&mut self, outs: Vec<TensorId>) {
        self.outputs = outs;
    }

    pub(crate) fn set_id(&mut self, id: usize) {
        self.id = id;
    }

    pub(crate) fn inputs_mut(&mut self) -> &mut Vec<TensorId> {
        &mut self.inputs
    }

    pub(crate) fn outputs_mut(&mut self) -> &mut Vec<TensorId> {
        &mut self.outputs
    }

    pub(crate) fn weights_mut(&mut self) -> &mut Vec<TensorId> {
        &mut self.weights
    }
}
