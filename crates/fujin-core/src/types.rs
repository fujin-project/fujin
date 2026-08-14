use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DataType {
    FP32,
    FP16,
    INT8,
    UINT8,
}

impl DataType {
    pub fn size(self) -> usize {
        match self {
            DataType::FP32 => 4,
            DataType::FP16 => 2,
            DataType::INT8 => 1,
            DataType::UINT8 => 1,
        }
    }
}

pub type Shape = Vec<i64>;
pub type Strides = Vec<i64>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryLayout {
    NCHW,
    NHWC,
    NCDHW,
    NDHWC,
    GENERIC,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Attr {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Ints(Shape),
}

pub type AttrMap = HashMap<String, Attr>;

pub fn element_count(shape: &Shape) -> i64 {
    shape.iter().product()
}
