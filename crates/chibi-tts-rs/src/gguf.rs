// Derived from chibi-runtime (Apache-2.0) and changed; see UPSTREAM.md.
//! The tensors and typed keys of a GGUF file, read in place. Every getter refuses a missing or mistyped one.
use std::collections::HashMap;
use std::sync::Arc;

use crate::weights::Weights;

pub struct Tensor {
    /// In PyTorch's order; GGUF lists the innermost dimension first.
    pub shape: Vec<usize>,
    pub weights: Weights,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

pub struct Gguf {
    pub keys: HashMap<String, Value>,
    pub tensors: HashMap<String, Tensor>,
}

impl Gguf {
    fn value(&self, key: &str) -> Result<&Value, String> {
        self.keys.get(key).ok_or_else(|| format!("the file has no key {key}"))
    }

    fn wrong(key: &str, want: &str) -> String {
        format!("key {key} is not {want}")
    }

    pub fn u32(&self, key: &str) -> Result<u32, String> {
        match self.value(key)? {
            Value::U32(v) => Ok(*v),
            _ => Err(Self::wrong(key, "a u32")),
        }
    }

    pub fn usize(&self, key: &str) -> Result<usize, String> {
        self.u32(key).map(|v| v as usize)
    }

    pub fn f32(&self, key: &str) -> Result<f32, String> {
        match self.value(key)? {
            Value::F32(v) => Ok(*v),
            _ => Err(Self::wrong(key, "an f32")),
        }
    }

    pub fn str(&self, key: &str) -> Result<&str, String> {
        match self.value(key)? {
            Value::Str(v) => Ok(v),
            _ => Err(Self::wrong(key, "a string")),
        }
    }

    fn array<T>(&self, key: &str, want: &str, each: impl Fn(&Value) -> Option<T>) -> Result<Vec<T>, String> {
        match self.value(key)? {
            Value::Array(items) => {
                items.iter().map(|v| each(v).ok_or_else(|| Self::wrong(key, want))).collect()
            }
            _ => Err(Self::wrong(key, want)),
        }
    }

    pub fn strings(&self, key: &str) -> Result<Vec<String>, String> {
        self.array(key, "an array of strings", |v| match v {
            Value::Str(s) => Some(s.clone()),
            _ => None,
        })
    }

    pub fn f32s(&self, key: &str) -> Result<Vec<f32>, String> {
        self.array(key, "an array of f32", |v| match v {
            Value::F32(x) => Some(*x),
            _ => None,
        })
    }

    /// The file is `architecture` in `layout`. A model asks this before any other key, so that a file of another model
    /// or layout is refused for that reason and not for a key it lacks.
    pub fn require_layout(&self, architecture: &str, layout: u32) -> Result<(), String> {
        let found = self.str("general.architecture")?;
        if found != architecture {
            return Err(format!("the file is {found}, not {architecture}"));
        }
        let version = self
            .u32("chibi.layout")
            .map_err(|_| format!("the file has no layout; this engine reads layout {layout}"))?;
        if version != layout {
            return Err(format!("the file has layout {version}; this engine reads layout {layout}"));
        }
        Ok(())
    }

    /// The tensor `name`, which must have this shape.
    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<Weights, String> {
        let t = self.tensors.get(name).ok_or_else(|| format!("the file has no tensor {name}"))?;
        if t.shape != shape {
            return Err(format!("{name} has shape {}, expected {}", shape_text(&t.shape), shape_text(shape)));
        }
        Ok(t.weights.clone())
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8], String> {
        let piece = self.bytes[self.at..].get(..count).ok_or("the GGUF file is cut short")?;
        self.at += count;
        Ok(piece)
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String, String> {
        let length = self.u64()? as usize;
        String::from_utf8(self.take(length)?.to_vec()).map_err(|_| "a GGUF string is not UTF-8".to_owned())
    }

    fn value(&mut self, kind: u32) -> Result<Value, String> {
        let bytes = |r: &mut Self, n: usize| r.take(n);
        Ok(match kind {
            0 => Value::U8(bytes(self, 1)?[0]),
            1 => Value::I8(bytes(self, 1)?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(bytes(self, 2)?.try_into().unwrap())),
            3 => Value::I16(i16::from_le_bytes(bytes(self, 2)?.try_into().unwrap())),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(i32::from_le_bytes(bytes(self, 4)?.try_into().unwrap())),
            6 => Value::F32(f32::from_le_bytes(bytes(self, 4)?.try_into().unwrap())),
            7 => Value::Bool(bytes(self, 1)?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let inner = self.u32()?;
                let count = self.u64()? as usize;
                Value::Array((0..count).map(|_| self.value(inner)).collect::<Result<_, _>>()?)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(bytes(self, 8)?.try_into().unwrap())),
            12 => Value::F64(f64::from_le_bytes(bytes(self, 8)?.try_into().unwrap())),
            _ => return Err(format!("unknown GGUF value type {kind}")),
        })
    }
}

/// A tensor shape as text, such as "256 x 1024", for errors.
fn shape_text(shape: &[usize]) -> String {
    shape.iter().map(usize::to_string).collect::<Vec<_>>().join(" x ")
}

pub fn read(bytes: Vec<u8>) -> Result<Gguf, String> {
    let file = Arc::new(bytes);
    let mut r = Reader { bytes: &file, at: 0 };
    if r.u32()? != 0x4655_4747 {
        return Err("not a GGUF file".into());
    }
    r.u32()?;
    let count = r.u64()?;
    let keys = r.u64()?;
    let mut values = HashMap::new();
    for _ in 0..keys {
        let key = r.string()?;
        let kind = r.u32()?;
        values.insert(key, r.value(kind)?);
    }
    let alignment = match values.get("general.alignment") {
        Some(Value::U32(a)) => *a as usize,
        _ => 32,
    };
    let mut infos = Vec::new();
    for _ in 0..count {
        let name = r.string()?;
        let dims = r.u32()? as usize;
        let mut shape = (0..dims).map(|_| r.u64().map(|d| d as usize)).collect::<Result<Vec<_>, _>>()?;
        shape.reverse();
        let kind = r.u32()?;
        infos.push((name, shape, kind, r.u64()? as usize));
    }
    let start = r.at.next_multiple_of(alignment);
    let mut tensors = HashMap::new();
    for (name, shape, kind, offset) in infos {
        let count: usize = shape.iter().product();
        let at = start.saturating_add(offset);
        let weights = match kind {
            1005 => Weights::ternary(&file, at, shape.last().copied().unwrap_or(0), count),
            _ => Weights::at(&file, at, kind, count),
        }
        .map_err(|e| format!("{name}{e}"))?;
        tensors.insert(name, Tensor { shape, weights });
    }
    Ok(Gguf { keys: values, tensors })
}
