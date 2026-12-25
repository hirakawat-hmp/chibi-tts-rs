//! `py/ref.py` が書いた safetensors を読む。値はすべて32ビット小数。

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use safetensors::{Dtype, SafeTensors};

pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

pub struct Fixture(HashMap<String, Tensor>);

impl Fixture {
    pub fn read(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("{} を読めません", path.display()))?;
        let file = SafeTensors::deserialize(&bytes)?;
        let mut map = HashMap::new();
        for (name, view) in file.tensors() {
            if view.dtype() != Dtype::F32 {
                bail!("{name} が32ビット小数ではありません");
            }
            let data =
                view.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            map.insert(name, Tensor { shape: view.shape().to_vec(), data });
        }
        Ok(Self(map))
    }

    pub fn get(&self, name: &str) -> Result<&Tensor> {
        self.0.get(name).with_context(|| format!("{name} がありません"))
    }

    pub fn data(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.get(name)?.data.clone())
    }
}
