//! The layers of a model file by their names in it.
use crate::gguf::Gguf;
use crate::matrix::{Linear, Precision};
use crate::nn::Norm;
use crate::weights::Weights;

pub struct Loader<'g> {
    pub file: &'g Gguf,
    pub precision: Precision,
}

impl Loader<'_> {
    pub fn floats(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        Ok(self.file.tensor(name, shape)?.to_vec(shape.iter().product()))
    }

    pub fn table(&self, name: &str, rows: usize, width: usize) -> Result<Weights, String> {
        let table = self.file.tensor(name, &[rows, width])?;
        // Where the matrices are not the file's own, nothing else needs the file.
        Ok(if self.precision == Precision::Compact { table } else { table.detached() })
    }

    pub fn norm(&self, name: &str, width: usize) -> Result<Norm, String> {
        let part = |of: &str| self.floats(&format!("{name}.{of}"), &[width]);
        Ok(Norm { weight: part("weight")?, bias: part("bias")? })
    }

    /// `name`.weight, stored as [outputs, inputs], and `name`.bias.
    pub fn linear(&self, name: &str, inputs: usize, outputs: usize) -> Result<Linear, String> {
        let bias = self.floats(&format!("{name}.bias"), &[outputs])?;
        self.matrix(&format!("{name}.weight"), Some(bias), inputs, outputs)
    }

    pub fn matrix(
        &self,
        name: &str,
        bias: Option<Vec<f32>>,
        inputs: usize,
        outputs: usize,
    ) -> Result<Linear, String> {
        Ok(self.of(self.file.tensor(name, &[outputs, inputs])?, bias, inputs, outputs))
    }

    pub fn of(&self, w: Weights, bias: Option<Vec<f32>>, inputs: usize, outputs: usize) -> Linear {
        Linear::new(w, bias, inputs, outputs, self.precision)
    }
}
