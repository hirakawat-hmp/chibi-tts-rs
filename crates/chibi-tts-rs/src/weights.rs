// Derived from chibi-runtime (Apache-2.0) and changed; see UPSTREAM.md.
//! Tensors as a GGUF file stores them, expanded to float32 where they are read. They share the file's bytes, which stay
//! in memory once however many tensors keep to them.
use std::ops::Range;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    F32,
    F16,
    /// A float16 scale and 32 signed bytes.
    Q8,
    /// A float16 scale and minimum, then 32 values of 4 bits: value j in the low half of byte j, 16 + j in the high half.
    Q4,
    /// The same with 64 values: two runs of 32 after one scale and minimum. Type 1004, this engine's own.
    Q4Wide,
    /// A float16 scale and minimum, then 64 values of 3 bits, as `eighths` reads them. Type 1003, this engine's own.
    Q3Wide,
}

impl Kind {
    /// The values of a block and its bytes.
    pub const fn block(self) -> (usize, usize) {
        match self {
            Kind::F32 => (1, 4),
            Kind::F16 => (1, 2),
            Kind::Q8 => (32, 34),
            Kind::Q4 => (32, 20),
            Kind::Q4Wide => (64, 36),
            Kind::Q3Wide => (64, 28),
        }
    }
}

#[derive(Clone)]
pub struct Weights {
    pub kind: Kind,
    file: Arc<Vec<u8>>,
    at: Range<usize>,
}

impl Weights {
    /// The tensor of `count` values at `start` in `file`, of GGUF's tensor type `kind`.
    pub fn at(file: &Arc<Vec<u8>>, start: usize, kind: u32, count: usize) -> Result<Self, String> {
        let kind = match kind {
            0 => Kind::F32,
            1 => Kind::F16,
            3 => Kind::Q4,
            8 => Kind::Q8,
            1003 => Kind::Q3Wide,
            1004 => Kind::Q4Wide,
            _ => {
                return Err(format!(
                    ": tensor type {kind} is not read (float32, float16, Q8_0, Q4_1, 1003, 1004 and 1005 are)"
                ));
            }
        };
        let (values, bytes) = kind.block();
        if !count.is_multiple_of(values) {
            return Err(" is not a whole number of blocks".into());
        }
        let end = start
            .checked_add(count / values * bytes)
            .filter(|end| *end <= file.len())
            .ok_or(" lies past the end")?;
        Ok(Weights { kind, file: file.clone(), at: start..end })
    }

    /// The tensor of `count` values at `start` in `file`, of type 1005, this engine's own: rows of `width` values that are
    /// -a, 0 or a. A row is a as float16, then its values as the digits 0, 1 and 2, five a byte in base 3 with the first
    /// one lowest. They are kept as blocks of 3 bits, which hold the same values and have their products already.
    pub fn ternary(file: &[u8], start: usize, width: usize, count: usize) -> Result<Self, String> {
        if width == 0 || !width.is_multiple_of(64) || !count.is_multiple_of(width) {
            return Err(" is not rows of a multiple of 64 values".into());
        }
        let size = 2 + width.div_ceil(5);
        let rows = start
            .checked_add(count / width * size)
            .and_then(|end| file.get(start..end))
            .ok_or(" lies past the end")?;
        let mut out = Vec::with_capacity(count / 64 * 28);
        let mut digits = vec![0u8; width.next_multiple_of(5)];
        for row in rows.chunks_exact(size) {
            for (five, b) in digits.chunks_exact_mut(5).zip(&row[2..]) {
                five.copy_from_slice(&[b % 3, b / 3 % 3, b / 9 % 3, b / 27 % 3, b / 81 % 3]);
            }
            for b in (0..width).step_by(64) {
                // As `eighths` reads them. A digit has no third bit, so lines 6 and 7 leave the last word alone.
                let digits: &[u8; 64] = digits[b..b + 64].try_into().unwrap();
                let q = |line: usize, j: usize| digits[8 * line + j];
                out.extend([row[0], row[1], row[0], row[1] ^ 0x80]);
                out.extend((0..8).map(|j| q(0, j) | q(2, j) << 3 | q(6, j) << 6));
                out.extend((0..8).map(|j| q(1, j) | q(3, j) << 3 | q(7, j) << 6));
                out.extend((0..8).map(|j| q(4, j) | q(5, j) << 3));
            }
        }
        Ok(Weights { kind: Kind::Q3Wide, at: 0..out.len(), file: Arc::new(out) })
    }

    /// The same with a copy of its bytes, apart from the file.
    pub fn detached(&self) -> Self {
        Weights { kind: self.kind, file: Arc::new(self.raw().to_vec()), at: 0..self.at.len() }
    }

    /// The bytes in the file.
    pub fn raw(&self) -> &[u8] {
        &self.file[self.at.clone()]
    }

    /// The `count` values from `start`, both whole blocks where the tensor is quantized.
    pub fn part(&self, start: usize, count: usize) -> Self {
        let (values, bytes) = self.kind.block();
        assert!(start.is_multiple_of(values) && count.is_multiple_of(values));
        let size = |count: usize| count / values * bytes;
        let from = self.at.start;
        let at = from + size(start)..from + size(start + count);
        assert!(at.end <= self.at.end);
        Weights { kind: self.kind, file: self.file.clone(), at }
    }

    /// Values `start..start + out.len()` in row-major order.
    pub fn values(&self, start: usize, out: &mut [f32]) {
        let count = out.len();
        match self.kind {
            Kind::F32 => {
                for (o, b) in out.iter_mut().zip(self.raw()[4 * start..4 * (start + count)].chunks_exact(4)) {
                    *o = f32::from_le_bytes(b.try_into().unwrap());
                }
            }
            Kind::F16 => {
                for (o, b) in out.iter_mut().zip(self.raw()[2 * start..2 * (start + count)].chunks_exact(2)) {
                    *o = half([b[0], b[1]]);
                }
            }
            _ => {
                let (values, _) = self.kind.block();
                let mut k = 0;
                while k < count {
                    let (block, within) = ((start + k) / values, (start + k) % values);
                    let take = (values - within).min(count - k);
                    out[k..k + take].copy_from_slice(&self.block(block)[within..within + take]);
                    k += take;
                }
            }
        }
    }

    /// Quantized block `at`, in the first values of the 64.
    #[inline(always)]
    fn block(&self, at: usize) -> [f32; 64] {
        let (values, bytes) = self.kind.block();
        let b = &self.raw()[bytes * at..][..bytes];
        let scale = half([b[0], b[1]]);
        let mut out = [0f32; 64];
        if self.kind == Kind::Q8 {
            out.iter_mut().zip(&b[2..]).for_each(|(o, q)| *o = f32::from(*q as i8) * scale);
            return out;
        }
        let low = half([b[2], b[3]]);
        if self.kind == Kind::Q3Wide {
            let q = eighths(b[4..].try_into().unwrap());
            out.iter_mut().zip(q.as_flattened()).for_each(|(o, q)| *o = f32::from(*q) * scale + low);
            return out;
        }
        for (out, b) in out[..values].chunks_exact_mut(32).zip(b[4..].chunks_exact(16)) {
            for j in 0..16 {
                out[j] = f32::from(b[j] & 15) * scale + low;
                out[16 + j] = f32::from(b[j] >> 4) * scale + low;
            }
        }
        out
    }

    pub fn to_vec(&self, count: usize) -> Vec<f32> {
        let mut out = vec![0f32; count];
        self.values(0, &mut out);
        out
    }

    /// Row `row` of a table `out.len()` wide.
    pub fn row(&self, row: usize, out: &mut [f32]) {
        self.values(row * out.len(), out);
    }

    /// Adds row `row` to `out`.
    pub fn add(&self, row: usize, out: &mut [f32]) {
        let mut line = vec![0f32; out.len()];
        self.row(row, &mut line);
        out.iter_mut().zip(&line).for_each(|(o, v)| *o += v);
    }
}

/// The 64 values of 3 bits in 24 bytes, eight of them a word. Bits 0..3 and 3..6 of the bytes are values: words 0 and 1
/// of the first 16 bytes have lines 0 and 2, 1 and 3, and word 2 has lines 4 and 5. The two bits left in each byte are
/// lines 6 and 7: their low bits in words 0 and 1, their high bits in word 2.
#[inline(always)]
pub fn eighths(b: &[u8; 24]) -> [[u8; 8]; 8] {
    const LOW: u64 = 0x0707_0707_0707_0707;
    const HIGH: u64 = 0x0404_0404_0404_0404;
    const TWO: u64 = 0x0303_0303_0303_0303;
    let [x, y, z]: [u64; 3] =
        std::array::from_fn(|k| u64::from_le_bytes(b[8 * k..8 * k + 8].try_into().unwrap()));
    [
        x & LOW,
        y & LOW,
        (x >> 3) & LOW,
        (y >> 3) & LOW,
        z & LOW,
        (z >> 3) & LOW,
        ((x >> 6) & TWO) | ((z >> 4) & HIGH),
        ((y >> 6) & TWO) | ((z >> 5) & HIGH),
    ]
    .map(u64::to_le_bytes)
}

/// A float16's value.
#[inline(always)]
pub fn half(bytes: [u8; 2]) -> f32 {
    let bits = u32::from(u16::from_le_bytes(bytes));
    let sign = (bits & 0x8000) << 16;
    // The bits moved into float32's places are worth 2^-112 of the value, subnormals included.
    let magnitude = f32::from_bits((bits & 0x7fff) << 13) * f32::from_bits(0x7780_0000);
    let magnitude = if bits & 0x7c00 == 0x7c00 { f32::INFINITY } else { magnitude };
    f32::from_bits(magnitude.to_bits() | sign)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_give_their_values_in_order() {
        let mut q8 = vec![0x00, 0x38, 0, 1, 0xff, 127, 0x81];
        q8.resize(34, 0);
        let w = Weights::at(&Arc::new(q8), 0, 8, 32).unwrap();
        assert_eq!(w.to_vec(32)[..5], [0.0, 0.5, -0.5, 63.5, -63.5]);
        let mut q4 = vec![0x00, 0x34, 0x00, 0xbc];
        q4.extend((0..16u8).map(|j| j | ((15 - j) << 4)));
        let q4 = Arc::new(q4);
        let w = Weights::at(&q4, 0, 3, 32).unwrap();
        let expected: Vec<f32> = (0..16).chain((0..16).rev()).map(|j| j as f32 * 0.25 - 1.0).collect();
        assert_eq!(w.to_vec(32), expected);
        assert!(Weights::at(&q4, 0, 3, 64).is_err() && Weights::at(&q4, 0, 3, 20).is_err());
    }

    #[test]
    fn wide_blocks_give_their_values_in_order() {
        // 0.25 a step from -1. Value j of the 64 is (5 * j + j / 8) % 8.
        let q: Vec<u8> = (0..64).map(|j| ((5 * j + j / 8) % 8) as u8).collect();
        let want: Vec<f32> = q.iter().map(|&q| f32::from(q) * 0.25 - 1.0).collect();
        let head = [0x00, 0x34, 0x00, 0xbc];
        let mut three = head.to_vec();
        three.extend((0..8).map(|j| q[j] | q[16 + j] << 3 | (q[48 + j] & 3) << 6));
        three.extend((0..8).map(|j| q[8 + j] | q[24 + j] << 3 | (q[56 + j] & 3) << 6));
        three.extend(
            (0..8).map(|j| q[32 + j] | q[40 + j] << 3 | (q[48 + j] >> 2) << 6 | (q[56 + j] >> 2) << 7),
        );
        assert_eq!(Weights::at(&Arc::new(three), 0, 1003, 64).unwrap().to_vec(64), want);
        let mut four = head.to_vec();
        for run in q.chunks_exact(32) {
            four.extend((0..16).map(|j| run[j] | run[16 + j] << 4));
        }
        let four = Arc::new(four);
        assert_eq!(Weights::at(&four, 0, 1004, 64).unwrap().to_vec(64), want);
        assert!(Weights::at(&four, 0, 1004, 32).is_err());
    }

    #[test]
    fn ternary_rows_give_their_values_in_order() {
        let digits: Vec<u8> = (0..384).map(|j| ((5 * j + j / 7) % 3) as u8).collect();
        let mut file = vec![9; 3];
        // 0.5 for the first row, 0.25 for the second.
        for (row, a) in digits.chunks_exact(192).zip([[0x00, 0x38], [0x00, 0x34]]) {
            file.extend(a);
            file.extend(row.chunks(5).map(|five| five.iter().rev().fold(0, |byte, d| byte * 3 + d)));
        }
        let want: Vec<f32> = digits
            .iter()
            .enumerate()
            .map(|(j, &d)| (f32::from(d) - 1.0) * if j < 192 { 0.5 } else { 0.25 })
            .collect();
        assert_eq!(Weights::ternary(&file, 3, 192, 384).unwrap().to_vec(384), want);
        assert!(
            Weights::ternary(&file, 4, 192, 384).is_err() && Weights::ternary(&file, 3, 96, 384).is_err()
        );
    }

    #[test]
    fn any_range_gives_the_values_of_the_whole() {
        let raw: Vec<u8> = (0..72).map(|i| if i % 34 == 1 { 0x38 } else { (i * 37 + 11) as u8 }).collect();
        let raw = Arc::new(raw);
        for (kind, count) in [(0, 17), (1, 34), (3, 96), (8, 64), (1003, 128), (1004, 128)] {
            let w = Weights::at(&raw, 0, kind, count).unwrap();
            let all = w.to_vec(count);
            for (start, n) in [(0, 16), (5, 11), (3, 14)] {
                let mut out = vec![0f32; n];
                w.values(start, &mut out);
                let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&out), bits(&all[start..start + n]), "type {kind} from {start}");
            }
        }
    }

    #[test]
    fn half_reads_every_class_of_float16() {
        for (bits, value) in
            [(0x3c00u16, 1.0), (0xc000, -2.0), (0x0001, 2f32.powi(-24)), (0x7bff, 65504.0), (0x8000, -0.0)]
        {
            assert_eq!(half(bits.to_le_bytes()).to_bits(), value.to_bits());
        }
    }
}
