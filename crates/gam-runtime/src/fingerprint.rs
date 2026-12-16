//! Fingerprints of data and problem specifications: equal inputs give equal
//! keys, whatever memory layout they arrive in.

use ndarray::ArrayView2;
use sha2::{Digest, Sha256};

/// Streaming SHA-256 over counts, strings and matrices. A string and a matrix
/// carry their sizes, so one value cannot run into the next.
#[derive(Default)]
pub struct Fingerprinter(Sha256);

impl Fingerprinter {
    pub fn new() -> Self {
        Self::default()
    }

    fn write_usize(&mut self, value: usize) {
        self.0.update((value as u64).to_le_bytes());
    }

    pub fn write_str(&mut self, value: &str) {
        self.write_usize(value.len());
        self.0.update(value);
    }

    /// The shape, then the rows in logical order, so a transposed or strided view
    /// of the same matrix gives the same key. `-0.0` counts as `0.0`.
    pub fn write_f64_array2(&mut self, values: ArrayView2<'_, f64>) {
        self.write_usize(values.nrows());
        self.write_usize(values.ncols());
        let mut bytes = Vec::with_capacity(values.ncols() * size_of::<f64>());
        for row in values.rows() {
            bytes.clear();
            for &value in row {
                let value = if value == 0.0 { 0.0 } else { value };
                bytes.extend(value.to_le_bytes());
            }
            self.0.update(&bytes);
        }
    }

    /// The first eight bytes of the digest as 16 hex digits.
    pub fn finish_hex(self) -> String {
        let digest = self.0.finalize();
        let head = digest[..8].try_into().expect("a SHA-256 digest has 32 bytes");
        format!("{:016x}", u64::from_le_bytes(head))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, ShapeBuilder, array};

    fn key(write: impl FnOnce(&mut Fingerprinter)) -> String {
        let mut fingerprint = Fingerprinter::new();
        write(&mut fingerprint);
        fingerprint.finish_hex()
    }

    #[test]
    fn a_matrix_has_one_key_in_every_layout_and_another_for_every_other_matrix() {
        let rows = array![[1.0, 2.0, f64::NAN], [4.0, 0.0, 6.0]];
        let expected = key(|f| f.write_f64_array2(rows.view()));

        let mut columns = Array2::zeros((2, 3).f());
        columns.assign(&rows);
        assert_eq!(key(|f| f.write_f64_array2(columns.view())), expected);
        let turned = rows.t().to_owned();
        assert_eq!(key(|f| f.write_f64_array2(turned.t())), expected);
        let mut signed = rows.clone();
        signed[[1, 1]] = -0.0;
        assert_eq!(key(|f| f.write_f64_array2(signed.view())), expected);

        assert_ne!(key(|f| f.write_f64_array2(turned.view())), expected);
        let reshaped = rows.to_shape((3, 2)).expect("six values");
        assert_ne!(key(|f| f.write_f64_array2(reshaped.view())), expected);
        let mut moved = rows.clone();
        moved[[0, 0]] = f64::from_bits(1.0_f64.to_bits() + 1);
        assert_ne!(key(|f| f.write_f64_array2(moved.view())), expected);
    }

    #[test]
    fn strings_do_not_run_into_each_other() {
        let pair = |a: &str, b: &str| {
            key(|f| {
                f.write_str(a);
                f.write_str(b);
            })
        };
        assert_ne!(pair("ab", "c"), pair("a", "bc"));
        assert_eq!(pair("ab", "c"), pair("ab", "c"));
    }
}
