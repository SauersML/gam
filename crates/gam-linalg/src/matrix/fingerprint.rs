//! Value identities of matrices, for caches.

/// A 64-bit FNV-1a fingerprint of a dense matrix's shape and every element's
/// bit pattern, in row-major order.
///
/// This is an identity of the VALUES, which is what a cache keyed on a matrix
/// needs. A heap address is not one: an allocation is freed and reused, and a
/// same-shaped matrix that lands at the same address is a different matrix
/// with the same key (gam#2515). The pass is `O(n·p)`, negligible beside the
/// `O(n·p²)` products such caches exist to skip, and bit-exact: `-0.0` and
/// `+0.0` differ, every NaN payload differs, exactly as the arithmetic that
/// consumes the matrix would see them. Any storage hashes by its logical
/// row-major order, so a view and an owned copy of the same values agree and a
/// caller never copies a large matrix just to fingerprint it.
pub fn array2_bits_fingerprint<S: ndarray::Data<Elem = f64>>(
    matrix: &ndarray::ArrayBase<S, ndarray::Ix2>,
) -> u64 {
    let mut hash = Fnv1a::new();
    hash.absorb(matrix.nrows() as u64);
    hash.absorb(matrix.ncols() as u64);
    for value in matrix.iter() {
        hash.absorb(value.to_bits());
    }
    hash.finish()
}

/// FNV-1a over little-endian `u64` words; the one hash every value identity in
/// this module is built from, so two identities of the same bytes agree.
pub(super) struct Fnv1a(u64);

impl Fnv1a {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    pub(super) fn new() -> Self {
        Self(Self::OFFSET)
    }

    pub(super) fn absorb(&mut self, value: u64) {
        for byte in value.to_le_bytes() {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    pub(super) fn finish(self) -> u64 {
        self.0
    }
}
