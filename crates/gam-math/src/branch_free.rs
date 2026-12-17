//! Row loops that compile to packed instructions, and `e^x − 1`, `e^x` and
//! `ln(1 + x)` without branches or tables for them to inline.
//!
//! The library functions are calls, which keep a loop scalar. Every polynomial
//! here is the function's own Taylor series, cut where its next term is below
//! half a unit roundoff on the reduced argument.

/// Rows evaluated together.
const LANES: usize = 8;

/// What a sweep hands its kernel at one row.
pub struct Row<const P: usize, const I: usize, const O: usize> {
    /// The same at every row.
    pub parameters: [f64; P],
    pub inputs: [f64; I],
    /// What the outputs hold before the row.
    pub outputs: [f64; O],
}

/// One row of a sweep: the outputs it writes and its term in each sum.
pub trait RowKernel<const P: usize, const I: usize, const O: usize, const S: usize> {
    fn at(row: Row<P, I, O>) -> ([f64; O], [f64; S]);
}

/// A sum with the rounding of every addition carried beside it (Knuth's
/// TwoSum), so its error has no factor of the term count.
#[derive(Clone, Copy, Default)]
struct Compensated {
    sum: f64,
    lost: f64,
}

impl Compensated {
    #[inline(always)]
    fn add(self, term: f64) -> Self {
        let sum = self.sum + term;
        let added = sum - self.sum;
        let lost = (self.sum - (sum - added)) + (term - added);
        Self { sum, lost: self.lost + lost }
    }
}

/// Run `K` over every row, writing the outputs in place, and return the
/// compensated sums of its terms. All slices have one length.
///
/// On x86-64 the sweep is compiled for `fma,avx2` too and that copy is picked
/// where the CPU has them. The words are the same either way: an FMA is an FMA,
/// and the lanes keep their order.
pub fn sweep_rows<K, const P: usize, const I: usize, const O: usize, const S: usize>(
    parameters: [f64; P],
    inputs: [&[f64]; I],
    outputs: [&mut [f64]; O],
) -> [f64; S]
where
    K: RowKernel<P, I, O, S>,
{
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "fma,avx2")]
        fn wide<K, const P: usize, const I: usize, const O: usize, const S: usize>(
            parameters: [f64; P],
            inputs: [&[f64]; I],
            outputs: [&mut [f64]; O],
        ) -> [f64; S]
        where
            K: RowKernel<P, I, O, S>,
        {
            sweep_rows_body::<K, P, I, O, S>(parameters, inputs, outputs)
        }
        if std::arch::is_x86_feature_detected!("fma") && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the two probes are for exactly the features `wide` enables.
            return unsafe { wide::<K, P, I, O, S>(parameters, inputs, outputs) };
        }
    }
    sweep_rows_body::<K, P, I, O, S>(parameters, inputs, outputs)
}

#[inline(always)]
fn sweep_rows_body<K, const P: usize, const I: usize, const O: usize, const S: usize>(
    parameters: [f64; P],
    inputs: [&[f64]; I],
    mut outputs: [&mut [f64]; O],
) -> [f64; S]
where
    K: RowKernel<P, I, O, S>,
{
    let mut lengths = inputs.iter().map(|x| x.len()).chain(outputs.iter().map(|y| y.len()));
    let n = lengths.next().unwrap_or(0);
    assert!(lengths.all(|length| length == n), "a row sweep reads slices of one length");
    let whole = n - n % LANES;
    let mut sums = [[Compensated::default(); LANES]; S];
    for start in (0..whole).step_by(LANES) {
        let mut x = [[0.0; LANES]; I];
        for (x, input) in x.iter_mut().zip(&inputs) {
            x.copy_from_slice(&input[start..start + LANES]);
        }
        let mut y = [[0.0; LANES]; O];
        for (y, output) in y.iter_mut().zip(&outputs) {
            y.copy_from_slice(&output[start..start + LANES]);
        }
        for lane in 0..LANES {
            let (written, terms) = K::at(Row {
                parameters,
                inputs: std::array::from_fn(|k| x[k][lane]),
                outputs: std::array::from_fn(|k| y[k][lane]),
            });
            for (y, value) in y.iter_mut().zip(written) {
                y[lane] = value;
            }
            for (sum, term) in sums.iter_mut().zip(terms) {
                sum[lane] = sum[lane].add(term);
            }
        }
        for (y, output) in y.iter().zip(outputs.iter_mut()) {
            output[start..start + LANES].copy_from_slice(y);
        }
    }
    let mut totals = sums.map(|lanes| {
        lanes.into_iter().fold(Compensated::default(), |total, lane| {
            let total = total.add(lane.sum);
            Compensated { sum: total.sum, lost: total.lost + lane.lost }
        })
    });
    for i in whole..n {
        let (written, terms) = K::at(Row {
            parameters,
            inputs: std::array::from_fn(|k| inputs[k][i]),
            outputs: std::array::from_fn(|k| outputs[k][i]),
        });
        for (output, value) in outputs.iter_mut().zip(written) {
            output[i] = value;
        }
        for (total, term) in totals.iter_mut().zip(terms) {
            *total = total.add(term);
        }
    }
    totals.map(|total| total.sum + total.lost)
}

/// The largest `|x|` at which [`exp_m1_exp`] is accurate: `e^x` and its
/// reciprocal are normal numbers there.
pub const EXP_ARGUMENT_LIMIT: f64 = 700.0;

/// The relative rounding of each result here, in unit roundoffs.
pub const FUNCTION_ROUNDINGS: usize = 4;

/// `ln 2` in two parts; the first has 21 trailing zero bits, so its product
/// with an exponent is exact.
const LN_2_HIGH: f64 = 6.931_471_803_691_238e-1;
const LN_2_LOW: f64 = 1.908_214_929_270_587_7e-10;

/// `1.5·2⁵²`: adding it rounds a number to an integer, held in the low bits.
const TO_INTEGER: f64 = 6_755_399_441_055_744.0;

const ONE_BITS: u64 = 1.0_f64.to_bits();
/// `√½`: a mantissa is taken in `[√½, √2)`.
const ROOT_HALF_BITS: u64 = std::f64::consts::FRAC_1_SQRT_2.to_bits();

/// `1/k!` for `k = 2..=14`.
const INVERSE_FACTORIALS: [f64; 13] = {
    let mut values = [0.0; 13];
    let mut factorial = 1.0;
    let mut k = 0;
    while k < values.len() {
        factorial *= (k + 2) as f64;
        values[k] = 1.0 / factorial;
        k += 1;
    }
    values
};

/// `1/(2k + 1)` for `k = 1..=11`.
const ODD_RECIPROCALS: [f64; 11] = {
    let mut values = [0.0; 11];
    let mut k = 0;
    while k < values.len() {
        values[k] = 1.0 / (2 * k + 3) as f64;
        k += 1;
    }
    values
};

/// `(e^x − 1, e^x)` for `|x| ≤` [`EXP_ARGUMENT_LIMIT`]; meaningless past it.
#[inline(always)]
pub fn exp_m1_exp(x: f64) -> (f64, f64) {
    let shifted = x.mul_add(std::f64::consts::LOG2_E, TO_INTEGER);
    let k = shifted - TO_INTEGER;
    // x = k ln 2 + r, with `lost` the part of `r` its rounding drops.
    let high = (-k).mul_add(LN_2_HIGH, x);
    let low = k * LN_2_LOW;
    let r = high - low;
    let lost = (high - r) - low;
    let mut series = INVERSE_FACTORIALS[12];
    let mut j = 12;
    while j > 0 {
        j -= 1;
        series = series.mul_add(r, INVERSE_FACTORIALS[j]);
    }
    let reduced = series.mul_add(r * r, lost) + r;
    let scale = f64::from_bits(shifted.to_bits().wrapping_add(1023) << 52);
    (scale.mul_add(reduced, scale - 1.0), scale.mul_add(reduced, scale))
}

/// `ln(1 + x)` for finite `x > −1`.
#[inline(always)]
pub fn ln_1p(x: f64) -> f64 {
    let y = 1.0 + x;
    let lost = x - (y - 1.0);
    // y = 2^k m.
    let biased = y.to_bits().wrapping_add(ONE_BITS - ROOT_HALF_BITS) >> 52;
    let k = f64::from_bits(biased | (1075 << 52)) - (4_503_599_627_370_496.0 + 1023.0);
    let m = f64::from_bits(y.to_bits().wrapping_sub(biased << 52).wrapping_add(ONE_BITS));
    // ln m = 2 artanh(t) = 2t + 2t(z/3 + z²/5 + …) with z = t², and 2t = d − t·d.
    let d = m - 1.0;
    let t = d / (m + 1.0);
    let z = t * t;
    let mut series = ODD_RECIPROCALS[10];
    let mut j = 10;
    while j > 0 {
        j -= 1;
        series = series.mul_add(z, ODD_RECIPROCALS[j]);
    }
    let small = k.mul_add(LN_2_LOW, lost / y);
    k.mul_add(LN_2_HIGH, d - t.mul_add(d, -2.0 * t * z * series - small))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arguments() -> impl Iterator<Item = f64> {
        let grid = (-4000..=4000).map(|i| f64::from(i) * 0.1723);
        let small = (0..4000).map(|i| 10.0_f64.powf(-16.0 + f64::from(i) * 0.0045));
        grid.chain(small.clone()).chain(small.map(|x| -x)).filter(|x| x.abs() <= EXP_ARGUMENT_LIMIT)
    }

    /// The library functions round within one unit in the last place, so each
    /// comparison allows theirs beside [`FUNCTION_ROUNDINGS`].
    fn assert_close(computed: f64, library: f64, at: f64) {
        let allowed = (FUNCTION_ROUNDINGS + 2) as f64 * 0.5 * f64::EPSILON * library.abs();
        assert!((computed - library).abs() <= allowed, "{computed:e} against {library:e} at {at:e}");
    }

    #[test]
    fn exponentials_match_the_library_over_their_whole_range() {
        let mut count = 0;
        for x in arguments() {
            let (exp_m1, exp) = exp_m1_exp(x);
            assert_close(exp_m1, x.exp_m1(), x);
            assert_close(exp, x.exp(), x);
            count += 1;
        }
        assert!(count > 10_000);
        assert_eq!(exp_m1_exp(0.0), (0.0, 1.0));
    }

    struct ScaledProduct;
    impl RowKernel<1, 2, 2, 1> for ScaledProduct {
        #[inline(always)]
        fn at(row: Row<1, 2, 2>) -> ([f64; 2], [f64; 1]) {
            let Row { parameters: [scale], inputs: [a, b], outputs: [sum, kept] } = row;
            ([sum + scale * a * b, kept.max(a)], [a * b])
        }
    }

    /// Every length around the lane width, so the whole lanes and the rest are
    /// both read.
    #[test]
    fn a_sweep_visits_every_row_once() {
        for n in 0..=3 * LANES {
            let a: Vec<f64> = (0..n).map(|i| i as f64 + 1.0).collect();
            let b: Vec<f64> = (0..n).map(|i| 2.0 - i as f64).collect();
            let (mut sum, mut kept) = (vec![0.5; n], vec![4.0; n]);
            let [total] = sweep_rows::<ScaledProduct, 1, 2, 2, 1>([3.0], [&a, &b], [&mut sum, &mut kept]);
            for i in 0..n {
                assert_eq!((sum[i], kept[i]), (0.5 + 3.0 * a[i] * b[i], a[i].max(4.0)));
            }
            assert_eq!(total, a.iter().zip(&b).map(|(a, b)| a * b).sum::<f64>());
        }
    }

    /// The terms cancel to `n·2⁻⁶⁰`, below the rounding of a plain sum that
    /// passes through `2²⁰`.
    #[test]
    fn a_sweep_keeps_what_its_additions_round_away() {
        let n = 30 * LANES;
        let ones = vec![1.0; n];
        let large = f64::from(1 << 20);
        let small = (-60.0_f64).exp2();
        let terms: Vec<f64> = (0..n)
            .map(|i| match i / LANES % 3 {
                0 => large,
                1 => small,
                _ => -large,
            })
            .collect();
        let (mut sum, mut kept) = (vec![0.0; n], vec![0.0; n]);
        let [total] = sweep_rows::<ScaledProduct, 1, 2, 2, 1>([0.0], [&terms, &ones], [&mut sum, &mut kept]);
        assert_eq!(total, (n / 3) as f64 * small);
        assert_ne!(terms.iter().sum::<f64>(), total);
    }

    #[test]
    fn logarithm_matches_the_library_from_just_above_minus_one_to_overflow() {
        for x in arguments() {
            let y = x.exp_m1();
            if y > -1.0 {
                assert_close(ln_1p(y), y.ln_1p(), y);
            }
        }
        assert_eq!(ln_1p(0.0), 0.0);
        assert_close(ln_1p(f64::MAX), f64::MAX.ln(), f64::MAX);
    }
}
