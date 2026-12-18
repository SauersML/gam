//! Row loops that compile to packed instructions, and `e^x − 1`, `e^x`, `ln(1 + x)` and `ln Φ`
//! without branches or tables for them to inline: a call to the library function keeps a loop
//! scalar.
//!
//! Every polynomial but [`SCALED_TAIL`] is the function's own Taylor series, cut where its next
//! term is below half a unit roundoff on the reduced argument.

use crate::roundoff::CompensatedSum;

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

/// Run `K` over every row, writing the outputs in place, and return the compensated sums of its
/// terms. All slices have one length.
///
/// On x86-64 the sweep is compiled for `fma,avx2` too and that copy is picked where the CPU has
/// them. The words are the same either way: an FMA is an FMA, and the lanes keep their order.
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
    let mut sums = [[CompensatedSum::default(); LANES]; S];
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
                sum[lane].add(term);
            }
        }
        for (y, output) in y.iter().zip(outputs.iter_mut()) {
            output[start..start + LANES].copy_from_slice(y);
        }
    }
    let mut totals = sums.map(|lanes| {
        let mut total = CompensatedSum::default();
        for lane in lanes {
            total.merge(lane);
        }
        total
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
            total.add(term);
        }
    }
    totals.map(CompensatedSum::value)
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

/// `(1 + 2a)·e^{a²} erfc(a)` for `a ≥ 0`, as a polynomial in `(a − 4)/(a + 4)`: its
/// Chebyshev series on `[−1, 1]` from values to 60 digits, cut where every later
/// coefficient is below `5·10⁻¹⁷`. The function itself runs from 1 to 1.13.
const SCALED_TAIL: [f64; 24] = [
    1.232_995_118_625_552_6,
    -0.139_621_116_840_562_3,
    0.015_379_652_102_610_473,
    0.068_097_054_254_669_08,
    -0.101_039_066_035_865_31,
    0.093_732_834_999_094_4,
    -0.066_330_365_820_311_54,
    0.037_167_515_526_555_67,
    -0.016_197_733_981_455_194,
    0.005_031_970_067_657_489,
    -0.000_757_773_707_063_825,
    -0.000_199_257_146_610_911_88,
    0.000_150_623_097_200_186_28,
    -2.439_774_642_243_641_6e-5,
    -1.122_510_187_565_917_8e-5,
    5.706_604_414_895_734e-6,
    2.980_135_380_303_133_3e-7,
    -8.210_939_042_560_568e-7,
    7.115_337_800_585_303e-8,
    1.063_385_561_859_488_4e-7,
    -1.637_177_976_356_696_7e-8,
    -1.234_686_604_382_353e-8,
    1.573_828_377_419_203_7e-9,
    9.311_744_978_232_572e-10,
];

/// The relative rounding of each result of [`neg_log_cdf_and_mills`], in unit
/// roundoffs.
pub const NORMAL_TAIL_ROUNDINGS: usize = 12;

/// `(−ln Φ(q), φ(q)/Φ(q))` at `q = x` and at `q = −x`. On the side where `Φ` is near
/// one, both are at least `e⁻⁷⁰⁰` times a factor of order one.
#[inline(always)]
pub fn neg_log_cdf_and_mills(x: f64) -> [(f64, f64); 2] {
    use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI};
    let distance = x.abs();
    let a = distance * FRAC_1_SQRT_2;
    let t = (a - 4.0) / (a + 4.0);
    let mut series = SCALED_TAIL[23];
    let mut j = 23;
    while j > 0 {
        j -= 1;
        series = series.mul_add(t, SCALED_TAIL[j]);
    }
    // 1/(e^{a²} erfc(a)), at least one.
    let inverse = 2.0_f64.mul_add(a, 1.0) / series;
    let square = distance * distance;
    let lost = distance.mul_add(distance, -square);
    let (_, rounded) = exp_m1_exp((-0.5 * square).max(-EXP_ARGUMENT_LIMIT));
    let density = (-0.5 * lost).mul_add(rounded, rounded);
    let tail = 0.5 * density / inverse;
    let normalizer = FRAC_2_SQRT_PI * FRAC_1_SQRT_2;
    let likely = (-ln_1p(-tail), 0.5 * normalizer * density / (1.0 - tail));
    let unlikely =
        (0.5_f64.mul_add(square, ln_1p(2.0_f64.mul_add(inverse, -1.0))), normalizer * inverse);
    if x >= 0.0 { [likely, unlikely] } else { [unlikely, likely] }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_tails_match_the_scalar_functions() {
        use crate::probability::signed_probit_logcdf_and_mills_ratio;
        let allowed = (NORMAL_TAIL_ROUNDINGS + 8) as f64 * 0.5 * f64::EPSILON;
        for i in -3700..=3700 {
            let x = f64::from(i) * 0.01;
            for (q, (value, mills)) in [x, -x].into_iter().zip(neg_log_cdf_and_mills(x)) {
                let (log_cdf, ratio) = signed_probit_logcdf_and_mills_ratio(q);
                // For `q > 0` the scalar function gives `erfc` the rounded `q/√2`, which
                // moves the upper tail by up to `q² ε`; the exact tails below have no such
                // error.
                let allowed_value = allowed + q.max(0.0).powi(2) * f64::EPSILON;
                assert!((value + log_cdf).abs() <= allowed_value * log_cdf.abs(), "ln Φ({q}): {value:e}, {log_cdf:e}");
                assert!((mills - ratio).abs() <= allowed * ratio, "φ/Φ({q}): {mills:e}, {ratio:e}");
            }
        }
        // `1 − Φ(x)`, correctly rounded from 60 digits.
        for (x, tail) in [
            (5.0, 2.866515718791933e-7_f64),
            (9.0, 1.1285884059538405e-19),
            (20.0, 2.7536241186062337e-89),
            (30.0, 4.906713927148187e-198),
            (37.0, 5.725571222524577e-300),
        ] {
            let exact = -(-tail).ln_1p();
            let [(value, _), _] = neg_log_cdf_and_mills(x);
            assert!((value - exact).abs() <= allowed * exact, "ln Φ({x}): {value:e}, {exact:e}");
        }
    }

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
