#![cfg(test)]

use super::*;
use crate::roundoff::accumulation_growth;

/// A deterministic `n × p` matrix whose entries span several binades, so a
/// change of summation order moves low-order bits.
fn design(n: usize, p: usize, seed: u64) -> Array2<f64> {
    let mut state = seed;
    Array2::from_shape_fn((n, p), |_| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = (state >> 11) as f64 / (1_u64 << 53) as f64;
        (unit - 0.5) * (1.0 + 7.0 * unit)
    })
}

fn signed_weights(n: usize) -> Array1<f64> {
    Array1::from_shape_fn(n, |i| (0.37 * i as f64).sin() + 0.25)
}

/// `Xᵀ·diag(w)·Y` entry by entry, and what a sum of the same terms in any order
/// may differ from it by.
struct WrittenOut {
    sums: Array2<f64>,
    bound: Array2<f64>,
}

impl WrittenOut {
    fn new(x: ArrayView2<'_, f64>, w: Option<&Array1<f64>>, y: ArrayView2<'_, f64>) -> Self {
        let mut sums = Array2::<f64>::zeros((x.ncols(), y.ncols()));
        let mut sizes = sums.clone();
        for (i, (x, y)) in x.rows().into_iter().zip(y.rows()).enumerate() {
            let weight = w.map_or(1.0, |w| w[i]);
            for (a, &x) in x.iter().enumerate() {
                for (b, &y) in y.iter().enumerate() {
                    sums[[a, b]] += x * weight * y;
                    sizes[[a, b]] += (x * weight * y).abs();
                }
            }
        }
        // Either of the two sums is within γ of the exact one.
        Self { sums, bound: sizes * (2.0 * accumulation_growth(x.nrows() + 3)) }
    }

    fn holds(&self, label: &str, got: &Array2<f64>) {
        assert_eq!(got.dim(), self.sums.dim(), "{label}");
        for (at, &got) in got.indexed_iter() {
            let (want, bound) = (self.sums[at], self.bound[at]);
            assert!((got - want).abs() <= bound, "{label} {at:?}: {got:e}, not {want:e} ± {bound:e}");
        }
    }
}

/// Several threads split a result this wide into parts. A split at 4,681, which is no whole number of
/// vectors, let one part overwrite the packed end of the part before it (private-gemm-x86 0.1.20, with
/// a third-level cache of 32 MB).
#[test]
fn a_product_wider_than_one_part_is_the_sum_of_its_products() {
    let (n, k) = (5000, 392);
    let (a, b) = (design(n, k, 11), design(k, n, 12));
    let row_sums = |a: &Array2<f64>, b: &Array2<f64>| fast_av(a, &fast_av(b, &Array1::ones(n)));
    let got = fast_av(&fast_ab(&a, &b), &Array1::ones(n));
    let want = row_sums(&a, &b);
    let bound = row_sums(&a.mapv(f64::abs), &b.mapv(f64::abs)) * (2.0 * accumulation_growth(n + k));
    for i in 0..n {
        assert!((got[i] - want[i]).abs() <= bound[i], "row {i}: {:e}, not {:e}", got[i], want[i]);
    }
}

/// Every product, on both sides of the size from which faer computes it and in
/// both storage orders.
#[test]
fn a_product_is_the_sum_of_its_products() {
    for (m, k, n) in [(2, 3, 2), (60, 40, 35), (3, 900, 40), (3, 0, 2)] {
        let (a, b, w) = (design(m, k, 1), design(k, n, 2), signed_weights(k));
        let by_columns = a.t().as_standard_layout().into_owned();
        let plain = WrittenOut::new(a.t(), None, b.view());
        let weighted = WrittenOut::new(a.t(), Some(&w), b.view());
        for a in [a.view(), by_columns.t()] {
            plain.holds("A·B", &fast_ab(&a, &b));
            plain.holds("A·Bᵀ", &fast_abt(&a, &b.t()));
            plain.holds("Aᵀ·B", &fast_atb(&a.t(), &b));
            weighted.holds("Xᵀ·diag(w)·Y", &fast_xt_diag_y(&a.t(), &w, &b));
            let (mut strided, mut contiguous) = (plain.sums.clone(), plain.sums.clone());
            for (j, column) in b.columns().into_iter().enumerate() {
                strided.column_mut(j).assign(&fast_av(&a, &column));
                contiguous.column_mut(j).assign(&fast_av(&a, &column.to_owned()));
            }
            plain.holds("A·v", &strided);
            plain.holds("A·v of a contiguous v", &contiguous);
            for (j, column) in b.columns().into_iter().enumerate() {
                strided.column_mut(j).assign(&fast_atv(&a.t(), &column));
                contiguous.column_mut(j).assign(&fast_atv(&a.t(), &column.to_owned()));
            }
            plain.holds("Aᵀ·v", &strided);
            plain.holds("Aᵀ·v of a contiguous v", &contiguous);
        }
    }
}

/// A product that sums over rows has the same words on pools of every width and
/// for a caller inside a parallel region, who asks for `Par::Seq`: split into
/// blocks of rows (up to 31,250 entries), by faer's tiles (200 × 200), or not at
/// all. A Gram matrix is exactly symmetric.
#[test]
fn a_sum_over_rows_has_the_same_words_at_every_degree() {
    for (k, m, n) in [(8, 3, 2), (50_000, 10, 7), (20_000, 50, 50), (2_000, 200, 200)] {
        let (x, y, w) = (design(k, m, 3), design(k, n, 4), signed_weights(k));
        let products = || {
            let mut added = Array2::from_elem((m, m), -7.0);
            stream_weighted_crossprod_into(&x, &w, &mut added, Accum::Replace, pool_parallelism());
            stream_weighted_crossprod_into(&x, &w, &mut added, Accum::Add, pool_parallelism());
            [
                fast_ata(&x),
                fast_xt_diag_x(&x, &w),
                added * 0.5,
                fast_xt_diag_x_with_parallelism(&x, &w, Par::Seq),
                fast_atb(&x, &y),
                fast_atb_with_parallelism(&x, &y, Par::Seq),
                fast_xt_diag_y(&x, &w, &y),
            ]
        };
        let at_width = |width: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(width).build().expect("pool");
            pool.install(products)
        };
        let alone = at_width(1);
        for width in [2, 3, 8] {
            for (place, (got, want)) in at_width(width).iter().zip(&alone).enumerate() {
                assert!(got == want, "product {place} of {k} × {m} on {width} threads");
            }
        }
        let [plain, weighted, added, sequential, cross, cross_sequential, weighted_cross] = &alone;
        WrittenOut::new(x.view(), None, x.view()).holds("XᵀX", plain);
        let gram = WrittenOut::new(x.view(), Some(&w), x.view());
        gram.holds("XᵀWX", weighted);
        gram.holds("XᵀWX added to itself", added);
        for gram in [plain, weighted, added] {
            assert!(gram == gram.t(), "{k} × {m}");
        }
        assert!(weighted == sequential && cross == cross_sequential, "{k} × {m}");
        WrittenOut::new(x.view(), None, y.view()).holds("XᵀY", cross);
        WrittenOut::new(x.view(), Some(&w), y.view()).holds("XᵀWY", weighted_cross);
    }
}

#[test]
fn a_joint_hessian_is_made_of_its_blocks() {
    let (n, a, b) = (3_000, 40, 9);
    let (x_a, x_b) = (design(n, a, 5), design(n, b, 6));
    let (w_aa, w_ab) = (signed_weights(n), Array1::from_shape_fn(n, |i| (0.21 * i as f64).cos()));
    let w_bb = &w_aa * 0.5;
    let joint = fast_joint_hessian_2x2(&x_a, &x_b, &w_aa, &w_ab, &w_bb);
    for (label, x, w, y, block) in [
        ("aa", &x_a, &w_aa, &x_a, s![..a, ..a]),
        ("ab", &x_a, &w_ab, &x_b, s![..a, a..]),
        ("bb", &x_b, &w_bb, &x_b, s![a.., a..]),
    ] {
        WrittenOut::new(x.view(), Some(w), y.view()).holds(label, &joint.slice(block).to_owned());
    }
    assert!(joint == joint.t());
}

/// Sums whose exact value is known: terms of 1e16 that cancel around ones, and
/// `(1 + e)(1 − e) − 1 = −e²`, of which a product rounded to a double keeps nothing.
#[test]
fn compensated_dot_keeps_what_cancels() {
    for len in 3..40 {
        for (up, down) in [(0, len - 1), (len / 2, len / 2 + 1), (0, 8.min(len - 1))] {
            let mut terms = vec![1.0; len];
            (terms[up], terms[down]) = (1e16, -1e16);
            let expected = (len - 2) as f64;
            assert_eq!(compensated_dot(&vec![1.0; len], &terms), expected, "{len}: {up}, {down}");
        }
        let e = (-30.0_f64).exp2();
        let (above, below) = ([1.0 + e, 1.0].repeat(len), [1.0 - e, -1.0].repeat(len));
        assert_eq!(compensated_dot(&above, &below), -(len as f64) * e * e, "{len} pairs");
    }
}

/// The error of `Aᵀ·v` grows with the block of rows, not with the rows: one
/// running sum of these 200,000 equal terms is nine times outside the bound.
#[test]
fn a_long_column_is_summed_in_blocks() {
    let (n, p) = (200_000_usize, 3);
    let got = fast_atv(&Array2::from_elem((n, p), 0.1), &Array1::ones(n));
    let want = 0.1 * n as f64;
    let additions = ATV_BLOCK_ROWS + n.div_ceil(ATV_BLOCK_ROWS).ilog2() as usize + 2;
    for got in got {
        assert!((got - want).abs() <= accumulation_growth(additions) * want, "{got}");
    }
}

/// The variants compiled for `fma,avx2` change how a product and a sum are
/// executed, never what they give. A machine without them has nothing to compare
/// and fails.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_compiled_variants_give_the_words_of_the_portable_code() {
    assert!(fma_avx2_available(), "this machine has no fma and avx2");
    for (n, p) in [(200, 7), (513, 8), (77, 19)] {
        // Magnitudes from 1e-16 to 1e16 whose sum cancels.
        let scaled = |seed: u64| {
            let mut x = design(n, p, seed);
            for (i, mut row) in x.rows_mut().into_iter().enumerate() {
                row *= 10f64.powi((i % 17) as i32 - 8);
            }
            x
        };
        let (x, y) = (scaled(7), scaled(8));
        let (x, y) = (x.as_slice().expect("row-major"), y.as_slice().expect("row-major"));
        // SAFETY: the assertion above established the features of both variants.
        let dot = unsafe { compensated_dot_fma_avx2(x, y) };
        assert_eq!(dot.to_bits(), compensated_dot_body(x, y).to_bits());
        let (mut portable, mut compiled) = (vec![0.0; p], vec![0.0; p]);
        add_weighted_rows_body(x, &y[..n], &mut portable);
        // SAFETY: as above.
        unsafe { add_weighted_rows_fma_avx2(x, &y[..n], &mut compiled) };
        assert_eq!(compiled, portable);
    }
}
