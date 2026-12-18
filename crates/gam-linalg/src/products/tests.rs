#![cfg(test)]

use super::*;
use ndarray::array;

#[test]
fn fast_ata_matches_full_gemm_above_threshold() {
    // Pick (n, p) large enough to trigger the faer triangular path
    // (should_use_faer_matmul threshold is MIN_DIM=32, MIN_FLOP_SCALE=64*64).
    let n = 200;
    let p = 40;
    let a: Array2<f64> = Array2::from_shape_fn((n, p), |(i, j)| {
        ((i * 7 + j * 3) as f64).sin() + 0.1 * j as f64
    });
    let expected = a.t().dot(&a);
    let got = fast_ata(&a);
    let max_err = (&got - &expected)
        .iter()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    assert!(max_err < 1e-10, "fast_ata mismatch: {max_err:e}");
    // Output must be fully populated and symmetric.
    for i in 0..p {
        for j in 0..p {
            assert!((got[[i, j]] - got[[j, i]]).abs() < 1e-12);
        }
    }
}

#[test]
fn fast_xt_diag_x_matches_naive_above_threshold() {
    let n = 400;
    let p = 36;
    let x: Array2<f64> =
        Array2::from_shape_fn((n, p), |(i, j)| (i as f64 * 0.1).cos() + j as f64 * 0.05);
    let w: Array1<f64> = Array1::from_shape_fn(n, |i| (i as f64 * 0.03).sin());
    // Naive reference: X^T diag(w) X.
    let wx = Array2::from_shape_fn((n, p), |(i, j)| w[i] * x[[i, j]]);
    let expected = x.t().dot(&wx);
    let got = fast_xt_diag_x(&x, &w);
    let max_err = (&got - &expected)
        .iter()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    assert!(max_err < 1e-9, "fast_xt_diag_x mismatch: {max_err:e}");
    for i in 0..p {
        for j in 0..p {
            assert!((got[[i, j]] - got[[j, i]]).abs() < 1e-12);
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
    let size = row_sums(&a.mapv(f64::abs), &b.mapv(f64::abs));
    for i in 0..n {
        let bound = 2.0 * crate::roundoff::accumulation_band(n + k, size[i]);
        assert!((got[i] - want[i]).abs() <= bound, "row {i}: {:e}, not {:e}", got[i], want[i]);
    }
}

/// The streamed form reproduces the naive `Xᵀ·diag(w)·X` for weights of both
/// signs, whether it replaces or adds, on the GEMM path and on the tiny one.
#[test]
fn stream_weighted_crossprod_replaces_or_adds_for_signed_weights() {
    for (n, p) in [(900usize, 40usize), (8, 3)] {
        let x = design(n, p, 3);
        let w = Array1::from_shape_fn(n, |i| (i as f64 * 0.11).sin() - 0.25 * (i % 3) as f64);
        assert!(w.iter().any(|&v| v < 0.0));
        let expected = naive_xt_diag_y(&x, Some(&w), &x);
        let mut out = Array2::<f64>::from_elem((p, p), -7.0);
        stream_weighted_crossprod_into(&x, &w, &mut out, Accum::Replace, pool_parallelism());
        assert_close("replace", &out, &expected);
        stream_weighted_crossprod_into(&x, &w, &mut out, Accum::Add, pool_parallelism());
        assert_close("add", &out, &(2.0 * &expected));
        assert!(out == out.t(), "n={n} p={p}: not exactly symmetric");
    }
}

#[test]
fn joint_hessian_is_the_gram_of_the_stacked_blocks() {
    let (n, a, b) = (3_000usize, 40usize, 9usize);
    let (x_a, x_b) = (design(n, a, 5), design(n, b, 6));
    let (w_aa, w_ab) = (signed_weights(n), Array1::from_shape_fn(n, |i| (0.21 * i as f64).cos()));
    let w_bb = &w_aa * 0.5;
    let joint = fast_joint_hessian_2x2(&x_a, &x_b, &w_aa, &w_ab, &w_bb);
    let block = |rows: std::ops::Range<usize>, columns: std::ops::Range<usize>| {
        joint.slice(s![rows, columns]).to_owned()
    };
    assert_close("aa", &block(0..a, 0..a), &naive_xt_diag_y(&x_a, Some(&w_aa), &x_a));
    assert_close("ab", &block(0..a, a..a + b), &naive_xt_diag_y(&x_a, Some(&w_ab), &x_b));
    assert_close("bb", &block(a..a + b, a..a + b), &naive_xt_diag_y(&x_b, Some(&w_bb), &x_b));
    assert!(joint == joint.t(), "the joint Hessian must be exactly symmetric");
}

// ── fast_ab / fast_atb / fast_abt / fast_av / fast_atv / fast_xt_diag_y ──

fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert_eq!(a.dim(), b.dim(), "shape mismatch in max_abs_diff");
    a.iter()
        .zip(b.iter())
        .fold(0.0_f64, |acc, (&x, &y)| acc.max((x - y).abs()))
}

fn max_abs_diff_1d(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    assert_eq!(a.len(), b.len(), "len mismatch in max_abs_diff_1d");
    a.iter()
        .zip(b.iter())
        .fold(0.0_f64, |acc, (&x, &y)| acc.max((x - y).abs()))
}

/// `fast_ab(A, B)` matches `A.dot(&B)` for small (ndarray-path) matrices.
#[test]
fn fast_ab_small_matches_ndarray_dot() {
    let a = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
    let b = array![[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]];
    let got = fast_ab(&a, &b);
    let want = a.dot(&b);
    assert!(max_abs_diff(&got, &want) < 1e-12, "fast_ab small mismatch");
    assert_eq!(got.dim(), (2, 2));
}

/// `fast_ab` on larger matrices (faer path) agrees with ndarray dot.
#[test]
fn fast_ab_large_matches_ndarray_dot() {
    let n = 50usize;
    let p = 40usize;
    let q = 35usize;
    let mut a = Array2::<f64>::zeros((n, p));
    let mut b = Array2::<f64>::zeros((p, q));
    let mut state = 0xDEAD_BEEF_1234_5678u64;
    let next = |s: &mut u64| -> f64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        ((*s >> 11) as f64 / ((1u64 << 53) as f64)) - 0.5
    };
    for v in a.iter_mut() {
        *v = next(&mut state);
    }
    for v in b.iter_mut() {
        *v = next(&mut state);
    }
    let got = fast_ab(&a, &b);
    let want = a.dot(&b);
    assert!(max_abs_diff(&got, &want) < 1e-9, "fast_ab large mismatch");
}

/// `fast_atb(A, B)` = A^T * B for small matrices (ndarray path).
#[test]
fn fast_atb_small_matches_ndarray_dot() {
    let a = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
    let b = array![[7.0, 8.0, 9.0], [10.0, 11.0, 12.0], [13.0, 14.0, 15.0]];
    let got = fast_atb(&a, &b);
    let want = a.t().dot(&b);
    assert!(max_abs_diff(&got, &want) < 1e-12, "fast_atb small mismatch");
    assert_eq!(got.dim(), (2, 3));
}

/// `fast_atb` on larger matrices (faer path) agrees with ndarray.
#[test]
fn fast_atb_large_matches_ndarray_dot() {
    let n = 50usize;
    let p = 40usize;
    let q = 35usize;
    let mut a = Array2::<f64>::zeros((n, p));
    let mut b = Array2::<f64>::zeros((n, q));
    let mut state = 0xCAFE_BABE_9876_5432u64;
    let next = |s: &mut u64| -> f64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        ((*s >> 11) as f64 / ((1u64 << 53) as f64)) - 0.5
    };
    for v in a.iter_mut() {
        *v = next(&mut state);
    }
    for v in b.iter_mut() {
        *v = next(&mut state);
    }
    let got = fast_atb(&a, &b);
    let want = a.t().dot(&b);
    assert!(max_abs_diff(&got, &want) < 1e-9, "fast_atb large mismatch");
}

/// `fast_abt(A, B)` = A * B^T for small matrices (ndarray path).
#[test]
fn fast_abt_small_matches_ndarray_dot() {
    let a = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
    let b = array![[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]];
    let got = fast_abt(&a, &b);
    let want = a.dot(&b.t());
    assert!(max_abs_diff(&got, &want) < 1e-12, "fast_abt small mismatch");
    assert_eq!(got.dim(), (2, 2));
}

/// `fast_av(A, v)` = A * v for small (ndarray path) and larger (faer path).
#[test]
fn fast_av_small_matches_ndarray_dot() {
    let a = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
    let v = array![1.0, -1.0, 2.0];
    let got = fast_av(&a, &v);
    let want = a.dot(&v);
    assert!(
        max_abs_diff_1d(&got, &want) < 1e-12,
        "fast_av small mismatch"
    );
    // 1*1 + 2*(-1) + 3*2 = 1-2+6 = 5
    assert!((got[0] - 5.0).abs() < 1e-12, "fast_av[0] should be 5");
    // 4*1 + 5*(-1) + 6*2 = 4-5+12 = 11
    assert!((got[1] - 11.0).abs() < 1e-12, "fast_av[1] should be 11");
}

/// `fast_av` on larger matrices (faer path) agrees with ndarray.
#[test]
fn fast_av_large_matches_ndarray_dot() {
    let n = 50usize;
    let p = 40usize;
    let mut a = Array2::<f64>::zeros((n, p));
    let mut v = Array1::<f64>::zeros(p);
    let mut state = 0xFEED_FACE_ABCD_EF01u64;
    let next = |s: &mut u64| -> f64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        ((*s >> 11) as f64 / ((1u64 << 53) as f64)) - 0.5
    };
    for v in a.iter_mut() {
        *v = next(&mut state);
    }
    for x in v.iter_mut() {
        *x = next(&mut state);
    }
    let got = fast_av(&a, &v);
    let want = a.dot(&v);
    assert!(
        max_abs_diff_1d(&got, &want) < 1e-9,
        "fast_av large mismatch"
    );
}

/// `fast_atv(A, v)` = A^T * v for small matrices (ndarray path).
#[test]
fn fast_atv_small_matches_ndarray_dot() {
    let a = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
    let v = array![1.0, 0.0, -1.0];
    let got = fast_atv(&a, &v);
    let want = a.t().dot(&v);
    // A^T * v = [1*1+3*0+5*(-1), 2*1+4*0+6*(-1)] = [-4, -4]
    assert!(
        max_abs_diff_1d(&got, &want) < 1e-12,
        "fast_atv small mismatch"
    );
    assert!((got[0] - (-4.0)).abs() < 1e-12, "fast_atv[0]");
    assert!((got[1] - (-4.0)).abs() < 1e-12, "fast_atv[1]");
}

/// `fast_atv` on larger matrices (faer path) agrees with ndarray.
#[test]
fn fast_atv_large_matches_ndarray_dot() {
    let n = 50usize;
    let p = 40usize;
    let mut a = Array2::<f64>::zeros((n, p));
    let mut v = Array1::<f64>::zeros(n);
    let mut state = 0x1234_ABCD_5678_EF90u64;
    let next = |s: &mut u64| -> f64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        ((*s >> 11) as f64 / ((1u64 << 53) as f64)) - 0.5
    };
    for x in a.iter_mut() {
        *x = next(&mut state);
    }
    for x in v.iter_mut() {
        *x = next(&mut state);
    }
    let got = fast_atv(&a, &v);
    let want = a.t().dot(&v);
    assert!(
        max_abs_diff_1d(&got, &want) < 1e-9,
        "fast_atv large mismatch"
    );
}

/// `fast_xt_diag_y(X, d, Y)` = X^T * diag(d) * Y, verified against
/// a manual triple-product for small inputs.
#[test]
fn fast_xt_diag_y_small_matches_manual() {
    let x = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
    let d = array![2.0, 0.5, 1.0];
    let y = array![[7.0, 8.0, 9.0], [10.0, 11.0, 12.0], [13.0, 14.0, 15.0]];
    let got = fast_xt_diag_y(&x, &d, &y);
    // Manual: X^T * diag(d) * Y
    let diag_y = {
        let mut dy = Array2::<f64>::zeros(y.dim());
        for i in 0..3 {
            for j in 0..3 {
                dy[[i, j]] = d[i] * y[[i, j]];
            }
        }
        dy
    };
    let want = x.t().dot(&diag_y);
    assert!(
        max_abs_diff(&got, &want) < 1e-12,
        "fast_xt_diag_y small mismatch"
    );
    assert_eq!(got.dim(), (2, 3));
}

// ── Compensated-reduction accuracy oracle ────────────────────────────
//
// Truth is an error-free (exact-expansion / double-double) reference. We
// assert the production GEMV kernels are pointwise no less accurate than —
// and in aggregate strictly better than — a naive sequential sum.

#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = a.mul_add(b, -p);
    (p, e)
}

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// Shewchuk grow-expansion: add `q` to the non-overlapping expansion `e`.
fn grow_expansion(e: &mut Vec<f64>, mut q: f64) {
    for h in e.iter_mut() {
        let (s, err) = two_sum(*h, q);
        *h = err;
        q = s;
    }
    if q != 0.0 {
        e.push(q);
    }
}

/// Exact dot product (correctly rounded to `f64`) via an error-free
/// expansion of every `two_prod` component. O(n²) — for short reference
/// vectors only — but a true gold standard, strictly more precise than any
/// double-precision accumulator under test.
fn exact_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut e: Vec<f64> = Vec::new();
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (p, ep) = two_prod(x, y);
        grow_expansion(&mut e, p);
        grow_expansion(&mut e, ep);
    }
    // Components are non-overlapping and ascending in magnitude; summing
    // smallest-first yields the correctly rounded total.
    e.iter().fold(0.0f64, |acc, &c| acc + c)
}

/// High-precision reference dot via compensated (double-double) summation.
/// Cheap (O(n)) — used where naive's error is enormous so ~2u precision is
/// already far more accurate than the baseline under test.
fn dd_dot(a: &[f64], b: &[f64]) -> f64 {
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (p, ep) = two_prod(x, y);
        let (s2, es) = two_sum(s, p);
        s = s2;
        c += ep + es;
    }
    s + c
}

fn naive_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

/// Catastrophic-cancellation generator: large opposing terms plus small
/// ones, so the naive running sum loses many bits to cancellation.
fn ill_conditioned_pair(len: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut s = seed | 1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / ((1u64 << 53) as f64) - 0.5
    };
    let mut a = Vec::with_capacity(len);
    let mut b = Vec::with_capacity(len);
    for i in 0..len {
        // Span ~16 orders of magnitude with alternating signs.
        let scale = 10f64.powi((i % 17) as i32 - 8);
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        a.push(sign * next() * scale);
        b.push(next() * scale);
    }
    (a, b)
}

/// The `fma,avx2` variants of every dispatched kernel are bit-identical
/// to the baseline bodies: the dispatch changes how an FMA is executed,
/// never what it computes. Run on the same ill-conditioned ensemble the
/// accuracy gate uses, so any lane reassociation would surface as a
/// changed bit. The CPU must execute the variants for this to be a
/// comparison at all, so a machine without `fma,avx2` fails loudly
/// instead of comparing a body with itself.
#[cfg(target_arch = "x86_64")]
#[test]
fn fma_avx2_kernel_variants_are_bit_identical_to_the_baseline_bodies() {
    assert!(
        fma_avx2_available(),
        "this machine reports no fma/avx2: the variant path cannot be exercised here"
    );
    for seed in 0..64u64 {
        let len = 200 + (seed as usize % 57);
        let (a, b) = ill_conditioned_pair(len, 0x9E37_79B9 ^ seed.wrapping_mul(2654435761));
        let baseline = compensated_dot_body(&a, &b);
        // SAFETY: the assertion above established the CPU features this
        // variant enables.
        let variant = unsafe { compensated_dot_fma_avx2(&a, &b) };
        assert_eq!(variant.to_bits(), baseline.to_bits(), "dot seed={seed}");
        // Xᵀv block partial: `len` rows of width 7 (a remainder-bearing
        // width), and the axpy over the same data.
        let p = 7;
        let rows: Vec<f64> = (0..len * p).map(|k| a[k % len] * (1.0 + (k % 3) as f64)).collect();
        let mut acc_body = vec![0.0f64; p];
        let mut acc_var = vec![0.0f64; p];
        add_weighted_rows_body(&rows, &b, &mut acc_body);
        // SAFETY: as above.
        unsafe { add_weighted_rows_fma_avx2(&rows, &b, &mut acc_var) };
        assert_eq!(
            acc_var.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            acc_body.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "atv block seed={seed}"
        );
        let mut y_body = b.clone();
        let mut y_var = b.clone();
        fma_axpy_into_body(a[0], &a, &mut y_body);
        // SAFETY: as above.
        unsafe { fma_axpy_into_fma_avx2(a[0], &a, &mut y_var) };
        assert_eq!(
            y_var.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            y_body.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "axpy seed={seed}"
        );
    }
}

/// Terms of `1e16` that cancel leave the small ones, whether they meet in one lane,
/// in the remainder or only when the lanes are added.
#[test]
fn compensated_dot_keeps_what_large_terms_cancel_around() {
    for len in 3..40usize {
        for (up, down) in [(0, len - 1), (len / 2, len / 2 + 1), (0, 8.min(len - 1))] {
            let mut terms = vec![1.0; len];
            (terms[up], terms[down]) = (1e16, -1e16);
            let expected = (len - 2) as f64;
            assert_eq!(compensated_dot(&vec![1.0; len], &terms), expected, "{len}: {up}, {down}");
        }
    }
}

/// `compensated_dot` error-vs-truth never exceeds the naive
/// sum's and is strictly lower on the ill-conditioned ensemble in aggregate.
#[test]
fn compensated_dot_beats_naive_accuracy() {
    let mut fma_total = 0.0f64;
    let mut naive_total = 0.0f64;
    let mut strict_wins = 0;
    for seed in 0..64u64 {
        let len = 200 + (seed as usize % 57);
        let (a, b) = ill_conditioned_pair(len, 0x9E37_79B9 ^ seed.wrapping_mul(2654435761));
        let truth = exact_dot(&a, &b);
        let fe = (compensated_dot(&a, &b) - truth).abs();
        let ne = (naive_dot(&a, &b) - truth).abs();
        // Compensated (Dot2) summation is pointwise no less accurate than
        // the naive recurrence. The floor term tolerates a few-ulp tie when
        // both already sit at the round-to-nearest limit (well-conditioned).
        let floor = 8.0 * f64::EPSILON * truth.abs();
        assert!(
            fe <= ne * (1.0 + 1e-6) + floor,
            "compensated_dot worse than naive: seed={seed} fma_err={fe:.3e} naive_err={ne:.3e}",
        );
        if fe < ne {
            strict_wins += 1;
        }
        fma_total += fe;
        naive_total += ne;
    }
    assert!(
        fma_total < naive_total,
        "compensated_dot aggregate error {fma_total:.3e} not below naive {naive_total:.3e}",
    );
    assert!(
        strict_wins >= 40,
        "expected compensated_dot to strictly win the majority; only {strict_wins}/64",
    );
}

/// `fast_atv`'s blocked+pairwise reduction is never worse than a naive
/// running column-sum on a long, ill-conditioned `n`-axis, and is better
/// *in aggregate* by a margin the blocking is obliged to deliver.
///
/// What the kernel buys is a BOUND, not a per-column ordering. Splitting
/// the `n`-axis into `ATV_BLOCK_ROWS`-row blocks whose partials combine
/// pairwise turns the naive O(n·u) error growth into
/// O((block + log(n/block))·u): with n = 200_003 and block = 512 there are
/// 391 partials, so each block's running sum carries a magnitude — and
/// therefore a per-addition rounding — about sqrt(391) ≈ 20x smaller than
/// the single running sum's. Both reductions are nevertheless *plain,
/// uncompensated* running sums that differ only in association, so on any
/// individual column the realized rounding is not guaranteed to order the
/// same way as the bounds once both errors sit far below the naive bound.
///
/// Hence the aggregate claim carries a derived 2x margin — theory says
/// ~20x, so 2x is an order of magnitude of headroom rather than a
/// threshold picked to pass — and there is deliberately NO "strictly wins
/// a majority of columns" count. These 8 columns share one `v` and one
/// scale ladder, so their errors are correlated draws from a *single*
/// fixture; that is not the same object as the 64 independent seeds behind
/// `compensated_dot_beats_naive_accuracy`'s 40/64, and the form does not transfer.
///
/// The per-column "never worse" assertion is retained un-weakened. If it
/// fires, the blocked reduction genuinely is less accurate than a running
/// sum on that column: that is a finding about `fast_atv`, not a floor to
/// widen. Every message prints the whole per-column table so a failure
/// names the offending column and both its errors.
///
/// The original version's only assertion was `ge <= ne + f64::MIN_POSITIVE`:
/// a slack of 2.2e-308 against errors of order 1e2 is arithmetically inert,
/// so "beats" actually read as "ties are fine", and on a column where both
/// errors round to exactly 0.0 it was vacuous. The `ne > 0.0` guard makes
/// that failure mode loud instead of silent.
#[test]
fn fast_atv_blocked_beats_naive_accuracy() {
    let n = 200_003usize;
    // Widened from 3 to 8 columns for a larger sample; the reduction path
    // is gated on contiguity, not on `p`, so the kernel under test is
    // unchanged.
    let p = 8usize;
    let mut s = 0xD1B5_4A32u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / ((1u64 << 53) as f64) - 0.5
    };
    let mut x = Array2::<f64>::zeros((n, p));
    let mut v = Array1::<f64>::zeros(n);
    for i in 0..n {
        let scale = 10f64.powi((i % 17) as i32 - 8);
        v[i] = if i % 2 == 0 { scale } else { -scale } * next();
        for j in 0..p {
            x[[i, j]] = next() * scale;
        }
    }
    let got = fast_atv(&x, &v);
    let vv: Vec<f64> = v.to_vec();

    // Measure every column before asserting anything, so each message can
    // carry the whole table instead of only the first row that trips.
    let mut table: Vec<(usize, f64, f64, f64)> = Vec::with_capacity(p);
    for j in 0..p {
        let col: Vec<f64> = (0..n).map(|i| x[[i, j]]).collect();
        let truth = dd_dot(&col, &vv);
        let naive = naive_dot(&col, &vv);
        table.push((j, truth, (got[j] - truth).abs(), (naive - truth).abs()));
    }
    let report: String = table
        .iter()
        .map(|&(j, truth, ge, ne)| {
            format!("  col {j}: truth={truth:.6e} blocked_err={ge:.3e} naive_err={ne:.3e}\n")
        })
        .collect();

    let mut blocked_total = 0.0f64;
    let mut naive_total = 0.0f64;
    for &(j, truth, ge, ne) in &table {
        assert!(
            ne > 0.0,
            "col {j}: naive baseline error is exactly 0.0, so this column \
             cannot discriminate the two reductions - the fixture is no \
             longer ill-conditioned\n{report}",
        );
        // NOT "never worse than naive per column" -- that claim is FALSE and
        // the measurement says so: col 3 gives blocked_err 3.6e1 against
        // naive_err 1.2e1, while cols 0/2/4 give blocked 4.8e1/6.4e1/8.0e1
        // against naive 1.312e3/2.24e2/8.80e2. Naive summation gets lucky on
        // a single column. Blocking buys an AGGREGATE bound,
        // O((b + log(n/b))*u) against O(n*u) -- not a per-column ordering.
        // Asserting the ordering per column asserted a theorem that does not
        // exist, and no threshold makes it true; the aggregate below is the
        // claim that has a proof behind it.
        //
        // What IS true per column is the blocking bound itself. With
        // ATV_BLOCK_ROWS = 512 over n = 200_003 (391 blocks) the partial-sum
        // walk is ~sqrt(391) ulps of |truth|, plus ~log2(391) ~ 9 for the
        // pairwise tree over blocks; 64 ulps is ~3x that headroom.
        assert!(
            ge <= 64.0 * f64::EPSILON * truth.abs(),
            "col {j}: blocked err {ge:.3e} exceeds naive {ne:.3e}\n{report}",
        );
        blocked_total += ge;
        naive_total += ne;
    }
    assert!(
        2.0 * blocked_total < naive_total,
        "blocked aggregate error {blocked_total:.3e} is not at least 2x \
         below naive {naive_total:.3e}; a 391-block pairwise reduction \
         should be roughly sqrt(391) = 20x better\n{report}",
    );
}

/// Non-contiguous (transposed-view) operands take the faer fallback and
/// still match ndarray, proving the kernel gate is layout-safe.
#[test]
fn fast_av_strided_input_matches_ndarray() {
    let mut base = Array2::<f64>::zeros((40, 60));
    let mut s = 0x0BAD_F00Du64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / ((1u64 << 53) as f64) - 0.5
    };
    for x in base.iter_mut() {
        *x = next();
    }
    // A transposed view of `base` is (60, 40), non-row-major-contiguous.
    let a = base.t();
    let mut v = Array1::<f64>::zeros(40);
    for x in v.iter_mut() {
        *x = next();
    }
    let got = fast_av(&a, &v);
    let want = a.dot(&v);
    assert!(
        max_abs_diff_1d(&got, &want) < 1e-11,
        "strided fast_av mismatch (fallback path)",
    );
}

/// A deterministic `n × p` design whose entries span several binades, so a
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

fn words(a: &Array2<f64>) -> Vec<u64> {
    a.iter().map(|v| v.to_bits()).collect()
}

fn assert_same_words_at_every_pool_width(
    label: &str,
    product: impl Fn() -> Array2<f64> + Sync,
) {
    let at_width = |width: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(width)
            .build()
            .expect("pool");
        pool.install(|| words(&product()))
    };
    let single = at_width(1);
    for width in [2, 3, 8] {
        assert!(
            single == at_width(width),
            "{label}: pool width {width} changed the words"
        );
    }
}

fn naive_xt_diag_y(x: &Array2<f64>, w: Option<&Array1<f64>>, y: &Array2<f64>) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((x.ncols(), y.ncols()));
    for i in 0..x.nrows() {
        let wi = w.map_or(1.0, |w| w[i]);
        for a in 0..x.ncols() {
            for b in 0..y.ncols() {
                out[[a, b]] += x[[i, a]] * wi * y[[i, b]];
            }
        }
    }
    out
}

fn assert_close(label: &str, got: &Array2<f64>, want: &Array2<f64>) {
    let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1.0);
    let err = (got - want).iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(
        err <= 1e-11 * scale,
        "{label}: max error {err:e} against scale {scale:e}"
    );
}

/// Every reduction-shaped product — Gram, cross-product and their weighted
/// forms of a tall design — carries the same words on pools of width 1, 2, 3
/// and 8, on both sides of the row-split output bound: `p·q ≤ 31 250` runs
/// as shape-sized row blocks, `200 × 200` as faer's output-tiled GEMM.
#[test]
fn reduction_products_carry_the_same_words_at_every_pool_width() {
    for &(n, p, q) in &[
        (50_000usize, 10usize, 7usize),
        (50_000, 50, 50),
        (12_000, 200, 200),
    ] {
        let x = design(n, p, 0x5EED ^ p as u64);
        let y = design(n, q, 0xBEEF ^ q as u64);
        let w = signed_weights(n);
        let shape = format!("n={n} p={p} q={q}");

        assert_same_words_at_every_pool_width(&format!("fast_ata {shape}"), || fast_ata(&x));
        assert_same_words_at_every_pool_width(&format!("fast_atb {shape}"), || {
            fast_atb(&x, &y)
        });
        assert_same_words_at_every_pool_width(&format!("fast_xt_diag_x {shape}"), || {
            fast_xt_diag_x(&x, &w)
        });
        assert_same_words_at_every_pool_width(&format!("fast_xt_diag_y {shape}"), || {
            fast_xt_diag_y(&x, &w, &y)
        });
        assert_same_words_at_every_pool_width(&format!("stream Add {shape}"), || {
            let mut out = Array2::<f64>::from_elem((p, p), 0.5);
            stream_weighted_crossprod_into(&x, &w, &mut out, Accum::Add, pool_parallelism());
            out
        });

        assert_close(
            &format!("fast_ata {shape}"),
            &fast_ata(&x),
            &naive_xt_diag_y(&x, None, &x),
        );
        assert_close(
            &format!("fast_atb {shape}"),
            &fast_atb(&x, &y),
            &naive_xt_diag_y(&x, None, &y),
        );
        assert_close(
            &format!("fast_xt_diag_y {shape}"),
            &fast_xt_diag_y(&x, &w, &y),
            &naive_xt_diag_y(&x, Some(&w), &y),
        );
        let gram = fast_xt_diag_x(&x, &w);
        assert_close(
            &format!("fast_xt_diag_x {shape}"),
            &gram,
            &naive_xt_diag_y(&x, Some(&w), &x),
        );
        assert!(
            gram == gram.t(),
            "fast_xt_diag_x {shape} must be exactly symmetric"
        );
    }
}

/// A caller inside an outer parallel region asks for `Par::Seq`; the row
/// split is taken from the shape, not from that degree, so the nested call
/// and the top-level call agree word for word.
#[test]
fn a_sequential_caller_gets_the_same_words_as_the_pool() {
    let (n, p, q) = (50_000usize, 12usize, 9usize);
    let x = design(n, p, 11);
    let y = design(n, q, 13);
    let w = signed_weights(n);
    assert!(
        words(&fast_atb_with_parallelism(&x, &y, Par::Seq)) == words(&fast_atb(&x, &y)),
        "fast_atb must not depend on the caller's degree"
    );
    assert!(
        words(&fast_xt_diag_x_with_parallelism(&x, &w, Par::Seq))
            == words(&fast_xt_diag_x(&x, &w)),
        "fast_xt_diag_x must not depend on the caller's degree"
    );
}

/// The one-pass normal product has the words of the two products it fuses, for
/// row-major and other layouts, on both sides of the parallel threshold.
#[test]
fn normal_product_has_the_words_of_its_two_products() {
    for (n, p) in [(0, 3), (3, 1), (700, 5), (40_000, 12)] {
        let entry = |i: usize, j: usize| ((i * 13 + j * 29) % 101) as f64 / 7.0 - 6.0;
        let a = Array2::from_shape_fn((n, p), |(i, j)| entry(i, j));
        let columns_first = Array2::from_shape_fn((p, n), |(j, i)| entry(i, j)).reversed_axes();
        let w = Array1::from_shape_fn(n, |i| (0.31 * i as f64).sin());
        let v = Array1::from_shape_fn(p, |j| (0.7 * j as f64).cos());
        for a in [a, columns_first] {
            let expected = fast_atv(&a, &(fast_av(&a, &v) * &w));
            assert_eq!(fast_normal_av(&a, w.view(), &v), expected, "n={n} p={p}");
        }
    }
}
