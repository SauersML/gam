//! The sum of a model's penalties at one λ: its root, its log-determinant and the slopes of that,
//! in both frames and in all units. Before it: what each penalty charges, and what it leaves free.

use super::*;
use crate::PenaltySpec;
use gam_linalg::faer_ndarray::FaerEigh;
use gam_linalg::utils::inf_norm;
use ndarray::array;

/// Penalties on `p` coefficients at `lambdas`, and how many directions they charge together.
struct Case {
    name: &'static str,
    p: usize,
    penalties: Vec<CanonicalPenalty>,
    lambdas: Vec<f64>,
    rank: usize,
}

type Part = (Array2<f64>, usize, f64);

impl Case {
    /// Each part is a root, its first column and its λ.
    fn new(name: &'static str, p: usize, rank: usize, parts: Vec<Part>) -> Self {
        let place = |(root, start, lambda): Part| {
            let columns = start..start + root.ncols();
            (CanonicalPenalty::from_root_on(root, columns, p), lambda)
        };
        let (penalties, lambdas) = parts.into_iter().map(place).unzip();
        Self { name, p, penalties, lambdas, rank }
    }

    fn at(&self, scale: f64, frame: PenaltyFrame) -> Result<ReparamResult, EstimationError> {
        let lambdas: Vec<f64> = self.lambdas.iter().map(|lambda| scale * lambda).collect();
        stable_reparameterization(&self.penalties, &lambdas, self.p, None, frame)
    }
}

/// Differences of neighbours with these weights.
fn differences(columns: usize, weights: &[f64]) -> Array2<f64> {
    let rows = columns + 1 - weights.len();
    Array2::from_shape_fn((rows, columns), |(row, column)| {
        column.checked_sub(row).and_then(|at| weights.get(at)).copied().unwrap_or(0.0)
    })
}

/// The penalties of a curve for each of four levels, `bs="fs"`: a bend and a level, on six
/// coefficients that are neighbours or lie among those of the other levels.
fn curves(neighbours: bool) -> Case {
    let (levels, own) = (4, 6);
    let of_all = |root: Array2<f64>| {
        let mut all = Array2::zeros((levels * root.nrows(), levels * own));
        for ((row, column), &value) in root.indexed_iter() {
            for level in 0..levels {
                let place = if neighbours { level * own + column } else { column * levels + level };
                all[[level * root.nrows() + row, place]] = value;
            }
        }
        all
    };
    let bend = of_all(differences(own, &[1.0, -2.0, 1.0]));
    let level = of_all(Array2::from_elem((1, own), 0.4));
    let name = if neighbours { "curves, one by one" } else { "curves, among each other" };
    Case::new(name, 25, levels * 5, vec![(bend, 1, 3e4), (level, 1, 0.2)])
}

/// `RᵀR` has these eigenvalues and one that is 0, in directions between all coordinates.
fn turned(eigenvalues: &[f64]) -> Array2<f64> {
    let p = eigenvalues.len() + 1;
    let normal = Array1::from_shape_fn(p, |i| 1.0 + i as f64);
    let length = normal.dot(&normal);
    Array2::from_shape_fn((p - 1, p), |(row, column)| {
        let one = if row == column { 1.0 } else { 0.0 };
        eigenvalues[row].sqrt() * (one - 2.0 * normal[row] * normal[column] / length)
    })
}

/// Everything that the solve and the criterion read is compared with the sum `Σ λ_k S_k` and its
/// own decomposition: the penalty, its root, the free directions, `log|S|₊` and its slopes
/// `λ_k tr(S⁺S_k)`. A change of the response's units multiplies all λ by one number. An absolute
/// floor for eigenvalues once made them all equal then.
#[test]
fn every_part_describes_the_weighted_sum_of_the_penalties() {
    let bend = |columns| differences(columns, &[1.0, -2.0, 1.0]);
    let step = |columns| differences(columns, &[-1.0, 1.0]);
    // Rows without a pattern, so that each penalty has a part in every direction but the last.
    let mixed = |k: usize| {
        Array2::from_shape_fn((2, 5), |(i, j)| ((1 + k + 3 * i + j).pow(2) as f64).sin())
    };
    let ridge = Array2::eye;
    let cases = [
        Case::new("none", 4, 0, vec![]),
        Case::new("apart", 14, 10, vec![(bend(5), 0, 2.0), (step(5), 5, 0.3), (ridge(3), 10, 5.0)]),
        Case::new(
            "overlapping",
            14,
            12,
            vec![(bend(5), 0, 2.0), (step(5), 5, 0.3), (ridge(3), 10, 5.0), (step(4), 3, 1.5)],
        ),
        Case::new("two on one block", 11, 9, vec![
            (bend(6), 0, 2.0),
            (step(6), 0, 0.5),
            (ridge(4), 6, 3.0),
        ]),
        Case::new("one ridge in another", 14, 6, vec![(ridge(6), 0, 2.0), (ridge(2), 3, 0.3)]),
        Case::new("mixed", 6, 5, vec![(mixed(0), 0, 2.0), (mixed(1), 0, 0.3), (mixed(2), 0, 8.0)]),
        curves(true),
        curves(false),
    ];
    for case in &cases {
        let (p, rank) = (case.p, case.rank);
        let mut sum = Array2::<f64>::zeros((p, p));
        for (penalty, &lambda) in case.penalties.iter().zip(&case.lambdas) {
            let root = penalty.full_width_root();
            sum = sum + root.t().dot(&root) * lambda;
        }
        let largest = inf_norm(sum.iter().copied());
        let (values, vectors) = sum.eigh(Side::Lower).expect("a spectrum");
        let charged = p - rank..p;
        let log_det: f64 = charged.clone().map(|l| values[l].ln()).sum();
        let slopes: Vec<f64> = case
            .penalties
            .iter()
            .zip(&case.lambdas)
            .map(|(penalty, lambda)| {
                let root = penalty.full_width_root();
                let share = |l: usize| {
                    let along = root.dot(&vectors.column(l));
                    lambda * along.dot(&along) / values[l]
                };
                charged.clone().map(share).sum()
            })
            .collect();

        for scale in [1.0, 1e-15, 1e-9, 1e9] {
            for frame in [PenaltyFrame::Original, PenaltyFrame::Transformed] {
                let what = format!("{}, {frame:?}, scale {scale:e}", case.name);
                let found = case.at(scale, frame).expect("a penalty");
                let back = |own: &Array2<f64>| found.qs.dot(own).dot(&found.qs.t());
                assert_eq!(found.e_transformed.dim(), (rank, p), "{what}");
                let square = found.e_transformed.t().dot(&found.e_transformed);
                for (part, own) in [("penalty", &found.s_transformed), ("root", &square)] {
                    let gap = back(own) / scale - &sum;
                    let gap = inf_norm(gap.iter().copied());
                    assert!(gap <= 1e-11 * largest, "{what}: the {part} is off by {gap:e}");
                }
                let free = found.qs.dot(&found.u_truncated);
                assert_eq!(free.dim(), (p, p - rank), "{what}");
                let charge = inf_norm(sum.dot(&free).iter().copied());
                assert!(charge <= 1e-11 * largest, "{what}: {charge:e} on a free direction");
                let gap = free.t().dot(&free) - Array2::<f64>::eye(p - rank);
                assert!(inf_norm(gap.iter().copied()) <= 1e-12, "{what}: {gap}");

                let want = log_det + rank as f64 * scale.ln();
                assert!((found.log_det - want).abs() <= 1e-7, "{what}: {} {want}", found.log_det);
                for (slope, want) in found.det1.iter().zip(&slopes) {
                    assert!((slope - want).abs() <= 1e-7, "{what}: slope {slope}, not {want}");
                }
                assert!((found.det1.sum() - rank as f64).abs() <= 1e-10, "{what}: {}", found.det1);
                for (own, penalty) in found.canonical_transformed.iter().zip(&case.penalties) {
                    let gap = own.full_width_root().dot(&found.qs.t()) - penalty.full_width_root();
                    assert!(inf_norm(gap.iter().copied()) <= 1e-12, "{what}");
                }
            }
        }
    }
}

/// `G` curves of `q` coefficients are `G·q³` work and not `(G·q)³`.
#[test]
fn the_curves_of_a_group_smooth_are_decomposed_apart() {
    for neighbours in [true, false] {
        let case = curves(neighbours);
        let split = precompute_reparam_invariant_from_canonical(&case.penalties, case.p)
            .expect("a split");
        assert_eq!(split.blocks.len(), 4, "{}", case.name);
    }
}

/// What the criterion counts as charged is what the solve charges, and all that is clear of
/// rounding is. With a floor of 1e-8, a sphere's spectrum, which falls through it without a gap,
/// left charged directions among the free ones, and every start was refused (#1802, #4057). Beside
/// a penalty of 1e6 one of 1e-9 is no rounding either (#2454).
#[test]
fn every_direction_above_rounding_is_charged_1802_2454_4057() {
    let falling = [1.0, 1e-2, 1e-4, 1e-6, 5e-9, 1e-10, 1e-11];
    let small = [1.0_f64, 3e-9, 2e-10, 4e-12];
    let diagonal = Array2::from_diag(&Array1::from_iter(small.iter().map(|value| value.sqrt())));
    let one = |column: usize, size: f64| {
        Array2::from_shape_fn((1, 3), |(_, at)| if at == column { size.sqrt() } else { 0.0 })
    };
    for (case, eigenvalues) in [
        (Case::new("falling", 8, 7, vec![(turned(&falling), 0, 1.0)]), falling.to_vec()),
        (
            Case::new("small", 9, 8, vec![(turned(&small), 0, 1.0), (diagonal, 5, 1.0)]),
            small.repeat(2),
        ),
        (
            Case::new("three sizes", 3, 3, vec![
                (one(0, 1e6), 0, 1.0),
                (one(1, 1e-9), 0, 1.0),
                (one(2, 1.0), 0, 1.0),
            ]),
            vec![1e6, 1e-9, 1.0],
        ),
    ] {
        let parts =
            case.penalties.iter().map(|part| (part.local_ref().view(), part.col_range.clone()));
        let counted = balanced_penalty_structural_rank(parts, case.p).expect("a rank");
        assert_eq!(counted, case.rank, "{}", case.name);
        let want: f64 = eigenvalues.iter().map(|value| value.ln()).sum();
        for frame in [PenaltyFrame::Original, PenaltyFrame::Transformed] {
            let found = case.at(1.0, frame).expect("a penalty");
            assert_eq!(found.e_transformed.nrows(), case.rank, "{}", case.name);
            let gap = (found.log_det - want).abs();
            assert!(gap < 1e-5, "{}: {} and not {want}", case.name, found.log_det);
        }
    }
}

/// The bound admits only roundoff: neither the #1802 share of `1.06e-8` on a null column
/// nor a whole penalized mode, both of which mean that the roots and the operator the split
/// was read from disagree.
#[test]
fn a_split_off_by_more_than_roundoff_is_refused_1802() {
    let p = 40;
    let identity = Array2::<f64>::eye(p);
    let (charged, free) = identity.view().split_at(Axis(1), p - 1);
    let (charged, free) = (charged.to_owned(), free.to_owned());
    let band = gam_linalg::roundoff::resolved_eigenvalue_band(&vec![1.0; p], 0.0);
    let tolerance = balanced_null_leakage_tolerance(p, 1, band);
    assert!(tolerance > 0.0 && tolerance < 1e-10, "roundoff-level, got {tolerance:.3e}");
    let check = |share: f64| {
        refuse_inconsistent_split(&charged, &free, &[(0, 0.0, 1.0), (1, share, 1.0)], tolerance)
    };
    check(0.0).expect("clean roots on an orthonormal split");
    for share in [1.06e-8, 1.0] {
        let refusal = check(share).expect_err("more than roundoff").to_string();
        assert!(refusal.contains("penalty 1 keeps a share"), "{refusal}");
    }
    let mut tilted = free.clone();
    tilted[[0, 0]] = 0.2;
    refuse_inconsistent_split(&charged, &tilted, &[], tolerance)
        .expect_err("the two parts of a split are orthogonal");
}

/// An infinite λ was once set to 1e300 in silence. That hid a search that sends away the λ of a
/// direction which nothing identifies (#1379, #1074). 1e300 itself is a number like others.
#[test]
fn an_infinite_strength_is_refused_and_a_large_one_is_not_1074() {
    let at = |lambda: f64| {
        let parts = vec![(array![[1.0, 0.0, 0.0]], 0, lambda), (array![[0.0, 1.0, 0.0]], 0, 3.0)];
        Case::new("two", 3, 2, parts).at(1.0, PenaltyFrame::Transformed)
    };
    assert!(at(f64::INFINITY).is_err());
    let found = at(1e300).expect("a penalty");
    let want = 1e300_f64.ln() + 3.0_f64.ln();
    assert!((found.log_det - want).abs() < 1e-9 * want, "{} and not {want}", found.log_det);
    assert!(found.det1.iter().all(|slope| (slope - 1.0).abs() < 1e-12), "{}", found.det1);
    assert!(found.s_transformed.iter().all(|value| value.is_finite()));
}

/// #1619: at extreme λ the sum `Σ_i λ_i d_iᵀd_i` failed as "indefinite" on roundoff. The rows
/// `d_i` of a second difference, with λ from `1e3` to `1e12`, leave exactly `{1, x}` free, and
/// every other eigenvalue is at least `λ_min·σ_min(D)² ≈ 24`.
#[test]
fn small_eigenvalues_are_resolved_beside_extreme_ones_1619() {
    let count = 12;
    let rows = differences(count, &[1.0, -2.0, 1.0]);
    let roots: Vec<Mat<f64>> =
        rows.rows().into_iter().map(|row| array_to_faer(&row.insert_axis(Axis(0)))).collect();
    let last = (roots.len() - 1) as f64;
    let lambdas: Vec<f64> =
        (0..roots.len()).map(|i| 10_f64.powf(3.0 + 9.0 * i as f64 / last)).collect();
    let spectrum = floored_block_spectrum(&roots, &lambdas, count).expect("a spectrum");
    let d = &spectrum.eigenvalues;
    assert!(d[count - 3] > 20.0, "resolved: {d:?}");
    assert!(d[count - 2] == d[count - 1], "both free directions at the floor: {d:?}");
    assert!(d[count - 1] < 1e-12, "the floor: {d:?}");
}

/// Rounding of either sign becomes 0. A negative eigenvalue beyond it, or one that is no number, is
/// an error with its place (#2469). Where the matrix itself has an error, the band is as wide.
#[test]
fn rounding_in_a_spectrum_is_zero_and_the_rest_is_refused_2469() {
    let read = |mut eigenvalues: Vec<f64>, assembly_band: f64| {
        classify_eigenvalues_strict(&mut eigenvalues, assembly_band, "test").map(|()| eigenvalues)
    };
    for (given, assembly_band, wanted) in [
        (vec![1.0, 0.5, -1e-16, 0.25], 0.0, vec![1.0, 0.5, 0.0, 0.25]),
        (vec![10.0, 1e-15], 0.0, vec![10.0, 0.0]),
        (vec![3.0, 1.5, -1.5e-9], 3e-9, vec![3.0, 1.5, 0.0]),
    ] {
        assert_eq!(read(given, assembly_band).expect("a spectrum"), wanted);
    }
    for (given, assembly_band, at) in
        [(vec![1.0, -1e-2, 0.5], 0.0, 1), (vec![3.0, 1.5, -6e-9], 3e-9, 2)]
    {
        let refused = read(given, assembly_band).expect_err("a negative eigenvalue");
        let place = matches!(refused, EstimationError::PenaltySpectrumIndefinite { index, .. }
            if index == at);
        assert!(place, "{refused}");
    }
    for (given, at) in [(vec![1.0, f64::NAN, 0.5], 1), (vec![1.0, 0.5, f64::INFINITY], 2)] {
        let refused = read(given, 0.0).expect_err("no number");
        let place = matches!(refused, EstimationError::PenaltySpectrumNonFinite { index, .. }
            if index == at);
        assert!(place, "{refused}");
    }
}

fn whole_block(local: Array2<f64>, structure_hint: Option<PenaltyStructureHint>) -> PenaltySpec {
    PenaltySpec::Block { col_range: 0..local.nrows(), local, structure_hint }
}

/// The rank of a penalty is fixed at the start of a search and has to hold at every length scale. A
/// matrix resolves half the digits of its factor, and its smallest charged direction came back as
/// rounding of either sign (#2959).
#[test]
fn a_rank_is_that_of_the_factor_2959() {
    let count = 8;
    // From 1 to 1e-9. The last squares are far below the rounding of the matrix.
    let sizes = Array1::from_shape_fn(count, |i| 10_f64.powf(-9.0 * i as f64 / 7.0));
    let factor = Array2::from_diag(&sizes);
    let local = factor.t().dot(&factor);
    let hint = PenaltyStructureHint::EnergyFactor { factor, declared_nullity: 0 };
    let ranks = |penalty: &PenaltySpec| {
        let one = std::slice::from_ref(penalty);
        penalty_structural_ranks_at_rounding_band(one, count, "test").expect("a rank")
    };
    assert!(ranks(&whole_block(local.clone(), None))[0] < count);
    let penalty = whole_block(local, Some(hint));
    assert_eq!(ranks(&penalty), [count]);
    let (found, _) =
        canonicalize_penalty_specs_at_frozen_ranks(&[penalty], &[0], &[count], count, "test")
            .expect("a root");
    let square = found[0].root.t().dot(&found[0].root);
    for (found, size) in square.diag().iter().zip(&sizes) {
        assert!((found / (size * size) - 1.0).abs() < 1e-6, "{square}");
    }
}

/// #2469: a direction that was charged at the start and is rounding now, of either sign, has no
/// logarithm. Such a trial is refused, and one with a small but clear eigenvalue is not.
#[test]
fn a_trial_that_loses_a_charged_direction_is_refused_2469() {
    let (sine, cosine) = 0.3_f64.sin_cos();
    let turn = array![[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]];
    let at = |last: f64| {
        let local = turn.dot(&Array2::from_diag(&array![1.0, 0.5, last])).dot(&turn.t());
        let penalty = whole_block(local, None);
        canonicalize_penalty_specs_at_frozen_ranks(&[penalty], &[0], &[3], 3, "test")
    };
    for last in [3e-17, -3e-17] {
        let refused = at(last).err().expect("a refusal");
        assert!(matches!(refused, EstimationError::TrialPointRefused { .. }), "{refused}");
        assert!(refused.to_string().contains("own rounding band"), "{refused}");
    }
    assert_eq!(at(1e-6).expect("a penalty").0[0].root.nrows(), 3);
}

/// A Duchon spline has a ridge of `√ε` on its slopes, which it declares free. As charged ones they
/// would tilt the criterion by ½ for each unit of ρ (#1561). A declaration takes directions away
/// and gives none back: a penalty can lose more to the data.
#[test]
fn a_declared_direction_is_free_though_its_eigenvalue_is_not_rounding_1561() {
    let ridge = f64::EPSILON.sqrt();
    let conditioned = array![1.0, 0.5, ridge];
    let single = array![1.0, 0.0, 0.0];
    let declare = |diagonal: &Array1<f64>, free: usize| {
        let penalty = whole_block(Array2::from_diag(diagonal), None);
        canonicalize_penalty_specs(&[penalty], &[free], 3, "test")
    };
    for (diagonal, declared, charged) in [
        (&conditioned, 0, vec![1.0, 0.5, ridge]),
        (&conditioned, 1, vec![1.0, 0.5]),
        (&single, 1, vec![1.0]),
    ] {
        let (penalties, free) = declare(diagonal, declared).expect("a penalty");
        let [penalty] = &penalties[..] else { panic!("{} penalties", penalties.len()) };
        assert_eq!(penalty.root.nrows(), charged.len());
        assert_eq!((penalty.nullity, &free[..]), (3 - charged.len(), &[3 - charged.len()][..]));
        for (found, want) in penalty.positive_eigenvalues.iter().zip(&charged) {
            assert!((found - want).abs() < 1e-15, "{found} and not {want}");
        }
    }
    let (penalties, free) = declare(&conditioned, 3).expect("nothing to charge");
    assert!(penalties.is_empty() && free.is_empty());
    let refused = declare(&conditioned, 4).err().expect("more than there are").to_string();
    assert!(refused.contains("dimension 3") && refused.contains("4 direction(s)"), "{refused}");
}
