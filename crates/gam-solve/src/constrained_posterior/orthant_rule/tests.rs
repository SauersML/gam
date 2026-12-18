//! The rule on faces captured from fits and on synthetic ones, against independent references, and
//! the one-dimensional law it is built from against closed forms.

use super::*;
use gam_math::probability::{normal_cdf, normal_pdf};
use ndarray::array;

/// Upper limits on coordinates that are non-negative anyway, as walls; `∞` is none.
fn ceilings(upper: &[f64]) -> LinearInequalityConstraints {
    let finite: Vec<usize> = (0..upper.len()).filter(|&k| upper[k].is_finite()).collect();
    LinearInequalityConstraints {
        a: Array2::from_shape_fn((finite.len(), upper.len()), |(wall, k)| {
            if finite[wall] == k { -1.0 } else { 0.0 }
        }),
        b: finite.iter().map(|&k| -upper[k]).collect(),
    }
}

/// Eleven rows of `s(x, shape=monotone_decreasing)` on 300 rows of increasing data, captured from
/// the fit that refused them (#2601).
fn face_2601() -> (Array1<f64>, Array2<f64>) {
    let mean = Array1::from_vec(vec![
        -1.73263658148929162e-01, -1.61028415044015161e-01, -1.53745491056003519e-01,
        -1.14020228922959738e-01, -1.13372022294778579e-01, -5.68386260921473555e-02,
        -2.01787006225858517e-02, 7.79317061445884696e-04, 1.73520774327455551e-03,
        2.00473386863282976e-02, 4.22790949294645502e-02,
    ]);
    let w = Array2::from_shape_vec(
        (11, 11),
        vec![
            4.28613165678045412e-03, -6.40620724624387243e-04, -6.68752057617351208e-04,
            -5.83957865274831135e-04, -5.55233848052857893e-04, -7.90532734874588739e-04,
            -8.09846363272953844e-04, -2.35978352506513071e-04, -4.59953354398140966e-04,
            -2.40276816847910670e-04, -4.66860409610777736e-04, -6.40620724624387243e-04,
            4.30519348418363125e-03, -5.77958088890881253e-04, -7.08255560103122385e-04,
            -6.52329255706248488e-04, -4.23821703180157501e-04, -7.53554384768477959e-04,
            -1.29045376459765944e-04, -2.55856263721782311e-04, -3.25781213177120355e-04,
            -6.88688636712164021e-04, -6.68752057617351208e-04, -5.77958088890881253e-04,
            4.33564940679504254e-03, -6.74857893211149419e-04, -6.22390211789637811e-04,
            -7.39567533429216599e-04, -4.59996677084055332e-04, -3.33480282492368946e-04,
            -7.09611827680745955e-04, -1.43809374573677527e-04, -2.85910172307334801e-04,
            -5.83957865274831135e-04, -7.08255560103122385e-04, -6.74857893211149419e-04,
            4.23561983569142528e-03, -3.68170739599590739e-04, -2.42878795544258373e-04,
            -6.65817316820568449e-04, -7.99047220448408411e-05, -1.55911037671571136e-04,
            -1.76197943321878327e-04, -2.51754204620259080e-04, -5.55233848052857893e-04,
            -6.52329255706248488e-04, -6.22390211789637811e-04, -3.68170739599590739e-04,
            4.29588162752489629e-03, -7.57152955247313302e-04, -2.80188801979815898e-04,
            -2.28980327675770300e-04, -3.66373527157145380e-04, -9.83175770979363879e-05,
            -1.94759571987295659e-04, -7.90532734874588739e-04, -4.23821703180157501e-04,
            -7.39567533429216599e-04, -2.42878795544258373e-04, -7.57152955247313302e-04,
            4.82590971142383366e-03, -2.30789443520484135e-04, 5.11092628516201207e-04,
            4.74012818803116673e-04, -1.01494286876908989e-04, -2.04446376075374456e-04,
            -8.09846363272953844e-04, -7.53554384768477959e-04, -4.59996677084055332e-04,
            -6.65817316820568449e-04, -2.80188801979815898e-04, -2.30789443520484135e-04,
            4.97201788205004890e-03, -9.74102815703460092e-05, -1.93235956110176968e-04,
            5.67517929096417986e-04, 5.90297796785945318e-04, -2.35978352506513071e-04,
            -1.29045376459765944e-04, -3.33480282492368946e-04, -7.99047220448408411e-05,
            -2.28980327675770300e-04, 5.11092628516201207e-04, -9.74102815703460092e-05,
            1.15689169020833748e-03, 1.48276767553545967e-03, -4.51194193048010442e-05,
            -9.11302898497036765e-05, -4.59953354398140966e-04, -2.55856263721782311e-04,
            -7.09611827680745955e-04, -1.55911037671571136e-04, -3.66373527157145380e-04,
            4.74012818803116673e-04, -1.93235956110176968e-04, 1.48276767553545967e-03,
            4.05500634945223787e-03, -8.98171912603273025e-05, -1.81408583551147815e-04,
            -2.40276816847910670e-04, -3.25781213177120355e-04, -1.43809374573677527e-04,
            -1.76197943321878327e-04, -9.83175770979363879e-05, -1.01494286876908989e-04,
            5.67517929096417986e-04, -4.51194193048010442e-05, -8.98171912603273025e-05,
            1.17935427809862667e-03, 1.52706063180176217e-03, -4.66860409610777736e-04,
            -6.88688636712164021e-04, -2.85910172307334801e-04, -2.51754204620259080e-04,
            -1.94759571987295659e-04, -2.04446376075374456e-04, 5.90297796785945318e-04,
            -9.11302898497036765e-05, -1.81408583551147815e-04, 1.52706063180176217e-03,
            4.14230573743777988e-03,
        ],
    )
    .expect("11x11 captured constraint-normal covariance");
    (mean, w)
}

#[derive(serde::Deserialize)]
struct FaceReference {
    mean: Vec<f64>,
    variance: Vec<f64>,
    mean_standard_error: Vec<f64>,
}

#[derive(serde::Deserialize)]
struct FaceFixture {
    mean: Vec<f64>,
    /// The lower triangle, row by row.
    covariance: Vec<Vec<f64>>,
    reference: FaceReference,
}

/// 120 rows of the monotonicity cone `ψ(x_i)ᵀA[k,:] ≥ 0` of a transformation fit, captured where the
/// rule refused them (#979):
///
///   wall depth        -0.87 .. +3.60 sd   (79 rows have the ambient centre infeasible)
///   max |corr|         0.961
///   corr eigenvalues   1.9e-7 .. 18.6      (65 of 120 below 0.1)
///
/// The reference moments are an exact Hamiltonian Monte Carlo run on the
/// same truncated Gaussian — a different algorithm with no separation of
/// variables in it — with its own batch-means standard error carried.
fn face_979() -> (Array1<f64>, Array2<f64>, FaceReference) {
    let fixture: FaceFixture =
        serde_json::from_str(include_str!("../../constrained_posterior_face_979.json"))
            .expect("the #979 face fixture parses");
    let q = fixture.mean.len();
    let mean = Array1::from_vec(fixture.mean);
    let mut covariance = Array2::<f64>::zeros((q, q));
    for (i, row) in fixture.covariance.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            covariance[[i, j]] = *value;
            covariance[[j, i]] = *value;
        }
    }
    (mean, covariance, fixture.reference)
}

/// The effective number of nodes of one replicate, as a share of those evaluated.
fn share_that_counts(rule: &OrthantRule) -> f64 {
    const NODES: usize = 1 << 14;
    let mut weights = Vec::new();
    rule.for_each_block(0, 0, NODES, |block| {
        weights.extend(block.log_weight().iter().copied());
        Ok(())
    })
    .expect("orthant nodes");
    let heaviest = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let (sum, squares) = weights.iter().fold((0.0, 0.0), |(sum, squares), weight| {
        let relative = (weight - heaviest).exp();
        (sum + relative, squares + relative * relative)
    });
    sum * sum / squares / NODES as f64
}

/// Newton's method reaches the saddle point of each face, and the share of the nodes that count
/// stays above what is stated, alone and against the same nodes without the tilt. In the caller's
/// order and without the tilt it is below a twentieth on the first face and below a thousandth on
/// the second, which then can't be certified. The third has twelve normals so close to parallel
/// that given the others each keeps down to 1e-4 of its deviation; the fourth has walls on both
/// sides.
#[test]
fn a_tilted_rule_makes_its_nodes_count() {
    let parallel = Array2::from_shape_fn((12, 12), |(i, j)| {
        let distance = i.abs_diff(j) as f64 / 5.0;
        (-0.5 * distance * distance).exp() + if i == j { 1e-9 } else { 0.0 }
    });
    let waves = Array1::from_shape_fn(12, |i| 5.0 * (0.9 * i as f64).cos());
    let boxed = array![[1.0, 0.7, 0.4], [0.7, 1.0, 0.6], [0.4, 0.6, 1.0]];
    let (mean_2601, w_2601) = face_2601();
    let (mean_979, w_979, _) = face_979();
    for (name, mean, w, upper, least, gain) in [
        ("#2601", mean_2601, w_2601, vec![f64::INFINITY; 11], 0.5, 1.0),
        ("#979", mean_979, w_979, vec![f64::INFINITY; 120], 0.1, 1.0),
        ("nearly parallel", waves, parallel, vec![f64::INFINITY; 12], 0.0, 1.5),
        ("box", array![-1.5, -0.8, 0.3], boxed, vec![1.0, f64::INFINITY, 2.5], 0.0, 0.9),
    ] {
        let mut rule = OrthantRule::new(&mean, &ceilings(&upper), &w).expect("rule");
        let share = share_that_counts(&rule);
        assert!(
            matches!(rule.nodes.tilt_status, TiltStatus::Converged { .. }),
            "{name}: {}",
            rule.nodes.tilt_status
        );
        rule.nodes.tilt.fill(0.0);
        let plain = share_that_counts(&rule);
        assert!(share > least && share > gain * plain, "{name}: {share}, and {plain} without the tilt");
    }
}

/// The certificate reads the worst entry of a covariance. A lattice whose generators nearly add up
/// to an integer in one pair of 96 coordinates left it 30 times worse than independent draws, and
/// the moments of a constrained fit with 60 rows took 40 s.
#[test]
fn no_pair_of_coordinates_is_worse_than_independent_draws() {
    const NODES: usize = 4096;
    const REPLICATES: usize = 32;
    let dimension = 96;
    let bases: Vec<usize> = (2..).filter(|&number| is_prime(number)).take(dimension).collect();
    let mut sum = Array2::<f64>::zeros((dimension, dimension));
    let mut squares = sum.clone();
    for replicate in 0..REPLICATES {
        // Independent draws of these have mean products off by `NODES^(-1/2)`.
        let mut values = Array2::<f64>::zeros((dimension, NODES));
        for ((axis, &base), mut row) in bases.iter().enumerate().zip(values.rows_mut()) {
            let seed = splitmix64_hash((replicate * dimension + axis) as u64);
            let row = row.as_slice_mut().expect("rows are contiguous");
            PermutedDigits::new(base, seed, NODES).write(0, row);
            let mut shorter = [0.0; 700];
            PermutedDigits::new(base, seed, 1000).write(300, &mut shorter);
            let same = |(share, value): (&f64, &f64)| (share - value).abs() < 1e-15;
            assert!(shorter.iter().zip(&row[300..]).all(same), "base {base} depends on the length");
            let mut cells = vec![0; base];
            row[..base].iter().for_each(|&share| cells[(share * base as f64) as usize] += 1);
            assert_eq!(cells, vec![1; base], "base {base} leaves a part of the interval empty");
            row.iter_mut().for_each(|share| *share = (*share - 0.5) * 12.0_f64.sqrt());
        }
        let products = values.dot(&values.t()) / (NODES as f64).sqrt();
        sum += &products;
        squares += &products.mapv(|product| product * product);
    }
    let count = REPLICATES as f64;
    let worst = (0..dimension)
        .flat_map(|i| (0..i).map(move |j| (i, j)))
        .map(|pair| (squares[pair] - sum[pair] * sum[pair] / count) / (count - 1.0))
        .fold(0.0, f64::max);
    // The largest of the 4,560 variances of independent draws, on 31 degrees of freedom, is about 2.2.
    assert!(worst < 3.0, "the worst pair has {worst} times the variance of independent draws");
}

/// Correlation, and not depth, is what made faces impossible to certify (#2601): the captured face
/// is at most three deviations deep.
#[test]
fn every_correlated_face_is_certified_at_any_depth() {
    let (mean, w) = face_2601();
    let captured = truncated_moments(&mean, &ceilings(&vec![f64::INFINITY; mean.len()]), &w);
    assert!(captured.is_ok(), "the captured face: {captured:?}");
    for q in [4, 8, 11] {
        for depth in [0.5, 1.0, 2.0, 4.0] {
            for correlation in [0.0_f64, 0.6, 0.9] {
                let w = Array2::from_shape_fn((q, q), |(i, j)| correlation.powi(i.abs_diff(j) as i32));
                let walls = ceilings(&vec![f64::INFINITY; q]);
                let moments = truncated_moments(&Array1::from_elem(q, -depth), &walls, &w);
                assert!(moments.is_ok(), "{q} rows, depth {depth}, correlation {correlation}: {moments:?}");
            }
        }
    }
}

/// The certified moments of the face of #979 are those of the reference, within both errors.
#[test]
fn the_979_face_has_the_moments_of_its_reference() {
    let (mean, w, reference) = face_979();
    let walls = ceilings(&vec![f64::INFINITY; mean.len()]);
    let (found, covariance) = truncated_moments(&mean, &walls, &w).expect("the face certifies");
    for i in 0..mean.len() {
        let deviation = w[[i, i]].sqrt();
        let band = (3.0 * reference.mean_standard_error[i]).max(0.001 * deviation)
            + 3.0 * ORTHANT_MOMENT_RELATIVE_TOLERANCE * deviation;
        assert!(
            found[i] > 0.0 && (found[i] - reference.mean[i]).abs() < band,
            "coordinate {i}: mean {}, not {} to {band}",
            found[i],
            reference.mean[i]
        );
        let ratio = covariance[[i, i]] / reference.variance[i];
        assert!((ratio - 1.0).abs() < 0.05, "coordinate {i}: variance {ratio} of the reference");
    }
}

#[derive(serde::Deserialize)]
struct WalledFace {
    mean: Vec<f64>,
    covariance: Vec<Vec<f64>>,
    walls: Vec<Vec<f64>>,
    bounds: Vec<f64>,
    reference_mean: Vec<f64>,
    reference_variance: Vec<f64>,
}

/// A face with 25 walls over 11 coordinates, from an interval-censored fit with 300 simulated rows.
/// Some walls have next to nothing left once the first directions are placed. The references are the
/// mean and the variance of 4.2 million draws inside, in the coordinates' own deviations.
#[test]
fn a_face_with_more_walls_than_coordinates_keeps_its_covariance() {
    let fixture: WalledFace =
        serde_json::from_str(include_str!("../../constrained_posterior_face_walls.json"))
            .expect("the face parses");
    let matrix = |rows: &[Vec<f64>]| {
        Array2::from_shape_fn((rows.len(), fixture.mean.len()), |(i, j)| rows[i][j])
    };
    let (mean, w) = (Array1::from_vec(fixture.mean.clone()), matrix(&fixture.covariance));
    let bounds = Array1::from_vec(fixture.bounds.clone());
    let walls = LinearInequalityConstraints { a: matrix(&fixture.walls), b: bounds };
    let deviation = w.diag().mapv(f64::sqrt);

    let face = ordered_face(&mean, &walls, &w).expect("ordered");
    let own = face.rows.select(Axis(0), &face.coordinate);
    // A settled row gives up what is left of it below its resolution. That is up to 1e-6 of its
    // deviation with 11 coordinates, and the moments are right to 3e-3.
    for ((i, j), product) in own.dot(&own.t()).indexed_iter() {
        let gap = (product - w[[i, j]]) / (deviation[i] * deviation[j]);
        assert!(gap.abs() < 2e-6, "the rows of coordinates {i} and {j} are off by {gap:.2e}");
    }

    let (found, covariance) = truncated_moments(&mean, &walls, &w).expect("moments");
    let band = 3.0 * ORTHANT_MOMENT_RELATIVE_TOLERANCE;
    for i in 0..mean.len() {
        let center = found[i] / deviation[i];
        let variance = covariance[[i, i]] / w[[i, i]];
        let references = (fixture.reference_mean[i], fixture.reference_variance[i]);
        assert!(
            (center - references.0).abs() < band && (variance - references.1).abs() < band,
            "coordinate {i}: mean {center}, variance {variance}, not {references:?}"
        );
    }
}

/// The interval law the ordering and the saddle point read, against the
/// textbook forms evaluated directly through `Φ` and `φ`, and its end
/// derivatives against central differences of its own mean.
#[test]
fn the_truncated_standard_normal_matches_its_closed_forms() {
    let direct = |low: f64, high: f64| -> (f64, f64) {
        let mass = normal_cdf(high) - normal_cdf(low);
        ((normal_pdf(low) - normal_pdf(high)) / mass, mass.ln())
    };
    for &(low, high) in &[
        (1.5, f64::INFINITY),
        (-0.5, 1.2),
        (-3.0, -1.0),
        (0.2, 0.9),
        (-2.0, f64::INFINITY),
    ] {
        let law = truncated_standard_normal(low, high).expect("representable");
        let (mean, log_mass) = if high.is_finite() {
            direct(low, high)
        } else {
            (normal_pdf(low) / (1.0 - normal_cdf(low)), (1.0 - normal_cdf(low)).ln())
        };
        assert!(
            (law.mean - mean).abs() < 1e-12 * (1.0 + mean.abs()),
            "[{low}, {high}] mean {} vs direct {mean}",
            law.mean
        );
        assert!(
            (law.log_mass - log_mass).abs() < 1e-12 * (1.0 + log_mass.abs()),
            "[{low}, {high}] log mass {} vs direct {log_mass}",
            law.log_mass
        );
        let h = 1e-5;
        let mean_at = |low: f64, high: f64| truncated_standard_normal(low, high).expect("shifted").mean;
        let [with_low, with_high] = law.end_derivatives(low, high);
        for (name, analytic, difference) in [
            ("low", with_low, mean_at(low + h, high) - mean_at(low - h, high)),
            ("high", with_high, mean_at(low, high + h) - mean_at(low, high - h)),
        ] {
            assert!(
                (analytic - difference / (2.0 * h)).abs() < 1e-7,
                "[{low}, {high}] {name} end: {analytic} vs central difference {}",
                difference / (2.0 * h)
            );
        }
    }
    // Reflection: the slab `[−3, −1]` is the mirror of `[1, 3]`.
    let left = truncated_standard_normal(-3.0, -1.0).expect("left slab");
    let right = truncated_standard_normal(1.0, 3.0).expect("right slab");
    assert!((left.mean + right.mean).abs() < 1e-14);
    assert!((left.log_mass - right.log_mass).abs() < 1e-14);
    let ([near, far], [far_mirrored, near_mirrored]) =
        (right.end_derivatives(1.0, 3.0), left.end_derivatives(-3.0, -1.0));
    assert!((near - near_mirrored).abs() < 1e-12 && (far - far_mirrored).abs() < 1e-12);
    // Deep tail: the half-line at 30 sd has the Mills mean `30 + 1/30 − …`
    // and a finite log mass; nothing here goes through `1 − Φ`.
    let deep = truncated_standard_normal(30.0, f64::INFINITY).expect("deep half-line");
    assert!(deep.log_mass.is_finite() && deep.log_mass < -400.0, "{}", deep.log_mass);
    assert!((deep.mean - 30.033).abs() < 1e-3, "{}", deep.mean);
    let [with_wall, _] = deep.end_derivatives(30.0, f64::INFINITY);
    assert!(with_wall > 0.99 && with_wall < 1.0, "{with_wall}");
    // A wall at −∞ truncates nothing.
    let none = truncated_standard_normal(f64::NEG_INFINITY, f64::INFINITY).expect("whole line");
    assert_eq!(none.log_mass, 0.0);
    assert_eq!(none.mean, 0.0);
    assert_eq!(none.end_derivatives(f64::NEG_INFINITY, f64::INFINITY), [0.0, 0.0]);
    // Crossed walls carry no mass.
    assert!(truncated_standard_normal(1.0, 0.5).is_none());
}

/// Walls whose rows read few coefficients are asked through them, and the furthest one of every
/// node is the one that the slopes on the face name.
#[test]
fn a_wall_is_asked_through_the_coefficients_its_row_reads() {
    let (coefficients, coordinates, count, nodes) = (24, 9, 160, 40);
    let wave = |at: usize| (1.0 + at as f64).sin();
    let lift = ndarray::Array2::from_shape_fn((coefficients, coordinates), |(a, j)| wave(7 * a + 3 * j));
    let rows = ndarray::Array2::from_shape_fn((count, coefficients), |(i, a)| {
        if a / 3 == i % 8 { wave(5 * i + a) } else { 0.0 }
    });
    let slopes = rows.dot(&lift);
    let heights = ndarray::Array1::from_shape_fn(count, |i| wave(11 * i));
    let candidates = super::CandidateWalls {
        walls: gam_problem::LinearInequalityConstraints { a: slopes.clone(), b: heights.clone() },
        rows,
        lift: &lift,
    };
    let walls = super::StandardizedWalls::new(&candidates, &ndarray::Array2::eye(coordinates));
    assert!(walls.lift.is_some() && walls.groups.len() == 8);
    let point = ndarray::Array2::from_shape_fn((coordinates, nodes), |(j, node)| wave(13 * node + j));
    let (furthest, places) = walls.furthest(point.view());
    for node in 0..nodes {
        let beyond = |wall: usize| {
            let slope = slopes.row(wall);
            (heights[wall] - slope.dot(&point.column(node))) / slope.dot(&slope).sqrt()
        };
        let most = (0..count).map(beyond).fold(0.0, f64::max);
        assert!((furthest[node] - most).abs() < 1e-12, "node {node}: {} and {most}", furthest[node]);
        assert!(most == 0.0 || (beyond(places[node]) - most).abs() < 1e-12, "node {node}");
    }
}
