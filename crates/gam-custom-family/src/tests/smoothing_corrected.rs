//! The covariance corrected for the uncertainty of the outer coordinates.

use super::*;
use gam_solve::constrained_posterior::{
    ConstrainedPosteriorGeometry, constrained_posterior_correction_from_covariance,
};
use gam_solve::model_types::{SmoothingCorrectionAbsence, SmoothingCorrectionMethod};
use ndarray::array;

/// A quadratic likelihood in blocks, with one outer strength for every entry of `rho`.
struct Fixture {
    specs: Vec<ParameterBlockSpec>,
    per_block: Vec<Array1<f64>>,
    strength_of: Vec<Option<usize>>,
    rho: Array1<f64>,
    gram: Array2<f64>,
    response: Array1<f64>,
    excluded: Vec<usize>,
}

fn block(penalties: Vec<Array2<f64>>) -> ParameterBlockSpec {
    let width = penalties[0].ncols();
    ParameterBlockSpec {
        name: "block".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(Array2::zeros((
            1, width,
        )))),
        offset: Array1::zeros(1),
        initial_log_lambdas: Array1::zeros(penalties.len()),
        penalties: penalties.into_iter().map(PenaltyMatrix::Dense).collect(),
        ..ParameterBlockSpec::defaults()
    }
}

fn free(precision: &Array2<f64>) -> FitGeometry {
    FitGeometry {
        coefficient_gauge: gam_problem::gauge::Gauge::identity(&[precision.nrows()]),
        penalized_hessian: precision.clone().into(),
        constrained_posterior: None,
        working: None,
    }
}

impl Fixture {
    /// Without constraints, with the penalized Hessian `precision` of this fixture.
    fn corrected(
        &self,
        precision: &Array2<f64>,
        psi_scores: Option<&Array2<f64>>,
        hessian: &Array2<f64>,
    ) -> Result<Result<SmoothingCorrected, SmoothingCorrectionAbsence>, CustomFamilyError> {
        let inverse = spd_covariance_from_precision(precision, "the fixture").expect("proper");
        let mode = inverse.dot(&self.response);
        self.corrected_at(mode, &free(precision), &inverse, psi_scores, hessian)
    }

    /// For the fit of `geometry` with its mode at `mode`, which reports the covariance `reported`.
    fn corrected_at(
        &self,
        mode: Array1<f64>,
        geometry: &FitGeometry,
        reported: &Array2<f64>,
        psi_scores: Option<&Array2<f64>>,
        hessian: &Array2<f64>,
    ) -> Result<Result<SmoothingCorrected, SmoothingCorrectionAbsence>, CustomFamilyError> {
        let likelihood = LikelihoodQuadratic {
            mode,
            gram: self.gram.clone(),
            rows: 1,
            response: self.response.clone(),
            criterion_gram: None,
        };
        let roots = BlockPenaltyRoots::new(&self.specs, &self.per_block, None)?;
        let (strengths, penalties) =
            strengths_with_penalties(&self.specs, &roots, &self.strength_of, &self.rho)?;
        let outer = OuterOptimum {
            strengths,
            penalties,
            searched: self.rho.len(),
            psi_scores,
            hessian,
            gradient: &Array1::zeros(0),
            excluded: &self.excluded,
        };
        smoothing_corrected(geometry, reported, likelihood, &outer)
    }

    fn averaged(&self, precision: &Array2<f64>, hessian: &Array2<f64>) -> SmoothingCorrected {
        self.corrected(precision, None, hessian).expect("well formed").expect("corrected")
    }
}

fn close(actual: &Array2<f64>, expected: &Array2<f64>, tolerance: f64) {
    let size = expected.iter().fold(0.0_f64, |size, value| size.max(value.abs()));
    for (&one, &other) in actual.iter().zip(expected.iter()) {
        assert!((one - other).abs() <= tolerance * size, "{actual:?} is not {expected:?}");
    }
}

/// Where the data are silent no strength has an average, and the correction is the first-order
/// one over all of `θ = [ρ | ψ]` (#2677). With `V = [[2, ½], [½, 1]]`, `S = diag(2, 1)`,
/// `β̂ = (1, −1)`, `λ = 3` and the ψ score `(½, 2)` the slopes are `−(21/2, 0)` and `−(2, 9/4)`.
/// A hyperparameter at a rail adds nothing.
#[test]
fn without_an_average_the_correction_is_first_order_in_every_coordinate_2677() {
    let precision = array![[1.0, -0.5], [-0.5, 2.0]] / 1.75;
    let mut fixture = Fixture {
        specs: vec![block(vec![array![[2.0, 0.0], [0.0, 1.0]]])],
        per_block: vec![array![3.0_f64.ln()]],
        strength_of: vec![Some(0)],
        rho: array![3.0_f64.ln()],
        gram: Array2::zeros((2, 2)),
        response: precision.dot(&array![1.0, -1.0]),
        excluded: Vec::new(),
    };
    let psi_scores = array![[0.5], [2.0]];
    let slopes = array![[-10.5, -2.0], [0.0, -2.25]];
    for (cross, determinant) in [(0.0, 32.0), (3.0, 23.0), (-5.0, 7.0)] {
        let hessian = array![[4.0, cross], [cross, 8.0]];
        let variance = array![[8.0, -cross], [-cross, 4.0]] / determinant;
        let corrected = fixture
            .corrected(&precision, Some(&psi_scores), &hessian)
            .expect("well formed")
            .expect("a positive outer Hessian");
        let expected = slopes.dot(&variance).dot(&slopes.t());
        close(corrected.first_order.as_ref().expect("beside an average"), &expected, 1e-13);
        close(&corrected.correction, &expected, 1e-13);
        let method = SmoothingCorrectionMethod::AveragedOverStrengths { rho_dimension: 1, first_order: 1, unbounded: 0 };
        assert_eq!(corrected.method, method);
    }

    let hessian = array![[4.0, 0.0], [0.0, 8.0]];
    let frame = array![[0.5], [2.0], [1.0]];
    assert!(
        fixture.corrected(&precision, Some(&frame), &hessian).is_err(),
        "psi scores in another coefficient frame are refused"
    );
    fixture.excluded = vec![1];
    let railed = fixture
        .corrected(&precision, Some(&psi_scores), &hessian)
        .expect("well formed")
        .expect("the strength is not at the rail");
    close(&railed.correction, &array![[27.5625, 0.0], [0.0, 0.0]], 1e-13);
}

/// The variance about `mode` of one coefficient with data `G` and `r`, a ridge of fixed strength
/// `f` and one whose strength `λ` is averaged over. `λ^(−1/2)` is half-Cauchy with the median
/// `(G + f)^(−1/2)`, so `u = G/(G + f + λ)` is `G/(G + f)·sin²φ` with `φ` uniform on `(0, π/2)`. The
/// coefficient has mean `ur/G` and variance `u/G` under the weight `√(1 − u)·exp(ur²/2G)`.
fn variance_by_integral(gram: f64, response: f64, fixed: f64, mode: f64) -> f64 {
    // Simpson's rule in `φ`.
    let steps = 2000;
    let (mut mass, mut square) = (0.0, 0.0);
    for step in 0..=steps {
        let angle = std::f64::consts::FRAC_PI_2 * f64::from(step) / f64::from(steps);
        let u = gram / (gram + fixed) * angle.sin().powi(2);
        let share = if step == 0 || step == steps { 1.0 } else { 2.0 + 2.0 * f64::from(step % 2) };
        let weight =
            share * (1.0 - u).max(0.0).sqrt() * (u * response * response / (2.0 * gram)).exp();
        mass += weight;
        square += weight * (u / gram + (u * response / gram - mode).powi(2));
    }
    square / mass
}

/// A ridge whose strength ran to its limit has no first-order correction. The average is that of
/// the integral.
#[test]
fn a_strength_at_its_limit_leaves_what_the_data_still_allow() {
    let (gram, response) = (4.0, 3.0);
    let rho = 25.0_f64;
    let fixture = Fixture {
        specs: vec![block(vec![array![[1.0]]])],
        per_block: vec![array![rho]],
        strength_of: vec![Some(0)],
        rho: array![rho],
        gram: array![[gram]],
        response: array![response],
        excluded: vec![0],
    };
    let precision = array![[gram + rho.exp()]];
    let corrected = fixture.averaged(&precision, &array![[1.0]]);
    assert_eq!(corrected.first_order, Some(array![[0.0]]));
    assert_eq!(
        corrected.method,
        SmoothingCorrectionMethod::AveragedOverStrengths { rho_dimension: 1, first_order: 0, unbounded: 0 }
    );

    let expected = variance_by_integral(gram, response, 0.0, response / precision[[0, 0]]);
    close(&corrected.covariance, &array![[expected]], 1e-3);
}

/// An average that misses its precision is refused with its reason, and so is one over a response
/// whose square is no number. The first strength is held at a limit where it hides 1e18 standard
/// deviations of signal, which no optimum does: the coefficients on its line differ by their rounding.
#[test]
fn an_average_that_misses_its_precision_is_refused() {
    let rho = 25.0_f64;
    let mut fixture = Fixture {
        specs: vec![block(vec![array![[1.0]]])],
        per_block: vec![array![rho]],
        strength_of: vec![Some(0)],
        rho: array![rho],
        gram: array![[4.0]],
        response: array![2e18],
        excluded: vec![0],
    };
    let precision = array![[4.0 + rho.exp()]];
    for (response, reason) in [(2e18, "keeps an error of"), (1e200, "cannot be averaged")] {
        fixture.response = array![response];
        let refused = fixture.corrected(&precision, None, &array![[1.0]]).err().expect("refused");
        assert!(refused.to_string().contains(reason), "{refused}");
    }
}

/// Two blocks tied to one strength are one penalty: the correction is that of a single block
/// with both coefficients. The strengths move together, so it isn't that of two strengths.
#[test]
fn penalties_tied_to_one_strength_are_averaged_as_one() {
    let rho = 0.7_f64;
    let gram = array![[4.0, 1.0], [1.0, 9.0]];
    let precision = &gram + &(Array2::<f64>::eye(2) * rho.exp());
    let single = Fixture {
        specs: vec![block(vec![Array2::eye(2)])],
        per_block: vec![array![rho]],
        strength_of: vec![Some(0)],
        rho: array![rho],
        gram,
        response: array![3.0, -2.0],
        excluded: Vec::new(),
    };
    let one = single.averaged(&precision, &array![[2.0]]);
    let mut tied = Fixture {
        specs: vec![block(vec![array![[1.0]]]), block(vec![array![[1.0]]])],
        per_block: vec![array![rho], array![rho]],
        strength_of: vec![Some(0), Some(0)],
        ..single
    };
    let two = tied.averaged(&precision, &array![[2.0]]);
    close(&two.correction, &one.correction, 1e-13);
    let first_order = |corrected: SmoothingCorrected| corrected.first_order.expect("averaged");
    let whole = one.correction.clone();
    close(&first_order(two), &first_order(one), 1e-13);

    tied.strength_of = vec![Some(0), Some(1)];
    tied.rho = array![rho, rho];
    let apart = tied.averaged(&precision, &array![[2.0, 0.0], [0.0, 2.0]]);
    assert!((apart.correction[[0, 1]] - whole[[0, 1]]).abs() > 1e-6);
}

/// A penalty of fixed strength on the same coefficient bounds the average from one side and is
/// not averaged over itself. Its place before the searched one in the block doesn't matter.
#[test]
fn a_fixed_strength_is_held_while_the_other_is_averaged() {
    let (gram, response) = (4.0, 3.0);
    let (rho, fixed) = (0.3_f64, 0.5_f64);
    let fixture = Fixture {
        specs: vec![block(vec![array![[1.0]], array![[1.0]]])],
        per_block: vec![array![fixed, rho]],
        strength_of: vec![None, Some(0)],
        rho: array![rho],
        gram: array![[gram]],
        response: array![response],
        excluded: Vec::new(),
    };
    let precision = array![[gram + fixed.exp() + rho.exp()]];
    let corrected = fixture.averaged(&precision, &array![[2.0]]);
    let mode = response / precision[[0, 0]];
    let expected = variance_by_integral(gram, response, fixed.exp(), mode);
    close(&corrected.covariance, &array![[expected]], 1e-3);
    let alone = variance_by_integral(gram, response, 0.0, mode);
    assert!((alone - expected).abs() > 1e-2 * expected, "the fixed strength must matter here");
}

/// Two penalties on the same coefficients under one strength are their sum.
#[test]
fn overlapping_penalties_of_one_strength_are_their_sum() {
    let rho = 0.7_f64;
    let (one, other) = (array![[1.0, 1.0], [1.0, 1.0]], Array2::<f64>::eye(2));
    let sum = &one + &other;
    let gram = array![[4.0, 1.0], [1.0, 9.0]];
    let precision = &gram + &(&sum * rho.exp());
    let whole = Fixture {
        specs: vec![block(vec![sum])],
        per_block: vec![array![rho]],
        strength_of: vec![Some(0)],
        rho: array![rho],
        gram,
        response: array![3.0, -2.0],
        excluded: Vec::new(),
    };
    let expected = whole.averaged(&precision, &array![[2.0]]).correction;
    let parts = Fixture {
        specs: vec![block(vec![one, other])],
        per_block: vec![array![rho, rho]],
        strength_of: vec![Some(0), Some(0)],
        ..whole
    };
    close(&parts.averaged(&precision, &array![[2.0]]).correction, &expected, 1e-12);
}

/// `4β²/2 − 3β` under a ridge of strength 2, whose mode is `β̂ = 1/2`.
#[derive(Clone)]
struct Ridge;

impl CustomFamily for Ridge {
    fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta = states[0].beta[0];
        Ok(FamilyEvaluation {
            log_likelihood: 3.0 * beta - 2.0 * beta * beta,
            blockworking_sets: vec![],
        })
    }
}

/// The likelihood's quadratic is the same from its minimum under the ridge, `½`, and from a point
/// beside it, where the gradient `(4 + 2)·β − 3` is not zero.
#[test]
fn the_likelihood_is_the_same_quadratic_from_every_point() {
    for beta in [0.5, 0.25] {
        let likelihood = required_covariance_tests::posterior_at(
            &Ridge,
            &[block(vec![array![[1.0]]])],
            &[ParameterBlockState { beta: array![beta], eta: array![0.0] }],
            &[array![2.0_f64.ln()]],
            &array![[4.0]],
            array![6.0 * beta - 3.0],
            true,
        )
        .expect("a proper posterior")
        .likelihood;
        assert_eq!(likelihood.gram, array![[4.0]]);
        assert!((likelihood.response[0] - 3.0).abs() <= 1e-15, "{}", likelihood.response[0]);
    }
}

/// A fit with this precision and centre whose first coefficient can't be negative: its mode, its
/// geometry and the covariance it reports.
fn nonnegative(
    precision: &Array2<f64>,
    center: &Array1<f64>,
) -> (Array1<f64>, FitGeometry, Array2<f64>) {
    let mut row = Array2::<f64>::zeros((1, center.len()));
    row[[0, 0]] = 1.0;
    let constraints = gam_problem::LinearInequalityConstraints::new(row, array![0.0])
        .expect("one nonnegativity row");
    let ambient = spd_covariance_from_precision(precision, "the fixture").expect("proper");
    let truncation = constrained_posterior_correction_from_covariance(&ambient, center, &constraints)
        .expect("the truncation at the mode");
    let pushed = (-center[0]).max(0.0) / ambient[[0, 0]];
    let mode = center + &(&ambient.column(0) * pushed);
    let posterior = ConstrainedPosteriorGeometry::with_moments(
        constraints,
        mode.clone(),
        center.clone(),
        truncation,
    );
    let reported = posterior.covariance(&ambient).expect("the reported covariance");
    let geometry = FitGeometry { constrained_posterior: Some(posterior), ..free(precision) };
    (mode, geometry, reported)
}

/// A strength is averaged over fits without the constraint, so only a fit it leaves alone has
/// that average. With data `G = 4` and `r` under a ridge of strength `e^ρ`, the bound is 30
/// standard deviations away in the first fit. In the second, too smooth for its data, the average
/// would bring it within three. Draws of the third meet it, and the fourth is held by it, where its
/// strength moves nothing.
#[test]
fn a_strength_is_averaged_over_only_out_of_reach_of_the_constraints() {
    let gram = 4.0;
    for (response, rho, averaged) in
        [(60.0, -5.4_f64, true), (60.0, 0.3, false), (1.0, 0.3, false), (-3.0, 0.3, false)]
    {
        let fixture = Fixture {
            specs: vec![block(vec![array![[1.0]]])],
            per_block: vec![array![rho]],
            strength_of: vec![Some(0)],
            rho: array![rho],
            gram: array![[gram]],
            response: array![response],
            excluded: Vec::new(),
        };
        let precision = gram + rho.exp();
        let (mode, geometry, reported) =
            nonnegative(&array![[precision]], &array![response / precision]);
        let slope = rho.exp() * mode[0] / precision;
        let corrected = fixture
            .corrected_at(mode, &geometry, &reported, None, &array![[2.0]])
            .expect("well formed")
            .expect("a proper posterior is corrected");
        let first_order = 0.5 * slope * slope;
        if averaged {
            let every =
                SmoothingCorrectionMethod::AveragedOverStrengths { rho_dimension: 1, first_order: 0, unbounded: 0 };
            assert_eq!(corrected.method, every);
            assert!(corrected.correction[[0, 0]] > 5.0 * first_order, "{corrected:?}");
        } else {
            assert!(corrected.first_order.is_none(), "the correction is the first-order one itself");
            close(&corrected.correction, &array![[first_order]], 1e-13);
        }
        if response < 0.0 {
            close(&corrected.covariance, &reported, 1e-13);
        }
    }
}

/// A free coefficient beside a constrained one keeps the average over its own strength, also where
/// the data tie the two together and the free strength moves both. The constrained coefficient's
/// conditional mean then stays within the 90 % limits of its corrected law, which is a normal law
/// cut at zero.
#[test]
fn a_free_strength_beside_a_constraint_keeps_its_average() {
    for cross in [0.0, 3.0, -3.0, 5.5, -5.5] {
        for response in [array![-3.0, 1.0], array![-30.0, 1.0], array![1.0, 0.2], array![0.0, 12.0]] {
            let gram = array![[4.0, cross], [cross, 9.0]];
            let rho = array![0.3_f64, 4.0];
            let precision = &gram + &Array2::from_diag(&rho.mapv(f64::exp));
            let ambient = spd_covariance_from_precision(&precision, "the fixture").expect("proper");
            let (mode, geometry, reported) = nonnegative(&precision, &ambient.dot(&response));
            let fixture = Fixture {
                specs: vec![block(vec![array![[1.0]]]), block(vec![array![[1.0]]])],
                per_block: vec![array![rho[0]], array![rho[1]]],
                strength_of: vec![Some(0), Some(1)],
                rho: rho.clone(),
                gram,
                response,
                excluded: Vec::new(),
            };
            let corrected = fixture
                .corrected_at(mode.clone(), &geometry, &reported, None, &array![[2.0, 0.0], [0.0, 2.0]])
                .expect("well formed")
                .expect("a proper posterior is corrected");
            let one_of_two =
                SmoothingCorrectionMethod::AveragedOverStrengths { rho_dimension: 2, first_order: 1, unbounded: 0 };
            assert_eq!(corrected.method, one_of_two);
            let first_order = corrected.first_order.as_ref().expect("beside an average");
            let grown = corrected.correction[[1, 1]] / first_order[[1, 1]];
            assert!(grown > 2.0, "tie {cross}: only {grown} times the first-order part");

            let posterior = geometry.constrained_posterior.as_ref().expect("a constraint");
            let slope = posterior.slope_at_mode(&precision, 1.0).expect("a slope");
            let (wide, law) = posterior
                .clone()
                .with_averaged_shift(corrected.averaged_shift.clone())
                .smoothing_corrected(&ambient, &corrected.correction, &slope)
                .expect("the corrected law");
            let center = law.unconstrained_center().expect("a centre")[0];
            let spread = wide[[0, 0]].sqrt();
            let point = posterior.posterior_mean().expect("a mean")[0];
            let step = (center.max(0.0) + 10.0 * spread) / 1e5;
            let (mut above, mut whole) = (0.0, 0.0);
            for place in 0..100_000 {
                let value = (f64::from(place) + 0.5) * step;
                let mass = (value * (center - 0.5 * value) / (spread * spread)).exp();
                whole += mass;
                above += if value > point { mass } else { 0.0 };
            }
            above /= whole;
            assert!((0.05..=0.95).contains(&above), "tie {cross}: {above} of the law lies above");
        }
    }
}

/// Precision 2 and centre `center` on `β ≥ 0`, corrected by `C = (Σ·u)²·V_ψ` with `u = 1` and
/// `V_ψ = 1/2`: beside the reported covariance, the pair the fit publishes.
fn constrained(center: f64) -> (Array2<f64>, SmoothingCorrected) {
    let (mode, geometry, reported) = nonnegative(&array![[2.0]], &array![center]);
    let likelihood = LikelihoodQuadratic {
        mode,
        gram: array![[2.0]],
        rows: 1,
        response: array![2.0 * center],
        criterion_gram: None,
    };
    let psi_scores = array![[1.0]];
    let outer = OuterOptimum {
        strengths: Array1::zeros(0),
        penalties: Vec::new(),
        searched: 0,
        psi_scores: Some(&psi_scores),
        hessian: &array![[2.0]],
        gradient: &Array1::zeros(0),
        excluded: &[],
    };
    let corrected = smoothing_corrected(&geometry, &reported, likelihood, &outer)
        .expect("well formed")
        .expect("a proper posterior is corrected");
    (reported, corrected)
}

/// The correction reads the covariance before the truncation, `C = ½²·½`, on both sides of
/// the bound, and the corrected law is truncated once, at `Σ + C` and with the slope the
/// density had at the mode. A bound forty standard deviations away changes nothing. The law has its
/// own mean, and the published covariance is about the published one.
#[test]
fn a_constrained_fit_is_corrected_before_it_is_truncated() {
    let is = |matrix: &Array2<f64>, value: f64| {
        assert!((matrix[[0, 0]] - value).abs() <= 1e-13, "{} is not {value}", matrix[[0, 0]]);
    };
    let (reported, slack) = constrained(40.0);
    is(&reported, 0.5);
    is(&slack.correction, 0.125);
    assert!(slack.first_order.is_none(), "the correction is the first-order one itself");
    is(&slack.covariance, 0.625);

    // At the wall the law is a half-normal, of variance `(1 − 2/π)·(Σ + C)`.
    let (reported, active) = constrained(0.0);
    let half_normal = 1.0 - 2.0 / std::f64::consts::PI;
    is(&reported, half_normal * 0.5);
    is(&active.correction, 0.125);
    let further = (2.0 / std::f64::consts::PI).sqrt() * (0.625_f64.sqrt() - 0.5_f64.sqrt());
    let shift = active.law.shift.as_ref().expect("a mean of its own")[0];
    assert!((shift - further).abs() <= 1e-13, "{shift} is not {further}");
    let root = active.law.root.as_ref().expect("a covariance of its own");
    is(&root.dot(&root.t()), half_normal * 0.625);
    is(&active.covariance, half_normal * 0.625 + further * further);

    // One unit past the wall the slope is `2·(−1 − 0)`, so `C` moves the centre by `−1/4`.
    let (_, past) = constrained(-1.0);
    let constraints = gam_problem::LinearInequalityConstraints::new(array![[1.0]], array![0.0])
        .expect("one nonnegativity row");
    let ambient = array![[0.625]];
    let law =
        constrained_posterior_correction_from_covariance(&ambient, &array![-1.25], &constraints)
            .expect("the truncation of the corrected law")
            .expect("a bound two standard deviations past the centre is visible");
    let expected = law
        .truncated_covariance_psd(&ambient, &constraints)
        .expect("a truncated variance");
    let root = past.law.root.as_ref().expect("a covariance of its own");
    is(&root.dot(&root.t()), expected[[0, 0]]);
}
