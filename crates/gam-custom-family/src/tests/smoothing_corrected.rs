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
        let likelihood = LikelihoodQuadratic {
            mode: inverse.dot(&self.response),
            gram: self.gram.clone(),
            response: self.response.clone(),
            criterion_gram: None,
        };
        let outer = OuterOptimum {
            specs: &self.specs,
            penalties: &BlockPenaltyRoots::new(&self.specs, &self.per_block, None)?,
            strength_of: &self.strength_of,
            rho: &self.rho,
            psi_scores,
            hessian,
            gradient: &Array1::zeros(0),
            excluded: &self.excluded,
        };
        smoothing_corrected(&free(precision), &inverse, likelihood, &outer)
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
/// `f` and one whose strength `λ` is averaged over. With `u = G/(G + f + λ)` uniform, the
/// coefficient has mean `ur/G` and variance `u/G` under the weight `√(1 − u)·exp(ur²/2G)`.
fn variance_by_integral(gram: f64, response: f64, fixed: f64, mode: f64) -> f64 {
    // Simpson's rule in `t` with `u = 1 − t²`, where the weight is smooth.
    let start = (fixed / (gram + fixed)).sqrt();
    let steps = 2000;
    let (mut mass, mut square) = (0.0, 0.0);
    for step in 0..=steps {
        let t = start + (1.0 - start) * f64::from(step) / f64::from(steps);
        let u = 1.0 - t * t;
        let share = if step == 0 || step == steps { 1.0 } else { 2.0 + 2.0 * f64::from(step % 2) };
        let weight = share * t * t * (u * response * response / (2.0 * gram)).exp();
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
        SmoothingCorrectionMethod::AveragedOverStrengths { rho_dimension: 1 }
    );

    let expected = variance_by_integral(gram, response, 0.0, response / precision[[0, 0]]);
    close(&corrected.covariance, &array![[expected]], 1e-3);
}

/// An average that misses its precision doesn't cost the fit: the correction is the first-order one,
/// and the fit says so. Here the strength is held at a limit where it hides 1e18 standard deviations
/// of signal, so the coefficients on its line differ by their rounding. A response whose square is no
/// number is an error.
#[test]
fn an_average_that_misses_its_precision_leaves_the_first_order_correction() {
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
    let corrected = fixture.averaged(&precision, &array![[1.0]]);
    assert!(matches!(
        corrected.method,
        SmoothingCorrectionMethod::FirstOrderIdentifiedSubspace { .. }
    ));
    assert_eq!(corrected.correction, array![[0.0]]);
    assert_eq!(corrected.first_order, None);
    close(&corrected.covariance, &array![[precision[[0, 0]].recip()]], 1e-14);

    fixture.response = array![1e200];
    assert!(fixture.corrected(&precision, None, &array![[1.0]]).is_err());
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

/// Precision 2 and centre `center` on `β ≥ 0`, corrected by `C = (Σ·u)²·V_ψ` with `u = 1` and
/// `V_ψ = 1/2`: beside the reported covariance, the pair the fit publishes.
fn constrained(center: f64) -> (Array2<f64>, SmoothingCorrected) {
    let constraints = gam_problem::LinearInequalityConstraints::new(array![[1.0]], array![0.0])
        .expect("one nonnegativity row");
    let ambient = array![[0.5]];
    let truncation =
        constrained_posterior_correction_from_covariance(&ambient, &array![center], &constraints)
            .expect("the truncation at the mode");
    let mode = array![center.max(0.0)];
    let posterior = ConstrainedPosteriorGeometry::with_moments(
        constraints,
        mode.clone(),
        array![center],
        truncation,
    );
    let reported = posterior.covariance(&ambient).expect("the reported covariance");
    let geometry =
        FitGeometry { constrained_posterior: Some(posterior), ..free(&array![[2.0]]) };
    let likelihood = LikelihoodQuadratic {
        mode,
        gram: array![[2.0]],
        response: array![2.0 * center],
        criterion_gram: None,
    };
    let psi_scores = array![[1.0]];
    let outer = OuterOptimum {
        specs: &[],
        penalties: &BlockPenaltyRoots::default(),
        strength_of: &[],
        rho: &Array1::zeros(0),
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
/// density had at the mode. A bound forty standard deviations away changes nothing.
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
    is(&active.covariance, half_normal * 0.625);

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
    is(&past.covariance, expected[[0, 0]]);
}

/// One coefficient on `β ≥ 0` with data `G = 10⁴`, a ridge of strength `λ` and the centre `center`.
fn constrained_ridge(center: f64, strength: f64) -> SmoothingCorrected {
    let gram = array![[1e4]];
    let precision = &gram + strength;
    let ambient = precision.mapv(f64::recip);
    let constraints = gam_problem::LinearInequalityConstraints::new(array![[1.0]], array![0.0])
        .expect("one nonnegativity row");
    let mode = array![center];
    let truncation =
        constrained_posterior_correction_from_covariance(&ambient, &mode, &constraints)
            .expect("the truncation at the mode");
    let posterior = ConstrainedPosteriorGeometry::with_moments(
        constraints,
        mode.clone(),
        mode.clone(),
        truncation,
    );
    let reported = posterior.covariance(&ambient).expect("the reported covariance");
    let response = precision.dot(&mode);
    let geometry = FitGeometry { constrained_posterior: Some(posterior), ..free(&precision) };
    let rho = array![strength.ln()];
    let specs = [block(vec![array![[1.0]]])];
    let outer = OuterOptimum {
        specs: &specs,
        penalties: &BlockPenaltyRoots::new(&specs, &[rho.clone()], None).expect("one ridge"),
        strength_of: &[Some(0)],
        rho: &rho,
        psi_scores: None,
        hessian: &array![[2.0]],
        gradient: &Array1::zeros(0),
        excluded: &[],
    };
    let likelihood = LikelihoodQuadratic { mode, gram, response, criterion_gram: None };
    smoothing_corrected(&geometry, &reported, likelihood, &outer)
        .expect("well formed")
        .expect("a proper posterior is corrected")
}

/// The average over a strength is over fits without the constraint. One standard deviation from the
/// bound the first-order correction `(λβ̂/H)²·V_ρ` stays, and 500 of them away the average is taken.
#[test]
fn a_strength_is_averaged_only_where_no_draw_meets_a_constraint() {
    let near = constrained_ridge(0.01, 100.0);
    assert!(matches!(
        near.method,
        SmoothingCorrectionMethod::FirstOrderIdentifiedSubspace { .. }
    ));
    assert!(near.first_order.is_none(), "the correction is the first-order one itself");
    close(&near.correction, &array![[(1.0_f64 / 10_100.0).powi(2) * 0.5]], 1e-12);

    let far = constrained_ridge(5.0, 0.04);
    assert_eq!(
        far.method,
        SmoothingCorrectionMethod::AveragedOverStrengths { rho_dimension: 1 }
    );
}
