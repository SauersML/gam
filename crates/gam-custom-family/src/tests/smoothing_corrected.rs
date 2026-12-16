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
    outer_of: Vec<Option<usize>>,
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
        nullspace_dims: vec![0; penalties.len()],
        initial_log_lambdas: Array1::zeros(penalties.len()),
        penalties: penalties.into_iter().map(PenaltyMatrix::Dense).collect(),
        initial_beta: None,
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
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
        };
        let outer = OuterOptimum {
            specs: &self.specs,
            per_block_log_lambdas: &self.per_block,
            joint_penalties: None,
            outer_of: &self.outer_of,
            rho: &self.rho,
            psi_scores,
            hessian,
            gradient: &Array1::zeros(0),
            excluded: &self.excluded,
        };
        smoothing_corrected(&free(precision), &inverse, Some(likelihood), &outer)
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
        outer_of: vec![Some(0)],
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
        close(&corrected.first_order, &expected, 1e-13);
        close(&corrected.correction, &expected, 1e-13);
        assert!(matches!(
            corrected.method_first_order,
            SmoothingCorrectionMethod::FirstOrderIdentifiedSubspace {
                active_rank: 2,
                rho_dimension: 2
            }
        ));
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

/// One coefficient with data `G = 4`, `r = 3` and a ridge whose strength ran to its limit. The
/// first-order correction is zero there. With `u = G/(G + λ)` uniform on `(0, 1)`, the
/// coefficient has mean `ur/G` and variance `u/G` under the weight `√(1 − u)·exp(ur²/2G)`.
#[test]
fn a_strength_at_its_limit_leaves_what_the_data_still_allow() {
    let (gram, response) = (4.0, 3.0);
    let rho = 25.0_f64;
    let fixture = Fixture {
        specs: vec![block(vec![array![[1.0]]])],
        per_block: vec![array![rho]],
        outer_of: vec![Some(0)],
        rho: array![rho],
        gram: array![[gram]],
        response: array![response],
        excluded: vec![0],
    };
    let precision = array![[gram + rho.exp()]];
    let corrected = fixture.averaged(&precision, &array![[1.0]]);
    assert_eq!(corrected.first_order, array![[0.0]]);
    assert_eq!(
        corrected.method,
        SmoothingCorrectionMethod::AveragedOverStrengths { rho_dimension: 1 }
    );

    // Simpson's rule in `t` with `u = 1 − t²`, where the weight is smooth.
    let mode = response / precision[[0, 0]];
    let steps = 2000;
    let (mut mass, mut square) = (0.0, 0.0);
    for step in 0..=steps {
        let t = f64::from(step) / f64::from(steps);
        let u = 1.0 - t * t;
        let simpson = if step == 0 || step == steps { 1.0 } else { 2.0 + 2.0 * f64::from(step % 2) };
        let weight = simpson * t * t * (u * response * response / (2.0 * gram)).exp();
        mass += weight;
        square += weight * (u / gram + (u * response / gram - mode).powi(2));
    }
    close(&corrected.covariance, &array![[square / mass]], 1e-3);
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
        outer_of: vec![Some(0)],
        rho: array![rho],
        gram,
        response: array![3.0, -2.0],
        excluded: Vec::new(),
    };
    let one = single.averaged(&precision, &array![[2.0]]);
    let mut tied = Fixture {
        specs: vec![block(vec![array![[1.0]]]), block(vec![array![[1.0]]])],
        per_block: vec![array![rho], array![rho]],
        outer_of: vec![Some(0), Some(0)],
        ..single
    };
    let two = tied.averaged(&precision, &array![[2.0]]);
    close(&two.correction, &one.correction, 1e-13);
    close(&two.first_order, &one.first_order, 1e-13);

    tied.outer_of = vec![Some(0), Some(1)];
    tied.rho = array![rho, rho];
    let apart = tied.averaged(&precision, &array![[2.0, 0.0], [0.0, 2.0]]);
    assert!((apart.correction[[0, 1]] - one.correction[[0, 1]]).abs() > 1e-6);
}

/// A penalty of fixed strength counts as data.
#[test]
fn a_fixed_strength_is_part_of_the_likelihood() {
    let (rho, fixed) = (0.3_f64, 1.5_f64);
    let precision = array![[4.0 + fixed.exp() + rho.exp()]];
    let beside = Fixture {
        specs: vec![block(vec![array![[1.0]], array![[1.0]]])],
        per_block: vec![array![fixed, rho]],
        outer_of: vec![None, Some(0)],
        rho: array![rho],
        gram: array![[4.0]],
        response: array![3.0],
        excluded: Vec::new(),
    };
    let inside = Fixture {
        specs: vec![block(vec![array![[1.0]]])],
        per_block: vec![array![rho]],
        outer_of: vec![Some(0)],
        gram: array![[4.0 + fixed.exp()]],
        rho: beside.rho.clone(),
        response: beside.response.clone(),
        excluded: Vec::new(),
    };
    let one = beside.averaged(&precision, &array![[2.0]]);
    close(&one.correction, &inside.averaged(&precision, &array![[2.0]]).correction, 1e-13);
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
    let likelihood =
        LikelihoodQuadratic { mode, gram: array![[2.0]], response: array![2.0 * center] };
    let psi_scores = array![[1.0]];
    let outer = OuterOptimum {
        specs: &[],
        per_block_log_lambdas: &[],
        joint_penalties: None,
        outer_of: &[],
        rho: &Array1::zeros(0),
        psi_scores: Some(&psi_scores),
        hessian: &array![[2.0]],
        gradient: &Array1::zeros(0),
        excluded: &[],
    };
    let corrected = smoothing_corrected(&geometry, &reported, Some(likelihood), &outer)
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
        assert!((matrix[[0, 0]] - value).abs() <= 1e-15, "{} is not {value}", matrix[[0, 0]]);
    };
    let (reported, slack) = constrained(40.0);
    is(&reported, 0.5);
    is(&slack.correction, 0.125);
    is(&slack.first_order, 0.125);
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
