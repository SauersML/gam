//! What several test modules share: six rows with both deviations, a derivative held to a
//! difference, what chance allows a count and a set of p-values, and the ordinary standard-normal
//! row as one jet program, the reference tower its closed forms are compared against.

use super::family::*;
use super::*;

/// A finite law that is neither even nor evenly weighted.
pub(super) fn five_point_law() -> EmpiricalZGrid {
    let weights = [0.14, 0.24, 0.28, 0.20, 0.14];
    let total: f64 = weights.iter().sum();
    EmpiricalZGrid::new(
        vec![-1.4, -0.6, 0.1, 0.8, 1.5],
        weights.iter().map(|weight| weight / total).collect(),
        "five-point law",
    )
    .expect("a valid law")
}

/// A family without frailty and deviations, for a standard normal score and rows of weight one.
pub(super) fn rigid_family(
    y: Array1<f64>,
    z: Array1<f64>,
    [marginal_design, slope_design]: [DesignMatrix; 2],
) -> BernoulliMarginalSlopeFamily {
    BernoulliMarginalSlopeFamily {
        jeffreys_armed: true,
        residual: None,
        search: None,
        weights: Arc::new(Array1::ones(y.len())),
        y: Arc::new(y),
        z: Arc::new(z),
        latent_measure: LatentMeasureKind::StandardNormal,
        gaussian_frailty_sd: None,
        base_link: InverseLink::Standard(StandardLink::Probit),
        marginal_design,
        slope_design,
        score_warp: None,
        link_dev: None,
        intercept_warm_starts: None,
        outer_start_levels: None,
    }
}

/// Six rows with an intercept and one covariate in either design, a frailty and both deviations.
pub(super) struct FlexFixture {
    pub(super) family: BernoulliMarginalSlopeFamily,
    /// The coefficients block after block: marginal, slope, score warp, link deviation.
    pub(super) beta: Array1<f64>,
    designs: [Array2<f64>; 2],
}

impl FlexFixture {
    pub(super) fn new(latent_measure: LatentMeasureKind, link_knots: usize) -> Self {
        let knots = |num_internal_knots| DeviationBlockConfig {
            num_internal_knots,
            ..DeviationBlockConfig::default()
        };
        let seed = Array1::linspace(-2.0, 2.0, 8);
        let warp = build_score_warp_deviation_block_from_seed(&seed, &knots(3))
            .expect("score warp")
            .runtime;
        let seed = Array1::linspace(-1.8, 1.8, 8);
        let link = build_link_deviation_block_from_knots_design_seed_and_weights(
            &seed,
            &seed,
            &knots(link_knots),
        )
        .expect("link deviation")
        .runtime;
        let mut beta = vec![0.18, -0.12, 0.32, 0.08];
        beta.extend((0..warp.basis_dim()).map(|k| 0.0015 * (k as f64 + 1.0)));
        beta.extend((0..link.basis_dim()).map(|k| -0.001 * (k as f64 + 1.0)));
        let covariate = Array1::linspace(-0.9, 1.1, 6);
        let design = |entry: &dyn Fn(usize) -> f64| {
            Array2::from_shape_fn((6, 2), |(row, column)| if column == 0 { 1.0 } else { entry(row) })
        };
        let designs = [design(&|row| covariate[row]), design(&|row| 0.5 * covariate[5 - row])];
        let family = BernoulliMarginalSlopeFamily {
            weights: Arc::new(vec![0.9, 1.1, 0.8, 1.0, 1.2, 0.7].into()),
            latent_measure,
            gaussian_frailty_sd: Some(0.15),
            score_warp: Some(warp),
            link_dev: Some(link),
            ..rigid_family(
                vec![1.0, 0.0, 1.0, 1.0, 0.0, 0.0].into(),
                Array1::linspace(-1.2, 1.4, 6),
                designs.each_ref().map(DesignMatrix::from),
            )
        };
        Self { family, beta: beta.into(), designs }
    }

    /// The same rows with the score warp and the link deviation only where asked for.
    pub(super) fn keep(mut self, [warp, link]: [bool; 2]) -> Self {
        let warp_end = 4 + self.family.score_warp.as_ref().map_or(0, DeviationRuntime::basis_dim);
        let mut beta = self.beta.slice(s![..4]).to_vec();
        if warp {
            beta.extend(self.beta.slice(s![4..warp_end]));
        } else {
            self.family.score_warp = None;
        }
        if link {
            beta.extend(self.beta.slice(s![warp_end..]));
        } else {
            self.family.link_dev = None;
        }
        self.beta = beta.into();
        self
    }

    pub(super) fn states(&self, beta: &Array1<f64>) -> Vec<ParameterBlockState> {
        let mut end = 0;
        let mut next = |width: usize| {
            end += width;
            beta.slice(s![end - width..end]).to_owned()
        };
        let mut states = Vec::new();
        for x in &self.designs {
            let beta = next(2);
            states.push(ParameterBlockState { eta: x.dot(&beta), beta });
        }
        for deviation in [&self.family.score_warp, &self.family.link_dev].into_iter().flatten() {
            let beta = next(deviation.basis_dim());
            states.push(ParameterBlockState { eta: Array1::zeros(6), beta });
        }
        states
    }
}

/// The counts of `trials` independent events of probability `rate` that chance allows: one below
/// them, and one above them, has a probability under 1e-3.
pub(super) fn count_band(trials: u32, rate: f64) -> std::ops::RangeInclusive<u32> {
    let mut mass = (1.0 - rate).powi(trials as i32);
    let mut up_to_most = mass;
    let (mut least, mut most) = (0, 0);
    while 1.0 - up_to_most > 1e-3 {
        if up_to_most < 1e-3 {
            least = most + 1;
        }
        mass *= f64::from(trials - most) / f64::from(most + 1) * (rate / (1.0 - rate));
        up_to_most += mass;
        most += 1;
    }
    least..=most
}

/// Fails unless `p_values` are as uniform on (0, 1) as all but a fraction `level` of uniform
/// samples.
pub(super) fn assert_uniform(what: &str, mut p_values: Vec<f64>, level: f64) {
    p_values.sort_by(f64::total_cmp);
    let count = p_values.len() as f64;
    let distance = p_values.iter().enumerate().fold(0.0_f64, |distance, (i, &p)| {
        distance.max(p - i as f64 / count).max((i + 1) as f64 / count - p)
    });
    let bound = kolmogorov_critical_distance(level, count);
    assert!(distance <= bound, "{what}: {distance} from uniform, above {bound}");
}

/// [`difference_misses_at`] a step of `1e-3`.
pub(super) fn difference_misses(
    what: &str,
    analytic: &Array2<f64>,
    at: &dyn Fn(f64) -> Array2<f64>,
) -> Vec<String> {
    difference_misses_at(what, analytic, 1e-3, at)
}

/// The entries of `analytic` that are not the derivative of `at` at zero, by a central difference
/// extrapolated from `step` and its half: agreement to `1e-5` of the largest entry plus four times
/// the difference's own uncertainty, which has to be small, and something to compare.
pub(super) fn difference_misses_at(
    what: &str,
    analytic: &Array2<f64>,
    step: f64,
    at: &dyn Fn(f64) -> Array2<f64>,
) -> Vec<String> {
    let coarse = (at(step) - at(-step)) / (2.0 * step);
    let fine = (at(0.5 * step) - at(-0.5 * step)) / step;
    let scale = analytic.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
    let mut misses = Vec::new();
    if !(scale > 1e-6) {
        misses.push(format!("{what} carries no curvature on this fixture ({scale:.3e})"));
    }
    for (((row, column), &want), (&c, &f)) in
        analytic.indexed_iter().zip(coarse.iter().zip(fine.iter()))
    {
        let value = (4.0 * f - c) / 3.0;
        let uncertainty = (f - c).abs() / 3.0;
        let denominator = scale.max(want.abs()).max(value.abs());
        if !(uncertainty <= 0.05 * denominator) {
            misses.push(format!(
                "{what}[{row}, {column}]: unresolved difference {value:.6e} ± {uncertainty:.3e}"
            ));
        }
        if !((want - value).abs() <= 1e-5 * denominator + 4.0 * uncertainty) {
            misses.push(format!(
                "{what}[{row}, {column}]: analytic={want:.9e} difference={value:.9e} uncertainty={uncertainty:.3e}"
            ));
        }
    }
    misses
}

pub(super) struct RigidStandardNormalRow {
    pub(super) marginal: super::family::BernoulliMarginalLinkMap,
    pub(super) g: f64,
    pub(super) z: f64,
    pub(super) y: f64,
    pub(super) w: f64,
    pub(super) probit_scale: f64,
}

impl gam_math::jet_tower::RowProgram<2> for RigidStandardNormalRow {
    fn n_rows(&self) -> usize {
        1
    }

    fn primaries(&self, row: usize) -> Result<[f64; 2], String> {
        if row != 0 {
            return Err(format!("RigidStandardNormalRow: row {row} out of range"));
        }
        Ok([self.marginal.eta_value(), self.g])
    }

    fn eval<S: gam_math::jet_scalar::JetScalar<2>>(
        &self,
        row: usize,
        p: &[S; 2],
    ) -> Result<S, String> {
        if row != 0 {
            return Err(format!("RigidStandardNormalRow: row {row} out of range"));
        }
        super::gradient_paths::rigid_standard_normal_row_nll_generic(
            p,
            self.marginal,
            self.z,
            self.y,
            self.w,
            self.probit_scale,
        )
    }
}

pub(super) fn rigid_standard_normal_tower(
    marginal: super::family::BernoulliMarginalLinkMap,
    g: f64,
    z: f64,
    y: f64,
    w: f64,
    probit_scale: f64,
) -> Result<gam_math::jet_tower::Tower4<2>, String> {
    let program = RigidStandardNormalRow {
        marginal,
        g,
        z,
        y,
        w,
        probit_scale,
    };
    gam_math::jet_tower::program_full_tower(&program, 0).map(|tower| *tower)
}
