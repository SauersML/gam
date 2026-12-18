//! Laws and joint-derivative entry points the survival marginal-slope tests share.

use super::*;
pub(crate) use crate::test_support::{gauss_hermite_probabilists, skewed_grid};
use gam_math::jet_scalar::JetScalar;

/// A rigid family of one score on `n` rows of weight one that all see their event, with a score and
/// an index of zero, whose rate is one. No block has a column, and the fit armed its Jeffreys prior.
/// A test states what it changes.
pub(crate) fn rigid_family(n: usize) -> SurvivalMarginalSlopeFamily {
    let no_columns = || DesignMatrix::from(Array2::zeros((n, 0)));
    let constant = |value: f64| Arc::new(Array1::from_elem(n, value));
    SurvivalMarginalSlopeFamily {
        jeffreys_armed: true,
        latent_law: None,
        n,
        event: constant(1.0),
        weights: constant(1.0),
        z: Arc::new(Array2::zeros((n, 1))),
        score_covariance: MarginalSlopeCovariance::diagonal(Array1::ones(1))
            .expect("a variance")
            .into(),
        gaussian_frailty_sd: None,
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
        derivative_guard: 1e-6,
        design_entry: no_columns(),
        design_exit: no_columns(),
        design_derivative_exit: no_columns(),
        offset_entry: constant(0.0),
        offset_exit: constant(0.0),
        derivative_offset_exit: constant(1.0),
        entry_at_origin: Arc::new(Array1::from_elem(n, false)),
        marginal_design: no_columns(),
        slope_layout: no_columns().into(),
        score_warp: None,
        link_dev: None,
        time_linear_constraints: None,
        time_wiggle_knots: None,
        time_wiggle_degree: None,
        time_wiggle_ncols: 0,
        intercept_warm_starts: None,
    }
}

/// [`rigid_family`] with a column in the marginal and in the slope design, and rows that differ in
/// everything but their entry after the origin.
pub(crate) fn varied_family(n: usize) -> SurvivalMarginalSlopeFamily {
    let size = n as f64;
    let mixed = |row: usize, by: usize, from: usize| ((row * by + from) % n) as f64;
    let rows = |value: &dyn Fn(usize) -> f64| Arc::new(Array1::from_shape_fn(n, value));
    let column =
        |value: &dyn Fn(usize) -> f64| Array2::from_shape_fn((n, 1), |(row, _)| value(row));
    SurvivalMarginalSlopeFamily {
        event: rows(&|row| if (row * 31 + 7) % 5 >= 3 { 1.0 } else { 0.0 }),
        weights: rows(&|row| 0.5 + ((row * 13 + 4) % 5) as f64 * 0.1),
        z: Arc::new(column(&|row| -1.0 + 2.0 * (mixed(row, 17, 5) + 0.5) / size)),
        offset_entry: rows(&|row| -0.4 + 0.7 * (mixed(row, 11, 3) + 0.5) / size),
        offset_exit: rows(&|row| 0.1 + 0.6 * (mixed(row, 19, 7) + 0.5) / size),
        derivative_offset_exit: rows(&|row| 0.5 + 0.05 * ((row * 23 + 1) % 3) as f64),
        marginal_design: column(&|row| 0.3 + 0.4 * mixed(row, 29, 11) / size).into(),
        slope_layout: DesignMatrix::from(column(&|row| 0.2 + 0.5 * mixed(row, 37, 9) / size))
            .into(),
        ..rigid_family(n)
    }
}

/// The crate's skewed grid as the declared latent law of `rows` rows.
pub(crate) fn skewed_latent_law(rows: usize) -> Arc<SurvivalLatentLaw> {
    let grid = skewed_grid();
    let grid = crate::bms::EmpiricalZGrid::new(grid.nodes, grid.weights, "skewed test law")
        .expect("a valid law");
    Arc::new(
        SurvivalLatentLaw::from_kind(&crate::bms::LatentMeasureKind::GlobalEmpirical { grid }, rows)
            .expect("materialise the law")
            .expect("an empirical law is a law"),
    )
}

impl SurvivalMarginalSlopeFamily {
    /// `∇³ℓ[u]` of a flexible row at its primaries.
    pub(crate) fn flex_row_third(
        &self,
        row: usize,
        states: &[ParameterBlockState],
        u: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        Ok(self.flex_row_at_states(row, states)?.third(u))
    }

    /// `∇⁴ℓ[u, v]` of a flexible row at its primaries.
    pub(crate) fn flex_row_fourth(
        &self,
        row: usize,
        states: &[ParameterBlockState],
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        Ok(self.flex_row_at_states(row, states)?.fourth(u, v))
    }

    /// A flexible row at the block states.
    pub(crate) fn flex_row_at_states(
        &self,
        row: usize,
        states: &[ParameterBlockState],
    ) -> Result<FlexRow, String> {
        let q = self.row_dynamic_q_values(row, states)?;
        let flex = self.flex_rows_at(states)?.ok_or("a fit without a deviation")?;
        flex.at(row, [q.q0, q.q1, q.qd1], states[2].eta[row])
    }
}

/// The rigid row's loss over any [`JetScalar`], from the frame's feature map and the one row program
/// (#932). Over `Tower4` it is what the direct lowerings and [`rigid_row_derivative`] are compared
/// with.
pub(crate) fn rigid_row_nll<const P: usize, G: SlopeRowGeometry<P>, S: JetScalar<P>>(
    vars: &[S; P],
    inputs: &RigidRowInputs,
) -> Result<S, String> {
    let features = G::feature_frame(vars, inputs);
    let (nll, [neg_eta0, neg_eta1, adjusted_derivative]) =
        rigid_feature_frame_program::<P, S>(
            &features,
            inputs.wi,
            inputs.wi_entry,
            inputs.di,
            inputs.probit_scale,
            follow_up_varying_flag::<P, G>(),
        );

    validate_rigid_row_admission::<P, G>(
        vars[PRIMARY_QD1].value(),
        inputs,
        neg_eta0,
        neg_eta1,
        adjusted_derivative,
    )?;
    Ok(nll)
}
