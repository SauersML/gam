//! Per-block effective Jacobians: the family scalars and the rigid / flex /
//! time-wiggle `BlockEffectiveJacobian` implementations (time, marginal,
//! slope, score-warp, link-dev) plus the primary->joint row chain.

use super::*;
use gam_math::jet_scalar::SymmetricQuadraticCoefficients;

/// Per-row scalars for survival marginal-slope Jacobian evaluation at a given β.
///
/// Fields:
/// - `q0_i`: entry-time probit argument (per-row, length n)
/// - `q1_i`: exit-time probit argument (per-row, length n)
/// - `qd1_i`: derivative probit argument (per-row, length n)
/// - `c_i`: `sqrt(1 + s² g_iᵀΣg_i)` (per-row, length n)
/// - `timewiggle_primary_rows`: canonical channel-major q-gradient rows when
///   the nonlinear timewiggle map is active
pub(crate) struct SurvivalMarginalSlopeFamilyScalars {
    pub(crate) q0_i: Vec<f64>,
    pub(crate) q1_i: Vec<f64>,
    pub(crate) qd1_i: Vec<f64>,
    pub(crate) c_i: Vec<f64>,
    /// Exact channel-major `(3n × p_time, 3n × p_marginal)` q-Jacobian rows
    /// when timewiggle is active, from the family's row composition; callbacks must not
    /// reconstruct joint state from a block-local audit coefficient slice.
    pub(crate) timewiggle_primary_rows: Option<(Array2<f64>, Array2<f64>)>,
}

fn scaled_channel_major_rows(
    source: &Array2<f64>,
    c_i: &[f64],
    n: usize,
    columns: usize,
    rows: std::ops::Range<usize>,
    label: &str,
) -> Result<Array2<f64>, String> {
    if c_i.len() != n {
        return Err(format!(
            "{label} c length {} does not match n={n}",
            c_i.len(),
        ));
    }
    if source.dim() != (3 * n, columns) {
        return Err(format!(
            "{label} primary rows are {}x{}, expected {}x{columns}",
            source.nrows(),
            source.ncols(),
            3 * n,
        ));
    }
    let chunk = rows.end - rows.start;
    let mut jacobian = Array2::<f64>::zeros((3 * chunk, columns));
    for row in rows.clone() {
        let local_row = row - rows.start;
        for channel in 0..3 {
            for column in 0..columns {
                jacobian[[channel * chunk + local_row, column]] =
                    c_i[row] * source[[channel * n + row, column]];
            }
        }
    }
    Ok(jacobian)
}

/// Rows `rows` of `design` as a dense `(rows.len(), ncols)` block. A design
/// that holds or has memoized a dense copy lends a view of it. Any other design
/// streams this one chunk through its operator. The callbacks and
/// the joint Hessian read their designs only through this helper, so an
/// operator-backed design is never materialized whole.
pub(super) fn design_row_block<'a>(
    design: &'a DesignMatrix,
    rows: std::ops::Range<usize>,
    label: &str,
) -> Result<ndarray::CowArray<'a, f64, ndarray::Ix2>, String> {
    match design.as_dense_ref() {
        Some(dense) => Ok(ndarray::CowArray::from(dense.slice(ndarray::s![rows, ..]))),
        None => design
            .try_row_chunk(rows)
            .map(ndarray::CowArray::from)
            .map_err(|error| format!("{label}: design row chunk failed: {error}")),
    }
}

impl SurvivalMarginalSlopeFamilyScalars {
    /// Construct the exact current primary geometry. The score covariance FIELD
    /// is part of the construction contract, so `c_i` cannot drift away from the
    /// vector likelihood's `g_iᵀΣ(a_i)g_i` scale — including when that `Σ` is
    /// the row's own conditional covariance (gam#2766).
    pub fn new(
        q0_i: Vec<f64>,
        q1_i: Vec<f64>,
        qd1_i: Vec<f64>,
        slopes: Array2<f64>,
        timewiggle_primary_rows: Option<(Array2<f64>, Array2<f64>)>,
        s: f64,
        covariance: &ScoreCovarianceField,
    ) -> Result<Self, String> {
        if !(s.is_finite() && s > 0.0) {
            return Err(format!(
                "survival marginal-slope family scalars require a positive finite probit scale, got {s}"
            ));
        }
        let n = q0_i.len();
        if q1_i.len() != n
            || qd1_i.len() != n
            || slopes.nrows() != n
            || slopes.ncols() != covariance.dim()
        {
            return Err(format!(
                "survival marginal-slope family scalar dimensions disagree: q0={n}, q1={}, qd1={}, slopes={}x{}, covariance K={}",
                q1_i.len(),
                qd1_i.len(),
                slopes.nrows(),
                slopes.ncols(),
                covariance.dim(),
            ));
        }
        if q0_i
            .iter()
            .chain(q1_i.iter())
            .chain(qd1_i.iter())
            .chain(slopes.iter())
            .any(|value| !value.is_finite())
        {
            return Err(
                "survival marginal-slope family scalars contain a non-finite primary value"
                    .to_string(),
            );
        }
        if let Some((time_rows, marginal_rows)) = &timewiggle_primary_rows {
            if time_rows.nrows() != 3 * n || marginal_rows.nrows() != 3 * n {
                return Err(format!(
                    "survival marginal-slope timewiggle primary rows must have 3n={} rows, got time={} marginal={}",
                    3 * n,
                    time_rows.nrows(),
                    marginal_rows.nrows(),
                ));
            }
            if time_rows
                .iter()
                .chain(marginal_rows.iter())
                .any(|value| !value.is_finite())
            {
                return Err(
                    "survival marginal-slope timewiggle primary rows contain a non-finite value"
                        .to_string(),
                );
            }
        }
        let mut c_i = Vec::with_capacity(n);
        for (index, row) in slopes.rows().into_iter().enumerate() {
            let variance = covariance
                .at_row(index)
                .quadratic_form(row.as_slice().ok_or_else(|| {
                    "survival marginal-slope slope row is not contiguous".to_string()
                })?)?;
            c_i.push((1.0 + s * s * variance).sqrt());
        }
        Ok(Self {
            q0_i,
            q1_i,
            qd1_i,
            c_i,
            timewiggle_primary_rows,
        })
    }
}

/// Three-output effective Jacobian for a shared or per-score slope layout.
///
/// For physical slopes `g ∈ R^K`, full-width channel rows `G_k`, covariance
/// `Σ`, and `c = sqrt(1 + s² gᵀΣg)`, this emits
/// `q0·dc + dlinear`, `q1·dc + dlinear`, and `qd1·dc`, where
/// `dc = s²(Σg)ᵀG/c` and `dlinear = s zᵀG`.
pub(crate) struct SlopeBlockJacobian {
    pub(crate) layout: SlopeLayout,
    pub(crate) z: Arc<Array2<f64>>,
    pub(crate) covariance: ScoreCovarianceField,
}

impl SlopeBlockJacobian {
    pub(crate) fn new(
        layout: SlopeLayout,
        z: Arc<Array2<f64>>,
        covariance: ScoreCovarianceField,
    ) -> Result<Self, String> {
        layout.validate_for(z.ncols())?;
        if covariance.dim() != z.ncols() {
            return Err(format!(
                "slope effective Jacobian covariance dimension {} does not match score dimension {}",
                covariance.dim(),
                z.ncols(),
            ));
        }
        Ok(Self {
            layout,
            z,
            covariance,
        })
    }
}

impl SlopeBlockJacobian {
    /// Exact `(η₀, η₁, η′₁)` rows when the slope moves along follow-up
    /// (gam#2765).
    ///
    /// With `c(g) = √(1 + s²Σg²)`, so `c′ = s²Σg/c` and `c″ = s²Σ/c³`,
    ///
    /// ```text
    ///   ∂η₀/∂β = (q₀·c′(g₀) + s·z)·G₀
    ///   ∂η₁/∂β = (q₁·c′(g₁) + s·z)·G₁
    ///   ∂η′₁/∂β = (q̇₁·c′(g₁) + q₁·c″(g₁)·ġ₁)·G₁ + (q₁·c′(g₁) + s·z)·Ġ
    /// ```
    ///
    /// where `G₀`, `G₁`, `Ġ` are the layout's entry, exit and exit-derivative
    /// design rows. Setting `g₀ = g₁`, `ġ₁ = 0`, `G₀ = G₁`, `Ġ = 0` recovers the
    /// time-constant rows below exactly, which is the check that the two
    /// branches are one formula.
    ///
    /// Scalar/shared score only: the follow-up margin is refused for a per-score
    /// topology at layout construction, so `z_sum` and `Σ` are scalars here.
    fn write_follow_up_varying_rows(
        &self,
        jac: &mut Array2<f64>,
        rows: &std::ops::Range<usize>,
        chunk: usize,
        p: usize,
        s: f64,
        beta: ArrayView1<'_, f64>,
        scalars: Option<&SurvivalMarginalSlopeFamilyScalars>,
    ) -> Result<(), String> {
        if self.z.ncols() != 1 {
            return Err(format!(
                "a follow-up-varying slope effective Jacobian is scalar-score only, got K={}",
                self.z.ncols(),
            ));
        }
        let channels = self.layout.primary_channels();
        let designs = channels.as_slice();
        if designs.len() != 3 {
            return Err(format!(
                "a follow-up-varying slope must expose three design channels, got {}",
                designs.len(),
            ));
        }
        let (entry_design, exit_design, rate_design) = (designs[0].1, designs[1].1, designs[2].1);
        for i in rows.clone() {
            let local_i = i - rows.start;
            // `Σ` is the row's own conditional covariance when the gam#2766 gate
            // fired; scalar score, so `1ᵀΣ1` IS `Σ`.
            let covariance_ones = self.covariance.at_row(i).quadratic_form_unchecked(&[1.0]);
            let slope = self.layout.row_channels_from_beta(i, beta)?;
            if !slope.entry.is_finite() || !slope.exit.is_finite() || !slope.rate.is_finite() {
                return Err(format!(
                    "follow-up-varying slope effective Jacobian row {i} has a non-finite \
                     slope channel"
                ));
            }
            let (q0, q1, qd1) = match scalars {
                Some(values) => (values.q0_i[i], values.q1_i[i], values.qd1_i[i]),
                None => (0.0, 0.0, 0.0),
            };
            let curvature = |g: f64| -> (f64, f64) {
                let c = (1.0 + s * s * g * g * covariance_ones).sqrt();
                (
                    s * s * covariance_ones * g / c,
                    s * s * covariance_ones / (c * c * c),
                )
            };
            let (c_first_entry, _) = curvature(slope.entry);
            let (c_first_exit, c_second_exit) = curvature(slope.exit);
            let z = self.z[[i, 0]];
            let entry_weight = q0 * c_first_entry + s * z;
            let exit_weight = q1 * c_first_exit + s * z;
            let rate_from_exit = qd1 * c_first_exit + q1 * c_second_exit * slope.rate;
            let entry_row = entry_design
                .try_row_chunk(i..i + 1)
                .map_err(|e| format!("slope follow-up entry row {i}: {e}"))?;
            let exit_row = exit_design
                .try_row_chunk(i..i + 1)
                .map_err(|e| format!("slope follow-up exit row {i}: {e}"))?;
            let rate_row = rate_design
                .try_row_chunk(i..i + 1)
                .map_err(|e| format!("slope follow-up derivative row {i}: {e}"))?;
            for j in 0..p {
                let entry_column = entry_row[[0, j]];
                let exit_column = exit_row[[0, j]];
                let rate_column = rate_row[[0, j]];
                jac[[local_i, j]] = entry_weight * entry_column;
                jac[[chunk + local_i, j]] = exit_weight * exit_column;
                jac[[2 * chunk + local_i, j]] =
                    rate_from_exit * exit_column + exit_weight * rate_column;
            }
        }
        Ok(())
    }
}

impl crate::custom_family::BlockEffectiveJacobian for SlopeBlockJacobian {
    fn effective_jacobian_rows(
        &self,
        state: &crate::custom_family::FamilyLinearizationState<'_>,
        rows: std::ops::Range<usize>,
    ) -> Result<Array2<f64>, String> {
        let n = self.layout.coefficient_design().nrows();
        let p = self.layout.coefficient_design().ncols();
        let rows = rows.start.min(n)..rows.end.min(n);
        let chunk = rows.end - rows.start;
        if self.z.nrows() != n {
            return Err(format!(
                "slope effective Jacobian score rows {} do not match layout rows {n}",
                self.z.nrows(),
            ));
        }
        let s = state.probit_frailty_scale;
        if !(s.is_finite() && s > 0.0) {
            return Err(format!(
                "slope effective Jacobian requires a positive finite probit scale, got {s}"
            ));
        }
        if !state.beta.is_empty() && state.beta.len() != p {
            return Err(format!(
                "slope effective Jacobian beta length {} does not match width {p}",
                state.beta.len(),
            ));
        }
        let structural_zero = state.beta.is_empty().then(|| Array1::<f64>::zeros(p));
        let beta = match structural_zero.as_ref() {
            Some(zero) => zero.view(),
            None => ArrayView1::from(state.beta),
        };
        let scalars = state
            .family_scalars
            .as_ref()
            .map(|value| {
                value
                    .downcast_ref::<SurvivalMarginalSlopeFamilyScalars>()
                    .ok_or_else(|| {
                        "slope effective Jacobian received the wrong family-scalar type"
                            .to_string()
                    })
            })
            .transpose()?;
        if let Some(scalars) = scalars {
            for (name, values) in [
                ("q0", &scalars.q0_i),
                ("q1", &scalars.q1_i),
                ("qd1", &scalars.qd1_i),
            ] {
                if values.len() != n {
                    return Err(format!(
                        "slope effective Jacobian {name} scalar length {} does not match n={n}",
                        values.len(),
                    ));
                }
            }
        }
        let mut jac = Array2::<f64>::zeros((3 * chunk, p));
        if self.layout.is_follow_up_varying() {
            self.write_follow_up_varying_rows(&mut jac, &rows, chunk, p, s, beta, scalars)?;
            return Ok(jac);
        }
        let mut workspace = self.layout.row_workspace(self.z.ncols())?;
        let mut sigma_g = vec![0.0; self.z.ncols()];
        for i in rows.clone() {
            let local_i = i - rows.start;
            self.layout
                .fill_callback_row(i, beta.view(), &mut workspace)?;
            let values = workspace.values();
            if values.iter().any(|value| !value.is_finite()) {
                return Err(format!(
                    "slope effective Jacobian row {i} contains a non-finite physical slope"
                ));
            }
            let covariance = self.covariance.at_row(i);
            covariance.multiply(values, &mut sigma_g);
            let variance = covariance.quadratic_form_unchecked(values);
            if !variance.is_finite() {
                return Err(format!(
                    "slope effective Jacobian covariance quadratic form is non-finite at row {i}: {variance}"
                ));
            }
            let c = (1.0 + s * s * variance).sqrt();
            let (q0, q1, qd1) = match scalars {
                Some(values) => (values.q0_i[i], values.q1_i[i], values.qd1_i[i]),
                // The pre-fit structural audit explicitly linearizes q at the
                // origin when no family state has yet been evaluated.
                None => (0.0, 0.0, 0.0),
            };
            let channel_rows = workspace.channel_rows();
            for j in 0..p {
                let mut covariance_direction = 0.0;
                let mut linear_direction = 0.0;
                for coordinate in 0..self.z.ncols() {
                    let channel_row = channel_rows[[coordinate, j]];
                    covariance_direction += sigma_g[coordinate] * channel_row;
                    linear_direction += self.z[[i, coordinate]] * channel_row;
                }
                let dc = s * s * covariance_direction / c;
                let dlinear = s * linear_direction;
                jac[[local_i, j]] = q0 * dc + dlinear;
                jac[[chunk + local_i, j]] = q1 * dc + dlinear;
                jac[[2 * chunk + local_i, j]] = qd1 * dc;
            }
        }
        Ok(jac)
    }

    fn n_outputs(&self) -> usize {
        3
    }

    fn locks_raw_width_reduction(&self) -> bool {
        // The exact survival workspace evaluates its family-owned raw
        // SlopeLayout, not this audit callback. A selection gauge applied
        // only to the spec would therefore hand that workspace a reduced beta
        // against a raw-width layout.
        true
    }
}

/// The family's current row scalars. Only zero coefficients may omit them: there every `c_i` is one
/// and the time wiggle is the identity.
fn current_family_scalars<'state>(
    state: &'state crate::custom_family::FamilyLinearizationState<'_>,
    block: &str,
) -> Result<Option<&'state SurvivalMarginalSlopeFamilyScalars>, String> {
    let scalars = state
        .family_scalars
        .as_ref()
        .and_then(|scalars| scalars.downcast_ref::<SurvivalMarginalSlopeFamilyScalars>());
    if scalars.is_none() && state.beta.iter().any(|&value| value != 0.0) {
        return Err(format!(
            "survival marginal-slope {block} block Jacobian needs the family's current row scalars at \
             nonzero coefficients"
        ));
    }
    Ok(scalars)
}

/// The marginal block's rows of `∂(η₀, η₁, η′₁)/∂β`, stacked by output: `c·M`, `c·M` and zero, or
/// under a time wiggle `c` times the family's own rows of `∂(q₀, q₁, q̇₁)/∂β`.
pub(crate) struct MarginalBlockJacobian {
    /// The marginal basis design (n × p_marginal), shared with its owner in
    /// the storage the owner holds (dense, streamed or sparse).
    pub(crate) design: DesignMatrix,
}

impl MarginalBlockJacobian {
    pub fn new(design: impl Into<DesignMatrix>) -> Self {
        Self {
            design: design.into(),
        }
    }
}

impl crate::custom_family::BlockEffectiveJacobian for MarginalBlockJacobian {
    fn effective_jacobian_rows(
        &self,
        state: &crate::custom_family::FamilyLinearizationState<'_>,
        rows: std::ops::Range<usize>,
    ) -> Result<Array2<f64>, String> {
        let (n, p) = (self.design.nrows(), self.design.ncols());
        let rows = rows.start.min(n)..rows.end.min(n);
        let chunk = rows.len();
        let label = "survival marginal-slope marginal block Jacobian";
        let scalars = current_family_scalars(state, "marginal")?;
        if let Some(scalars) = scalars
            && let Some((_, current)) = &scalars.timewiggle_primary_rows
        {
            return scaled_channel_major_rows(current, &scalars.c_i, n, p, rows, label);
        }
        let design = design_row_block(&self.design, rows.clone(), label)?;
        let mut jacobian = Array2::<f64>::zeros((3 * chunk, p));
        for (local, row) in rows.enumerate() {
            let c = scalars.map_or(1.0, |scalars| scalars.c_i[row]);
            for output in [PRIMARY_Q0, PRIMARY_Q1] {
                jacobian
                    .row_mut(output * chunk + local)
                    .scaled_add(c, &design.row(local));
            }
        }
        Ok(jacobian)
    }

    fn n_outputs(&self) -> usize {
        3
    }

    fn locks_raw_width_reduction(&self) -> bool {
        // The exact survival workspace evaluates `family.marginal_design`
        // directly. Keep the coefficient width paired with that owned design;
        // composing a gauge into this callback alone cannot transform it.
        true
    }
}

/// The time wiggle at zero coefficients, where the derivatives of `(q₀, q₁, q̇₁)` in the wiggle
/// coefficients are `B(h₀)`, `B(h₁)` and `B′(h₁)·ḣ₁` at the offsets.
pub(crate) struct TimeWiggleOrigin {
    pub(crate) knots: Array1<f64>,
    pub(crate) degree: usize,
    pub(crate) entry: Array1<f64>,
    pub(crate) exit: Array1<f64>,
    pub(crate) exit_rate: Array1<f64>,
}

/// The time block's rows of `∂(η₀, η₁, η′₁)/∂β`, stacked by output: `c` times the entry, exit and
/// derivative designs, or under a time wiggle `c` times the family's own rows of
/// `∂(q₀, q₁, q̇₁)/∂β`.
pub(crate) struct TimeBlockJacobian {
    // Shared with their owners in the storage the owners hold.
    pub(crate) design_entry: DesignMatrix,
    pub(crate) design_exit: DesignMatrix,
    pub(crate) design_deriv: DesignMatrix,
    pub(crate) wiggle: Option<TimeWiggleOrigin>,
}

impl TimeBlockJacobian {
    pub fn new(
        design_entry: impl Into<DesignMatrix>,
        design_exit: impl Into<DesignMatrix>,
        design_deriv: impl Into<DesignMatrix>,
        wiggle: Option<TimeWiggleOrigin>,
    ) -> Self {
        Self {
            design_entry: design_entry.into(),
            design_exit: design_exit.into(),
            design_deriv: design_deriv.into(),
            wiggle,
        }
    }
}

impl crate::custom_family::BlockEffectiveJacobian for TimeBlockJacobian {
    fn effective_jacobian_rows(
        &self,
        state: &crate::custom_family::FamilyLinearizationState<'_>,
        rows: std::ops::Range<usize>,
    ) -> Result<Array2<f64>, String> {
        let designs = [&self.design_entry, &self.design_exit, &self.design_deriv];
        let (n, p) = (self.design_entry.nrows(), self.design_entry.ncols());
        if designs.iter().any(|design| design.nrows() != n || design.ncols() != p) {
            return Err(format!(
                "survival marginal-slope time block Jacobian: the exit and derivative designs do not \
                 have the entry design's shape {n}x{p}"
            ));
        }
        let rows = rows.start.min(n)..rows.end.min(n);
        let chunk = rows.len();
        let label = "survival marginal-slope time block Jacobian";
        let scalars = current_family_scalars(state, "time")?;
        if let Some(scalars) = scalars
            && let Some((current, _)) = &scalars.timewiggle_primary_rows
        {
            return scaled_channel_major_rows(current, &scalars.c_i, n, p, rows, label);
        }
        let mut jacobian = Array2::<f64>::zeros((3 * chunk, p));
        for (output, design) in designs.into_iter().enumerate() {
            jacobian
                .slice_mut(s![output * chunk..(output + 1) * chunk, ..])
                .assign(&design_row_block(design, rows.clone(), label)?);
        }
        if let Some(wiggle) = &self.wiggle {
            let basis = |index: &Array1<f64>, order: usize| {
                monotone_wiggle_basis_with_derivative_order(
                    index.slice(s![rows.clone()]),
                    &wiggle.knots,
                    wiggle.degree,
                    order,
                )
            };
            let mut exit_rate = basis(&wiggle.exit, 1)?;
            for (mut line, &rate) in exit_rate
                .rows_mut()
                .into_iter()
                .zip(wiggle.exit_rate.slice(s![rows.clone()]))
            {
                line *= rate;
            }
            let columns = [basis(&wiggle.entry, 0)?, basis(&wiggle.exit, 0)?, exit_rate];
            for (output, columns) in columns.iter().enumerate() {
                jacobian
                    .slice_mut(s![output * chunk..(output + 1) * chunk, p - columns.ncols()..])
                    .assign(columns);
            }
        }
        if let Some(scalars) = scalars {
            for (local, row) in rows.enumerate() {
                for output in 0..3 {
                    let mut line = jacobian.row_mut(output * chunk + local);
                    line *= scalars.c_i[row];
                }
            }
        }
        Ok(jacobian)
    }

    fn n_outputs(&self) -> usize {
        3
    }

    fn locks_raw_width_reduction(&self) -> bool {
        // One beta drives the family-owned entry, exit, and derivative
        // designs. They are consumed directly by exact row geometry, so a
        // callback-only selection gauge would desynchronise all three.
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn per_score_slope_callback_uses_offsets_covariance_and_full_width_rows() {
        let topology = SlopeTopology::per_score(vec![0..1, 1..2], 2).unwrap();
        let layout = topology
            .materialize_identity(DesignMatrix::from(array![[2.0, 3.0]]), &array![0.4])
            .unwrap();
        let covariance = MarginalSlopeCovariance::diagonal(array![2.0, 0.5]).unwrap();
        let callback =
            SlopeBlockJacobian::new(
                layout,
                Arc::new(array![[1.5, -0.5]]),
                covariance.clone().into(),
            )
                .unwrap();
        assert_eq!(
            crate::custom_family::BlockEffectiveJacobian::n_outputs(&callback),
            3
        );
        let scalars: Arc<dyn std::any::Any + Send + Sync> = Arc::new(
            SurvivalMarginalSlopeFamilyScalars::new(
                vec![1.1],
                vec![1.3],
                vec![0.7],
                array![[0.0, 0.0]],
                None,
                0.8,
                &covariance.clone().into(),
            )
            .unwrap(),
        );
        let beta = [0.1, 0.2];
        let state = crate::custom_family::FamilyLinearizationState {
            beta: &beta,
            family_scalars: Some(scalars),
            probit_frailty_scale: 0.8,
        };
        let jacobian = crate::custom_family::BlockEffectiveJacobian::effective_jacobian_rows(
            &callback,
            &state,
            0..1,
        )
        .unwrap();

        // g=(2*.1+.4, 3*.2+.4)=(.6,1), Sigma*g=(1.2,.5).
        let c = (1.0_f64 + 0.8_f64.powi(2) * 1.22).sqrt();
        let dc0 = 0.8_f64.powi(2) * (1.2 * 2.0) / c;
        let dc1 = 0.8_f64.powi(2) * (0.5 * 3.0) / c;
        let linear0 = 0.8 * 1.5 * 2.0;
        let linear1 = 0.8 * -0.5 * 3.0;
        let expected = array![
            [1.1 * dc0 + linear0, 1.1 * dc1 + linear1],
            [1.3 * dc0 + linear0, 1.3 * dc1 + linear1],
            [0.7 * dc0, 0.7 * dc1],
        ];
        for (actual, expected) in jacobian.iter().zip(expected.iter()) {
            assert!((actual - expected).abs() <= 1e-12, "{actual} != {expected}");
        }
    }

    /// The slope block's Jacobian of one person's `(η₀, η₁, η′₁)` at the location indices
    /// `(q₀, q₁, q̇₁)` = (0.4, 1.1, 0.7), the score −0.6 and the frailty scale 0.8.
    fn shared_slope_jacobian(layout: SlopeLayout, beta: &Array1<f64>) -> Array2<f64> {
        let covariance = MarginalSlopeCovariance::diagonal(array![1.7]).unwrap();
        let slope = layout.row_channels_from_beta(0, beta.view()).unwrap().exit;
        let scalars = SurvivalMarginalSlopeFamilyScalars::new(
            vec![0.4],
            vec![1.1],
            vec![0.7],
            array![[slope]],
            None,
            0.8,
            &covariance.clone().into(),
        )
        .unwrap();
        let callback =
            SlopeBlockJacobian::new(layout, Arc::new(array![[-0.6]]), covariance.into()).unwrap();
        let state = crate::custom_family::FamilyLinearizationState {
            beta: beta.as_slice().unwrap(),
            family_scalars: Some(Arc::new(scalars)),
            probit_frailty_scale: 0.8,
        };
        let callback: &dyn crate::custom_family::BlockEffectiveJacobian = &callback;
        callback.effective_jacobian_rows(&state, 0..1).unwrap()
    }

    #[test]
    fn a_slope_along_follow_up_moves_the_indices_as_their_formula_says() {
        let [entry, exit, rate] =
            [array![[0.5, -0.3]], array![[0.7, 0.4]], array![[0.2, 0.6]]];
        let layout = || {
            SlopeLayout::from(DesignMatrix::from(exit.clone()))
                .with_follow_up(DesignMatrix::from(entry.clone()), DesignMatrix::from(rate.clone()))
                .unwrap()
        };
        // `η = q c(g) + s z g` with `c(g) = √(1 + s² Σ g²)`, at entry and at exit, and its rate.
        let indices = |beta: &Array1<f64>| {
            let [g0, g1, rate] = [&entry, &exit, &rate].map(|design| design.row(0).dot(beta));
            let (s, z) = (0.8, -0.6);
            let c = |g: f64| (1.0 + s * s * 1.7 * g * g).sqrt();
            let index = |q: f64, g: f64| q * c(g) + s * z * g;
            let slope = 1.1 * s * s * 1.7 * g1 / c(g1) + s * z;
            array![index(0.4, g0), index(1.1, g1), 0.7 * c(g1) + slope * rate]
        };
        let beta = array![0.9, -0.5];
        let jacobian = shared_slope_jacobian(layout(), &beta);
        crate::test_support::assert_derivatives(
            "a slope along follow-up",
            &[("indices", 1e-8)],
            beta.len(),
            |axis| vec![jacobian.column(axis).to_owned()],
            |axis, step| vec![indices(&crate::test_support::moved(&beta, axis, step))],
        );
    }

    #[test]
    fn a_slope_that_stays_along_follow_up_moves_the_indices_like_a_constant_one() {
        let design = || DesignMatrix::from(array![[0.7, 0.4]]);
        let still = DesignMatrix::from(array![[0.0, 0.0]]);
        let along = SlopeLayout::from(design()).with_follow_up(design(), still).unwrap();
        let beta = array![0.9, -0.5];
        let [along, constant] = [along, SlopeLayout::from(design())]
            .map(|layout| shared_slope_jacobian(layout, &beta));
        for (along, constant) in along.iter().zip(&constant) {
            assert!((along - constant).abs() <= 4.0 * f64::EPSILON, "{along:e}, {constant:e}");
        }
    }

    #[test]
    fn timewiggle_current_audit_uses_family_q_gradient_rows_932() {
        let n = 2;
        let p_time = 2;
        let p_marginal = 1;
        let time_rows = array![
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
            [7.0, 8.0],
            [9.0, 10.0],
            [11.0, 12.0],
        ];
        let marginal_rows = array![[13.0], [14.0], [15.0], [16.0], [17.0], [18.0]];
        let covariance = MarginalSlopeCovariance::diagonal(array![2.0]).unwrap();
        let scalars = SurvivalMarginalSlopeFamilyScalars::new(
            vec![0.1, 0.2],
            vec![0.3, 0.4],
            vec![0.5, 0.6],
            array![[0.5], [-0.25]],
            Some((time_rows.clone(), marginal_rows.clone())),
            0.8,
            &covariance.clone().into(),
        )
        .unwrap();
        let c_i = scalars.c_i.clone();
        let scalars: Arc<dyn std::any::Any + Send + Sync> = Arc::new(scalars);

        let design_time = Arc::new(Array2::<f64>::zeros((n, p_time)));
        let design_marginal = Arc::new(Array2::<f64>::zeros((n, p_marginal)));
        let time_callback = TimeBlockJacobian::new(
            design_time.clone(),
            design_time.clone(),
            design_time,
            None,
        );
        let marginal_callback = MarginalBlockJacobian::new(design_marginal);

        // Each callback receives only its own block's nonzero coefficients.
        // The exact current rows must therefore come from the family scalar
        // snapshot, never from parsing this slice as a joint coefficient vector.
        let time_beta = [7.0, -3.0];
        let time_state = crate::custom_family::FamilyLinearizationState {
            beta: &time_beta,
            family_scalars: Some(scalars.clone()),
            probit_frailty_scale: 0.8,
        };
        let marginal_beta = [11.0];
        let marginal_state = crate::custom_family::FamilyLinearizationState {
            beta: &marginal_beta,
            family_scalars: Some(scalars),
            probit_frailty_scale: 0.8,
        };
        let actual_time = crate::custom_family::BlockEffectiveJacobian::effective_jacobian_rows(
            &time_callback,
            &time_state,
            0..n,
        )
        .unwrap();
        let actual_marginal =
            crate::custom_family::BlockEffectiveJacobian::effective_jacobian_rows(
                &marginal_callback,
                &marginal_state,
                0..n,
            )
            .unwrap();

        for row in 0..n {
            for channel in 0..3 {
                for column in 0..p_time {
                    let index = channel * n + row;
                    assert_eq!(
                        actual_time[[index, column]],
                        c_i[row] * time_rows[[index, column]]
                    );
                }
                let index = channel * n + row;
                assert_eq!(
                    actual_marginal[[index, 0]],
                    c_i[row] * marginal_rows[[index, 0]],
                );
            }
        }
    }
}
