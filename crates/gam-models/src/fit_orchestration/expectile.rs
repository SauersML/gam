//! Expectile regression: one level by asymmetric least squares around the
//! Gaussian fit, several levels by one joint location-scale fit.

use super::*;
use gam_linalg::matrix::LinearOperator;
use gam_problem::FailureCategory;

/// Parse, materialize, and fit a model in one call.
/// Resolve the expectile levels requested by `config`, if any.
///
/// Thin typed-error wrapper over [`FitConfig::resolved_expectile_levels`],
/// the one rule [`FitConfig::resolve`] also enforces: `Some(levels)` for the
/// expectile family, `None` for every other family, and `Err` for a malformed
/// expectile request or an `expectile_tau` given with a non-expectile family.
pub fn expectile_levels_for_config(config: &FitConfig) -> Result<Option<Vec<f64>>, WorkflowError> {
    config
        .resolved_expectile_levels()
        .map_err(|reason| WorkflowError::InvalidConfig { reason })
}

/// Prior-weighted empirical `τ`-expectile of `z` in closed form.
///
/// The expectile is the unique root `c` of the strictly decreasing, piecewise
/// linear estimating function
/// `g(c) = τ·Σ_{zᵢ>c} pᵢ(zᵢ − c) − (1 − τ)·Σ_{zᵢ≤c} pᵢ(c − zᵢ)`.
/// Sorting `z` and carrying the prefix sums `A = Σ p`, `B = Σ p·z` over the
/// rows below the root's segment, `g` is linear on that segment and vanishes
/// exactly at `c = [τ(Z − B) + (1 − τ)B] / [τ(P − A) + (1 − τ)A]` with totals
/// `P`, `Z`. The segment is the first one whose right sorted endpoint has
/// `g ≤ 0`; no iteration or tolerance is involved.
fn weighted_empirical_expectile(z: &[f64], p: &[f64], tau: f64) -> Result<f64, String> {
    if z.len() != p.len() || z.is_empty() {
        return Err(format!(
            "weighted expectile needs matching non-empty inputs; got {} values and {} weights",
            z.len(),
            p.len()
        ));
    }
    if z.iter().any(|v| !v.is_finite()) || p.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err(
            "weighted expectile needs finite values and finite non-negative weights".to_string(),
        );
    }
    let mut order: Vec<usize> = (0..z.len()).collect();
    order.sort_by(|&a, &b| z[a].total_cmp(&z[b]));
    let total_p: f64 = p.iter().sum();
    let total_z: f64 = z.iter().zip(p).map(|(v, w)| v * w).sum();
    if !(total_p > 0.0) {
        return Err("weighted expectile needs a positive total weight".to_string());
    }
    let root = |below_p: f64, below_z: f64| {
        (tau * (total_z - below_z) + (1.0 - tau) * below_z)
            / (tau * (total_p - below_p) + (1.0 - tau) * below_p)
    };
    let (mut below_p, mut below_z) = (0.0_f64, 0.0_f64);
    for &i in &order {
        let at = z[i];
        let (upto_p, upto_z) = (below_p + p[i], below_z + p[i] * z[i]);
        let g = tau * ((total_z - upto_z) - at * (total_p - upto_p))
            - (1.0 - tau) * (at * upto_p - upto_z);
        if g <= 0.0 {
            // The root lies on the segment ending at `at`, whose lower set is
            // the rows strictly before this one.
            return Ok(root(below_p, below_z).min(at));
        }
        below_p = upto_p;
        below_z = upto_z;
    }
    // Unreachable for positive total weight: g at the largest value is ≤ 0.
    Ok(root(below_p, below_z))
}

/// Per-row asymmetric LAWS weight `wᵢ(τ) = τ` if `yᵢ > μᵢ` else `1 − τ`, scaled
/// by the base prior weight. At the boundary `yᵢ = μᵢ` the two half-weights
/// agree in the limit only at `τ = 0.5`; the convention `yᵢ > μᵢ ⇒ τ` (strict)
/// matches Newey–Powell's lower-closed asymmetric loss and is what `expectreg`
/// uses. The fixed point is independent of the tie convention because ties form
/// a measure-zero set under any continuous response.
fn expectile_row_weights(
    y: ArrayView1<f64>,
    mu: ArrayView1<f64>,
    base: ArrayView1<f64>,
    tau: f64,
) -> Array1<f64> {
    Array1::from_shape_fn(y.len(), |i| {
        let asym = if y[i] > mu[i] { tau } else { 1.0 - tau };
        base[i] * asym
    })
}

/// Constant-history cycle detector for the deterministic LAWS sign map.
///
/// Brent's power-of-two schedule detects a cycle of any length while retaining
/// one `Vec<bool>` checkpoint, rather than one sign vector per iteration.  That
/// keeps cycle detection O(n) in the number of observations even when a caller
/// grants a large iteration budget.
#[derive(Debug, Default)]
struct ExpectileSignCycle {
    anchor: Option<Vec<bool>>,
    power: usize,
    span: usize,
}

impl ExpectileSignCycle {
    /// Observe the next sign state. Returns the detected cycle length once the
    /// current state revisits Brent's anchor.
    fn observe(&mut self, sign: &[bool]) -> Option<usize> {
        let Some(anchor) = self.anchor.as_deref() else {
            self.anchor = Some(sign.to_vec());
            self.power = 1;
            return None;
        };

        self.span += 1;
        if anchor == sign {
            return Some(self.span);
        }
        if self.span == self.power {
            self.anchor = Some(sign.to_vec());
            self.power = self.power.saturating_mul(2);
            self.span = 0;
        }
        None
    }
}

/// Moves the free rows of the generalized fixed point: by the joint Newton step
/// while that works, otherwise each row by a step size of its own.
struct AsymmetrySteps {
    lo: f64,
    hi: f64,
    /// KKT residual at which the last joint Newton step was taken.
    newton_kkt: f64,
    rows: BTreeMap<usize, AsymmetryStep>,
}

/// How far one row may move, which way it moved last, how often it has started
/// to move by itself, and whether it has been free since.
#[derive(Default)]
struct AsymmetryStep {
    size: f64,
    up: bool,
    visits: i32,
    free: bool,
}

impl AsymmetrySteps {
    fn new(lo: f64, hi: f64) -> Self {
        Self {
            lo,
            hi,
            newton_kkt: f64::INFINITY,
            rows: BTreeMap::new(),
        }
    }

    /// Move the rows `free` (ascending) of `at`, where the KKT residual is `kkt`.
    /// The sign of row `i`'s residual asks for the endpoint `target[i]`, and
    /// `newton` holds the joint Newton step of the free rows.
    ///
    /// The Newton step is taken if it leaves every row in `[lo, hi]` and the KKT
    /// residual has halved since the last one was taken. Only this step can move a
    /// row away from the endpoint its residual asks for, which rows that move each
    /// other's root need.
    ///
    /// Otherwise each row moves toward its endpoint, by its part of the Newton step
    /// where that points the same way and is shorter than the row's step size. The
    /// size starts at the way to the endpoint, halves when the residual turns and
    /// grows by a fifth when it does not. A row that is free again after it agreed
    /// with an endpoint starts with half the share of the way it started with the
    /// last time; without that, two rows can chase each other around the corners of
    /// the box for ever.
    fn advance(
        &mut self,
        at: &mut Array1<f64>,
        target: &Array1<f64>,
        free: &[usize],
        newton: &Array1<f64>,
        kkt: f64,
    ) {
        for (row, step) in &mut self.rows {
            step.free &= free.binary_search(row).is_ok();
        }
        let inside =
            |(&i, &newton): (&usize, &f64)| (self.lo..=self.hi).contains(&(at[i] + newton));
        if kkt <= 0.5 * self.newton_kkt && free.iter().zip(newton).all(inside) {
            self.newton_kkt = kkt;
            for (&i, &newton) in free.iter().zip(newton) {
                at[i] += newton;
            }
            return;
        }
        for (&i, &newton) in free.iter().zip(newton) {
            let way = target[i] - at[i];
            let up = way > 0.0;
            let step = self.rows.entry(i).or_default();
            if step.free {
                step.size *= if up == step.up { 1.2 } else { 0.5 };
                step.size = step.size.min(way.abs());
            } else {
                step.size = way.abs() * 0.5_f64.powi(step.visits);
                step.visits += 1;
                step.free = true;
            }
            step.up = up;
            let toward = newton * way.signum();
            at[i] = if 0.0 < toward && toward < step.size {
                at[i] + newton
            } else if step.size == way.abs() {
                target[i]
            } else {
                at[i] + step.size * way.signum()
            };
        }
    }
}

/// Dimensionless KKT residual for the asymmetric objective at a frozen-weight
/// WLS solution.
///
/// For coefficient `j`, `d_j = x_j'((w_frozen - w_target) ⊙ r)` is the
/// gradient defect introduced by using the old residual signs.  Normalize it
/// by `sqrt((x_j' W_audit x_j) (r' W_audit r))`, its Cauchy–Schwarz scale with
/// `W_audit = max(W_frozen, W_target)`.  The maximum coordinate residual is
/// invariant to response scale, column scale, and a common rescaling of prior
/// weights; unlike a score-relative ratio, it remains meaningful when the
/// frozen unpenalized score cancels to zero.
fn expectile_kkt_residual(
    design: &gam_linalg::matrix::DesignMatrix,
    residual: ArrayView1<'_, f64>,
    frozen_weights: ArrayView1<'_, f64>,
    target_weights: ArrayView1<'_, f64>,
) -> Result<f64, String> {
    let n = design.nrows();
    if residual.len() != n || frozen_weights.len() != n || target_weights.len() != n {
        return Err(format!(
            "expectile KKT dimension mismatch: design rows={n}, residual={}, frozen weights={}, \
             target weights={}",
            residual.len(),
            frozen_weights.len(),
            target_weights.len(),
        ));
    }
    if residual.iter().any(|v| !v.is_finite())
        || frozen_weights
            .iter()
            .chain(target_weights.iter())
            .any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(
            "expectile KKT audit requires finite residuals and finite non-negative weights"
                .to_string(),
        );
    }

    let mut row_scratch =
        Array1::from_shape_fn(n, |i| (frozen_weights[i] - target_weights[i]) * residual[i]);
    let defect = design.apply_transpose(&row_scratch);
    for i in 0..n {
        row_scratch[i] = frozen_weights[i].max(target_weights[i]);
    }
    let energy = (0..n)
        .map(|i| row_scratch[i] * residual[i] * residual[i])
        .sum::<f64>();
    if !energy.is_finite() || energy < 0.0 {
        return Err(format!(
            "expectile KKT audit produced invalid residual energy {energy:?}"
        ));
    }
    let gram_diag = design.diag_gram(&row_scratch)?;
    if defect.len() != gram_diag.len()
        || defect.iter().any(|v| !v.is_finite())
        || gram_diag.iter().any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err("expectile KKT audit produced invalid score/Gram evidence".to_string());
    }

    let mut max_scaled = 0.0_f64;
    for (&d, &q) in defect.iter().zip(gram_diag.iter()) {
        let denominator_squared = q * energy;
        let scaled = if denominator_squared > 0.0 {
            d.abs() / denominator_squared.sqrt()
        } else if d == 0.0 {
            0.0
        } else {
            f64::INFINITY
        };
        max_scaled = max_scaled.max(scaled);
    }
    Ok(max_scaled)
}

/// Sensitivity `∂r_F/∂a_F` of the LAWS residuals on the rows `F` to their own
/// asymmetry levels `a_l` (row weight `w_l = base_l·a_l`), through both the
/// frozen-λ weighted solve and the REML-selected smoothing parameters.
///
/// With `H = XᵀWX + S_λ` and `u_k = λ_k S_k(β̂ − m_k)`, implicit
/// differentiation of the normal equations `XᵀW r = S_λ(β̂ − m)` gives
/// `∂β̂/∂w_l = H⁻¹x_l r_l` at fixed ρ and `∂β̂/∂ρ_k = −H⁻¹u_k`. The REML
/// optimum moves by `dρ̂/dw_l = −V_ρ g_l`, where `V_ρ` is the certified inverse
/// of the outer ρ-Hessian the fit published and `g_l = ∂_{w_l}∇_ρ V` is the
/// mixed partial of the negative log restricted likelihood:
///
///   `g_{l,k} = −½ λ_k (H⁻¹x_l)ᵀ S_k (H⁻¹x_l) + u_kᵀH⁻¹x_l · r_l / φ̂ + O(r_l²)`.
///
/// The first term is `∂_{w_l} ½∂_{ρ_k} log|H|`, exact because `H` is affine
/// in `w_l`; the second is the penalty-quadratic `u_kᵀ∂β̂/∂w_l / φ̂` shared
/// by the profiled and the joint-φ criteria (their `r_l²` terms differ and are
/// dropped). Every omitted term is `O(r_l²)`, so the Jacobian is exact at
/// the generalized fixed point `r_F = 0` it is used to locate. Assembled:
///
///   `∂r_j/∂a_l = base_l·(−x_jᵀH⁻¹x_l r_l + Σ_k (x_jᵀH⁻¹u_k)(dρ̂_k/dw_l))`.
///
/// Returned with it is `∂ρ̂/∂a_F`, one column per row of `F`.
///
/// `H⁻¹` is `Vb/φ̂`, which already carries any identifiability or active
/// constraint projection `Z(ZᵀHZ)⁻¹Zᵀ`. A railed or unidentified ρ direction
/// has zero `V_ρ` rows, i.e. it does not move with the weights.
fn expectile_free_row_jacobian(
    fit: &gam_solve::estimate::UnifiedFitResult,
    design: &TermCollectionDesign,
    residual: ArrayView1<'_, f64>,
    base_weights: ArrayView1<'_, f64>,
    rows: &[usize],
) -> Result<(Array2<f64>, Array2<f64>), String> {
    let n = design.design.nrows();
    let p = fit.beta.len();
    let k_count = fit.lambdas.len();
    let vb = fit.covariance_conditional.as_ref().ok_or_else(|| {
        "the inner fit published no dense conditional covariance Vb = φ̂·H⁻¹".to_string()
    })?;
    let v_rho = fit.artifacts.rho_covariance.as_ref().ok_or_else(|| {
        "the inner fit published no certified inverse outer ρ-Hessian".to_string()
    })?;
    let phi = fit
        .coefficient_covariance_scale()
        .map_err(|error| error.to_string())?;
    if !(phi.is_finite() && phi > 0.0) {
        return Err(format!(
            "the inner fit's coefficient covariance scale must be finite and positive, got {phi:?}"
        ));
    }
    if design.design.ncols() != p
        || vb.dim() != (p, p)
        || design.penalties.len() != k_count
        || v_rho.dim() != (k_count, k_count)
        || residual.len() != n
        || base_weights.len() != n
        || rows.iter().any(|&row| row >= n)
    {
        return Err(format!(
            "dimension mismatch: design {n}x{}, beta {p}, Vb {:?}, penalties {}, lambdas \
             {k_count}, V_rho {:?}, residual {}, base weights {}",
            design.design.ncols(),
            vb.dim(),
            design.penalties.len(),
            v_rho.dim(),
            residual.len(),
            base_weights.len(),
        ));
    }
    let h_inverse = |vector: &Array1<f64>| -> Array1<f64> { vb.dot(vector) / phi };

    // u_k = λ_k S_k β̂ embedded in the global coefficient vector, and its
    // H⁻¹ image −∂β̂/∂ρ_k.
    let mut penalty_scores = Vec::with_capacity(k_count);
    for (k, block) in design.penalties.iter().enumerate() {
        let range = block.col_range.clone();
        if range.end > p || block.local.dim() != (range.len(), range.len()) {
            return Err(format!(
                "penalty {k} block {range:?} with local {:?} does not fit {p} coefficients",
                block.local.dim()
            ));
        }
        let beta_block = fit.beta.slice(ndarray::s![range.clone()]);
        let mut score = Array1::<f64>::zeros(p);
        score
            .slice_mut(ndarray::s![range])
            .assign(&(block.local.dot(&beta_block) * fit.lambdas[k]));
        let image = h_inverse(&score);
        penalty_scores.push((score, image));
    }

    let rows_x: Vec<Array1<f64>> = rows
        .iter()
        .map(|&row| {
            let mut unit = Array1::<f64>::zeros(n);
            unit[row] = 1.0;
            design.design.apply_transpose(&unit)
        })
        .collect();
    let rows_z: Vec<Array1<f64>> = rows_x.iter().map(h_inverse).collect();

    let m = rows.len();
    let mut jacobian = Array2::<f64>::zeros((m, m));
    let mut rho_jacobian = Array2::<f64>::zeros((k_count, m));
    for (l_slot, &l) in rows.iter().enumerate() {
        let z_l = &rows_z[l_slot];
        let r_l = residual[l];
        // g_l = ∂_{w_l}∇_ρ V, then dρ̂/dw_l = −V_ρ g_l.
        let mixed = Array1::from_shape_fn(k_count, |k| {
            let block = &design.penalties[k];
            let z_block = z_l.slice(ndarray::s![block.col_range.clone()]);
            let log_det_term = -0.5 * fit.lambdas[k] * z_block.dot(&block.local.dot(&z_block));
            let quadratic_term = penalty_scores[k].0.dot(z_l) * r_l / phi;
            log_det_term + quadratic_term
        });
        let rho_response = -v_rho.dot(&mixed);
        rho_jacobian.column_mut(l_slot).assign(&(&rho_response * base_weights[l]));
        for (j_slot, x_j) in rows_x.iter().enumerate() {
            let through_rho = (0..k_count)
                .map(|k| x_j.dot(&penalty_scores[k].1) * rho_response[k])
                .sum::<f64>();
            jacobian[[j_slot, l_slot]] = base_weights[l] * (-x_j.dot(z_l) * r_l + through_rho);
        }
    }
    if jacobian.iter().chain(&rho_jacobian).any(|value| !value.is_finite()) {
        return Err("the residual-weight Jacobian is not finite".to_string());
    }
    Ok((jacobian, rho_jacobian))
}

/// Solve the square system `a·x = b` through the workspace's partial-pivoting
/// LU, [`gam_linalg::faer_ndarray::FaerLu`], which is the owner of this
/// operation: it names the first column with no usable pivot instead of
/// dividing by it, so a singular system is a typed refusal here and never a
/// regularized solve. An empty system has the empty solution and nothing to
/// factor.
fn solve_square_partial_pivot(a: Array2<f64>, b: Array1<f64>) -> Result<Array1<f64>, String> {
    let m = b.len();
    if a.dim() != (m, m) {
        return Err(format!(
            "system {:?} does not match right-hand side {m}",
            a.dim()
        ));
    }
    if m == 0 {
        return Ok(b);
    }
    let view = gam_linalg::faer_ndarray::FaerArrayView::new(&a);
    let lu = gam_linalg::faer_ndarray::FaerLu::new(view.as_ref())
        .map_err(|column| format!("the {m}x{m} system is singular at column {column}"))?;
    let solved = lu.solve(faer::Mat::from_fn(m, 1, |row, _| b[row]).as_ref());
    let x = Array1::from_shape_fn(m, |row| solved[(row, 0)]);
    if x.iter().any(|value| !value.is_finite()) {
        return Err("the solution is not finite".to_string());
    }
    Ok(x)
}

#[cfg(test)]
mod expectile_convergence_tests {
    use super::{
        AsymmetrySteps, ExpectileSignCycle, expectile_kkt_residual, weighted_empirical_expectile,
    };
    use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix};
    use ndarray::{Array1, array};

    #[test]
    fn brent_detector_finds_fixed_sign_state() {
        let mut detector = ExpectileSignCycle::default();
        let sign = vec![true, false, true, true];
        assert_eq!(detector.observe(&sign), None);
        assert_eq!(detector.observe(&sign), Some(1));
    }

    #[test]
    fn brent_detector_finds_longer_cycle_without_storing_history() {
        let mut detector = ExpectileSignCycle::default();
        let cycle = [
            vec![true, false, false],
            vec![false, true, false],
            vec![false, false, true],
        ];
        let mut detected = None;
        for sign in cycle.iter().cycle().take(9) {
            detected = detector.observe(sign);
            if detected.is_some() {
                break;
            }
        }
        assert_eq!(detected, Some(3));
        assert_eq!(detector.anchor.as_ref().map(Vec::len), Some(3));
    }

    /// Move the rows from `start` until each residual vanishes or agrees with the
    /// endpoint its row is at. The box is `[0.05, 0.95]`, a positive residual asks
    /// for the upper end, and `newton` gets the free rows.
    fn asymmetries_from<const ROWS: usize>(
        start: [f64; ROWS],
        residual: impl Fn(&Array1<f64>) -> [f64; ROWS],
        newton: impl Fn(&Array1<f64>, &[usize]) -> Array1<f64>,
    ) -> (Array1<f64>, usize) {
        let mut at = Array1::from_iter(start);
        let mut steps = AsymmetrySteps::new(0.05, 0.95);
        for iteration in 0..200 {
            let r = residual(&at);
            let target = Array1::from_iter(r.map(|r| if r > 0.0 { 0.95 } else { 0.05 }));
            let free: Vec<usize> = (0..ROWS).filter(|&i| at[i] != target[i]).collect();
            if free.iter().all(|&i| r[i].abs() <= 1.0e-9) {
                return (at, iteration);
            }
            let defect = |worst: f64, &i: &usize| worst.max((r[i] * (at[i] - target[i])).abs());
            let kkt = free.iter().fold(0.0, defect);
            let step = newton(&at, &free);
            steps.advance(&mut at, &target, &free, &step, kkt);
        }
        panic!("no solution after 200 iterations; the last asymmetries were {at}");
    }

    /// Two rows with the residuals `-slope·(at - roots)`, moved with the exact
    /// Newton step of the free ones.
    fn linear_pair(start: [f64; 2], slope: [[f64; 2]; 2], roots: [f64; 2]) -> (f64, usize) {
        let residual = |at: &Array1<f64>| {
            slope.map(|[a, b]| -(a * (at[0] - roots[0]) + b * (at[1] - roots[1])))
        };
        let newton = |at: &Array1<f64>, free: &[usize]| {
            let r = residual(at);
            let [[a, b], [c, d]] = slope;
            match free {
                &[i] => array![r[i] / slope[i][i]],
                _ => array![d * r[0] - b * r[1], a * r[1] - c * r[0]] / (a * d - b * c),
            }
        };
        let (at, iterations) = asymmetries_from(start, residual, newton);
        let error = (at[0] - roots[0]).abs().max((at[1] - roots[1]).abs());
        (error, iterations)
    }

    #[test]
    fn a_row_whose_residual_never_turns_goes_to_its_own_endpoint() {
        // The row's weight shrinks a negative residual, so Newton points up and
        // the solution is the lower end.
        let residual = |a: &Array1<f64>| [-1.0 / (1.0 + a[0])];
        let newton = |a: &Array1<f64>, _: &[usize]| a + 1.0;
        for start in [0.95, 0.5] {
            assert_eq!(asymmetries_from([start], residual, newton), (array![0.05], 1));
        }
    }

    #[test]
    fn a_row_whose_newton_steps_leave_the_box_both_ways_still_finds_its_root() {
        // Flat at both ends and steep at the root: from either end the tangent
        // reaches past the other one.
        let residual = |a: &Array1<f64>| [-(20.0 * (a[0] - 0.3)).tanh()];
        let newton = |a: &Array1<f64>, _: &[usize]| {
            a.mapv(|a| {
                let u = 20.0 * (a - 0.3);
                -u.sinh() * u.cosh() / 20.0
            })
        };
        for start in [0.05, 0.95, 0.6] {
            let (at, iterations) = asymmetries_from([start], residual, newton);
            assert!((at[0] - 0.3).abs() < 1.0e-9, "{at} after {iterations} iterations");
        }
    }

    #[test]
    fn rows_that_move_each_others_root_find_both_without_newton() {
        // The step points out of the box all the time. An interval kept around one
        // row's root loses it when the other row moves.
        for (coupling, roots) in [(0.5, [0.3, 0.6]), (0.5, [0.7, 0.4]), (-0.5, [0.7, 0.4])] {
            let residual = |a: &Array1<f64>| {
                let off = [a[0] - roots[0], a[1] - roots[1]];
                [-(off[0] + coupling * off[1]), -(off[1] + coupling * off[0])]
            };
            let outward = |_: &Array1<f64>, free: &[usize]| Array1::from_elem(free.len(), 2.0);
            let (at, iterations) = asymmetries_from([0.95, 0.05], residual, outward);
            let error = (at[0] - roots[0]).abs().max((at[1] - roots[1]).abs());
            assert!(error < 1.0e-8, "{at} after {iterations} iterations");
        }
    }

    #[test]
    fn rows_that_nearly_share_a_root_take_the_joint_newton_step() {
        // The solution is not between a row and the endpoint its residual asks
        // for. Row by row the two are not there after 200 iterations.
        let (error, iterations) = linear_pair([0.95, 0.05], [[1.0, 0.9], [0.9, 1.0]], [0.6, 0.5]);
        assert!(error < 1.0e-8 && iterations <= 3, "{error:e} after {iterations} iterations");
    }

    #[test]
    fn rows_that_chase_each_other_around_the_corners_of_the_box_stop() {
        // One row's residual follows the other's asymmetry, the other's opposes
        // it: each corner sends one row to the next corner, and a row agrees with
        // its endpoint in between.
        let (error, iterations) = linear_pair([0.95, 0.95], [[1.0, 2.0], [-2.0, 1.0]], [0.5, 0.5]);
        assert!(error < 1.0e-8, "{error:e} after {iterations} iterations");
    }

    #[test]
    fn normalized_kkt_residual_handles_a_cancelling_frozen_score() {
        let design = DesignMatrix::Dense(DenseDesignMatrix::from(array![[1.0], [1.0]]));
        // The frozen intercept score is exactly zero. A score-relative ratio
        // would divide the tiny target defect by itself and report O(1); the
        // Cauchy–Schwarz normalization correctly recognizes a near-tie.
        let residual = array![-1.0, 1.0];
        let frozen = array![1.0, 1.0];
        let target = array![1.0, 1.0 + 1.0e-12];
        let kkt = expectile_kkt_residual(&design, residual.view(), frozen.view(), target.view())
            .expect("finite KKT audit");
        assert!(kkt < 1.0e-10, "normalized residual was {kkt:.3e}");
    }

    #[test]
    fn normalized_kkt_residual_is_column_and_weight_scale_invariant() {
        let residual = array![-2.0, 1.0, 1.0];
        let frozen = array![1.0, 1.0, 1.0];
        let target = array![1.0, 1.25, 0.75];
        let x = array![[1.0], [2.0], [-1.0]];
        let base = DesignMatrix::Dense(DenseDesignMatrix::from(x.clone()));
        let scaled = DesignMatrix::Dense(DenseDesignMatrix::from(x * 1.0e6));
        let base_kkt = expectile_kkt_residual(&base, residual.view(), frozen.view(), target.view())
            .expect("base KKT audit");
        let scaled_kkt = expectile_kkt_residual(
            &scaled,
            residual.view(),
            (frozen.clone() * 1.0e4).view(),
            (target.clone() * 1.0e4).view(),
        )
        .expect("scaled KKT audit");
        assert!((base_kkt - scaled_kkt).abs() <= f64::EPSILON.sqrt());
    }

    /// `g(c)` from the doc comment of `weighted_empirical_expectile`.
    fn expectile_estimating_function(z: &[f64], p: &[f64], tau: f64, c: f64) -> f64 {
        z.iter()
            .zip(p)
            .map(|(&v, &w)| {
                if v > c {
                    tau * w * (v - c)
                } else {
                    -(1.0 - tau) * w * (c - v)
                }
            })
            .sum()
    }

    #[test]
    fn weighted_expectile_is_the_exact_root_of_the_estimating_function() {
        let z = [0.3, -1.7, 2.4, 0.3, -0.2, 5.1, -3.3];
        let p = [1.0, 0.5, 2.0, 0.0, 1.5, 0.25, 1.0];
        for tau in [0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98] {
            let c = weighted_empirical_expectile(&z, &p, tau).expect("expectile");
            let scale: f64 = z.iter().zip(&p).map(|(v, w)| w * v.abs()).sum();
            let g = expectile_estimating_function(&z, &p, tau, c);
            assert!(g.abs() <= 1.0e-13 * scale, "tau={tau}: g(c)={g:e}");
        }
    }

    #[test]
    fn weighted_expectile_at_one_half_is_the_weighted_mean() {
        let z = [4.0, -2.0, 1.0, 7.5];
        let p = [1.0, 3.0, 0.5, 2.0];
        let mean = z.iter().zip(&p).map(|(v, w)| v * w).sum::<f64>() / p.iter().sum::<f64>();
        let c = weighted_empirical_expectile(&z, &p, 0.5).expect("expectile");
        assert!((c - mean).abs() <= 1.0e-14 * mean.abs().max(1.0));
    }

    #[test]
    fn weighted_expectile_is_strictly_increasing_in_the_level() {
        let z = [0.9, -0.4, 1.3, -2.2, 0.1, 3.0];
        let p = [1.0; 6];
        let levels = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99];
        let values: Vec<f64> = levels
            .iter()
            .map(|&tau| weighted_empirical_expectile(&z, &p, tau).expect("expectile"))
            .collect();
        assert!(
            values.windows(2).all(|pair| pair[0] < pair[1]),
            "expectiles not strictly increasing: {values:?}"
        );
        assert!(values[0] > -2.2 && values[values.len() - 1] < 3.0);
    }

    #[test]
    fn weighted_expectile_ignores_zero_weight_rows_and_rejects_bad_input() {
        let with_dead = weighted_empirical_expectile(&[1.0, 100.0, 3.0], &[1.0, 0.0, 1.0], 0.8)
            .expect("expectile");
        let without =
            weighted_empirical_expectile(&[1.0, 3.0], &[1.0, 1.0], 0.8).expect("expectile");
        assert!((with_dead - without).abs() <= 1.0e-15);
        assert!(weighted_empirical_expectile(&[], &[], 0.5).is_err());
        assert!(weighted_empirical_expectile(&[1.0], &[1.0, 1.0], 0.5).is_err());
        assert!(weighted_empirical_expectile(&[1.0, 2.0], &[0.0, 0.0], 0.5).is_err());
        assert!(weighted_empirical_expectile(&[1.0, f64::NAN], &[1.0, 1.0], 0.5).is_err());
        assert!(weighted_empirical_expectile(&[1.0, 2.0], &[1.0, -1.0], 0.5).is_err());
    }
}

/// The log-σ formula of a joint expectile fit: the caller's `noise_formula`, or
/// else the mean formula's right-hand side, so `σ(x)` is as flexible as `μ(x)`.
pub(crate) fn expectile_noise_formula(
    formula: &str,
    config: &FitConfig,
) -> Result<String, WorkflowError> {
    match config.noise_formula.as_deref() {
        Some(noise) => Ok(noise.to_string()),
        None => formula
            .split_once('~')
            .map(|(_, rhs)| rhs.trim().to_string())
            .ok_or_else(|| WorkflowError::InvalidConfig {
                reason: format!("expectile formula `{formula}` has no `~`"),
            }),
    }
}

/// Joint non-crossing multi-level expectile fit.
///
/// Fitting each level on its own lets the curves cross: nothing ties the
/// separately penalized surfaces together, and under heteroscedasticity their
/// slopes differ, so they meet as soon as the data (or an extrapolation) is far
/// enough from the centre. The joint model is the location-scale expectile
///
/// ```text
///   e_τ(x) = μ(x) + c_τ·σ(x),     y = μ(x) + σ(x)·ε,  ε ⟂ x,
/// ```
///
/// under which every conditional expectile of `y | x` has exactly this form,
/// with `c_τ` the `τ`-expectile of `ε`. `μ` and `σ` are the Gaussian
/// location-scale GAM (`noise_formula`, defaulting to the mean formula's
/// right-hand side), so both surfaces carry their own function penalties and
/// REML/LAML-selected smoothing and come only from a certified fit. `c_τ` is the
/// prior-weighted empirical `τ`-expectile of the standardized residuals
/// `(yᵢ − μᵢ)/E[σᵢ]`, solved in closed form.
///
/// The expectile of a fixed sample is strictly increasing in `τ`, and
/// `σ(x) > 0` everywhere (the link has a positive floor), so for `τ₁ < τ₂`
/// `e_τ₂(x) − e_τ₁(x) = (c_τ₂ − c_τ₁)·σ(x) > 0` at *every* `x`, extrapolation
/// included. Ordering is a property of the construction, never a post-hoc sort.
///
/// `σ` enters as its posterior mean `E[σ] = f + exp(m + v/2)` under the log-σ
/// block's conditional Gaussian posterior `N(m, v)` — the same functional the
/// predictor evaluates — and `μ` is identity-linked, so its plug-in is its
/// posterior mean.
pub(super) fn fit_expectile_location_scale(
    request: FitRequest<'_>,
    levels: Vec<f64>,
) -> Result<ExpectileLocationScaleFitResult, WorkflowError> {
    let FitRequest::GaussianLocationScale(request) = request else {
        return Err(WorkflowError::InvalidConfig {
            reason: "joint expectile regression is only defined for a Gaussian location-scale \
                     response (non-survival, non-latent)"
                .to_string(),
        });
    };
    if request.wiggle.is_some() {
        return Err(WorkflowError::InvalidConfig {
            reason: "expectile regression does not support flexible-link wiggle".to_string(),
        });
    }
    let y = request.spec.y.clone();
    let prior_weights = request.spec.weights.clone();
    let mean_offset = request.spec.mean_offset.clone();
    let log_sigma_offset = request.spec.log_sigma_offset.clone();
    let location_scale = fit_gaussian_location_scale_model(request)
        .map_err(|failure| WorkflowError::from(failure.ending_the_fit()))?;

    let standardized_expectiles = joint_expectile_standardized_expectiles(
        &location_scale,
        y.view(),
        prior_weights.view(),
        mean_offset.view(),
        log_sigma_offset.view(),
        &levels,
    )?;
    Ok(ExpectileLocationScaleFitResult {
        location_scale,
        levels,
        standardized_expectiles,
    })
}

/// The level constants `c_τ` of a joint expectile fit: the prior-weighted
/// empirical `τ`-expectiles of the standardized residuals `(yᵢ − μᵢ)/E[σᵢ]`,
/// with `E[σᵢ] = f + exp(mᵢ + vᵢ/2)` under the log-σ block's conditional
/// Gaussian posterior `N(mᵢ, vᵢ)`.
///
/// `vᵢ` comes from the Scale block of the fit's joint conditional covariance
/// (coefficient layout `[mean | scale]`). That covariance is part of the
/// estimand, so a fit without it is refused with a typed error instead of
/// being standardized by the plug-in σ.
fn joint_expectile_standardized_expectiles(
    location_scale: &GaussianLocationScaleFitResult,
    y: ArrayView1<'_, f64>,
    prior_weights: ArrayView1<'_, f64>,
    mean_offset: ArrayView1<'_, f64>,
    log_sigma_offset: ArrayView1<'_, f64>,
    levels: &[f64],
) -> Result<Vec<f64>, WorkflowError> {
    use gam_linalg::matrix::DenseDesignOperator;
    use gam_problem::BlockRole;

    let invariant = |reason: String| {
        raised_fit_failure(
            FailureCategory::Invariant,
            format!("joint expectile: {reason}"),
        )
    };
    let fit = &location_scale.fit;
    let beta_mu = crate::inference::model::gaussian_location_scale_mean_beta(&fit.fit)
        .ok_or_else(|| invariant("fit has no location block".to_string()))?;
    let beta_sigma = fit
        .fit
        .block_by_role(BlockRole::Scale)
        .map(|block| block.beta.clone())
        .ok_or_else(|| invariant("fit has no scale block".to_string()))?;
    let mu = fit
        .mean_design
        .apply(beta_mu.view())
        .map_err(|error| invariant(format!("could not evaluate the mean design: {error}")))?
        + &mean_offset;
    let eta_sigma = fit
        .noise_design
        .apply(beta_sigma.view())
        .map_err(|error| invariant(format!("could not evaluate the log-σ design: {error}")))?
        + &log_sigma_offset;
    let n = y.len();
    if mu.len() != n || eta_sigma.len() != n || prior_weights.len() != n {
        return Err(invariant(format!(
            "row counts disagree: y={n}, μ={}, η_σ={}, weights={}",
            mu.len(),
            eta_sigma.len(),
            prior_weights.len()
        )));
    }
    // Posterior variance of η_σ per row from the Scale block of the joint
    // conditional covariance (coefficient layout `[mean | scale]`). `c_τ`
    // integrates σ over this posterior, so a fit without it has no `c_τ`:
    // a typed constrained-posterior decline is refused with its reason, and a
    // missing covariance with no decline breaks the location-scale fit contract.
    // Neither is ever read as zero posterior variance (the plug-in σ).
    let p_mu = beta_mu.len();
    let p_sigma = beta_sigma.len();
    fit.fit
        .require_posterior_mean("joint expectile c_τ")
        .map_err(|error| {
            raised_fit_failure(FailureCategory::Input, format!("joint expectile: {error}"))
        })?;
    let covariance = fit.fit.beta_covariance().ok_or_else(|| {
        invariant(
            "c_τ integrates σ over the log-σ posterior, but the location-scale fit carries \
             neither its joint posterior covariance nor a typed posterior-moment decline"
                .to_string(),
        )
    })?;
    if covariance.nrows() < p_mu + p_sigma || covariance.ncols() < p_mu + p_sigma {
        return Err(invariant(format!(
            "covariance is {}x{}, smaller than the {} location-scale coefficients",
            covariance.nrows(),
            covariance.ncols(),
            p_mu + p_sigma
        )));
    }
    let scale_block = covariance
        .slice(ndarray::s![p_mu..p_mu + p_sigma, p_mu..p_mu + p_sigma])
        .to_owned();
    let log_sigma_variance = fit
        .noise_design
        .design
        .quadratic_form_diag(&scale_block)
        .map_err(|error| invariant(format!("log-σ posterior variance: {error}")))?;
    let sigma_floor = location_scale.response_scale * location_scale.sigma_floor;
    let standardized: Vec<f64> = (0..n)
        .map(|i| {
            let sigma = crate::sigma_link::logb_sigma_posterior_mean_with_floor_scalar(
                sigma_floor,
                eta_sigma[i],
                log_sigma_variance[i],
            );
            (y[i] - mu[i]) / sigma
        })
        .collect();
    let prior_weights = prior_weights.to_vec();
    let standardized_expectiles = levels
        .iter()
        .map(|&tau| weighted_empirical_expectile(&standardized, &prior_weights, tau))
        .collect::<Result<Vec<f64>, String>>()
        .map_err(|reason| {
            raised_fit_failure(FailureCategory::Input, format!("joint expectile: {reason}"))
        })?;
    if standardized_expectiles
        .windows(2)
        .any(|pair| !(pair[0] < pair[1]))
    {
        return Err(raised_fit_failure(
            FailureCategory::Input,
            format!(
                "joint expectile: the standardized residual expectiles {standardized_expectiles:?} \
                 at levels {levels:?} are not strictly increasing — the standardized residuals \
                 carry no spread to order the levels by"
            ),
        ));
    }
    Ok(standardized_expectiles)
}

/// Least Asymmetrically Weighted Squares (LAWS) driver for expectile GAMs.
///
/// The τ-expectile surface minimizes `Σ wᵢ(τ)·(yᵢ − μᵢ)²` with the residual-
/// sign asymmetric weight `wᵢ(τ)`. The asymmetric loss is convex and
/// continuously differentiable: each side of zero is a positive quadratic and
/// both one-sided derivatives agree at zero. LAWS solves the penalized WLS
/// problem with weights frozen at the current sign pattern, then recomputes the
/// pattern. A returned estimator must satisfy the KKT residual of the original
/// asymmetric objective; an iteration cap is only termination evidence, never
/// an estimator-selection rule.
///
/// Because λ̂ is re-selected on every weight vector, the sign map can have no
/// fixed point: a boundary row whose weight flip moves λ̂ enough to flip its
/// own residual back makes the map cycle (#3039). A proven cycle hands the
/// disagreeing rows to the generalized (Clarke) fixed point of the
/// subgradient weight map, where a row at `r = 0` takes a fractional
/// asymmetry in `[min(τ,1−τ), max(τ,1−τ)]`, solved by projected Newton with
/// the analytic residual-weight Jacobian through `dρ̂/dw`. The same KKT
/// certificate is the only acceptance.
///
/// Each inner solve is the FULL standard Gaussian-identity GAM: any basis,
/// tensor, spatial smooth, by-variable, random effect, plus REML λ-selection on
/// the current asymmetric weights. The returned fit is an ordinary
/// [`FitResult::Standard`] whose coefficients ARE the penalized τ-expectile —
/// every downstream consumer (predict, posterior bands, persistence) works
/// unchanged. Its published coefficient covariance is the penalized
/// Newey–Powell sandwich of [`publish_expectile_sandwich_covariance`], never
/// the Gaussian working-model `φ̂·H⁻¹` of the last inner solve.
///
/// Inner fits are ordinary Gaussian-identity GAMs on the one materialized
/// request; the τ asymmetry lives entirely in the per-iteration prior weights
/// this driver injects. The design (basis, penalties, identifiability
/// transforms) does not depend on the prior weights, so it is reused across
/// every LAWS iteration; only the weight vector and the resulting β change.
pub(super) fn fit_expectile_laws(
    request: FitRequest<'_>,
    tau: f64,
) -> Result<StandardFitResult, WorkflowError> {
    let FitRequest::Standard(base_request) = request else {
        return Err(WorkflowError::InvalidConfig {
            reason: "expectile regression is only defined for standard (non-survival, \
                     non-location-scale) responses"
                .to_string(),
        });
    };
    let StandardFitRequest {
        data: design_data,
        y,
        weights: base_weights,
        offset,
        spec,
        family: materialized_family,
        mut options,
        kappa_options,
        wiggle,
        coefficient_groups,
        penalty_block_gamma_priors,
        latent_coord,
    } = base_request;
    // The materializer already resolved the inner family to Gaussian-identity
    // from `gaussian_config`; assert it so a future materializer change that
    // silently picked a different family for `"gaussian"` is caught here rather
    // than producing a non-expectile fit.
    if !materialized_family.is_gaussian_identity() {
        return Err(WorkflowError::InvalidConfig {
            reason: format!(
                "expectile LAWS requires a Gaussian-identity inner family; materializer produced {}",
                materialized_family.name()
            ),
        });
    }

    if wiggle.is_some() || latent_coord.is_some() {
        return Err(WorkflowError::InvalidConfig {
            reason: "expectile regression does not support flexible-link wiggle or latent \
                     coordinates"
                .to_string(),
        });
    }

    let n = y.len();
    let gaussian_family = LikelihoodSpec::gaussian_identity();
    // Cold start: unweighted base weights ⇒ the first inner fit is the OLS
    // mean GAM, the natural warm start for any τ.
    let mut weights = Arc::clone(&base_weights);
    // The LAWS map is deterministic given a sign pattern. Brent detection
    // proves recurrence using one O(n) sign checkpoint; no iteration-count
    // multiple of the training data is retained.
    let mut sign_cycle = ExpectileSignCycle::default();
    // Asymmetry `a_i = w_i / base_i` of the weights the next inner fit uses;
    // `None` while the weights are still the cold-start base weights.
    let mut asymmetry: Option<Array1<f64>> = None;
    // Set once the sign map has provably cycled: from then on the rows whose
    // weight disagrees with their residual sign are resolved at the
    // generalized fixed point instead of by the (cycling) sign map. Holds the
    // iteration and cycle length that triggered it, for diagnostics.
    let mut generalized_since: Option<(usize, usize)> = None;
    let mut steps = AsymmetrySteps::new(tau.min(1.0 - tau), tau.max(1.0 - tau));
    // Evidence for the typed exhaustion error: (dimensionless KKT residual,
    // configured KKT bound) of the final uncertified iterate.
    let mut last_kkt = (f64::NAN, f64::NAN);
    let mut last_rho_checkpoint = Vec::new();

    // Reuse the request's explicit outer-work budget; LAWS does not introduce a
    // second hidden iteration knob. The budget is a safety guard only: hitting
    // it without the certificate below is typed nonconvergence (SPEC rule 20).
    let max_laws_iters = options.max_iter;
    if max_laws_iters == 0 || !(options.tol.is_finite() && options.tol > 0.0) {
        return Err(WorkflowError::InvalidConfig {
            reason: format!(
                "expectile LAWS requires a positive iteration budget and finite positive KKT \
                 tolerance; got max_iter={max_laws_iters}, tol={}",
                options.tol,
            ),
        });
    }

    for iteration in 1..=max_laws_iters {
        let request = StandardFitRequest {
            data: design_data.clone(),
            y: Arc::clone(&y),
            weights: Arc::clone(&weights),
            offset: Arc::clone(&offset),
            spec: spec.clone(),
            family: gaussian_family.clone(),
            // Expectile LAWS fits a Gaussian-identity inner family; no Tweedie
            // power to estimate (#2026).
            options: options.clone(),
            kappa_options: kappa_options.clone(),
            wiggle: None,
            coefficient_groups: coefficient_groups.clone(),
            penalty_block_gamma_priors: penalty_block_gamma_priors.clone(),
            latent_coord: None,
        };
        let result = fit_standard_model(request, None).map_err(WorkflowError::from)?;
        // Training-scale fitted mean μ = X·β (identity link, zero-checked
        // offset folded by the design path). The design columns match the
        // combined coefficient vector exactly (the same contract `predict`
        // and the safety tests rely on).
        let mu = result
            .design
            .apply(result.fit.beta.view())
            .map_err(|error| {
                raised_fit_failure(
                    FailureCategory::Invariant,
                    format!("expectile LAWS could not evaluate fitted design: {error}"),
                )
            })?;
        if mu.len() != n {
            return Err(raised_fit_failure(
                FailureCategory::Invariant,
                format!(
                    "expectile LAWS: fitted mean length {} disagrees with response length {n}",
                    mu.len()
                ),
            ));
        }
        // `design.apply` already folds the design's fixed affine channel
        // (non-zero endpoint anchor, #2297) into `X·β`, so only the user offset
        // is added; adding `affine_offset` again would double-count the pin and
        // bias every expectile working weight for an anchored smooth.
        let mut mu_off = mu;
        mu_off += offset.as_ref();

        let sign: Vec<bool> = (0..n).map(|i| y[i] > mu_off[i]).collect();
        let next_weights = expectile_row_weights(y.view(), mu_off.view(), base_weights.view(), tau);

        // KKT certificate for the CONVEX penalized asymmetric-least-squares
        // problem at the fit's own selected λ. The asymmetric loss
        // ρ_τ(r) = |τ − 1[r<0]|·r² is convex and continuously differentiable
        // (its derivative vanishes at r = 0 from both sides), so the true
        // penalized objective J(β) = Σ wᵢ(τ)·rᵢ² + βᵀS_λβ has a checkable
        // gradient at the returned β. The inner solve certifies stationarity
        // of the FROZEN-weight problem, Xᵀ(w_used ∘ r) = S_λ β, hence
        //   ∇J(β)/2 = Xᵀ((w_used − w_new) ∘ r),
        // supported exactly on rows whose residual sign disagrees with the
        // pattern the weights were frozen at. The production audit normalizes
        // each coefficient defect by its Cauchy–Schwarz score scale, making the
        // result invariant to column, response, and prior-weight scale while
        // remaining defined when an unpenalized frozen score cancels to zero.
        let residual = y.as_ref() - &mu_off;
        let kkt = expectile_kkt_residual(
            &result.design.design,
            residual.view(),
            weights.view(),
            next_weights.view(),
        )
        .map_err(|reason| {
            raised_fit_failure(
                FailureCategory::Numerical,
                format!(
                    "expectile LAWS KKT audit failed at iteration {iteration} \
                     (rho_checkpoint={:?}): {reason}",
                    result.fit.log_lambdas.to_vec(),
                ),
            )
        })?;
        let kkt_bound = options.tol;
        if kkt <= kkt_bound {
            let mut result = result;
            publish_expectile_sandwich_covariance(
                &mut result.fit,
                &result.design.design,
                residual.view(),
                weights.view(),
                tau,
            )?;
            return Ok(result);
        }
        last_kkt = (kkt, kkt_bound);
        last_rho_checkpoint = result.fit.log_lambdas.to_vec();
        let target_asymmetry = Array1::from_shape_fn(n, |i| if sign[i] { tau } else { 1.0 - tau });
        let (entered_at, cycle_length) = match generalized_since {
            Some(entered) => entered,
            None => match sign_cycle.observe(&sign) {
                None => {
                    weights = Arc::new(next_weights);
                    asymmetry = Some(target_asymmetry);
                    continue;
                }
                Some(cycle_length) => {
                    generalized_since = Some((iteration, cycle_length));
                    (iteration, cycle_length)
                }
            },
        };

        // Generalized (Clarke) fixed point. The REML-selected λ̂ depends on the
        // weights, so a row whose residual sits at the sign boundary can have
        // `r > 0` at one endpoint weight and `r < 0` at the other: the sign map
        // then has no fixed point and cycles. The LAWS weight is the
        // subgradient `|τ − 1[r < 0]|`, which at `r = 0` is the whole interval
        // `[min(τ,1−τ), max(τ,1−τ)]`; the fixed point of that set-valued map is
        // the complementarity problem
        //   a_i = τ-side endpoint if r_i > 0, other endpoint if r_i < 0,
        //   a_i ∈ [lo, hi] if r_i = 0,
        // which exists by the intermediate value theorem. It is solved by
        // Newton steps on the free rows (interior asymmetry, or an endpoint
        // that disagrees with the residual sign), driving `r_F → 0` with the
        // analytic Jacobian of `expectile_free_row_jacobian` and safeguarded by
        // [`AsymmetrySteps`]. Rows at a sign-consistent endpoint are
        // complementary already and stay fixed. Acceptance is still the KKT certificate above, whose defect on
        // a fractional row is `(a_i − target_i)·base_i·r_i → 0` as `r_i → 0`.
        //
        // A search returns λ̂ only to its own tolerance, which is coarser than
        // that certificate. So the next one starts where the step sends λ̂,
        // `ρ̂ + (∂ρ̂/∂a_F)·Δa_F`. As soon as that point is within the search's
        // tolerance it is returned as it stands, `r_F` misses zero only by the
        // second order of the step, and the certificate is reached. Before the
        // cycle every search starts cold: its result is then a function of the
        // signs alone, which is what makes a repeated sign pattern a cycle.
        let generalized_failure = |reason: String| {
            raised_fit_failure(
                FailureCategory::Convergence,
                format!(
                    "expectile LAWS sign map cycled (tau={tau}, detected at iteration \
                     {entered_at}, cycle_length={cycle_length}) and the generalized fixed \
                     point could not be advanced at iteration {iteration} (KKT residual \
                     {kkt:.3e} vs scaled tolerance {kkt_bound:.3e}, rho_checkpoint={:?}): \
                     {reason}; non-convergence is a typed error, never a best-effort fit",
                    result.fit.log_lambdas.to_vec(),
                ),
            )
        };
        let Some(current) = asymmetry.as_mut() else {
            return Err(generalized_failure(
                "the cycle was detected before any sign-derived weights were used".to_string(),
            ));
        };
        let free: Vec<usize> = (0..n)
            .filter(|&i| base_weights[i] > 0.0 && current[i] != target_asymmetry[i])
            .collect();
        let (jacobian, rho_jacobian) = expectile_free_row_jacobian(
            &result.fit,
            &result.design,
            residual.view(),
            base_weights.view(),
            &free,
        )
        .map_err(|reason| generalized_failure(format!("residual-weight Jacobian: {reason}")))?;
        let newton_rhs = Array1::from_iter(free.iter().map(|&i| -residual[i]));
        let step = solve_square_partial_pivot(jacobian, newton_rhs)
            .map_err(|reason| generalized_failure(format!("Newton system: {reason}")))?;
        let before = Array1::from_iter(free.iter().map(|&i| current[i]));
        steps.advance(current, &target_asymmetry, &free, &step, kkt);
        log::debug!(
            "[expectile] generalized fixed point iteration {iteration}: {} free rows, \
             max |r_F| = {:.3e}, KKT = {kkt:.3e}, rho = {:?}, most starts of a row {}, \
             rows {free:?}",
            free.len(),
            free.iter().fold(0.0_f64, |worst, &i| worst.max(residual[i].abs())),
            result.fit.log_lambdas.to_vec(),
            steps.rows.values().map(|step| step.visits).max().unwrap_or(0),
        );
        options.start_log_strengths = result.log_strengths();
        if let Some(start) = options.start_log_strengths.as_mut() {
            let change = Array1::from_iter(free.iter().map(|&i| current[i])) - &before;
            for (strength, response) in start.iter_mut().zip(rho_jacobian.dot(&change)) {
                *strength += response;
            }
        }
        weights = Arc::new(Array1::from_shape_fn(n, |i| base_weights[i] * current[i]));
    }

    Err(raised_fit_failure(
        FailureCategory::Convergence,
        format!(
            "expectile LAWS exhausted its {max_laws_iters}-iteration safety cap without a \
             KKT certificate for the convex asymmetric least-squares problem (tau={tau}, \
             final KKT residual={:.3e} vs scaled tolerance {:.3e}, \
             rho_checkpoint={last_rho_checkpoint:?}); the iteration cap \
             never selects the estimator — non-convergence is a typed error",
            last_kkt.0, last_kkt.1,
        ),
    ))
}

/// Replace the working-model covariance of a certified LAWS fixed point with
/// the penalized Newey–Powell sandwich.
///
/// The expectile is an M-estimator, not a likelihood fit: `β̂` solves
/// `ψ(β) = Xᵀ(w ∘ r) − S_λβ = 0` with `wᵢ = baseᵢ·|τ − 1[rᵢ < 0]|`, whose
/// Jacobian is `−H`, `H = XᵀWX + S_λ` — the unscaled penalized Hessian the
/// last inner solve already factored. The inner fit publishes
/// `Vb = φ̂·H⁻¹`, which is correct only if `Var(wᵢrᵢ) = φ̂·wᵢ`, i.e. only if
/// the asymmetric weights were inverse variances. They are not: they are the
/// loss asymmetry, and under heteroscedastic noise the working model
/// under-covers wherever the noise is large (τ = 0.05/0.95 bands covered
/// 0.81/0.73 at nominal 0.95).
///
/// Newey & Powell (1987, Thm 3) give the unpenalized law
/// `√n(β̂ − β) → N(0, A⁻¹BA⁻¹)`, `A = E[w xxᵀ]`, `B = E[w²r² xxᵀ]`, with no
/// dispersion factor anywhere: the scale lives in `r` itself. The penalized
/// analogue keeps the smoothing prior `β ~ N(0, φ̂·S_λ⁻)` that makes `Vb`
/// Bayesian (Wahba 1983; Nychka 1988), so the published covariance is the
/// prior-inclusive sandwich
///
///   `V = H⁻¹ (c·Xᵀ diag(w²r²) X + φ̂·S_λ) H⁻¹`,   `c = n₊ / (n₊ − edf)`,
///
/// the Bayesian ("penalty as prior") form of the Huber–White sandwich.
/// Three limits pin every constant:
///
/// * `S_λ → 0` recovers the Newey–Powell `A⁻¹BA⁻¹` exactly (up to `c`).
/// * Under the working model, `E[c·w²r²] = φ̂·w` row by row, so `V → Vb`: the
///   sandwich changes nothing where the Gaussian form was already right.
/// * `c` is the HC1 degrees-of-freedom correction, the same `n₊ − edf` the
///   inner fit's `φ̂ = Σwr² / (n₊ − edf)` divides by (mgcv `gam.scale`), so the
///   meat and the prior term are debiased on one scale; `n₊` counts the rows
///   with positive weight, exactly as `φ̂` does.
///
/// `φ̂` enters only through the prior term, where it is the posterior
/// variance's own scale; it never multiplies the meat.
///
/// Because `φ̂·S_λ = φ̂·H − φ̂·XᵀWX`, the sandwich is an exact rank-`n`
/// correction of the published `Vb` that needs neither `S_λ` nor `H`:
///
///   `V = Vb + Vb Xᵀ diag(d) X Vb`,   `dᵢ = c·wᵢ²rᵢ²/φ̂² − wᵢ/φ̂`.
///
/// It holds verbatim for a constraint-projected `Vb = φ̂·Z(ZᵀHZ)⁻¹Zᵀ`, so the
/// identifiability and active-constraint gauge the fit already chose carries
/// over. The correction is added to the conditional AND smoothing-corrected
/// stores through the one seam that keeps them consistent, so the
/// smoothing-parameter uncertainty term `Vp − Vb` survives and every consumer
/// — predict bands, posterior draws, summary SEs, the CLI, Python — reads the
/// same matrix. A fit on the zero-dispersion boundary (`φ̂ = 0`, every
/// residual zero) has a zero meat and nothing to correct.
///
/// A fit with no dense `Vb` (the memory governor refused it and published only
/// a factorized diagonal, or inference was off) cannot carry the sandwich, so
/// its covariance is declined with a typed reason instead of leaving the
/// working-model diagonal or Hessian to be read under the expectile's name.
fn publish_expectile_sandwich_covariance(
    fit: &mut gam_solve::estimate::UnifiedFitResult,
    design: &gam_linalg::matrix::DesignMatrix,
    residual: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    tau: f64,
) -> Result<(), WorkflowError> {
    let invariant = |reason: String| {
        raised_fit_failure(
            FailureCategory::Invariant,
            format!("expectile sandwich covariance (tau={tau}): {reason}"),
        )
    };
    let Some(vb) = fit.covariance_conditional.clone() else {
        // The declination is also what stops every Hessian reconstruction
        // (summary, predict, sampling) from rebuilding the working-model `Vb`.
        let declined =
            gam_solve::estimate::CovarianceDeclined::ExpectileSandwichRequiresDenseCovariance {
                coefficients: fit.beta.len(),
            };
        log::debug!("[expectile] {}", declined.explain());
        fit.covariance_corrected = None;
        if let Some(inference) = fit.inference.as_mut() {
            inference.factorized_standard_errors = None;
            inference.smoothing_correction_factorized = None;
        }
        fit.artifacts.covariance_declined = Some(declined);
        return Ok(());
    };
    let n = design.nrows();
    if residual.len() != n || weights.len() != n {
        return Err(invariant(format!(
            "design rows={n}, residual={}, weights={}",
            residual.len(),
            weights.len()
        )));
    }
    let phi = fit
        .coefficient_covariance_scale()
        .map_err(|error| invariant(error.to_string()))?;
    if !(phi.is_finite() && phi >= 0.0) {
        return Err(invariant(format!(
            "coefficient covariance scale must be finite and non-negative, got {phi:?}"
        )));
    }
    if phi == 0.0 {
        return Ok(());
    }
    let edf = fit.edf_total().ok_or_else(|| {
        invariant(
            "a fit that publishes a covariance must carry its effective degrees of freedom"
                .to_string(),
        )
    })?;
    let n_positive = weights.iter().filter(|&&w| w > 0.0).count() as f64;
    let residual_df = n_positive - edf;
    if !(residual_df.is_finite() && residual_df > 0.0) {
        return Err(invariant(format!(
            "residual degrees of freedom n₊ − edf = {n_positive} − {edf} must be positive"
        )));
    }
    let hc1 = n_positive / residual_df;
    let row_correction = Array1::from_shape_fn(n, |i| {
        let score = weights[i] * residual[i];
        hc1 * score * score / (phi * phi) - weights[i] / phi
    });
    let certified = gam_linalg::matrix::FiniteSignedWeightsView::try_from_array(&row_correction)
        .map_err(invariant)?;
    let middle = gam_linalg::matrix::xt_diag_x_signed(design, certified)
        .map_err(invariant)?
        .to_dense();
    if middle.dim() != vb.dim() {
        return Err(invariant(format!(
            "design Gram is {:?} but the published covariance is {:?}",
            middle.dim(),
            vb.dim()
        )));
    }
    let mut correction = vb.dot(&middle).dot(&vb);
    gam_linalg::matrix::symmetrize_in_place(&mut correction);
    fit.add_coefficient_covariance_correction(&correction)
        .map_err(|error| invariant(error.to_string()))
}

#[cfg(test)]
mod joint_expectile_scale_posterior_tests {
    use super::*;

    const LEVELS: [f64; 3] = [0.1, 0.5, 0.9];

    /// Heteroscedastic `y = sin(3x) + (0.3 + 0.6x)·ε`, `ε ~ N(0, 1)` from a
    /// fixed LCG with Box–Muller, so the fixture is reproducible.
    fn heteroscedastic_dataset(n: usize) -> Dataset {
        let mut state: u64 = 0x3056_2026_0919_0001;
        let mut unif = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let rows = (0..n)
            .map(|i| {
                let x = i as f64 / (n as f64 - 1.0);
                let u1 = 1.0 - unif();
                let u2 = unif();
                let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
                let y = (3.0 * x).sin() + (0.3 + 0.6 * x) * z;
                csv::StringRecord::from(vec![x.to_string(), y.to_string()])
            })
            .collect();
        let headers = ["x", "y"].into_iter().map(String::from).collect();
        gam_data::encode_recordswith_inferred_schema(headers, rows).expect("encode fixture")
    }

    /// `c_τ` standardizes each residual by the posterior mean of σ, which needs
    /// the Scale block of the joint covariance. The fitted `c_τ` is exactly the
    /// covariance-integrated value, and the same fit with its covariance
    /// removed is refused with a typed error — never standardized by the
    /// plug-in σ as if the log-σ posterior variance were zero (#3056).
    #[test]
    fn joint_expectile_c_tau_requires_the_scale_block_posterior() {
        let n = 200;
        let data = heteroscedastic_dataset(n);
        let config = FitConfig {
            family: Some("expectile".to_string()),
            expectile_tau: Some(LEVELS.to_vec()),
            ..FitConfig::default()
        };
        let FitResult::ExpectileLocationScale(mut result) =
            fit_from_formula("y ~ s(x)", &data, &config).expect("joint expectile fit")
        else {
            panic!("two levels must give the joint expectile fit");
        };
        let y_index = data
            .headers
            .iter()
            .position(|h| h == "y")
            .expect("response column");
        let y = data.values.column(y_index).to_owned();
        let ones = Array1::<f64>::ones(n);
        let zeros = Array1::<f64>::zeros(n);
        let c_tau = |location_scale: &GaussianLocationScaleFitResult| {
            joint_expectile_standardized_expectiles(
                location_scale,
                y.view(),
                ones.view(),
                zeros.view(),
                zeros.view(),
                &LEVELS,
            )
        };

        assert!(
            result.location_scale.fit.fit.beta_covariance().is_some(),
            "a joint expectile fit carries its joint posterior covariance"
        );
        let integrated = c_tau(&result.location_scale).expect("c_τ with covariance");
        assert_eq!(integrated, result.standardized_expectiles);

        result.location_scale.fit.fit.covariance_conditional = None;
        match c_tau(&result.location_scale) {
            Err(error) => {
                let message = error.to_string();
                assert!(
                    message.contains("joint posterior covariance"),
                    "refusal must name the missing covariance: {message}"
                );
            }
            Ok(plug_in) => panic!(
                "c_τ without the scale-block covariance must be refused, got the plug-in \
                 {plug_in:?} (integrated {integrated:?})"
            ),
        }
    }
}

#[cfg(test)]
mod expectile_front_end_tests {
    use super::*;

    const CR_CAP: &str = "cubic-regression ('cr'/'sz') basis reduced from k=8 to k=5";

    /// `y = sin(3x) + (0.3 + 0.6x)·ε` on a covariate with 5 distinct values,
    /// from a fixed LCG with Box–Muller, so `s(x, bs='cr', k=8)` is capped.
    fn five_level_dataset(n: usize) -> Dataset {
        let mut state: u64 = 0x1543_2026_0920_0007;
        let mut unif = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let rows = (0..n)
            .map(|i| {
                let x = (i % 5) as f64 / 4.0;
                let u1 = 1.0 - unif();
                let u2 = unif();
                let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
                let y = (3.0 * x).sin() + (0.3 + 0.6 * x) * z;
                csv::StringRecord::from(vec![x.to_string(), y.to_string()])
            })
            .collect();
        let headers = ["x", "y"].into_iter().map(String::from).collect();
        gam_data::encode_recordswith_inferred_schema(headers, rows).expect("encode fixture")
    }

    fn expectile_config(levels: &[f64]) -> FitConfig {
        FitConfig {
            family: Some("expectile".to_string()),
            expectile_tau: Some(levels.to_vec()),
            ..FitConfig::default()
        }
    }

    fn assert_cr_cap_reported(advisories: &[String], route: &str) {
        assert!(
            advisories.iter().any(|note| note.contains(CR_CAP)),
            "{route}: the inner materialization's k cap must reach the caller, got {advisories:?}"
        );
    }

    /// The expectile drivers materialize their own inner Gaussian design, and
    /// what that materialization reports describes the fitted model. A capped
    /// `k` must reach the library caller and the saved payload alike, as it
    /// does for every other family (#1543).
    #[test]
    fn expectile_fits_report_the_inner_materialization_advisories() {
        let data = five_level_dataset(200);
        let formula = "y ~ s(x, bs='cr', k=8)";

        let single = expectile_config(&[0.5]);
        let library = fit_from_formula_with_notes(formula, &data, &single)
            .expect("single-level expectile fit");
        assert_cr_cap_reported(&library.inference_notes.advisories, "library, one level");
        let payload = crate::inference::model_payload_builders::fit_formula_to_payload(
            formula.to_string(),
            &data,
            &single,
        )
        .expect("single-level expectile payload");
        assert_cr_cap_reported(&payload.inference_notes, "payload, one level");

        let joint = expectile_config(&[0.25, 0.75]);
        let library = fit_from_formula_with_notes(formula, &data, &joint)
            .expect("joint expectile fit");
        assert_cr_cap_reported(&library.inference_notes.advisories, "library, two levels");
        let payload = crate::inference::model_payload_builders::fit_formula_to_payload(
            formula.to_string(),
            &data,
            &joint,
        )
        .expect("joint expectile payload");
        assert_cr_cap_reported(&payload.inference_notes, "payload, two levels");
    }

    /// `z = sin(3x₁)·cos(2x₂) + 0.3ε` on a scattered 2-D design, so the
    /// default `s(x1, x2)` is a multivariate radial smooth whose adaptive start
    /// is smaller than its fully provisioned basis.
    fn scattered_surface_dataset(n: usize) -> Dataset {
        let mut state: u64 = 0x4062_2026_0920_0011;
        let mut unif = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let rows = (0..n)
            .map(|_| {
                let x1 = unif();
                let x2 = unif();
                let u1 = 1.0 - unif();
                let u2 = unif();
                let e = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
                let z = (3.0 * x1).sin() * (2.0 * x2).cos() + 0.3 * e;
                csv::StringRecord::from(vec![x1.to_string(), x2.to_string(), z.to_string()])
            })
            .collect();
        let headers = ["x1", "x2", "z"].into_iter().map(String::from).collect();
        gam_data::encode_recordswith_inferred_schema(headers, rows).expect("encode fixture")
    }

    /// A one-level expectile fit is a standard fit, so the library and the
    /// saved payload must reach it through the same adaptive-resolution loop
    /// and land on the same basis and coefficients (#4062). The payload route
    /// used to fit the fully provisioned radial basis instead.
    #[test]
    fn single_level_expectile_payload_matches_the_library_fit() {
        let data = scattered_surface_dataset(200);
        let formula = "z ~ s(x1, x2)";
        let config = expectile_config(&[0.5]);
        let library = fit_from_formula_with_notes(formula, &data, &config)
            .expect("library expectile fit");
        let FitResult::Standard(library) = library.result else {
            panic!("a one-level expectile fit is a standard fit");
        };
        let payload = crate::inference::model_payload_builders::fit_formula_to_payload(
            formula.to_string(),
            &data,
            &config,
        )
        .expect("expectile payload");
        let saved = payload
            .fit_result
            .as_ref()
            .expect("standard expectile payload carries its fit result");
        assert_eq!(
            saved.beta.len(),
            library.fit.beta.len(),
            "Python / CLI --out and the library must fit the same expectile basis"
        );
        for (saved_coef, library_coef) in saved.beta.iter().zip(library.fit.beta.iter()) {
            assert!(
                (saved_coef - library_coef).abs() <= 1e-4 * (1.0 + library_coef.abs()),
                "coefficients differ between front ends: {saved_coef} vs {library_coef}"
            );
        }
    }?;
    refuse_unread_term_constraints(&materialized.request)?;
    Ok(materialized)
}

/// Refuse a constrained term in a model whose solver does not read term
/// constraints. Only the standard fit does; every other family would fit the
/// coefficient as if it were free.
fn refuse_unread_term_constraints(request: &FitRequest<'_>) -> Result<(), WorkflowError> {
    let (model, specs) = match request {
        FitRequest::Standard(request) if request.wiggle.is_none() => return Ok(()),
        FitRequest::Standard(request) => ("a link-wiggle fit", vec![&request.spec]),
        FitRequest::GaussianLocationScale(request) => (
            "a location-scale fit",
            vec![&request.spec.meanspec, &request.spec.log_sigmaspec],
        ),
        FitRequest::BinomialLocationScale(request) => (
            "a location-scale fit",
            vec![&request.spec.thresholdspec, &request.spec.log_sigmaspec],
        ),
        FitRequest::DispersionLocationScale(request) => (
            "a location-scale fit",
            vec![&request.spec.meanspec, &request.spec.log_dispspec],
        ),
        FitRequest::BernoulliMarginalSlope(request) => (
            "a marginal-slope fit",
            vec![&request.spec.marginalspec, &request.spec.slopespec],
        ),
        FitRequest::TransformationNormal(request) => {
            ("a transformation-normal fit", vec![&request.covariate_spec])
        }
        FitRequest::SurvivalTransformation(request) => {
            ("a survival fit", vec![&request.spec.covariate_spec])
        }
        FitRequest::SurvivalLocationScale(request) => (
            "a survival fit",
            vec![&request.spec.thresholdspec, &request.spec.log_sigmaspec],
        ),
        FitRequest::SurvivalMarginalSlope(request) => {
            let mut specs = vec![&request.spec.marginalspec, &request.spec.slopespec];
            specs.extend(request.spec.slopespecs.iter().flatten());
            ("a survival fit", specs)
        }
        FitRequest::LatentSurvival(request) => ("a survival fit", vec![&request.spec.meanspec]),
        FitRequest::LatentBinary(request) => {
            ("a latent-binary fit", vec![&request.spec.meanspec])
        }
    };
    TermCollectionSpec::refuse_constrained_terms(model, specs)
        .map_err(|reason| WorkflowError::InvalidConfig { reason })
}
