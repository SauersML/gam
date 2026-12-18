//! The Jeffreys prior on the directions of a coupled model that no penalty and no data bound.
//!
//! `Φ(β) = ½ Σ φ(λ_i)` over the eigenvalues of `Z_Jᵀ I(β) Z_J`: `I` the information of the
//! likelihood, `Z_J` an orthonormal basis of the prior's span, and `φ` the function of
//! `spectral`, Jeffreys' logarithm where the data say little and zero where they say enough.
//! One formula holds at every point, so the objective `−ℓ + ½βᵀSβ − Φ` has all its derivatives
//! everywhere, and [`JointJeffreysPlan`] reads its value, score and curvature from one
//! eigendecomposition.
//!
//! `Z_J` is constant in `β` and in the smoothing parameters; the functions here that measure it
//! are plain linear algebra. A penalized direction already has a proper prior, so the span is
//! `ker(S)` ([`jeffreys_subspace_from_penalty`]) or what a family has measured
//! ([`under_identified_subspace_in_metric`]).

use super::reml_outer_engine::DenseCholeskyOperator;
use faer::Side;
mod drift;
mod spectral;
pub use drift::{
    JeffreysCurvatureTrace, JeffreysDirectionFrame, JeffreysHphiDriftBase, JeffreysRotated,
    JeffreysRotatedAxes,
};
use gam_linalg::faer_ndarray::FaerEigh;
use gam_linalg::matrix::symmetrize_in_place;
use gam_problem::custom_family::jeffreys_symmetric_basis_contraction;
use ndarray::{Array1, Array2, ArrayView2};
use spectral::DividedDifferences;
use std::sync::Arc;

/// One observation's information: what a unit design entry at a Gaussian unit weight gives. A
/// direction with less is not identified by the data.
const ONE_OBSERVATION: f64 = 1.0;

/// An eigenvalue at or below this share of the largest one counts as zero.
const RELATIVE_ZERO: f64 = 1e-10;

/// The same where the largest eigenvalue is itself nearly zero.
const ABSOLUTE_ZERO: f64 = 1e-12;

/// An orthonormal basis of `ker(S)`, the directions that no penalty reaches (gam#2612).
/// `aggregate_penalty` is the positive semidefinite sum `S`; a zero one gives `I_p`.
///
/// An eigenvalue at or below `100·p·ε·λ_max` counts as zero. The penalty-rank measurements
/// use the same rule.
pub fn jeffreys_subspace_from_penalty(
    aggregate_penalty: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, String> {
    let p = aggregate_penalty.nrows();
    if aggregate_penalty.ncols() != p {
        return Err(format!(
            "jeffreys_subspace: aggregate penalty must be square, got {}x{}",
            aggregate_penalty.nrows(),
            aggregate_penalty.ncols()
        ));
    }
    if p == 0 {
        return Ok(Array2::zeros((0, 0)));
    }
    // An eigensolver would return an arbitrary rotation of the identity.
    if aggregate_penalty.iter().all(|value| *value == 0.0) {
        return Ok(Array2::eye(p));
    }
    let mut symmetric = aggregate_penalty.to_owned();
    symmetrize_in_place(&mut symmetric);
    let (eigenvalues, eigenvectors) = symmetric.eigh(Side::Lower).map_err(|e| {
        format!("jeffreys_subspace: aggregate-penalty eigendecomposition failed: {e}")
    })?;
    let max_abs = eigenvalues
        .iter()
        .fold(0.0_f64, |acc, &value| acc.max(value.abs()));
    let tolerance = 100.0 * (p as f64) * f64::EPSILON * max_abs;
    let null_columns: Vec<usize> = (0..eigenvalues.len())
        .filter(|&i| eigenvalues[i] <= tolerance)
        .collect();
    let mut columns = Array2::<f64>::zeros((p, null_columns.len()));
    for (target, &source) in null_columns.iter().enumerate() {
        for row in 0..p {
            columns[[row, target]] = eigenvectors[[row, source]];
        }
    }
    Ok(columns)
}

/// The same measurement, taken in a METRIC rather than in the raw coordinates:
/// the span of generalized eigenvectors of `A v = μ G v` with `μ` below one
/// observation-equivalent, returned as an orthonormal basis.
///
/// # Why a metric is not optional for a gauge-carrying family
///
/// An eigenvalue threshold is a statement about coordinates. When the model's
/// own parameterization is a GAUGE CHOICE, the same physical direction has
/// different curvature in different gauges, and a threshold on the raw spectrum
/// selects a different physical subspace in each — which is a fit that depends on
/// an arbitrary convention.
///
/// The multinomial is exactly that case. Its coefficients live in the ALR frame
/// anchored at an arbitrary reference class; relabelling classes acts on `θ` by a
/// NON-orthogonal contrast change `R`, so the likelihood information transforms
/// by congruence `H ↦ R⁻ᵀ H R⁻¹` and its eigenvalues move. `ker(S_λ)` survives
/// that (a kernel is congruence-invariant) which is why the derived span never
/// had this problem; a threshold does not. Measured on
/// `multinomial_fit_is_invariant_to_reference_class_1587`, three labelings of one
/// dataset: predicted-probability drift `4.093e-3` against a `1e-3` bar, with
/// refit noise `0.0` — structural, not numerical.
///
/// The repair is the metric gam#1587 already owns. `G` must transform the same
/// way as `A` (`G ↦ R⁻ᵀ G R⁻¹`); then `G^{-1/2} A G^{-1/2}` is orthogonally
/// similar across gauges, so its spectrum — and the subspace this selects — is a
/// property of the model rather than of the labelling. For the multinomial that
/// `G` is the centered class metric `M ⊗ I_P`, the closed-form CLR whitening
/// factor of the softmax gauge and the same `M` the reference-symmetric penalty
/// `M ⊗ S_t` is built from.
///
/// The returned basis is orthonormalized in the ORDINARY inner product, because
/// that is what `Z_JᵀHZ_J` is defined against. Orthonormalising a fixed span is a
/// within-span rotation, so it changes `log|Z_JᵀHZ_J|` only by a `β`-independent
/// constant — it moves no mode and no gradient.
pub fn under_identified_subspace_in_metric(
    a: ArrayView2<'_, f64>,
    g: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, String> {
    let p = a.nrows();
    if a.ncols() != p {
        return Err(format!(
            "under_identified_subspace_in_metric: curvature must be square, got {}x{}",
            a.nrows(),
            a.ncols()
        ));
    }
    if g.nrows() != p || g.ncols() != p {
        return Err(format!(
            "under_identified_subspace_in_metric: metric is {}x{}, expected {p}x{p}",
            g.nrows(),
            g.ncols()
        ));
    }
    if p == 0 {
        return Ok(Array2::zeros((0, 0)));
    }
    let mut metric = g.to_owned();
    symmetrize_in_place(&mut metric);
    let metric = DenseCholeskyOperator::from_positive_definite(&metric).map_err(|e| {
        format!(
            "under_identified_subspace_in_metric: the metric is not positive definite ({e}); a \
             gauge metric that is singular does not define which directions are unit-scale"
        )
    })?;
    let mut symmetric = a.to_owned();
    symmetrize_in_place(&mut symmetric);
    // `W = L⁻¹ A L⁻ᵀ` for the metric `L Lᵀ`.
    let mut whitened = metric.inverse_root.projected(&symmetric);
    symmetrize_in_place(&mut whitened);
    let (eigenvalues, eigenvectors) = whitened.eigh(Side::Lower).map_err(|e| {
        format!("under_identified_subspace_in_metric: whitened eigendecomposition failed: {e}")
    })?;
    let selected = select_under_identified_columns(&eigenvalues, &eigenvectors);
    if selected.ncols() == 0 {
        return Ok(selected);
    }
    // Back to the model's own coordinates: `v = L⁻ᵀ w`.
    orthonormalize_columns(&metric.inverse_root.factor.dot(&selected))
}

/// Columns of `eigenvectors` whose eigenvalue is below one observation-equivalent.
///
/// Written as the NEGATION of "is bounded" rather than as `< threshold` so a
/// non-finite eigenvalue lands in the span rather than out of it. A curvature
/// this function cannot read is not a curvature that bounds anything, and the
/// safe direction for a prior's support is to include the direction it cannot
/// vouch for.
fn select_under_identified_columns(
    eigenvalues: &Array1<f64>,
    eigenvectors: &Array2<f64>,
) -> Array2<f64> {
    let p = eigenvectors.nrows();
    let columns_wanted: Vec<usize> = (0..eigenvalues.len())
        .filter(|&i| !(eigenvalues[i] >= ONE_OBSERVATION))
        .collect();
    let mut columns = Array2::<f64>::zeros((p, columns_wanted.len()));
    for (target, &source) in columns_wanted.iter().enumerate() {
        for row in 0..p {
            columns[[row, target]] = eigenvectors[[row, source]];
        }
    }
    columns
}

/// Modified Gram-Schmidt, twice, so the returned columns are orthonormal to
/// working precision even when the input is ill-conditioned. Columns that
/// collapse to round-off are dropped rather than kept as noise: a span is what
/// this returns, and a numerically dependent column is not part of it. The one
/// implementation is [`crate::penalty_invariance::orthonormalize_columns`],
/// whose drop tolerance is the projections' own rounding bound; an input with
/// nothing surviving returns the empty basis.
fn orthonormalize_columns(columns: &Array2<f64>) -> Result<Array2<f64>, String> {
    Ok(crate::penalty_invariance::orthonormalize_columns(columns)
        .unwrap_or_else(|| Array2::<f64>::zeros((columns.nrows(), 0))))
}

/// `U·M·Uᵀ`.
fn conjugate(basis: ArrayView2<'_, f64>, reduced: &Array2<f64>) -> Array2<f64> {
    basis.dot(reduced).dot(&basis.t())
}

/// The information at one coefficient point, decomposed on the prior's span.
///
/// Preparing it is the only eigendecomposition an evaluation makes. [`Self::is_active`] answers
/// before the family forms any derivative of the information, which is the dominant cost.
#[derive(Clone)]
pub struct JointJeffreysPlan {
    /// `U = Z_J V`: the eigenvectors in coefficients.
    basis: Array2<f64>,
    evals: Array1<f64>,
    differences: Arc<DividedDifferences>,
    /// The rounding band `b` of the computed spectrum: every computed eigenvalue lies within `b`
    /// of one of the exact `Z_Jᵀ·H·Z_J`. It is the family's assembly band where it declares one,
    /// the eigensolve's own, and that of forming the product.
    information_rounding_band: f64,
    /// The share of the rounding band that the family's own assembly left.
    assembly_band: f64,
}

/// The Jeffreys term at one coefficient point.
#[derive(Clone, Debug)]
pub struct JointJeffreysTerm {
    /// `Φ`.
    pub value: f64,
    /// `∇Φ`.
    pub gradient: Array1<f64>,
    /// `H_Φ`, the part of `−∇²Φ` that the information's first derivatives give. The rest is the
    /// completion ([`JointJeffreysPlan::observed_hessian_completion`]).
    pub curvature: Array2<f64>,
    /// `|fl(∇Φ_k) − ∇Φ_k| ≤ score_rounding_band[k]`, to first order in the rounding of the
    /// information (`JointJeffreysPlan::information_rounding_band`).
    pub score_rounding_band: Array1<f64>,
}

impl JointJeffreysTerm {
    /// The term of `strength · Φ`.
    pub fn scaled(mut self, strength: f64) -> Self {
        self.value *= strength;
        self.gradient *= strength;
        self.curvature *= strength;
        self.score_rounding_band *= strength.abs();
        self
    }
}

impl JointJeffreysPlan {
    /// The information `h_joint` on the span `z_j`, for a consumer that prices the term.
    ///
    /// A span on which no eigenvalue is resolved from zero is refused: its value and score would
    /// be rounding noise over `spectral::RESOLVED_INFORMATION` (#979). The refusal reaches a
    /// custom-family caller as that of a trial point.
    pub fn prepare(h_joint: ArrayView2<'_, f64>, z_j: ArrayView2<'_, f64>) -> Result<Self, String> {
        Self::prepare_with_assembly_band(h_joint, z_j, None)
    }

    /// [`Self::prepare`] for an information whose assembly the family bounds entrywise:
    /// `|fl(H) − H|_ab ≤ assembly_band_ab`.
    ///
    /// The plan's own bands start from the `H` it is handed. On a separated multinomial each
    /// saturated row's weight `p_a(1 − p_a)` is formed by cancellation: its absolute error is
    /// `O(u·p_a)` while its value is `O(e^{−|η|})`, and six hundred such rows moved `Φ` by eight
    /// times what the inner solve could admit (#2668). On the span the error is at most
    /// `|U|ᵀ·B·|U|` entrywise, whose Frobenius norm bounds every eigenvalue's motion.
    pub fn prepare_with_assembly_band(
        h_joint: ArrayView2<'_, f64>,
        z_j: ArrayView2<'_, f64>,
        assembly_band: Option<ArrayView2<'_, f64>>,
    ) -> Result<Self, String> {
        let plan = Self::diagnose_with_assembly_band(h_joint, z_j, assembly_band)?;
        let band = plan.information_rounding_band;
        if !plan.evals.is_empty() && plan.evals.iter().all(|lambda| lambda.abs() <= band) {
            let (lambda_min, lambda_max) = plan.information_extrema();
            return Err(format!(
                "joint_jeffreys_term: the reduced information on the {}-dimensional Jeffreys \
                 span has no eigenvalue resolved from zero (extrema [{lambda_min:e}, \
                 {lambda_max:e}] within the rounding band {band:e} of its formation and \
                 eigensolve), so the term has no information to price",
                plan.evals.len(),
            ));
        }
        Ok(plan)
    }

    /// [`Self::prepare_with_assembly_band`] without its refusal.
    pub fn diagnose_with_assembly_band(
        h_joint: ArrayView2<'_, f64>,
        z_j: ArrayView2<'_, f64>,
        assembly_band: Option<ArrayView2<'_, f64>>,
    ) -> Result<Self, String> {
        let mut plan = Self::diagnose(h_joint, z_j)?;
        if let Some(band) = assembly_band {
            plan.add_assembly_band(band)?;
        }
        Ok(plan)
    }

    /// [`Self::prepare`] without its refusal, for a consumer that reads only how well the span is
    /// identified: an information indistinguishable from zero is an answer to that.
    pub fn diagnose(h_joint: ArrayView2<'_, f64>, z_j: ArrayView2<'_, f64>) -> Result<Self, String> {
        let p = h_joint.nrows();
        if h_joint.ncols() != p || z_j.nrows() != p {
            return Err(format!(
                "joint_jeffreys_term: an information of shape {:?} does not match a span of shape \
                 {:?}",
                h_joint.dim(),
                z_j.dim()
            ));
        }
        let reduced = jeffreys_symmetric_basis_contraction(h_joint, z_j);
        let (evals, evecs) = if reduced.is_empty() {
            (Array1::zeros(0), Array2::zeros((0, 0)))
        } else {
            reduced.eigh(Side::Lower).map_err(|error| {
                format!("joint_jeffreys_term: the information's eigendecomposition failed: {error}")
            })?
        };
        let information_rounding_band =
            gam_linalg::roundoff::symmetric_spectrum_rounding_band(&evals.to_vec())
                + formation_band(h_joint, z_j);
        Ok(Self {
            basis: z_j.dot(&evecs),
            differences: Arc::new(DividedDifferences::new(&evals)),
            evals,
            information_rounding_band,
            assembly_band: 0.0,
        })
    }

    fn add_assembly_band(&mut self, band: ArrayView2<'_, f64>) -> Result<(), String> {
        let p = self.basis.nrows();
        if band.dim() != (p, p) || !band.iter().all(|value| value.is_finite() && *value >= 0.0) {
            return Err(format!(
                "joint_jeffreys_term: the information's assembly band must be {p}x{p}, finite and \
                 non-negative, got shape {:?}",
                band.dim()
            ));
        }
        let magnitude = self.basis.mapv(f64::abs);
        let reduced = magnitude.t().dot(&band.dot(&magnitude));
        self.assembly_band = reduced.iter().map(|value| value * value).sum::<f64>().sqrt();
        self.information_rounding_band += self.assembly_band;
        Ok(())
    }

    /// Whether some direction has less than `spectral::SILENT_INFORMATION`. Otherwise the term
    /// is zero to rounding, and so is every derivative of it.
    pub fn is_active(&self) -> bool {
        self.information_extrema().0 < spectral::SILENT_INFORMATION
    }

    /// `U = Z_J V`, which a family rotates its axis derivatives into (#1082).
    pub fn ambient_eigenbasis(&self) -> &Array2<f64> {
        &self.basis
    }

    /// `K = Σ d(λ_i) u_i u_iᵀ`: `∇Φ_k = ½⟨K, D I[e_k]⟩`, and a family's contracted completion is
    /// `−½⟨K, D²I[e_a, e_b]⟩`.
    pub fn contracted_trace_weight(&self) -> Array2<f64> {
        conjugate(self.basis.view(), &Array2::from_diag(self.differences.slopes()))
    }

    /// `Φ`.
    pub fn value(&self) -> f64 {
        0.5 * self.evals.iter().map(|&lambda| spectral::value(lambda)).sum::<f64>()
    }

    /// `Φ` and the `K` of its slope ([`Self::contracted_trace_weight`]) without the smoothing at
    /// `spectral::RESOLVED_INFORMATION`, for a density of the coefficients.
    ///
    /// The smoothing gives a fit its derivatives everywhere, and levels `Φ` off where a direction
    /// loses its information. The likelihood of separated data is level there too, so with the
    /// smoothed prior their posterior has no finite mass. `None` where the information of some
    /// direction is not told from zero: Jeffreys' density goes to zero with it.
    pub fn density(&self) -> Option<(f64, Array2<f64>)> {
        if self.evals.iter().any(|&lambda| lambda <= self.information_rounding_band) {
            return None;
        }
        let (values, slopes): (Vec<f64>, Vec<f64>) =
            self.evals.iter().map(|&lambda| spectral::unsmoothed(lambda)).unzip();
        let weight = conjugate(self.basis.view(), &Array2::from_diag(&Array1::from(slopes)));
        Some((0.5 * values.iter().sum::<f64>(), weight))
    }

    /// The rounding one evaluation of [`Self::value`] carries (gam#2718): the eigensolve returns
    /// each `λ_i` for a perturbation of at most `m·ε·λ_max`, the family's assembly left its band,
    /// and the value moves with `½ Σ d(λ_i)`. The inner solve's objective resolution admits it.
    pub fn value_roundoff_bound(&self) -> f64 {
        let largest = self.evals.iter().fold(0.0_f64, |largest, value| largest.max(value.abs()));
        let motion = self.evals.len() as f64 * f64::EPSILON * largest + self.assembly_band;
        0.5 * motion * self.differences.slopes().sum()
    }

    /// Whether some direction of the span has less than one observation's information: a unit
    /// design entry at a Gaussian unit weight gives one.
    pub fn is_under_identified(&self) -> bool {
        !self.evals.is_empty() && !(self.information_extrema().0 >= ONE_OBSERVATION)
    }

    /// Whether the information is singular at [`Self::numerical_zero`]: the likelihood then has
    /// no finite mode on the span, while a direction with any positive curvature has one,
    /// however wide (gam#2612).
    pub fn reduced_information_is_singular(&self) -> bool {
        !self.evals.is_empty() && !(self.information_extrema().0 > self.numerical_zero())
    }

    /// The information at and below which a direction counts as having none.
    pub fn numerical_zero(&self) -> f64 {
        (RELATIVE_ZERO * self.information_extrema().1).max(ABSOLUTE_ZERO)
    }

    /// The smallest and the largest eigenvalue: `(∞, 0)` on an empty span.
    pub fn information_extrema(&self) -> (f64, f64) {
        self.evals
            .iter()
            .fold((f64::INFINITY, 0.0), |(least, most), &value| (value.min(least), value.max(most)))
    }

    fn expect_rotated_rows(&self, rows: &Array2<f64>) -> Result<(), String> {
        let (p, m) = self.basis.dim();
        if rows.dim() == (p, m * m) {
            Ok(())
        } else {
            Err(format!(
                "joint_jeffreys_term: rotated axis rows have shape {:?}, expected ({p}, {})",
                rows.dim(),
                m * m
            ))
        }
    }

    /// The term from the information's coefficient-axis derivatives: row `k` of `rows` is
    /// `vec(sym(Uᵀ D I[e_k] U))`.
    ///
    /// The score's rounding (#3345): the computed spectrum is exact for an information off by
    /// `E`, `‖E‖₂ ≤ b`, and `K` moves by `U(Ψ ∘ UᵀEU)Uᵀ` with `Ψ` the divided differences of `d`,
    /// so `|δ∇Φ_k| ≤ ½·b·Σ_ij |Ψ_ij|·|rows[k]_ij|`.
    pub fn term_from_rotated_rows(&self, rows: &Array2<f64>) -> Result<JointJeffreysTerm, String> {
        self.expect_rotated_rows(rows)?;
        let m = self.evals.len();
        let slopes = self.differences.slopes();
        let weighted = self.differences.first_order_rows(rows);
        let gradient = rows
            .outer_iter()
            .map(|row| 0.5 * (0..m).map(|i| slopes[i] * row[i * m + i]).sum::<f64>())
            .collect();
        let score_rounding_band = weighted
            .outer_iter()
            .map(|row| {
                0.5 * self.information_rounding_band
                    * row.iter().map(|value| value.abs()).sum::<f64>()
            })
            .collect();
        let mut curvature = gam_linalg::faer_ndarray::fast_abt(&weighted, rows);
        curvature *= -0.5;
        symmetrize_in_place(&mut curvature);
        Ok(JointJeffreysTerm {
            value: self.value(),
            gradient,
            curvature,
            score_rounding_band,
        })
    }

    /// `C = −∇²Φ − H_Φ` for an information that is the Hessian of one scalar `f` (gam#2893).
    ///
    /// `D²I[u, v]_ab = ∂⁴f[a, b, u, v]` is symmetric in all four slots, so
    /// `⟨K, D²I[e_a, e_b]⟩ = Σ_i d(λ_i)·D²I[u_i, u_i]_ab`: one full-data pass for each direction
    /// that the data leave open. An expected information has no such symmetry
    /// ([`Self::pairwise_completion`]). `None` where `second` is.
    pub fn observed_hessian_completion<Second>(
        &self,
        second: Second,
    ) -> Result<Option<Array2<f64>>, String>
    where
        Second: Fn(&Array1<f64>, &Array1<f64>) -> Result<Option<Array2<f64>>, String> + Sync,
    {
        let p = self.basis.nrows();
        let Some(passes) = self.along_open_directions(|u| second(u, u))? else {
            return Ok(None);
        };
        let mut completion = Array2::<f64>::zeros((p, p));
        for (i, moved) in passes {
            completion.scaled_add(-0.5 * self.differences.slopes()[i], &moved);
        }
        symmetrize_in_place(&mut completion);
        Ok(Some(completion))
    }

    /// `⟨K, DI[e_a]⟩` for every coefficient `a`, with the `K` of [`Self::density`] where that is one,
    /// for an information that is the Hessian of one scalar.
    ///
    /// `DI[u]_ab` is then symmetric in all three slots, so the slope is `Σ_i d(λ_i)·DI[u_i]·u_i`: one
    /// full-data pass for each direction that the data leave open. `None` where `first` is.
    pub fn observed_hessian_slope<First>(
        &self,
        first: First,
    ) -> Result<Option<Array1<f64>>, String>
    where
        First: Fn(&Array1<f64>) -> Result<Option<Array2<f64>>, String> + Sync,
    {
        let Some(passes) = self.along_open_directions(first)? else {
            return Ok(None);
        };
        let mut slope = Array1::zeros(self.basis.nrows());
        for (i, moved) in passes {
            let (_, weight) = spectral::unsmoothed(self.evals[i]);
            slope.scaled_add(weight, &moved.dot(&self.basis.column(i)));
        }
        Ok(Some(slope))
    }

    /// `derivative(u_i)` with its `i`, for each eigenvector `u_i` that the data leave open.
    fn along_open_directions<Derivative>(
        &self,
        derivative: Derivative,
    ) -> Result<Option<Vec<(usize, Array2<f64>)>>, String>
    where
        Derivative: Fn(&Array1<f64>) -> Result<Option<Array2<f64>>, String> + Sync,
    {
        use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
        let open: Vec<usize> = (0..self.evals.len())
            .filter(|&i| self.evals[i] < spectral::SILENT_INFORMATION)
            .collect();
        let passes: Vec<Result<Option<Array2<f64>>, String>> = open
            .par_iter()
            .map(|&i| {
                let direction = self.basis.column(i).to_owned();
                gam_problem::with_nested_parallel(|| derivative(&direction))
            })
            .collect();
        open.into_iter()
            .zip(passes)
            .map(|(i, pass)| Ok(expected_shape(pass?, self.basis.nrows())?.map(|moved| (i, moved))))
            .collect()
    }

    /// `C` for any information: `−½⟨K, D²I[e_a, e_b]⟩`, one full-data pass for each pair of
    /// coefficients.
    pub fn pairwise_completion<Second>(
        &self,
        second: Second,
    ) -> Result<Option<Array2<f64>>, String>
    where
        Second: Fn(&Array1<f64>, &Array1<f64>) -> Result<Option<Array2<f64>>, String> + Sync,
    {
        use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
        let p = self.basis.nrows();
        let weight = self.contracted_trace_weight();
        let axis = |a: usize| Array1::from_shape_fn(p, |i| if i == a { 1.0 } else { 0.0 });
        let pairs: Vec<(usize, usize)> = (0..p).flat_map(|a| (a..p).map(move |b| (a, b))).collect();
        let traces: Vec<Result<Option<f64>, String>> = pairs
            .par_iter()
            .map(|&(a, b)| {
                let moved =
                    gam_problem::with_nested_parallel(|| second(&axis(a), &axis(b)))?;
                Ok(expected_shape(moved, p)?.map(|moved| -0.5 * (&weight * &moved).sum()))
            })
            .collect();
        let mut completion = Array2::<f64>::zeros((p, p));
        for (&(a, b), trace) in pairs.iter().zip(traces) {
            let Some(value) = trace? else {
                return Ok(None);
            };
            completion[[a, b]] = value;
            completion[[b, a]] = value;
        }
        Ok(Some(completion))
    }
}

fn expected_shape(
    derivative: Option<Array2<f64>>,
    p: usize,
) -> Result<Option<Array2<f64>>, String> {
    match derivative {
        Some(derivative) if derivative.dim() != (p, p) => Err(format!(
            "joint_jeffreys_term: an information derivative has shape {:?}, expected {p} \
             coefficients",
            derivative.dim()
        )),
        derivative => Ok(derivative),
    }
}

/// The rounding that forming `Z_Jᵀ·(H·Z_J)` leaves in its spectrum.
///
/// Every entry is rounded along `2p + 1` operations (Higham, *ASNA* 2nd ed., §3.5):
/// `|fl(H_id) − H_id|_ij ≤ γ_{2p+1}·Σ_ab |z_ai|·|H_ab|·|z_bj| ≤ γ_{2p+1}·M·‖z_i‖₁·‖z_j‖₁`, with
/// `M` the largest `|H_ab|` on the support of `Z_J`. The last bound is `M` times a rank-one
/// matrix of norm `Σ_i ‖z_i‖₁²`, and by Weyl an eigenvalue moves by no more.
fn formation_band(h_joint: ArrayView2<'_, f64>, z_j: ArrayView2<'_, f64>) -> f64 {
    let support: Vec<usize> = (0..z_j.nrows())
        .filter(|&row| z_j.row(row).iter().any(|&value| value != 0.0))
        .collect();
    let largest = support
        .iter()
        .flat_map(|&a| support.iter().map(move |&b| h_joint[[a, b]].abs()))
        .fold(0.0_f64, f64::max);
    let norms: f64 = z_j
        .columns()
        .into_iter()
        .map(|column| column.iter().map(|value| value.abs()).sum::<f64>().powi(2))
        .sum();
    gam_linalg::roundoff::accumulation_growth(2 * z_j.nrows() + 1) * largest * norms
}

#[cfg(test)]
mod tests;
