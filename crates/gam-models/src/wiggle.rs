use crate::parameter_block::ParameterBlockInput;
use gam_linalg::faer_ndarray::fast_ab;
use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix};
use gam_solve::pirls::LinearInequalityConstraints;
use gam_terms::basis::ispline_function_penalties;
use gam_terms::inference::formula_dsl::LinkWiggleFormulaSpec;
use ndarray::{Array1, Array2, ArrayView1};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug)]
pub(crate) struct WiggleBlockConfig {
    pub degree: usize,
    pub num_internal_knots: usize,
    pub penalty_order: usize,
    pub double_penalty: bool,
}

/// The basis a `linkwiggle(...)` request builds. The curvature penalty is the
/// primary one; `penalty_orders` of the request is passed beside this config.
impl From<&LinkWiggleFormulaSpec> for WiggleBlockConfig {
    fn from(spec: &LinkWiggleFormulaSpec) -> Self {
        Self {
            degree: spec.degree,
            num_internal_knots: spec.num_internal_knots,
            penalty_order: 2,
            double_penalty: spec.double_penalty,
        }
    }
}

/// What one I-spline penalty block is, in the order of the smoothing parameters. Saved, so that nobody
/// has to guess a derivative order from the place of a strength.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum WigglePenaltyBlockKind {
    Roughness { derivative_order: usize },
    NullspaceShrinkage { derivative_order: usize },
}

/// What a monotone wiggle's penalties are.
///
/// `derivative_orders` stand in the fitting order: the primary roughness, then the others without
/// repeats. `blocks` also says whether the primary one has a shrinkage of its null space: a roughness of
/// order one on an anchored I-spline has full rank and gets none, also with `double_penalty=true`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct WigglePenaltyMetadata {
    pub derivative_orders: Vec<usize>,
    pub double_penalty: bool,
    pub blocks: Vec<WigglePenaltyBlockKind>,
}

/// Exact matrices and nullities accompanying [`WigglePenaltyMetadata`].
#[derive(Clone, Debug)]
pub struct CanonicalWigglePenaltySet {
    pub metadata: WigglePenaltyMetadata,
    pub matrices: Vec<Array2<f64>>,
    pub nullspace_dims: Vec<usize>,
}

#[derive(Clone)]
pub(crate) struct SelectedWiggleBasis {
    pub knots: Array1<f64>,
    pub degree: usize,
    pub block: ParameterBlockInput,
    pub penalty_metadata: WigglePenaltyMetadata,
}

// gam#2695: the knots of a WARP, which is composed onto an index that moves with β. The multiplicity of
// a boundary knot is then a step in the inner objective. `initializewiggle_knots_from_seed`, with clamped
// ends, is for a basis on FIXED data, a response transform, whose points never cross that boundary.
pub(crate) use gam_terms::basis::monotone_warp_knots_from_seed;

/// The highest derivative of a composed warp's basis that must be continuous for the inner objective to
/// be continuously differentiable (gam#2695).
///
/// A composed warp sits on the model's index, `q = q₀ + Σ_j βw_j·I_j(q₀)` with `q₀ = −η_t·e^{−η_ls}`, so
/// `q₀` moves with β while the knots stay, and the objective differentiates the basis.
/// `sls_wiggle_program` composes it into the row twice, and the second place sets the order:
///
/// ```text
///   q₁ʷ = q₁ + Σ βw_j·I_j(q₁)          stack [I, I′, I″, I‴, I⁗]
///   m₁  = 1  + Σ βw_j·I′_j(q₁)         stack [I′, I″, I‴, I⁗, …]   <- SHIFTED BY ONE
///   g   = η_t′ + m₁·q̇₀,  and  ℓ ∋ −d·log g
/// ```
///
/// Each derivative of the row therefore reads one order more of the basis:
///
/// ```text
///   jet order  lowering                          basis order  consumer
///   0          value                             I′  (m₁)     ℓ in the accept test
///   1          gradient                          I″  (m₁)     ∇ℓ, KKT residual
///   2          row_order2 → H                    I‴  (m₁)     Φ = ½Σ g(λ(Z_JᵀHZ_J))  <- objective VALUE
///   3          row_third_contracted → ∂H/∂β      I⁗  (m₁)     ∇Φ (Newton rhs, KKT residual), H_Φ
///   4          row_fourth_contracted → ∂²H/∂β²   I⁗′ (m₁)     exact Jeffreys completion, outer second
/// ```
///
/// `Φ` is a term of the inner objective `−ℓ + ½βᵀSβ − Φ`, so a step in `I‴` is a jump in what the trust
/// region compares. The optimizer also reads `∇Φ`, so the objective has to be `C¹` where an event row's
/// index crosses a knot.
///
/// The table would ask for a continuous `I⁗`, degree 5. That is too much, and the order is MEASURED: the
/// gap of the production `∇Φ` across a knot shrinks 99.5 times at degree 4 when the two points move 100
/// times closer, about 100 times at 5 and 6, and 1.02 times at degree 3. The piecewise constant part of
/// `I⁗` does not reach `∇Φ`; that of `I‴` does. The knot-crossing tests in
/// `survival/location_scale/tests.rs` hold it there.
pub(crate) const COMPOSED_WARP_REQUIRED_CONTINUOUS_BASIS_DERIVATIVE_ORDER: usize = 3;

/// The smallest degree at which a composed warp is continuous to
/// [`COMPOSED_WARP_REQUIRED_CONTINUOUS_BASIS_DERIVATIVE_ORDER`]: an I-spline of degree `d` is `C^{d−1}` at
/// a simple knot.
///
/// A smaller request is RAISED to it and not refused: the objective needs it, as a B-spline basis needs
/// `degree + 1` knots, and a refusal would give nobody a fit. The degree that was built stands in the
/// block, the knots, the penalties and the saved model, and the raise is logged.
#[inline]
pub(crate) fn composed_warp_minimum_degree() -> usize {
    COMPOSED_WARP_REQUIRED_CONTINUOUS_BASIS_DERIVATIVE_ORDER + 1
}

#[inline]
pub(crate) fn monotone_wiggle_internal_degree(degree: usize) -> Result<usize, String> {
    // The public degree is that of the values. The I-spline builder integrates a spline of one degree
    // less.
    degree
        .checked_sub(1)
        .filter(|&internal_degree| internal_degree >= 1)
        .ok_or_else(|| "monotone wiggle degree must be >= 2".to_string())
}

/// The penalties of an anchored I-spline wiggle, in the order of `derivative_orders`, which has no
/// repeats. Every matrix is the function Gram `C^T S_B C`. Only the null space of the first order, the
/// primary roughness, is eligible for the double penalty.
///
/// # No direction is left without a penalty (gam#2647)
///
/// A link warp is composed onto a free index, `q = q₀ + w(q₀)` with `q₀ = −η_t·e^{−η_ls}`, which has a
/// free scale of its own. The warp's LINEAR direction is therefore a gauge ([`CentredWarp`] has none):
/// for any `s > 0`,
///
/// ```text
///   (β_index, β_w)  ↦  (β_index / s,  β_w + (s−1)·ℓ),      B·ℓ = (u − left)
/// ```
///
/// gives the same `q` on every row inside the knots, up to a constant that the warp absorbs. The
/// likelihood does not change along that orbit, but the penalty of the index falls like `1/s²`. If `ℓ` has
/// no penalty the criterion has **no minimiser**, and the inner solve walks the orbit for ever.
///
/// A roughness of order `k` leaves `k − 1` directions free, so every set whose smallest order exceeds one
/// leaves `ℓ`. Whether the criterion is bounded can't hang on the user's `double_penalty`: the JOINT null
/// space of the set is computed in the function metric, and if there is one, a shrinkage of it is
/// appended, with a strength that REML chooses. The default `[1, 2, 3]` has none.
///
/// The index scale of the binomial location-scale model, `(β_t, β_ls) ↦ (c·β_t, β_ls + ln c)`, is a
/// column of the design, the intercept of log σ, and is left out there (#3879).
pub fn canonical_wiggle_function_penalties(
    knots: &Array1<f64>,
    degree: usize,
    derivative_orders: &[usize],
    double_penalty: bool,
) -> Result<CanonicalWigglePenaltySet, String> {
    penalties_in_chart(knots, degree, derivative_orders, double_penalty, None)
}

/// [`canonical_wiggle_function_penalties`], in the coefficients of a [`CentredWarp`]'s chart if
/// one is given.
///
/// Such a warp has no straight part. The null space of every roughness is then one smaller, and
/// what the double penalty would shrink is gone, so only the closure below adds a block.
fn penalties_in_chart(
    knots: &Array1<f64>,
    degree: usize,
    derivative_orders: &[usize],
    double_penalty: bool,
    chart: Option<&Array2<f64>>,
) -> Result<CanonicalWigglePenaltySet, String> {
    let in_chart = |matrix: Array2<f64>| match chart {
        Some(chart) => chart.t().dot(&matrix).dot(chart),
        None => matrix,
    };
    if derivative_orders.is_empty() {
        return Err("wiggle penalty metadata requires at least one derivative order".to_string());
    }
    if derivative_orders.contains(&0) {
        return Err("wiggle penalty derivative orders must all be positive".to_string());
    }
    for (index, &order) in derivative_orders.iter().enumerate() {
        if derivative_orders[..index].contains(&order) {
            return Err(format!(
                "wiggle penalty derivative order {order} is duplicated in canonical metadata"
            ));
        }
    }

    let internal_degree = monotone_wiggle_internal_degree(degree)?;
    let mut blocks = Vec::new();
    let mut matrices = Vec::new();
    let mut nullspace_dims = Vec::new();
    for (index, &derivative_order) in derivative_orders.iter().enumerate() {
        let penalties = ispline_function_penalties(
            knots.view(),
            internal_degree,
            derivative_order,
            index == 0 && double_penalty && chart.is_none(),
        )
        .map_err(|error| error.to_string())?;
        blocks.push(WigglePenaltyBlockKind::Roughness { derivative_order });
        matrices.push(in_chart(penalties.roughness));
        let straight = usize::from(chart.is_some());
        nullspace_dims.push(penalties.roughness_nullspace_dim.saturating_sub(straight));
        if let Some(nullspace_shrinkage) = penalties.nullspace_shrinkage {
            blocks.push(WigglePenaltyBlockKind::NullspaceShrinkage { derivative_order });
            matrices.push(nullspace_shrinkage);
            nullspace_dims.push(0);
        }
    }

    // The closure of gam#2647, above. Every block is positive semidefinite, so the null space of their
    // SUM is what NO block penalizes; a double penalty is one of them, and then nothing is appended.
    // Tagged with the PRIMARY order, so that a single order has the same blocks with and without
    // `double_penalty`.
    //
    // Each block is divided by its OWN mean diagonal. A roughness of order 3 has eigenvalues orders above
    // one of order 1 on the same knots: unscaled, the order-1 block that closes the gauge in `[1, 2, 3]`
    // would lie inside the rank tolerance of the other, and the sum would show a null space that isn't
    // there.
    let primary_order = derivative_orders[0];
    let joint_dim = matrices.first().map_or(0, |m| m.nrows());
    if joint_dim > 0 {
        let mut joint = Array2::<f64>::zeros((joint_dim, joint_dim));
        for matrix in &matrices {
            let mean_diagonal =
                (0..joint_dim).map(|i| matrix[[i, i]].abs()).sum::<f64>() / joint_dim as f64;
            if !(mean_diagonal > 0.0) || !mean_diagonal.is_finite() {
                continue;
            }
            joint.scaled_add(1.0 / mean_diagonal, matrix);
        }
        // An error is passed on: without the closure the criterion could have no minimiser.
        let function_gram = gam_terms::basis::ispline_function_gram(knots.view(), internal_degree)
            .map_err(|error| {
                format!(
                    "wiggle gauge closure needs the I-spline function Gram to decide whether the \
                     assembled penalty set leaves a reparameterization of the index unpenalized, \
                     and it could not be built: {error}"
                )
            })?;
        if let Some(gauge_shrinkage) =
            gam_terms::basis::function_space_nullspace_shrinkage(&joint, &in_chart(function_gram)).map_err(
                |error| {
                    format!(
                        "wiggle gauge closure could not resolve the joint null space of the \
                         assembled penalty set: {error}"
                    )
                },
            )?
        {
            blocks.push(WigglePenaltyBlockKind::NullspaceShrinkage {
                derivative_order: primary_order,
            });
            matrices.push(gauge_shrinkage);
            nullspace_dims.push(0);
        }
    }

    Ok(CanonicalWigglePenaltySet {
        metadata: WigglePenaltyMetadata {
            derivative_orders: derivative_orders.to_vec(),
            double_penalty,
            blocks,
        },
        matrices,
        nullspace_dims,
    })
}

fn wiggle_block_from_canonical_penalties(
    design: Array2<f64>,
    canonical: &CanonicalWigglePenaltySet,
) -> Result<ParameterBlockInput, String> {
    let (n, p) = design.dim();
    if p == 0 {
        return Err("wiggle basis has no free monotone columns".to_string());
    }
    if canonical.matrices.len() != canonical.nullspace_dims.len()
        || canonical.matrices.len() != canonical.metadata.blocks.len()
    {
        return Err(
            "canonical wiggle penalty matrices, nullities, and topology disagree".to_string(),
        );
    }
    for (index, matrix) in canonical.matrices.iter().enumerate() {
        if matrix.dim() != (p, p) {
            return Err(format!(
                "canonical I-spline penalty block {index} is {}x{} but wiggle design has {p} columns",
                matrix.nrows(),
                matrix.ncols(),
            ));
        }
    }
    Ok(ParameterBlockInput {
        design: DesignMatrix::Dense(DenseDesignMatrix::from(design)),
        offset: Array1::zeros(n),
        penalties: canonical
            .matrices
            .iter()
            .cloned()
            .map(crate::model_types::PenaltySpec::Dense)
            .collect(),
        nullspace_dims: canonical.nullspace_dims.clone(),
        initial_log_lambdas: None,
        initial_beta: Some(Array1::zeros(p)),
    })
}

/// A monotone I-spline block with ALL the penalty orders asked for.
///
/// All at once, because the closure in [`canonical_wiggle_function_penalties`] asks what the whole set
/// leaves free; the primary order alone could get a block that the others make needless. They stand as the
/// primary roughness, its double penalty if any, and the other orders as given.
pub fn buildwiggle_block_input_from_orders(
    seed: ArrayView1<'_, f64>,
    knots: &Array1<f64>,
    degree: usize,
    derivative_orders: &[usize],
    double_penalty: bool,
) -> Result<ParameterBlockInput, String> {
    let canonical =
        canonical_wiggle_function_penalties(knots, degree, derivative_orders, double_penalty)?;
    let design = monotone_wiggle_basis_from_knots(seed, knots, degree)?;
    wiggle_block_from_canonical_penalties(design, &canonical)
}

pub(crate) fn monotone_wiggle_basis_from_knots(
    seed: ArrayView1<'_, f64>,
    knots: &Array1<f64>,
    degree: usize,
) -> Result<Array2<f64>, String> {
    monotone_wiggle_basis_with_derivative_order(seed, knots, degree, 0)
}

/// A derivative of a monotone warp's basis, as one function on all of `ℝ`.
///
/// The inner objective reads up to the third derivative of a warp and has to be `C¹`
/// ([`COMPOSED_WARP_REQUIRED_CONTINUOUS_BASIS_DERIVATIVE_ORDER`]), also where the index leaves the knots.
/// A column is `C^{degree−1−m}` at a knot of multiplicity `m`. At a clamped edge most columns have
/// `I′ = 0` and `I″ ≠ 0`, and where `I″ < 0` no monotone `C²` extension exists, so the end knots are simple
/// ([`gam_terms::basis::monotone_warp_knots`]) and
/// [`gam_terms::basis::ispline_ramp_basis_dense`] is the same ramp everywhere (gam#2695).
pub fn monotone_wiggle_basis_with_derivative_order(
    seed: ArrayView1<'_, f64>,
    knots: &Array1<f64>,
    degree: usize,
    derivative_order: usize,
) -> Result<Array2<f64>, String> {
    let internal_degree = monotone_wiggle_internal_degree(degree)?;
    gam_terms::basis::ispline_ramp_basis_dense(
        seed,
        knots.view(),
        internal_degree,
        derivative_order,
    )
    .map_err(|error| error.to_string())
}

/// The warp of a learned link: `h(u) = (B(u) - centre) chart c`, with neither a constant nor a
/// straight part.
///
/// Over the range the knots were laid on, `h` averages zero at the breaks and ends as high as it
/// starts. The shift and the scale of the index are then only in its own coefficients. `B` is the
/// basis of [`monotone_wiggle_basis_with_derivative_order`] and `chart c` its coefficients.
#[derive(Clone, Debug)]
pub struct CentredWarp {
    knots: Array1<f64>,
    degree: usize,
    centre: Array1<f64>,
    chart: Array2<f64>,
}

impl CentredWarp {
    pub fn new(knots: &Array1<f64>, degree: usize) -> Result<Self, String> {
        monotone_wiggle_internal_degree(degree)?;
        if knots.len() < 2 * degree + 2 {
            return Err(format!(
                "a warp of degree {degree} needs at least {} knots, got {}",
                2 * degree + 2,
                knots.len()
            ));
        }
        let breaks = knots.slice(ndarray::s![degree..knots.len() - degree]);
        let at_breaks = monotone_wiggle_basis_with_derivative_order(breaks, knots, degree, 0)?;
        let last = at_breaks.nrows() - 1;
        let rise = &at_breaks.row(last) - &at_breaks.row(0);
        // The reflection that maps `rise` onto its first axis: its other columns are orthonormal
        // and orthogonal to `rise`.
        let mut normal = rise.clone();
        normal[0] += rise.dot(&rise).sqrt();
        let scaled = &normal * (2.0 / normal.dot(&normal));
        let width = rise.len();
        let chart = Array2::from_shape_fn((width, width - 1), |(row, column)| {
            f64::from(u8::from(row == column + 1)) - scaled[row] * normal[column + 1]
        });
        let centre = at_breaks.sum_axis(ndarray::Axis(0)) / at_breaks.nrows() as f64;
        Ok(Self {
            knots: knots.clone(),
            degree,
            centre,
            chart,
        })
    }

    pub(crate) fn knots(&self) -> &Array1<f64> {
        &self.knots
    }

    pub(crate) fn degree(&self) -> usize {
        self.degree
    }

    /// The number of its coefficients.
    pub fn width(&self) -> usize {
        self.chart.ncols()
    }

    /// The derivative of the given order of every column at every point.
    pub fn basis(&self, index: ArrayView1<'_, f64>, order: usize) -> Result<Array2<f64>, String> {
        let mut raw =
            monotone_wiggle_basis_with_derivative_order(index, &self.knots, self.degree, order)?;
        if order == 0 {
            raw -= &self.centre;
        }
        Ok(fast_ab(&raw, &self.chart))
    }

    /// The rows that keep the whole link from falling: `1 + h'(u) >= 0` for every `u`.
    ///
    /// The slope is `sum_j w_j d / (t_(j+1+d) - t_(j+1)) N_j(u)` for `w = chart c`, with
    /// B-splines `N_j` that are nonnegative and sum to at most one.
    pub(crate) fn never_falling(&self) -> LinearInequalityConstraints {
        let spans = (0..self.chart.nrows())
            .map(|j| (self.knots[j + 1] - self.knots[j + 1 + self.degree]) / self.degree as f64);
        LinearInequalityConstraints {
            a: self.chart.clone(),
            b: spans.collect(),
        }
    }

    /// The penalties of [`canonical_wiggle_function_penalties`] in the coefficients `c`.
    pub fn penalties(
        &self,
        derivative_orders: &[usize],
        double_penalty: bool,
    ) -> Result<CanonicalWigglePenaltySet, String> {
        let (knots, chart) = (&self.knots, Some(&self.chart));
        penalties_in_chart(knots, self.degree, derivative_orders, double_penalty, chart)
    }
}

/// The system `β ≥ 0` of a monotone wiggle, with unit rows. The ONE definition of that cone: the QP
/// ([`monotone_wiggle_nonnegative_constraints`]) and every barrier that clips a step inside it are built
/// from it. With two of them the barrier and the QP had different tolerances (gam#2719).
pub(crate) fn monotone_wiggle_nonnegative_system(
    beta_dim: usize,
) -> Option<LinearInequalityConstraints> {
    if beta_dim == 0 {
        return None;
    }
    let mut a = Array2::<f64>::zeros((beta_dim, beta_dim));
    for i in 0..beta_dim {
        a[[i, i]] = 1.0;
    }
    Some(LinearInequalityConstraints {
        a,
        b: Array1::zeros(beta_dim),
    })
}

pub(crate) fn monotone_wiggle_nonnegative_constraints(
    beta_dim: usize,
) -> Option<gam_solve::pirls::ConstraintSet> {
    monotone_wiggle_nonnegative_system(beta_dim).map(gam_solve::pirls::ConstraintSet::Dense)
}

pub(crate) fn validate_monotone_wiggle_beta_nonnegative<'a>(
    beta: impl IntoIterator<Item = &'a f64>,
    context: &str,
) -> Result<(), String> {
    for (idx, &value) in beta.into_iter().enumerate() {
        if !value.is_finite() {
            return Err(format!("{context} coefficient {idx} is non-finite"));
        }
        if value < 0.0 {
            return Err(format!(
                "{context} coefficient {idx} is negative ({value:.3e}); monotone wiggle coefficients must be non-negative"
            ));
        }
    }
    Ok(())
}

/// Puts a monotone wiggle's coefficients onto the cone `β ≥ 0`.
///
/// The QP holds a binding row only to [`gam_solve::pirls::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL`] of its scaled
/// slack, which is the coefficient itself here. One in `[−tol, 0)` is feasible to the solver and becomes
/// exactly `0`; one further below is refused.
pub(crate) fn onto_monotone_wiggle_cone(mut beta: Array1<f64>) -> Result<Array1<f64>, String> {
    for value in beta.iter_mut() {
        if *value < 0.0 && *value >= -gam_solve::pirls::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL {
            *value = 0.0;
        }
    }
    validate_monotone_wiggle_beta_nonnegative(&beta, "a step's link-wiggle")?;
    Ok(beta)
}

/// Splits the penalty orders asked for into the primary one, the smallest, and the others in the order
/// given, without repeats. An empty list means `default_primary`. Zero is no roughness and is refused.
pub fn split_wiggle_penalty_orders(
    default_primary: usize,
    penalty_orders: &[usize],
) -> Result<(usize, Vec<usize>), String> {
    if default_primary == 0 {
        return Err("default wiggle penalty derivative order must be positive".to_string());
    }
    if penalty_orders.contains(&0) {
        return Err("wiggle penalty derivative orders must all be positive".to_string());
    }
    let primary_order = penalty_orders
        .iter()
        .copied()
        .min()
        .unwrap_or(default_primary);
    let mut extras = Vec::new();
    for &order in penalty_orders {
        if order == primary_order || extras.contains(&order) {
            continue;
        }
        extras.push(order);
    }
    Ok((primary_order, extras))
}

/// The end knots of a warp.
///
/// At a boundary knot of multiplicity `degree + 1` the ramp's `I'` steps from `0` outside to its value
/// inside, and `I''` with it. Through `H` that step reaches the inner objective (gam#2695), so a warp that
/// the objective differentiates needs [`WarpKnotEnds::Simple`]: also the link deviation of a marginal
/// slope, read at `a + b·z` (gam#3011).
///
/// [`WarpKnotEnds::Clamped`] is for FIXED arguments, which no β moves across a knot: the score warp of a
/// marginal slope, read at the data's `z`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WarpKnotEnds {
    Clamped,
    Simple,
}

/// The warp of a location-scale link, with knots over `seed`, the index of the pilot fit.
///
/// The index moves with β, so the end knots are simple: at a clamped end `I'`
/// jumps, and with it `H` and the `log|H|` of the smoothing criterion.
pub(crate) fn select_wiggle_basis_from_seed(
    seed: ArrayView1<'_, f64>,
    cfg: &WiggleBlockConfig,
    penalty_orders: &[usize],
) -> Result<SelectedWiggleBasis, String> {
    let (derivative_orders, degree, knots) = lay_wiggle_knots(seed, cfg, penalty_orders)?;
    let canonical =
        canonical_wiggle_function_penalties(&knots, degree, &derivative_orders, cfg.double_penalty)?;
    let design = monotone_wiggle_basis_from_knots(seed, &knots, degree)?;
    Ok(SelectedWiggleBasis {
        block: wiggle_block_from_canonical_penalties(design, &canonical)?,
        knots,
        degree,
        penalty_metadata: canonical.metadata,
    })
}

/// The [`CentredWarp`] of a learned link, with knots over `seed`, the index of the pilot fit.
pub(crate) fn select_centred_warp_from_seed(
    seed: ArrayView1<'_, f64>,
    cfg: &WiggleBlockConfig,
    penalty_orders: &[usize],
) -> Result<SelectedWiggleBasis, String> {
    let (derivative_orders, degree, knots) = lay_wiggle_knots(seed, cfg, penalty_orders)?;
    let warp = CentredWarp::new(&knots, degree)?;
    let canonical = warp.penalties(&derivative_orders, cfg.double_penalty)?;
    Ok(SelectedWiggleBasis {
        block: wiggle_block_from_canonical_penalties(warp.basis(seed, 0)?, &canonical)?,
        knots,
        degree,
        penalty_metadata: canonical.metadata,
    })
}

/// The penalty orders in fitting order, the degree a warp is built at, and its knots.
fn lay_wiggle_knots(
    seed: ArrayView1<'_, f64>,
    cfg: &WiggleBlockConfig,
    penalty_orders: &[usize],
) -> Result<(Vec<usize>, usize, Array1<f64>), String> {
    let (primary_order, extra_orders) =
        split_wiggle_penalty_orders(cfg.penalty_order, penalty_orders)?;
    let mut derivative_orders = Vec::with_capacity(1 + extra_orders.len());
    derivative_orders.push(primary_order);
    derivative_orders.extend(extra_orders);
    // The objective COMPOSES the warp, so the basis needs a certain smoothness (gam#2695).
    let minimum = composed_warp_minimum_degree();
    let degree = cfg.degree.max(minimum);
    if cfg.degree < minimum {
        log::debug!(
            "[warp-degree] link warp of degree {} is built at {minimum}: below that the \
             gradient of the fit jumps at every knot the index crosses (gam#2695)",
            cfg.degree,
        );
    }
    let knots = monotone_warp_knots_from_seed(seed, degree, cfg.num_internal_knots)?;
    Ok((derivative_orders, degree, knots))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_terms::basis::initializewiggle_knots_from_seed;
    use ndarray::Array1;

    // ---- monotone_wiggle_internal_degree ----

    #[test]
    fn internal_degree_rejects_degree_below_two() {
        // degree 0 and 1 yield internal_degree < 1 -> Err with the documented message.
        for d in [0usize, 1] {
            let err = monotone_wiggle_internal_degree(d).unwrap_err();
            assert_eq!(err, "monotone wiggle degree must be >= 2");
        }
    }

    #[test]
    fn internal_degree_is_degree_minus_one_for_valid_degrees() {
        // degree >= 2 -> Ok(degree - 1): the per-span value degree aligned to the
        // public value-basis degree.
        assert_eq!(monotone_wiggle_internal_degree(2).unwrap(), 1);
        assert_eq!(monotone_wiggle_internal_degree(3).unwrap(), 2);
        assert_eq!(monotone_wiggle_internal_degree(10).unwrap(), 9);
    }

    /// A learned link's warp has no straight part, and at its bound the link is flat somewhere
    /// but falls nowhere, neither between the knots nor beyond them.
    #[test]
    fn a_centred_warp_has_no_line_and_its_bound_keeps_the_link_from_falling_4630() {
        for (degree, internal) in [(4, 3), (4, 7), (5, 2)] {
            let knots = gam_terms::basis::monotone_warp_knots(-2.0, 1.0, degree, internal);
            let warp = CentredWarp::new(&knots.expect("knots"), degree).expect("warp");
            let breaks = Array1::linspace(-2.0, 1.0, internal + 2);
            let at_breaks = warp.basis(breaks.view(), 0).expect("values");
            let bound = warp.never_falling();
            let grid = Array1::linspace(-9.0, 8.0, 4001);
            let slopes = warp.basis(grid.view(), 1).expect("slopes");
            for seed in 0..6 {
                let shape = Array1::from_shape_fn(at_breaks.ncols(), |j| {
                    (1.7 * (seed * 5 + j) as f64 + 0.3).sin()
                });
                let curve = at_breaks.dot(&shape);
                assert!(curve.sum().abs() < 1e-12, "mean at the breaks {}", curve.sum());
                let rise = curve[internal + 1] - curve[0];
                assert!(rise.abs() < 1e-12, "rise over the range {rise}");

                let reach = bound.a.dot(&shape);
                let ratios = reach.iter().zip(&bound.b).map(|(reach, bound)| reach / bound);
                let largest = ratios.fold(0.0_f64, f64::max);
                let link = slopes.dot(&(&shape / largest)) + 1.0;
                let least = link.iter().copied().fold(f64::INFINITY, f64::min);
                assert!(least > -1e-10, "degree {degree}: the link falls with slope {least}");
                assert!(least < 0.5, "degree {degree}: the bound is far from needed: {least}");
            }
        }
    }

    /// Every penalty set leaves no curve of a centred warp free, with and without the double
    /// penalty, and declares the null space each block really has.
    #[test]
    fn the_penalties_of_a_centred_warp_leave_no_curve_free_4630() {
        use faer::Side;
        use gam_linalg::faer_ndarray::FaerEigh;
        let knots = gam_terms::basis::monotone_warp_knots(-1.0, 2.0, 4, 6).expect("knots");
        let warp = CentredWarp::new(&knots, 4).expect("warp");
        for (orders, blocks) in [(vec![1, 2, 3], 3), (vec![2], 1), (vec![3], 2)] {
            for double_penalty in [false, true] {
                let set = warp.penalties(&orders, double_penalty).expect("penalties");
                assert_eq!(set.matrices.len(), blocks, "orders {orders:?}");
                let mut joint = Array2::<f64>::zeros(set.matrices[0].dim());
                for (matrix, &nullity) in set.matrices.iter().zip(&set.nullspace_dims) {
                    let (values, _) = matrix.eigh(Side::Lower).expect("eigenvalues");
                    let top = values.iter().copied().fold(0.0_f64, f64::max);
                    let free = values.iter().filter(|value| **value < 1e-10 * top).count();
                    if matrix.nrows() - free > 1 {
                        assert_eq!(free, nullity, "orders {orders:?}");
                    }
                    joint.scaled_add(1.0 / top, matrix);
                }
                let (values, _) = joint.eigh(Side::Lower).expect("eigenvalues");
                let least = values.iter().copied().fold(f64::INFINITY, f64::min);
                assert!(least > 1e-9, "orders {orders:?}: a free curve, {least}");
            }
        }
    }

    // ---- buildwiggle_block_input_from_orders (driven via seed for valid knots) ----

    /// Smallest generalized eigenvalue of `Σ_j S_j` against the I-spline
    /// function Gram, relative to the largest — i.e. how close the assembled
    /// penalty set comes to leaving a whole function direction free.
    fn relative_joint_nullity_margin(
        knots: &Array1<f64>,
        degree: usize,
        orders: &[usize],
        double_penalty: bool,
    ) -> f64 {
        use faer::Side;
        use gam_linalg::faer_ndarray::FaerEigh;

        let canonical = canonical_wiggle_function_penalties(knots, degree, orders, double_penalty)
            .expect("canonical wiggle penalties");
        let dim = canonical.matrices[0].nrows();
        // Per-block normalization, matching the closure. The fitted penalty is
        // `Σ_j λ_j S_j` with each `λ_j > 0` chosen independently by REML, so the
        // set leaves a direction free iff EVERY block does — `⋂_j null(S_j)`,
        // which is weight-independent. Summing the raw matrices asks a different
        // and wrong question: an order-4 roughness dominates an order-1 one by
        // five orders on these knots, so the raw sum reports as "free" every
        // direction that is merely penalized much more weakly than the stiffest
        // block, and the shrinkage coordinate — whose scale is the function
        // Gram, not a high derivative — looks like nothing next to it.
        let mut joint = Array2::<f64>::zeros((dim, dim));
        for matrix in &canonical.matrices {
            let mean_diagonal =
                (0..dim).map(|i| matrix[[i, i]].abs()).sum::<f64>() / dim as f64;
            if !(mean_diagonal > 0.0) || !mean_diagonal.is_finite() {
                continue;
            }
            joint.scaled_add(1.0 / mean_diagonal, matrix);
        }
        let internal_degree = monotone_wiggle_internal_degree(degree).expect("internal degree");
        let gram = gam_terms::basis::ispline_function_gram(knots.view(), internal_degree)
            .expect("I-spline function Gram");
        // Whiten by the function metric so the ratio is a statement about
        // FUNCTIONS, not about the coefficient chart: `G^{-1/2} S G^{-1/2}`.
        let (gvals, gvecs) = gram.eigh(Side::Lower).expect("Gram eigh");
        let gmax = gvals.iter().copied().fold(0.0_f64, f64::max);
        let mut g_inv_sqrt = Array2::<f64>::zeros((dim, dim));
        for k in 0..dim {
            let lam = gvals[k].max(1e-14 * gmax);
            let scale = 1.0 / lam.sqrt();
            let vk = gvecs.column(k);
            for i in 0..dim {
                for j in 0..dim {
                    g_inv_sqrt[[i, j]] += scale * vk[i] * vk[j];
                }
            }
        }
        let whitened = g_inv_sqrt.dot(&joint).dot(&g_inv_sqrt);
        let (svals, _) = whitened.eigh(Side::Lower).expect("whitened penalty eigh");
        let hi = svals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lo = svals.iter().copied().fold(f64::INFINITY, f64::min);
        lo / hi.max(f64::MIN_POSITIVE)
    }

    /// gam#2647. A monotone link warp is composed onto a free index, so any
    /// function direction the assembled penalty set leaves unpenalized is a
    /// reparameterization the index absorbs for free: the penalized criterion then
    /// has no minimiser and the inner solve diverges along the orbit. So for every
    /// configuration this crate can emit, the assembled set has a trivial joint null
    /// space, checked in the function metric so that a coefficient rescale cannot
    /// make the verdict.
    #[test]
    fn wiggle_penalty_set_always_closes_its_own_null_space_2647() {
        let seed = Array1::linspace(0.0, 1.0, 60);
        for degree in [2usize, 3, 4] {
            let knots = initializewiggle_knots_from_seed(seed.view(), degree, 5)
                .expect("knot init for the invariant sweep");
            let max_order = degree; // value degree = degree, so order <= degree is represented
            let mut order_sets: Vec<Vec<usize>> = Vec::new();
            for primary in 1..=max_order {
                order_sets.push(vec![primary]);
            }
            if max_order >= 2 {
                order_sets.push((1..=max_order).collect());
                order_sets.push((2..=max_order).collect());
            }
            for orders in &order_sets {
                for double_penalty in [false, true] {
                    let margin =
                        relative_joint_nullity_margin(&knots, degree, orders, double_penalty);
                    assert!(
                        margin > 1e-10,
                        "degree {degree}, orders {orders:?}, double_penalty={double_penalty}: \
                         the assembled wiggle penalty set leaves a function direction free \
                         (smallest/largest whitened penalty eigenvalue = {margin:.6e}). That \
                         direction is a reparameterization of the index the warp is composed \
                         onto, so the penalized criterion is unbounded below along it (gam#2647)."
                    );
                }
            }
        }
    }

    /// The gauge closure must be **invisible** to every configuration that was
    /// already well posed — most of all the shipped default.
    ///
    /// `WigglePenaltyConfig::cubic_triple_operator_default` is `degree = 3`,
    /// `orders = [1, 2, 3]`, `double_penalty = true`. Order one is full rank on
    /// the anchored basis (`roughness_nullspace_dim = order − 1 = 0`), so that
    /// set already leaves nothing free and the closure must append nothing: the
    /// emitted topology has to stay exactly three roughness blocks, in order,
    /// with no shrinkage coordinate anywhere. Asserted on the topology rather
    /// than on a count so a coordinate appearing in the middle is caught too.
    ///
    /// This is the assertion that would fail if the joint-null test were done
    /// on the RAW sum instead of on the per-block-normalized one: the order-3
    /// roughness dominates the order-1 roughness by orders of magnitude on these
    /// knots, and an unnormalized sum reports a null space the set does not have.
    #[test]
    fn shipped_default_wiggle_topology_is_untouched_by_the_gauge_closure_2647() {
        let seed = Array1::linspace(0.0, 1.0, 60);
        let cfg = gam_problem::WigglePenaltyConfig::cubic_triple_operator_default();
        let knots = initializewiggle_knots_from_seed(seed.view(), cfg.degree, cfg.num_internal_knots)
            .expect("knot init for the shipped default");
        let canonical = canonical_wiggle_function_penalties(
            &knots,
            cfg.degree,
            &cfg.penalty_orders,
            cfg.double_penalty,
        )
        .expect("shipped-default canonical penalties");
        assert_eq!(
            canonical.metadata.blocks,
            vec![
                WigglePenaltyBlockKind::Roughness {
                    derivative_order: 1
                },
                WigglePenaltyBlockKind::Roughness {
                    derivative_order: 2
                },
                WigglePenaltyBlockKind::Roughness {
                    derivative_order: 3
                },
            ],
            "the gauge closure changed the shipped-default wiggle penalty topology"
        );
        assert_eq!(canonical.matrices.len(), 3);
        assert_eq!(canonical.nullspace_dims, vec![0, 1, 2]);
    }

    /// The concrete gauge, named: an order-two roughness leaves the LINEAR warp
    /// free, and the linear warp is exactly the index rescale
    /// `(β_index, β_w) ↦ (β_index/s, β_w + (s−1)ℓ)`. The closure must charge for
    /// it while the roughness alone does not.
    #[test]
    fn linear_warp_direction_is_free_under_roughness_and_charged_after_closure_2647() {
        use faer::Side;
        use gam_linalg::faer_ndarray::FaerEigh;

        let seed = Array1::linspace(0.0, 1.0, 60);
        let degree = 3usize;
        let knots = initializewiggle_knots_from_seed(seed.view(), degree, 5).expect("knot init");
        let canonical = canonical_wiggle_function_penalties(&knots, degree, &[2], false)
            .expect("order-two canonical set");
        assert_eq!(
            canonical.matrices.len(),
            2,
            "order-two roughness must be accompanied by its gauge closure"
        );
        let roughness = &canonical.matrices[0];
        let closure = &canonical.matrices[1];
        let dim = roughness.nrows();

        // ℓ: the coefficient vector of the linear warp, recovered as the
        // roughness null direction (the anchored basis excludes constants, so
        // the order-two null space is exactly the linear ramp).
        let (rvals, rvecs) = roughness.eigh(Side::Lower).expect("roughness eigh");
        let rmax = rvals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut k_min = 0usize;
        for k in 0..dim {
            if rvals[k] < rvals[k_min] {
                k_min = k;
            }
        }
        let ell = rvecs.column(k_min).to_owned();
        let rough_energy = ell.dot(&roughness.dot(&ell));
        let closure_energy = ell.dot(&closure.dot(&ell));
        assert!(
            rough_energy <= 1e-10 * rmax,
            "the linear warp must be free under an order-two roughness: ℓᵀSℓ = {rough_energy:.6e} \
             against λ_max = {rmax:.6e}"
        );
        assert!(
            closure_energy > 1e-8 * rmax.max(1.0),
            "the gauge closure must charge for the linear warp: ℓᵀRℓ = {closure_energy:.6e}"
        );
        // And the free direction must be the one it charges MOST. Exact
        // complementarity is deliberately not asserted: the shrinkage is
        // `(G Z)(G Z)ᵀ` with `Z` spanning `null(S)` in the FUNCTION metric, so
        // it annihilates the metric-generalized eigenvectors of `(S, G)` — not
        // the ordinary coefficient-space eigenvectors of `S` used here, which
        // are not `G`-orthogonal to `Z`. Measured on this fixture the null
        // direction carries 2.35 against a worst range direction of 0.449, and
        // demanding zero there would be asserting a property this construction
        // (the one the `double_penalty` path has always used) does not have.
        let range_energy = (0..dim)
            .filter(|&k| rvals[k] > 1e-8 * rmax)
            .map(|k| {
                let v = rvecs.column(k);
                v.dot(&closure.dot(&v)).abs()
            })
            .fold(0.0_f64, f64::max);
        assert!(
            closure_energy > range_energy,
            "the closure must charge the FREE direction more than any direction the roughness \
             already penalizes: null energy {closure_energy:.6e} against max range energy \
             {range_energy:.6e}"
        );
    }

    #[test]
    fn explicit_zero_penalty_order_is_rejected() {
        let error = split_wiggle_penalty_orders(2, &[0, 2]).unwrap_err();
        assert_eq!(
            error,
            "wiggle penalty derivative orders must all be positive"
        );
    }
}

/// gam#2695 — the monotone warp basis is ONE `C^{degree−1}` function on `ℝ`.
///
/// The composed warp `q = q₀ + Σ_j βw_j·I_j(q₀)` is differentiated three times
/// by the joint-Newton machinery — `ℓ` reads `w′`, `∇ℓ` reads `w″`, and `H`
/// (which the Firth value `Φ = ½Σ g(λ(Z_JᵀHZ_J))` is a function of, inside the
/// accept test) reads `w‴` — in a state where `q₀` moves with β while the knots
/// stay where the seed put them. A basis that STEPS at any of those orders puts
/// that step into the objective, and `actual/predicted` then cannot approach
/// `1` at any step size.
///
/// These pins are stated on the basis itself, where the contract lives, rather
/// than on the fit that exposed it.
#[cfg(test)]
mod warp_basis_smoothness_2695_tests {
    use super::*;
    use gam_terms::basis::monotone_warp_knots;
    use ndarray::Array1;

    const DEGREE: usize = 2;

    /// The shipped `linkwiggle(internal_knots=2)` shape over `[-1, 2]`, built
    /// by the WARP generator: simple knots throughout, the grid continued by
    /// `degree` spans at each end. Degree 2 is deliberate here — this module
    /// pins the BASIS, whose contract is `C^{degree−1}`; whether a COMPOSED
    /// warp may be built at that degree is a separate question, and the answer
    /// is measured on the FIT rather than asserted here — see
    /// `a_degree_two_composed_warp_steps_even_on_the_warp_knot_vector_2695`.
    fn knots() -> Array1<f64> {
        monotone_warp_knots(-1.0, 2.0, DEGREE, 2).expect("warp knots")
    }

    fn basis_at(x: f64, order: usize) -> Array1<f64> {
        let seed = Array1::from_elem(1, x);
        monotone_wiggle_basis_with_derivative_order(seed.view(), &knots(), DEGREE, order)
            .expect("warp basis")
            .row(0)
            .to_owned()
    }

    /// The contract, at every knot and every order the objective reads.
    ///
    /// Scale-free: the one-sided gap must FALL with the step. A step leaves it
    /// flat, which is what the clamped vector does at order 2 — see
    /// `gam_terms::basis::ispline_ramp::tests::the_clamped_vector_steps_at_order_two_at_every_degree`
    /// for that negative control.
    #[test]
    fn every_derivative_below_the_degree_is_continuous_at_every_knot() {
        let knots = knots();
        for order in 0..DEGREE {
            for &knot in knots.iter() {
                let gap = |h: f64| -> f64 {
                    let lo = basis_at(knot - h, order);
                    let hi = basis_at(knot + h, order);
                    lo.iter()
                        .zip(hi.iter())
                        .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()))
                };
                let coarse = gap(1.0e-3);
                let fine = gap(1.0e-6);
                assert!(
                    fine <= coarse / 100.0 + 1.0e-12,
                    "order {order} steps at knot {knot}: gap {coarse:.3e} at h=1e-3 and \
                     {fine:.3e} at h=1e-6, a ratio of {:.2e} against the 1000x a continuous \
                     derivative must give",
                    coarse / fine.max(f64::MIN_POSITIVE),
                );
            }
        }
    }

    /// Non-vacuity for the pin above: the basis MOVES across those knots, so
    /// "continuous" is not being satisfied by a table of zeros.
    #[test]
    fn the_basis_moves_materially_across_its_own_knots() {
        let knots = knots();
        let low = basis_at(knots[0] - 1.0, 0);
        let high = basis_at(knots[knots.len() - 1] + 1.0, 0);
        for j in 0..low.len() {
            assert!(
                (high[j] - low[j]).abs() > 0.5,
                "column {j} must traverse its whole ramp across the knot vector; got \
                 {:.3e} -> {:.3e}",
                low[j],
                high[j],
            );
        }
    }

    /// Value and derivative are one function: a central difference of the
    /// VALUE reproduces the reported DERIVATIVE, inside the knots and outside.
    #[test]
    fn the_value_and_its_reported_derivative_are_one_function() {
        let cbrt_eps = f64::EPSILON.cbrt();
        for &x in &[-6.0_f64, -2.5, -1.0, -0.25, 0.5, 1.25, 2.0, 3.0, 7.0] {
            let h = cbrt_eps * (1.0 + x.abs());
            let analytic = basis_at(x, 1);
            let plus = basis_at(x + h, 0);
            let minus = basis_at(x - h, 0);
            for j in 0..analytic.len() {
                // A degree-2 warp is `C¹` but not `C²`, so a difference
                // straddling a knot is only first-order accurate; keep the
                // bound at the straddling accuracy rather than the interior one.
                let fd = (plus[j] - minus[j]) / (2.0 * h);
                let tol = 1.0e-4 * (1.0 + analytic[j].abs());
                assert!(
                    (fd - analytic[j]).abs() <= tol,
                    "at x={x} column {j}: analytic I' = {:.9e} but a central difference of \
                     the SAME basis's value is {fd:.9e}",
                    analytic[j],
                );
            }
        }
    }

    /// The warp stays a warp: every column is non-decreasing on all of `ℝ`, so
    /// `w = Σ βw_j I_j` with `βw ≥ 0` is monotone everywhere.
    #[test]
    fn every_column_is_non_decreasing_on_the_whole_line() {
        let grid = Array1::linspace(-8.0, 9.0, 341);
        let values = monotone_wiggle_basis_with_derivative_order(grid.view(), &knots(), DEGREE, 0)
            .expect("warp values");
        let slopes = monotone_wiggle_basis_with_derivative_order(grid.view(), &knots(), DEGREE, 1)
            .expect("warp slopes");
        for j in 0..values.ncols() {
            for i in 1..values.nrows() {
                assert!(
                    values[[i, j]] >= values[[i - 1, j]] - 1.0e-12,
                    "column {j} decreases between x={} and x={}: {} -> {}",
                    grid[i - 1],
                    grid[i],
                    values[[i - 1, j]],
                    values[[i, j]],
                );
            }
            for i in 0..slopes.nrows() {
                assert!(
                    slopes[[i, j]] >= -1.0e-12,
                    "column {j} has a negative slope {} at x={}",
                    slopes[[i, j]],
                    grid[i],
                );
            }
        }
    }

    /// Outside its own support a ramp is EXACTLY `0` or `1`, with every
    /// derivative exactly zero — the property that lets the warp be extended to
    /// all of `ℝ` with no tail convention at all.
    #[test]
    fn each_column_is_flat_outside_its_own_support() {
        let knots = knots();
        for far in [knots[0] - 3.0, knots[knots.len() - 1] + 3.0] {
            let value = basis_at(far, 0);
            for order in 1..=3usize {
                let derivative = basis_at(far, order);
                for j in 0..derivative.len() {
                    assert_eq!(
                        derivative[j], 0.0,
                        "column {j} order {order} at x={far} must be exactly zero"
                    );
                }
            }
            for j in 0..value.len() {
                assert!(
                    value[j] == 0.0 || value[j] == 1.0,
                    "column {j} at x={far} must be exactly 0 or 1, got {}",
                    value[j]
                );
            }
        }
    }
}

/// gam#2695 — a COMPOSED warp is built at the degree its own objective requires.
///
/// The basis module above pins `C^{degree−1}`, a property of the basis. This
/// module pins the other half: which degree a warp the objective COMPOSES is
/// allowed to be built at, and that the answer is applied by construction rather
/// than by refusal.
#[cfg(test)]
mod composed_warp_degree_2695_tests {
    use super::*;
    use ndarray::Array1;

    fn seed() -> Array1<f64> {
        Array1::from_shape_fn(24, |i| -1.5 + 3.0 * (i as f64) / 23.0)
    }

    fn cfg(degree: usize) -> WiggleBlockConfig {
        WiggleBlockConfig {
            degree,
            num_internal_knots: 2,
            penalty_order: 2,
            double_penalty: false,
        }
    }

    /// The floor is derived from two stated facts, so it must equal their
    /// composition rather than a literal that happens to agree today.
    #[test]
    fn the_minimum_degree_is_the_required_continuity_order_plus_the_spline_loss() {
        assert_eq!(
            composed_warp_minimum_degree(),
            COMPOSED_WARP_REQUIRED_CONTINUOUS_BASIS_DERIVATIVE_ORDER + 1,
            "a degree-d I-spline is C^(d-1) at a simple knot, so continuity to order k \
             needs d >= k + 1"
        );
        // Non-vacuity: the floor has to bind on the shipped witness, which asks
        // for `linkwiggle(degree=2, internal_knots=2)`.
        assert!(
            composed_warp_minimum_degree() > 2,
            "the floor must exclude degree 2 or the witness this issue is named for is \
             unaffected by it"
        );
    }

    /// A simple-ended (composed) warp asked for a degree below the floor is
    /// BUILT at the floor, and every object it returns carries the realised
    /// degree — the knot vector's span count, the design's column count, and the
    /// degree the block reports to the saved model.
    #[test]
    fn a_composed_warp_below_the_floor_is_built_at_the_floor() {
        let minimum = composed_warp_minimum_degree();
        let seed = seed();
        for requested in 2..=minimum {
            let selected = select_wiggle_basis_from_seed(seed.view(), &cfg(requested), &[2])
                .expect("composed warp basis");
            assert_eq!(
                selected.degree,
                requested.max(minimum),
                "requested degree {requested}"
            );
            // `monotone_warp_knots` emits `num_internal_knots + 1` spans across
            // the range and continues the grid by `degree` spans at each end,
            // all simple — `num_internal_knots + 2 + 2·degree` knots. So the
            // knot count is a direct readout of the degree the basis was
            // actually built at.
            assert_eq!(
                selected.knots.len(),
                2 + 2 + 2 * selected.degree,
                "knot count must follow the REALISED degree, not the requested one"
            );
            // Column count is `num_internal_knots + degree` for this generator.
            assert_eq!(
                selected.block.design.ncols(),
                2 + selected.degree,
                "the design must be the realised degree's basis"
            );
        }
    }

    /// Above the floor nothing moves: the realised degree is the requested one.
    #[test]
    fn a_composed_warp_at_or_above_the_floor_is_untouched() {
        let seed = seed();
        for requested in composed_warp_minimum_degree()..=composed_warp_minimum_degree() + 2 {
            let selected = select_wiggle_basis_from_seed(seed.view(), &cfg(requested), &[2])
                .expect("composed warp basis");
            assert_eq!(selected.degree, requested);
        }
    }

    /// The index of a row crosses every knot freely, the end knots included, so
    /// the derivatives that the objective and its gradient read have no jump there.
    #[test]
    fn a_link_warp_has_no_corner_at_any_knot() {
        let selected = select_wiggle_basis_from_seed(seed().view(), &cfg(3), &[2])
            .expect("link warp basis");
        for order in 1..=COMPOSED_WARP_REQUIRED_CONTINUOUS_BASIS_DERIVATIVE_ORDER {
            for &knot in &selected.knots {
                let jump = |step: f64| {
                    let sides = monotone_wiggle_basis_with_derivative_order(
                        ndarray::array![knot - step, knot + step].view(),
                        &selected.knots,
                        selected.degree,
                        order,
                    )
                    .expect("warp basis beside a knot");
                    (&sides.row(1) - &sides.row(0))
                        .iter()
                        .fold(0.0_f64, |largest, gap| largest.max(gap.abs()))
                };
                let (wide, narrow) = (jump(1e-4), jump(1e-6));
                assert!(
                    narrow <= 0.02 * wide + 1e-9,
                    "derivative {order} jumps at knot {knot}: {narrow:.3e} against {wide:.3e}"
                );
            }
        }
    }
}
