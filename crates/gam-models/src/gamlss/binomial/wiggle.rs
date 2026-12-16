// Real concern-organized submodule of the gamlss family stack.
// Cross-module items are re-exported flat through the parent (`gamlss.rs`),
// so `use super::*;` makes the sibling-concern symbols this module references
// resolve through the parent namespace.
use super::*;

use gam_row_macros::row_program;

/// Canonical runtime-width scalar program for one binomial location-scale
/// wiggle row.  The model expression is
///
/// `q0 = -eta_t * exp(-eta_ls); q = q0 + sum_j beta_w[j] * B_j(q0)`
///
/// followed by the scalar binomial negative log likelihood.  Basis functions
/// enter as certified derivative-stack atoms; all product and composition
/// combinatorics are owned by the jet algebra.  Production Hessian lowerings
/// use the same expression with a small set of typed probe axes, keeping their
/// cost linear in the runtime wiggle width instead of materializing a dense
/// runtime-width fourth-order tensor.
pub(crate) struct BinomialLocationScaleWiggleRowProgram<'a> {
    family: &'a BinomialLocationScaleWiggleFamily,
    eta_t: &'a Array1<f64>,
    eta_ls: &'a Array1<f64>,
    etaw: &'a Array1<f64>,
    pub(super) beta_w: &'a Array1<f64>,
    parts: BinomialLocationScaleWiggleRowPartsSource<'a>,
    /// The highest basis derivative this program reads. Shared parts may hold more.
    derivative_order: usize,
}

/// The direction-independent pieces of the row program at one set of block states: the
/// binomial core and the wiggle basis derivatives. They depend only on the states, so a Hessian
/// workspace builds them once and every directional operator it builds reads them (#2940).
pub(crate) struct BinomialLocationScaleWiggleRowParts {
    core: BinomialLocationScaleCore,
    /// `basis_derivatives[d][[row, j]] = d^d B_j(q0[row]) / dq0^d`.
    basis_derivatives: Vec<Array2<f64>>,
}

/// Everything a binomial location-scale wiggle directional Hessian operator reads that does not
/// depend on its direction: the row program's parts at the workspace's frozen states, and every
/// design as a shared channel. A workspace builds one, so its operators share one row evaluation
/// and one pair-gram identity per design (#2940).
pub(crate) struct BlsWiggleOperatorGeometry {
    parts: BinomialLocationScaleWiggleRowParts,
    x_t: SharedDesign,
    x_ls: SharedDesign,
    /// `B`, `B'`, `B''`, `B'''` at `q0`, as far as the parts reach.
    basis: Vec<SharedDesign>,
}

enum BinomialLocationScaleWiggleRowPartsSource<'a> {
    Owned(BinomialLocationScaleWiggleRowParts),
    Shared(&'a BinomialLocationScaleWiggleRowParts),
}

impl BinomialLocationScaleWiggleRowParts {
    /// The core and the basis derivatives through `derivative_order` at `block_states`.
    fn new(
        family: &BinomialLocationScaleWiggleFamily,
        block_states: &[ParameterBlockState],
        derivative_order: usize,
    ) -> Result<Self, String> {
        assert!(derivative_order <= 4);
        let (_, eta_t, eta_ls, etaw) = family.validated_block_etas(block_states)?;
        let beta_w = &block_states[BinomialLocationScaleWiggleFamily::BLOCK_WIGGLE].beta;
        let core = binomial_location_scale_core(
            &family.y,
            &family.weights,
            eta_t,
            eta_ls,
            Some(etaw),
            &family.link_kind,
        )?;
        let mut basis_derivatives = Vec::with_capacity(derivative_order + 1);
        for order in 0..=derivative_order {
            let basis = monotone_wiggle_basis_with_derivative_order(
                core.q0.view(),
                &family.wiggle_knots,
                family.wiggle_degree,
                order,
            )?;
            if basis.ncols() != beta_w.len() {
                return Err(GamlssError::DimensionMismatch {
                    reason: format!(
                        "binomial wiggle row program derivative-{order} basis width {} != beta width {}",
                        basis.ncols(),
                        beta_w.len()
                    ),
                }
                .into());
            }
            basis_derivatives.push(basis);
        }
        Ok(Self {
            core,
            basis_derivatives,
        })
    }
}

// Expected information `f(q)·q_a·q_b` of one row and its directional
// derivatives (#932). At one row a wiggle coefficient vector `w` moves `q` by
// the function `Σ_j w_j B_j(q0)`, of which only the Taylor coefficients at the
// row's `q0` matter: `wiggle_d` moves the `d`th. They are zero at the row, so
// their supplied stacks are `(0, 1, 0, …)`. A coefficient direction `u_w` moves
// `wiggle_d` by `B^{(d)}(q0)·u_w`, and the matrix column of `wiggle_d` belongs
// to the design `B^{(d)}(q0)`.
row_program! {
    pub(crate) fn binomial_ls_wiggle_information(
        eta_t, eta_ls, wiggle_0, wiggle_1, wiggle_2;
        inv_sigma, warp_1, warp_2, warp_3, f, f1, f2
    )
    emit [order2, third, fourth];
    leaves { taylor => supplied }
    witnesses [];
    {
        let log_inv_sigma = neg(eta_ls);
        let inv = compose(
            taylor, log_inv_sigma, inv_sigma, inv_sigma, inv_sigma, inv_sigma, inv_sigma
        );
        let q0 = neg(mul(eta_t, inv));
        let warp = compose(taylor, q0, 0.0, warp_1, warp_2, warp_3, 0.0);
        let constant = compose(taylor, wiggle_0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let slope = compose(taylor, wiggle_1, 0.0, 1.0, 0.0, 0.0, 0.0);
        let curvature = compose(taylor, wiggle_2, 0.0, 1.0, 0.0, 0.0, 0.0);
        let linear = compose(taylor, q0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let quadratic = compose(taylor, q0, 0.0, 0.0, 1.0, 0.0, 0.0);
        let wiggle = add(constant, add(mul(slope, linear), mul(curvature, quadratic)));
        let q = add(add(q0, warp), wiggle);
        return information(taylor, q, f, f1, f2, 0.0, 0.0);
    }
}

// The row loss `ℓ(q)` in the same coordinates, one Taylor order further because
// the loss contributes a derivative of its own. `slope` and `warp_d` are the
// derivatives of `q` in `q0`, `m_k` those of `ℓ` in `q`.
row_program! {
    pub(crate) fn binomial_ls_wiggle_loss(
        eta_t, eta_ls, wiggle_0, wiggle_1, wiggle_2, wiggle_3;
        inv_sigma, slope, warp_2, warp_3, warp_4, m1, m2, m3, m4
    )
    emit [order2, third, fourth];
    leaves { taylor => supplied }
    witnesses [];
    {
        let log_inv_sigma = neg(eta_ls);
        let inv = compose(
            taylor, log_inv_sigma, inv_sigma, inv_sigma, inv_sigma, inv_sigma, inv_sigma
        );
        let q0 = neg(mul(eta_t, inv));
        let warped = compose(taylor, q0, 0.0, slope, warp_2, warp_3, warp_4);
        let w0 = compose(taylor, wiggle_0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let w1 = compose(taylor, wiggle_1, 0.0, 1.0, 0.0, 0.0, 0.0);
        let w2 = compose(taylor, wiggle_2, 0.0, 1.0, 0.0, 0.0, 0.0);
        let w3 = compose(taylor, wiggle_3, 0.0, 1.0, 0.0, 0.0, 0.0);
        let linear = compose(taylor, q0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let quadratic = compose(taylor, q0, 0.0, 0.0, 1.0, 0.0, 0.0);
        let cubic = compose(taylor, q0, 0.0, 0.0, 0.0, 1.0, 0.0);
        let bent = add(mul(w2, quadratic), mul(w3, cubic));
        let q = add(warped, add(w0, add(mul(w1, linear), bent)));
        return compose(taylor, q, 0.0, m1, m2, m3, m4);
    }
}

/// One row of [`binomial_ls_wiggle_loss`] at the current coefficients, where
/// the wiggle channels are zero.
pub(crate) struct BinomialLsWiggleRow {
    eta_t: f64,
    eta_ls: f64,
    inv_sigma: f64,
    /// Derivatives one to four of `q` in `q0`.
    warp: [f64; 4],
    /// Derivatives one to four of the loss in `q`.
    loss: [f64; 4],
}

impl BinomialLsWiggleRow {
    /// A row without loss contributes nothing, even where `1/σ` overflowed.
    fn is_void(&self) -> bool {
        self.loss == [0.0; 4]
    }
}

impl design_motion::ChannelRow<6> for BinomialLsWiggleRow {
    fn gradient_hessian(&self) -> ([f64; 6], [[f64; 6]; 6]) {
        if self.is_void() {
            return ([0.0; 6], [[0.0; 6]; 6]);
        }
        let ([d1, d2, d3, d4], [m1, m2, m3, m4]) = (self.warp, self.loss);
        let (_, gradient, hessian, _) = binomial_ls_wiggle_loss_order2(
            self.eta_t, self.eta_ls, 0.0, 0.0, 0.0, 0.0, self.inv_sigma, d1, d2, d3, d4, m1, m2,
            m3, m4,
        );
        (gradient, hessian)
    }

    fn third(&self, z: &[f64; 6]) -> [[f64; 6]; 6] {
        if self.is_void() {
            return [[0.0; 6]; 6];
        }
        let ([d1, d2, d3, d4], [m1, m2, m3, m4]) = (self.warp, self.loss);
        binomial_ls_wiggle_loss_third_contracted(
            self.eta_t, self.eta_ls, 0.0, 0.0, 0.0, 0.0, self.inv_sigma, d1, d2, d3, d4, m1, m2,
            m3, m4, z,
        )
    }

    fn fourth(&self, z: &[f64; 6], w: &[f64; 6]) -> [[f64; 6]; 6] {
        if self.is_void() {
            return [[0.0; 6]; 6];
        }
        let ([d1, d2, d3, d4], [m1, m2, m3, m4]) = (self.warp, self.loss);
        binomial_ls_wiggle_loss_fourth_contracted(
            self.eta_t, self.eta_ls, 0.0, 0.0, 0.0, 0.0, self.inv_sigma, d1, d2, d3, d4, m1, m2,
            m3, m4, z, w,
        )
    }
}

/// Evaluate the one canonical predictor expression over an arbitrary scalar
/// algebra.  Operation closures let both const-width `JetScalar` and
/// runtime-width `RuntimeJetScalar` instantiate this exact body.
#[inline]
fn binomial_location_scale_wiggle_predictor_expression<S: Clone>(
    primaries: &[S],
    warp_stack: Option<[f64; 5]>,
    term_count: usize,
    term: impl Fn(usize) -> (usize, [f64; 5]),
    value: impl Fn(&S) -> f64,
    add: impl Fn(&S, &S) -> S,
    mul: impl Fn(&S, &S) -> S,
    neg: impl Fn(&S) -> S,
    compose: impl Fn(&S, [f64; 5]) -> S,
) -> S {
    let neg_eta_ls = neg(&primaries[1]);
    let exp_neg_eta_ls = value(&neg_eta_ls).exp();
    let inv_sigma = compose(
        &neg_eta_ls,
        [
            exp_neg_eta_ls,
            exp_neg_eta_ls,
            exp_neg_eta_ls,
            exp_neg_eta_ls,
            exp_neg_eta_ls,
        ],
    );
    let q0 = mul(&neg(&primaries[0]), &inv_sigma);
    let mut q = q0.clone();
    if let Some(stack) = warp_stack {
        q = add(&q, &compose(&q0, stack));
    }
    for slot in 0..term_count {
        let (axis, stack) = term(slot);
        q = add(&q, &mul(&primaries[axis], &compose(&q0, stack)));
    }
    q
}

impl<'a> BinomialLocationScaleWiggleRowProgram<'a> {
    /// The program at `block_states` over its own parts, built through `derivative_order`.
    pub(super) fn new(
        family: &'a BinomialLocationScaleWiggleFamily,
        block_states: &'a [ParameterBlockState],
        derivative_order: usize,
    ) -> Result<Self, String> {
        let parts =
            BinomialLocationScaleWiggleRowParts::new(family, block_states, derivative_order)?;
        Self::over_parts(
            family,
            block_states,
            BinomialLocationScaleWiggleRowPartsSource::Owned(parts),
            derivative_order,
        )
    }

    /// The program at `block_states` over `parts` built at those same states, reading the basis
    /// derivatives through `derivative_order` only, so it evaluates exactly as a program built
    /// through that order would.
    fn from_parts(
        family: &'a BinomialLocationScaleWiggleFamily,
        block_states: &'a [ParameterBlockState],
        parts: &'a BinomialLocationScaleWiggleRowParts,
        derivative_order: usize,
    ) -> Result<Self, String> {
        if parts.basis_derivatives.len() <= derivative_order {
            return Err(GamlssError::InvalidInput {
                reason: format!(
                    "binomial wiggle row program needs basis derivatives through order \
                     {derivative_order}, but its parts hold {}",
                    parts.basis_derivatives.len()
                ),
            }
            .into());
        }
        Self::over_parts(
            family,
            block_states,
            BinomialLocationScaleWiggleRowPartsSource::Shared(parts),
            derivative_order,
        )
    }

    fn over_parts(
        family: &'a BinomialLocationScaleWiggleFamily,
        block_states: &'a [ParameterBlockState],
        parts: BinomialLocationScaleWiggleRowPartsSource<'a>,
        derivative_order: usize,
    ) -> Result<Self, String> {
        let (_, eta_t, eta_ls, etaw) = family.validated_block_etas(block_states)?;
        let beta_w = &block_states[BinomialLocationScaleWiggleFamily::BLOCK_WIGGLE].beta;
        Ok(Self {
            family,
            eta_t,
            eta_ls,
            etaw,
            beta_w,
            parts,
            derivative_order,
        })
    }

    fn parts(&self) -> &BinomialLocationScaleWiggleRowParts {
        match &self.parts {
            BinomialLocationScaleWiggleRowPartsSource::Owned(parts) => parts,
            BinomialLocationScaleWiggleRowPartsSource::Shared(parts) => parts,
        }
    }

    fn core(&self) -> &BinomialLocationScaleCore {
        &self.parts().core
    }

    /// `d^d B(q0) / dq0^d` for `d` through this program's derivative order.
    pub(super) fn basis_derivatives(&self) -> &[Array2<f64>] {
        &self.parts().basis_derivatives[..=self.derivative_order]
    }

    #[inline]
    fn linear_basis_stack(
        &self,
        row: usize,
        coefficients: ArrayView1<'_, f64>,
        authoritative_value: Option<f64>,
    ) -> [f64; 5] {
        assert_eq!(coefficients.len(), self.beta_w.len());
        let mut stack = [0.0; 5];
        for (order, basis) in self.basis_derivatives().iter().enumerate() {
            stack[order] = basis.row(row).dot(&coefficients);
        }
        if let Some(value) = authoritative_value {
            stack[0] = value;
        }
        stack
    }

    #[inline]
    fn objective_stack(&self, row: usize, derivative_order: usize) -> Result<[f64; 5], String> {
        let q = self.core().q0[row] + self.etaw[row];
        let [m1, m2, m3, m4] = self.core().loss_derivatives(
            row,
            self.family.y[row],
            self.family.weights[row],
            q,
            &self.family.link_kind,
            derivative_order >= 4,
        )?;
        Ok([0.0, m1, m2, m3, m4])
    }

    /// `(f, f′, f″)` of the row's expected information at its `q`.
    fn information_stack(&self, row: usize) -> Result<(f64, f64, f64), String> {
        binomial_expected_q_information_derivatives(
            self.family.weights[row],
            self.core().q0[row] + self.etaw[row],
            &self.family.link_kind,
            self.core().mu[row],
            self.core().dmu_dq[row],
            self.core().d2mu_dq2[row],
            self.core().d3mu_dq3[row],
        )
    }

    /// The designs of the channels of [`binomial_ls_wiggle_loss`]. The four
    /// wiggle channels read the same coefficients.
    fn motion_channels<'b>(
        &'b self,
        x_t: &'b Array2<f64>,
        x_ls: &'b Array2<f64>,
    ) -> design_motion::Channels<'b, 6> {
        let [b0, b1, b2, b3] = std::array::from_fn(|order| &self.basis_derivatives()[order]);
        let ls = x_t.ncols()..x_t.ncols() + x_ls.ncols();
        let wiggle = ls.end..ls.end + b0.ncols();
        design_motion::Channels {
            designs: [x_t, x_ls, b0, b1, b2, b3],
            ranges: [
                0..x_t.ncols(),
                ls,
                wiggle.clone(),
                wiggle.clone(),
                wiggle.clone(),
                wiggle,
            ],
        }
    }

    fn motion_row(&self, row: usize) -> Result<BinomialLsWiggleRow, String> {
        let [_, d1, d2, d3, d4] = self.linear_basis_stack(row, self.beta_w.view(), None);
        let [_, loss @ ..] = self.objective_stack(row, self.derivative_order)?;
        Ok(BinomialLsWiggleRow {
            eta_t: self.eta_t[row],
            eta_ls: self.eta_ls[row],
            inv_sigma: self.core().sigma[row].recip(),
            warp: [1.0 + d1, d2, d3, d4],
            loss,
        })
    }

    /// One coefficient direction in the coordinates of [`binomial_ls_wiggle_information`].
    fn information_direction(
        &self,
        row: usize,
        d_eta_t: &Array1<f64>,
        d_eta_ls: &Array1<f64>,
        d_w: ArrayView1<'_, f64>,
    ) -> [f64; 5] {
        let [value, slope, curvature, _, _] = self.linear_basis_stack(row, d_w, None);
        [d_eta_t[row], d_eta_ls[row], value, slope, curvature]
    }

    #[inline]
    fn eval_fixed<const K: usize, S: gam_math::jet_scalar::JetScalar<K>>(
        &self,
        row: usize,
        primaries: &[S; K],
        warp_stack: [f64; 5],
        terms: &[(usize, [f64; 5])],
        derivative_order: usize,
    ) -> Result<S, String> {
        use gam_math::nested_dual::JetField;
        let q = binomial_location_scale_wiggle_predictor_expression(
            primaries,
            Some(warp_stack),
            terms.len(),
            |slot| terms[slot],
            JetField::value,
            JetField::add,
            JetField::mul,
            JetField::neg,
            JetField::compose_unary,
        );
        Ok(q.compose_unary(self.objective_stack(row, derivative_order)?))
    }

    /// One row's typed-probe order-2 Hessian over `(eta_t, eta_ls,
    /// basis-value probe, basis-derivative probe)` at the linear predictors
    /// given: ONE `Order2<4>` evaluation whose Hessian holds the row's eight
    /// coefficients. The batch loop passes the row's own predictors; the
    /// speed gate BLS-WIGGLE-ORDER2-932 passes them nudged, so this is the
    /// unit it times against the per-column tower assembly, with the batch's
    /// core and bases built once outside the timed region.
    pub(crate) fn order2_row(
        &self,
        row: usize,
        eta_t: f64,
        eta_ls: f64,
    ) -> Result<[[f64; 4]; 4], String> {
        use gam_math::jet_scalar::{JetScalar, Order2};

        let probe_terms = [
            (2, [1.0, 0.0, 0.0, 0.0, 0.0]),
            (3, [0.0, 1.0, 0.0, 0.0, 0.0]),
        ];
        let values = [eta_t, eta_ls, 0.0, 0.0];
        let primaries: [Order2<4>; 4] =
            std::array::from_fn(|axis| Order2::variable(values[axis], axis));
        let warp = self.linear_basis_stack(row, self.beta_w.view(), Some(self.etaw[row]));
        Ok(self
            .eval_fixed(row, &primaries, warp, &probe_terms, 2)?
            .into_channels()
            .2)
    }

    fn zero_order2_rows(&self) -> BinomialWiggleOrder2Rows {
        BinomialWiggleOrder2Rows::zeros(
            self.family.y.len(),
            self.basis_derivatives()[0].clone(),
            self.basis_derivatives()[1].clone(),
        )
    }

    fn order2_rows(&self) -> Result<BinomialWiggleOrder2Rows, String> {
        let mut rows = self.zero_order2_rows();
        for row in 0..self.family.y.len() {
            let h = self.order2_row(row, self.eta_t[row], self.eta_ls[row])?;
            rows.coeff_tt[row] = h[0][0];
            rows.coeff_tl[row] = h[0][1];
            rows.coeff_ll[row] = h[1][1];
            rows.coeff_tw_b[row] = h[0][2];
            rows.coeff_tw_d[row] = h[0][3];
            rows.coeff_lw_b[row] = h[1][2];
            rows.coeff_lw_d[row] = h[1][3];
            rows.coeff_ww[row] = h[2][2];
        }
        Ok(rows)
    }

    /// Typed-probe lowering of the observed joint-Hessian directional
    /// derivative `D H[u]`, the third symmetric jet channel of `φ∘q`. The
    /// expected information is no scalar's Hessian and has its own rows,
    /// [`Self::information_first_directional_rows`] (#2353).
    pub(super) fn first_directional_rows(
        &self,
        d_eta_t: &Array1<f64>,
        d_eta_ls: &Array1<f64>,
        u_w: ArrayView1<'_, f64>,
    ) -> Result<BinomialWiggleFirstDirectionalRows, String> {
        use gam_math::jet_scalar::OneSeed;

        let n = self.family.y.len();
        assert_eq!(d_eta_t.len(), n);
        assert_eq!(d_eta_ls.len(), n);
        let mut rows = BinomialWiggleFirstDirectionalRows::zeros(n);
        let probe_terms = [
            (3, [1.0, 0.0, 0.0, 0.0, 0.0]),
            (4, [0.0, 1.0, 0.0, 0.0, 0.0]),
            (5, [0.0, 0.0, 1.0, 0.0, 0.0]),
        ];
        for row in 0..n {
            let values = [self.eta_t[row], self.eta_ls[row], 0.0, 0.0, 0.0, 0.0];
            let direction = [d_eta_t[row], d_eta_ls[row], 1.0, 0.0, 0.0, 0.0];
            let primaries: [OneSeed<6>; 6] = std::array::from_fn(|axis| {
                OneSeed::seed_direction(values[axis], axis, direction[axis])
            });
            let warp = self.linear_basis_stack(row, self.beta_w.view(), Some(self.etaw[row]));
            let direction_stack = self.linear_basis_stack(row, u_w, None);
            let mut terms = [(0, [0.0; 5]); 4];
            terms[0] = (2, direction_stack);
            terms[1..].copy_from_slice(&probe_terms);
            let h = self
                .eval_fixed(row, &primaries, warp, &terms, 3)?
                .contracted_third();
            rows.set(row, &h, 3);
        }
        Ok(rows)
    }

    /// Typed-probe lowering of the observed joint-Hessian second directional
    /// derivative `D² H[u, v]`, the fourth symmetric jet channel of `φ∘q`.
    pub(super) fn second_directional_rows(
        &self,
        d_eta_t_u: &Array1<f64>,
        d_eta_ls_u: &Array1<f64>,
        u_w: ArrayView1<'_, f64>,
        d_eta_t_v: &Array1<f64>,
        d_eta_ls_v: &Array1<f64>,
        v_w: ArrayView1<'_, f64>,
    ) -> Result<BinomialWiggleSecondDirectionalRows, String> {
        use gam_math::jet_scalar::TwoSeed;

        let n = self.family.y.len();
        assert_eq!(d_eta_t_u.len(), n);
        assert_eq!(d_eta_ls_u.len(), n);
        assert_eq!(d_eta_t_v.len(), n);
        assert_eq!(d_eta_ls_v.len(), n);
        let mut rows = BinomialWiggleSecondDirectionalRows::zeros(n);
        let probe_terms = [
            (4, [1.0, 0.0, 0.0, 0.0, 0.0]),
            (5, [0.0, 1.0, 0.0, 0.0, 0.0]),
            (6, [0.0, 0.0, 1.0, 0.0, 0.0]),
            (7, [0.0, 0.0, 0.0, 1.0, 0.0]),
        ];
        for row in 0..n {
            let values = [
                self.eta_t[row],
                self.eta_ls[row],
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ];
            let direction_u = [
                d_eta_t_u[row],
                d_eta_ls_u[row],
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ];
            let direction_v = [
                d_eta_t_v[row],
                d_eta_ls_v[row],
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ];
            let primaries: [TwoSeed<8>; 8] = std::array::from_fn(|axis| {
                TwoSeed::seed(values[axis], axis, direction_u[axis], direction_v[axis])
            });
            let warp = self.linear_basis_stack(row, self.beta_w.view(), Some(self.etaw[row]));
            let mut terms = [(0, [0.0; 5]); 6];
            terms[0] = (2, self.linear_basis_stack(row, u_w, None));
            terms[1] = (3, self.linear_basis_stack(row, v_w, None));
            terms[2..].copy_from_slice(&probe_terms);
            let h = self
                .eval_fixed(row, &primaries, warp, &terms, 4)?
                .contracted_fourth();
            rows.set(row, &h, 4);
            rows.coeff_tw_d3[row] = h[0][7];
            rows.coeff_lw_d3[row] = h[1][7];
        }
        Ok(rows)
    }

    /// The expected information itself. A row that carries none (zero weight, a
    /// saturated tail) keeps its zero coefficients, here and in its directional
    /// derivatives below.
    fn information_rows(&self) -> Result<BinomialWiggleOrder2Rows, String> {
        let mut rows = self.zero_order2_rows();
        for row in 0..self.family.y.len() {
            let (f, f1, f2) = self.information_stack(row)?;
            if f == 0.0 {
                continue;
            }
            let warp = self.linear_basis_stack(row, self.beta_w.view(), None);
            let (_, _, h, _) = binomial_ls_wiggle_information_order2(
                self.eta_t[row],
                self.eta_ls[row],
                0.0,
                0.0,
                0.0,
                self.core().sigma[row].recip(),
                warp[1],
                warp[2],
                warp[3],
                f,
                f1,
                f2,
            );
            rows.coeff_tt[row] = h[0][0];
            rows.coeff_tl[row] = h[0][1];
            rows.coeff_ll[row] = h[1][1];
            rows.coeff_tw_b[row] = h[0][2];
            rows.coeff_lw_b[row] = h[1][2];
            rows.coeff_ww[row] = h[2][2];
        }
        Ok(rows)
    }

    /// Directional derivative `D_u` of the expected information.
    fn information_first_directional_rows(
        &self,
        d_eta_t: &Array1<f64>,
        d_eta_ls: &Array1<f64>,
        u_w: ArrayView1<'_, f64>,
    ) -> Result<BinomialWiggleFirstDirectionalRows, String> {
        let n = self.family.y.len();
        let mut rows = BinomialWiggleFirstDirectionalRows::zeros(n);
        for row in 0..n {
            let (f, f1, f2) = self.information_stack(row)?;
            if f == 0.0 && f1 == 0.0 {
                continue;
            }
            let warp = self.linear_basis_stack(row, self.beta_w.view(), None);
            let h = binomial_ls_wiggle_information_third_contracted(
                self.eta_t[row],
                self.eta_ls[row],
                0.0,
                0.0,
                0.0,
                self.core().sigma[row].recip(),
                warp[1],
                warp[2],
                warp[3],
                f,
                f1,
                f2,
                &self.information_direction(row, d_eta_t, d_eta_ls, u_w),
            );
            rows.set(row, &h, 2);
        }
        Ok(rows)
    }

    /// Second directional derivative `D_v D_u` of the expected information.
    fn information_second_directional_rows(
        &self,
        d_eta_t_u: &Array1<f64>,
        d_eta_ls_u: &Array1<f64>,
        u_w: ArrayView1<'_, f64>,
        d_eta_t_v: &Array1<f64>,
        d_eta_ls_v: &Array1<f64>,
        v_w: ArrayView1<'_, f64>,
    ) -> Result<BinomialWiggleSecondDirectionalRows, String> {
        let n = self.family.y.len();
        let mut rows = BinomialWiggleSecondDirectionalRows::zeros(n);
        for row in 0..n {
            let (f, f1, f2) = self.information_stack(row)?;
            if f == 0.0 && f1 == 0.0 && f2 == 0.0 {
                continue;
            }
            let warp = self.linear_basis_stack(row, self.beta_w.view(), None);
            let h = binomial_ls_wiggle_information_fourth_contracted(
                self.eta_t[row],
                self.eta_ls[row],
                0.0,
                0.0,
                0.0,
                self.core().sigma[row].recip(),
                warp[1],
                warp[2],
                warp[3],
                f,
                f1,
                f2,
                &self.information_direction(row, d_eta_t_u, d_eta_ls_u, u_w),
                &self.information_direction(row, d_eta_t_v, d_eta_ls_v, v_w),
            );
            rows.set(row, &h, 2);
        }
        Ok(rows)
    }
}

#[derive(Clone)]
pub struct BinomialLocationScaleWiggleFamily {
    pub y: Array1<f64>,
    pub weights: Array1<f64>,
    pub link_kind: InverseLink,
    pub threshold_design: Option<DesignMatrix>,
    pub log_sigma_design: Option<DesignMatrix>,
    pub wiggle_knots: Array1<f64>,
    pub wiggle_degree: usize,
    /// Resource policy threaded into PsiDesignMap construction (and any other
    /// per-call materialization decision) made during exact-Newton joint psi
    /// derivative evaluation. Defaults to `ResourcePolicy::default_library()`
    /// when the family is built without an explicit policy.
    pub policy: gam_runtime::resource::ResourcePolicy,
    /// Whether this member's Jeffreys/Firth prior is armed. A fit arms it only
    /// on the unarmed fit's own evidence, through
    /// `fit_custom_family_arming_on_evidence` (#979).
    pub jeffreys_armed: bool,
}

impl MonotoneWiggleFamily for BinomialLocationScaleWiggleFamily {
    fn wiggle_knots(&self) -> &Array1<f64> {
        &self.wiggle_knots
    }

    fn wiggle_degree(&self) -> usize {
        self.wiggle_degree
    }
}

impl BinomialLocationScaleWiggleFamily {
    pub const BLOCK_T: usize = 0;
    pub const BLOCK_LOG_SIGMA: usize = 1;
    pub const BLOCK_WIGGLE: usize = 2;

    pub(crate) fn exact_joint_supported(&self) -> bool {
        self.threshold_design.is_some() && self.log_sigma_design.is_some()
    }

    /// Validate that `block_states` carries exactly the three BLS-wiggle blocks
    /// (threshold, log-sigma, wiggle) with `η` slices all sized to `n = y.len()`
    /// and matching `weights`, then return `(n, η_t, η_ls, η_w)`.
    ///
    /// This is the shared entry guard for every per-row BLS-wiggle evaluator
    /// (log-likelihood, core, joint psi, directional operators). Hoisting it
    /// keeps the block-count contract and the dimension-mismatch error message
    /// identical across all call sites.
    pub(crate) fn validated_block_etas<'a>(
        &self,
        block_states: &'a [ParameterBlockState],
    ) -> Result<(usize, &'a Array1<f64>, &'a Array1<f64>, &'a Array1<f64>), String> {
        validate_block_count::<GamlssError>(
            "BinomialLocationScaleWiggleFamily",
            3,
            block_states.len(),
        )?;
        let n = self.y.len();
        let eta_t = &block_states[Self::BLOCK_T].eta;
        let eta_ls = &block_states[Self::BLOCK_LOG_SIGMA].eta;
        let etaw = &block_states[Self::BLOCK_WIGGLE].eta;
        if eta_t.len() != n || eta_ls.len() != n || etaw.len() != n || self.weights.len() != n {
            return Err(GamlssError::DimensionMismatch {
                reason: "BinomialLocationScaleWiggleFamily input size mismatch".to_string(),
            }
            .into());
        }
        Ok((n, eta_t, eta_ls, etaw))
    }

    pub(crate) fn dense_block_designs(
        &self,
    ) -> Result<(Cow<'_, Array2<f64>>, Cow<'_, Array2<f64>>), String> {
        dense_locscale_block_designs_cached(
            self.threshold_design.as_ref(),
            self.log_sigma_design.as_ref(),
            "BinomialLocationScaleWiggleFamily",
            "BinomialLocationScaleWiggle",
            "threshold",
            &self.policy.material_policy(),
        )
    }

    pub(crate) fn exact_joint_dense_block_designs<'a>(
        &'a self,
        specs: Option<&'a [ParameterBlockSpec]>,
    ) -> Result<Option<(Cow<'a, Array2<f64>>, Cow<'a, Array2<f64>>)>, String> {
        exact_joint_locscale_block_designs(
            (self.threshold_design.as_ref(), self.log_sigma_design.as_ref()),
            specs,
            3,
            "BinomialLocationScaleWiggleFamily",
            "BinomialLocationScaleWiggle",
            Self::BLOCK_T,
            Self::BLOCK_LOG_SIGMA,
            "threshold",
            &self.policy.material_policy(),
        )
    }

    pub(crate) fn shadow_with_exact_joint_designs(
        &self,
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Self>, String> {
        let Some((x_t, x_ls)) = self.exact_joint_dense_block_designs(Some(specs))? else {
            return Ok(None);
        };
        Ok(Some(Self {
            y: self.y.clone(),
            weights: self.weights.clone(),
            link_kind: self.link_kind.clone(),
            threshold_design: Some(DesignMatrix::Dense(
                gam_linalg::matrix::DenseDesignMatrix::from(x_t.into_owned()),
            )),
            log_sigma_design: Some(DesignMatrix::Dense(
                gam_linalg::matrix::DenseDesignMatrix::from(x_ls.into_owned()),
            )),
            wiggle_knots: self.wiggle_knots.clone(),
            wiggle_degree: self.wiggle_degree,
            policy: self.policy.clone(),
            jeffreys_armed: self.jeffreys_armed,
        }))
    }

    pub(crate) fn exact_newton_joint_psi_terms_for_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiTerms>, String> {
        let Some((x_t, x_ls)) = self.exact_joint_dense_block_designs(Some(specs))? else {
            return Ok(None);
        };
        self.exact_newton_joint_psi_terms_from_designs(
            block_states,
            derivative_blocks,
            psi_index,
            &x_t,
            &x_ls,
        )
    }

    pub(crate) fn exact_newton_joint_psisecond_order_terms_for_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiSecondOrderTerms>, String> {
        let Some((x_t, x_ls)) = self.exact_joint_dense_block_designs(Some(specs))? else {
            return Ok(None);
        };
        self.exact_newton_joint_psisecond_order_terms_from_designs(
            block_states,
            derivative_blocks,
            psi_i,
            psi_j,
            &x_t,
            &x_ls,
        )
    }

    pub(crate) fn exact_newton_joint_psi_terms_from_designs(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
        x_t: &Array2<f64>,
        x_ls: &Array2<f64>,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiTerms>, String> {
        let Some(dir_a) = self.exact_newton_joint_psi_direction(
            block_states,
            derivative_blocks,
            psi_index,
            x_t,
            x_ls,
            &self.policy,
        )?
        else {
            return Ok(None);
        };
        let program = BinomialLocationScaleWiggleRowProgram::new(self, block_states, 3)?;
        design_motion::first_order(
            &program.motion_channels(x_t, x_ls),
            dir_a.motion(),
            None,
            |row| program.motion_row(row),
        )
        .map(Some)
    }

    pub(crate) fn exact_newton_joint_psisecond_order_terms_from_designs(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_i: usize,
        psi_j: usize,
        x_t: &Array2<f64>,
        x_ls: &Array2<f64>,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiSecondOrderTerms>, String> {
        let Some(dir_a) = self.exact_newton_joint_psi_direction(
            block_states,
            derivative_blocks,
            psi_i,
            x_t,
            x_ls,
            &self.policy,
        )?
        else {
            return Ok(None);
        };
        let Some(dir_b) = self.exact_newton_joint_psi_direction(
            block_states,
            derivative_blocks,
            psi_j,
            x_t,
            x_ls,
            &self.policy,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(
            self.exact_newton_joint_psisecond_order_terms_from_parts(
                block_states,
                derivative_blocks,
                &dir_a,
                &dir_b,
                x_t,
                x_ls,
            )?,
        ))
    }

    pub(crate) fn exact_newton_joint_psisecond_order_terms_from_parts(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        dir_a: &LocationScaleJointPsiDirection,
        dir_b: &LocationScaleJointPsiDirection,
        x_t: &Array2<f64>,
        x_ls: &Array2<f64>,
    ) -> Result<gam_problem::ExactNewtonJointPsiSecondOrderTerms, String> {
        let second_drifts = self.exact_newton_joint_psisecond_design_drifts(
            block_states,
            derivative_blocks,
            dir_a,
            dir_b,
            x_t,
            x_ls,
        )?;
        let program = BinomialLocationScaleWiggleRowProgram::new(self, block_states, 4)?;
        design_motion::second_order(
            &program.motion_channels(x_t, x_ls),
            dir_a.motion(),
            dir_b.motion(),
            second_drifts.motion(x_t, x_ls),
            None,
            |row| program.motion_row(row),
        )
    }

    pub(crate) fn exact_newton_joint_psihessian_directional_derivative_from_parts(
        &self,
        block_states: &[ParameterBlockState],
        dir_a: &LocationScaleJointPsiDirection,
        d_beta_flat: &Array1<f64>,
        x_t: &Array2<f64>,
        x_ls: &Array2<f64>,
    ) -> Result<Array2<f64>, String> {
        let program = BinomialLocationScaleWiggleRowProgram::new(self, block_states, 4)?;
        design_motion::hessian_drift(
            &program.motion_channels(x_t, x_ls),
            dir_a.motion(),
            d_beta_flat,
            None,
            |row| program.motion_row(row),
        )
    }

    /// Lower the canonical runtime-width row program to the eight structured
    /// order-two coefficient channels consumed by dense and matrix-free paths.
    /// The order-2 row program of one batch: the core and the wiggle bases
    /// through second order, built once, over which every row is evaluated.
    pub(crate) fn wiggle_row_program<'a>(
        &'a self,
        block_states: &'a [ParameterBlockState],
    ) -> Result<BinomialLocationScaleWiggleRowProgram<'a>, String> {
        BinomialLocationScaleWiggleRowProgram::new(self, block_states, 2)
    }

    pub(crate) fn wiggle_order2_rows(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<BinomialWiggleOrder2Rows, String> {
        self.wiggle_row_program(block_states)?
            .order2_rows()
    }

    pub(crate) fn expected_wiggle_information_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Array2<f64>>, String> {
        let Some((x_t, x_ls)) = self.exact_joint_dense_block_designs(Some(specs))? else {
            return Ok(None);
        };
        let program = BinomialLocationScaleWiggleRowProgram::new(self, block_states, 2)?;
        let rows = program.information_rows()?;
        Ok(Some(rows.assemble_dense(x_t.as_ref(), x_ls.as_ref())?))
    }

    pub(crate) fn expected_wiggle_information_directional_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let Some((x_t, x_ls)) = self.exact_joint_dense_block_designs(Some(specs))? else {
            return Ok(None);
        };
        let program = BinomialLocationScaleWiggleRowProgram::new(self, block_states, 3)?;
        let layout = GamlssBetaLayout::withwiggle(x_t.ncols(), x_ls.ncols(), program.beta_w.len());
        let (u_t, u_ls, u_w) = layout.split_three(d_beta_flat, "expected wiggle d_beta")?;
        let d_eta_t = fast_av(&x_t, &u_t);
        let d_eta_ls = fast_av(&x_ls, &u_ls);
        let rows = program.information_first_directional_rows(&d_eta_t, &d_eta_ls, u_w.view())?;
        Ok(Some(rows.assemble_dense(
            x_t.as_ref(),
            x_ls.as_ref(),
            program.basis_derivatives(),
        )?))
    }

    pub(crate) fn expected_wiggle_information_second_directional_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let Some((x_t, x_ls)) = self.exact_joint_dense_block_designs(Some(specs))? else {
            return Ok(None);
        };
        let program = BinomialLocationScaleWiggleRowProgram::new(self, block_states, 4)?;
        let layout = GamlssBetaLayout::withwiggle(x_t.ncols(), x_ls.ncols(), program.beta_w.len());
        let (u_t, u_ls, u_w) = layout.split_three(d_beta_u_flat, "expected wiggle d_beta_u")?;
        let (v_t, v_ls, v_w) = layout.split_three(d_beta_v_flat, "expected wiggle d_beta_v")?;
        let d_eta_t_u = fast_av(&x_t, &u_t);
        let d_eta_ls_u = fast_av(&x_ls, &u_ls);
        let d_eta_t_v = fast_av(&x_t, &v_t);
        let d_eta_ls_v = fast_av(&x_ls, &v_ls);
        let rows = program.information_second_directional_rows(
            &d_eta_t_u,
            &d_eta_ls_u,
            u_w.view(),
            &d_eta_t_v,
            &d_eta_ls_v,
            v_w.view(),
        )?;
        Ok(Some(rows.assemble_dense(
            x_t.as_ref(),
            x_ls.as_ref(),
            program.basis_derivatives(),
        )?))
    }
}

/// Per-row pieces of the 3-block wiggle joint Hessian.
///
/// `coeff_*` are diagonal weights (length n). `b0` and `d0` are the realized
/// wiggle basis values and first-derivative values at the current q0
/// (n × p_w). The dense Hessian path assembles these into a (p_t+p_ls+p_w)²
/// matrix; the matrix-free workspace applies the operator
///
///   r_t = D_tt u_t + D_tl u_ls + D_tw_b (B v_w) + D_tw_d (B' v_w),
///   r_ls = D_tl u_t + D_ll u_ls + D_lw_b (B v_w) + D_lw_d (B' v_w),
///   r_b = D_tw_b u_t + D_lw_b u_ls + D_ww (B v_w),
///   r_d = D_tw_d u_t + D_lw_d u_ls,
///
/// and combines `out_w = B^T r_b + (B')^T r_d` to form `H v` directly.
pub(crate) struct BinomialWiggleOrder2Rows {
    pub(crate) coeff_tt: Array1<f64>,
    pub(crate) coeff_tl: Array1<f64>,
    pub(crate) coeff_ll: Array1<f64>,
    pub(crate) coeff_tw_b: Array1<f64>,
    pub(crate) coeff_tw_d: Array1<f64>,
    pub(crate) coeff_lw_b: Array1<f64>,
    pub(crate) coeff_lw_d: Array1<f64>,
    pub(crate) coeff_ww: Array1<f64>,
    pub(crate) b0: Array2<f64>,
    pub(crate) d0: Array2<f64>,
}

impl BinomialWiggleOrder2Rows {
    fn zeros(n: usize, b0: Array2<f64>, d0: Array2<f64>) -> Self {
        Self {
            coeff_tt: Array1::zeros(n),
            coeff_tl: Array1::zeros(n),
            coeff_ll: Array1::zeros(n),
            coeff_tw_b: Array1::zeros(n),
            coeff_tw_d: Array1::zeros(n),
            coeff_lw_b: Array1::zeros(n),
            coeff_lw_d: Array1::zeros(n),
            coeff_ww: Array1::zeros(n),
            b0,
            d0,
        }
    }

    pub(crate) fn assemble_dense(
        &self,
        x_t: &Array2<f64>,
        x_ls: &Array2<f64>,
    ) -> Result<Array2<f64>, String> {
        let pt = x_t.ncols();
        let pls = x_ls.ncols();
        let pw = self.b0.ncols();
        let total = pt + pls + pw;
        let h_tt = xt_diag_x_dense(x_t, &self.coeff_tt)?;
        let h_tl = xt_diag_y_dense(x_t, &self.coeff_tl, x_ls)?;
        let h_ll = xt_diag_x_dense(x_ls, &self.coeff_ll)?;
        let h_tw = xt_diag_y_dense(x_t, &self.coeff_tw_b, &self.b0)?
            + &xt_diag_y_dense(x_t, &self.coeff_tw_d, &self.d0)?;
        let h_lw = xt_diag_y_dense(x_ls, &self.coeff_lw_b, &self.b0)?
            + &xt_diag_y_dense(x_ls, &self.coeff_lw_d, &self.d0)?;
        let hww = xt_diag_x_dense(&self.b0, &self.coeff_ww)?;

        let mut h = Array2::<f64>::zeros((total, total));
        h.slice_mut(s![0..pt, 0..pt]).assign(&h_tt);
        h.slice_mut(s![0..pt, pt..pt + pls]).assign(&h_tl);
        h.slice_mut(s![pt..pt + pls, pt..pt + pls]).assign(&h_ll);
        h.slice_mut(s![0..pt, pt + pls..total]).assign(&h_tw);
        h.slice_mut(s![pt..pt + pls, pt + pls..total]).assign(&h_lw);
        h.slice_mut(s![pt + pls..total, pt + pls..total])
            .assign(&hww);
        mirror_upper_to_lower(&mut h);
        Ok(h)
    }
}

/// Typed-probe lowering of `D H[u]` from the canonical wiggle row program.
pub(crate) struct BinomialWiggleFirstDirectionalRows {
    pub(crate) coeff_tt: Array1<f64>,
    pub(crate) coeff_tl: Array1<f64>,
    pub(crate) coeff_ll: Array1<f64>,
    pub(crate) coeff_tw_b: Array1<f64>,
    pub(crate) coeff_tw_d: Array1<f64>,
    pub(crate) coeff_tw_dd: Array1<f64>,
    pub(crate) coeff_lw_b: Array1<f64>,
    pub(crate) coeff_lw_d: Array1<f64>,
    pub(crate) coeff_lw_dd: Array1<f64>,
    pub(crate) coeff_ww_bb: Array1<f64>,
    pub(crate) coeff_ww_bd: Array1<f64>,
}

impl BinomialWiggleFirstDirectionalRows {
    fn zeros(n: usize) -> Self {
        Self {
            coeff_tt: Array1::zeros(n),
            coeff_tl: Array1::zeros(n),
            coeff_ll: Array1::zeros(n),
            coeff_tw_b: Array1::zeros(n),
            coeff_tw_d: Array1::zeros(n),
            coeff_tw_dd: Array1::zeros(n),
            coeff_lw_b: Array1::zeros(n),
            coeff_lw_d: Array1::zeros(n),
            coeff_lw_dd: Array1::zeros(n),
            coeff_ww_bb: Array1::zeros(n),
            coeff_ww_bd: Array1::zeros(n),
        }
    }

    /// Row `row` from its matrix over `(eta_t, eta_ls)` and the probes of `B`,
    /// `B'` and `B''`, which start at axis `probe`.
    fn set<const K: usize>(&mut self, row: usize, h: &[[f64; K]; K], probe: usize) {
        self.coeff_tt[row] = h[0][0];
        self.coeff_tl[row] = h[0][1];
        self.coeff_ll[row] = h[1][1];
        self.coeff_tw_b[row] = h[0][probe];
        self.coeff_tw_d[row] = h[0][probe + 1];
        self.coeff_tw_dd[row] = h[0][probe + 2];
        self.coeff_lw_b[row] = h[1][probe];
        self.coeff_lw_d[row] = h[1][probe + 1];
        self.coeff_lw_dd[row] = h[1][probe + 2];
        self.coeff_ww_bb[row] = h[probe][probe];
        self.coeff_ww_bd[row] = h[probe][probe + 1];
    }

    pub(super) fn assemble_dense(
        &self,
        x_t: &Array2<f64>,
        x_ls: &Array2<f64>,
        basis: &[Array2<f64>],
    ) -> Result<Array2<f64>, String> {
        let pt = x_t.ncols();
        let pls = x_ls.ncols();
        let pw = basis[0].ncols();
        let total = pt + pls + pw;
        let mut out = Array2::zeros((total, total));
        out.slice_mut(s![0..pt, 0..pt])
            .assign(&xt_diag_x_dense(x_t, &self.coeff_tt)?);
        out.slice_mut(s![0..pt, pt..pt + pls])
            .assign(&xt_diag_y_dense(x_t, &self.coeff_tl, x_ls)?);
        out.slice_mut(s![pt..pt + pls, pt..pt + pls])
            .assign(&xt_diag_x_dense(x_ls, &self.coeff_ll)?);
        let h_tw = xt_diag_y_dense(x_t, &self.coeff_tw_b, &basis[0])?
            + xt_diag_y_dense(x_t, &self.coeff_tw_d, &basis[1])?
            + xt_diag_y_dense(x_t, &self.coeff_tw_dd, &basis[2])?;
        let h_lw = xt_diag_y_dense(x_ls, &self.coeff_lw_b, &basis[0])?
            + xt_diag_y_dense(x_ls, &self.coeff_lw_d, &basis[1])?
            + xt_diag_y_dense(x_ls, &self.coeff_lw_dd, &basis[2])?;
        let h_ww = xt_diag_x_dense(&basis[0], &self.coeff_ww_bb)?
            + xt_diag_y_dense(&basis[0], &self.coeff_ww_bd, &basis[1])?
            + xt_diag_y_dense(&basis[1], &self.coeff_ww_bd, &basis[0])?;
        out.slice_mut(s![0..pt, pt + pls..]).assign(&h_tw);
        out.slice_mut(s![pt..pt + pls, pt + pls..]).assign(&h_lw);
        out.slice_mut(s![pt + pls.., pt + pls..]).assign(&h_ww);
        mirror_upper_to_lower(&mut out);
        Ok(out)
    }
}

/// Typed-probe lowering of `D² H[u,v]` from the canonical wiggle row program.
pub(crate) struct BinomialWiggleSecondDirectionalRows {
    pub(crate) coeff_tt: Array1<f64>,
    pub(crate) coeff_tl: Array1<f64>,
    pub(crate) coeff_ll: Array1<f64>,
    pub(crate) coeff_tw_b: Array1<f64>,
    pub(crate) coeff_tw_d: Array1<f64>,
    pub(crate) coeff_tw_dd: Array1<f64>,
    pub(crate) coeff_tw_d3: Array1<f64>,
    pub(crate) coeff_lw_b: Array1<f64>,
    pub(crate) coeff_lw_d: Array1<f64>,
    pub(crate) coeff_lw_dd: Array1<f64>,
    pub(crate) coeff_lw_d3: Array1<f64>,
    pub(crate) coeff_ww_bb: Array1<f64>,
    pub(crate) coeff_ww_bd: Array1<f64>,
    pub(crate) coeff_ww_bdd: Array1<f64>,
    pub(crate) coeff_ww_dd: Array1<f64>,
}

impl BinomialWiggleSecondDirectionalRows {
    fn zeros(n: usize) -> Self {
        Self {
            coeff_tt: Array1::zeros(n),
            coeff_tl: Array1::zeros(n),
            coeff_ll: Array1::zeros(n),
            coeff_tw_b: Array1::zeros(n),
            coeff_tw_d: Array1::zeros(n),
            coeff_tw_dd: Array1::zeros(n),
            coeff_tw_d3: Array1::zeros(n),
            coeff_lw_b: Array1::zeros(n),
            coeff_lw_d: Array1::zeros(n),
            coeff_lw_dd: Array1::zeros(n),
            coeff_lw_d3: Array1::zeros(n),
            coeff_ww_bb: Array1::zeros(n),
            coeff_ww_bd: Array1::zeros(n),
            coeff_ww_bdd: Array1::zeros(n),
            coeff_ww_dd: Array1::zeros(n),
        }
    }

    /// Row `row` from its matrix over `(eta_t, eta_ls)` and the probes of `B`,
    /// `B'` and `B''`, which start at axis `probe`.
    fn set<const K: usize>(&mut self, row: usize, h: &[[f64; K]; K], probe: usize) {
        self.coeff_tt[row] = h[0][0];
        self.coeff_tl[row] = h[0][1];
        self.coeff_ll[row] = h[1][1];
        self.coeff_tw_b[row] = h[0][probe];
        self.coeff_tw_d[row] = h[0][probe + 1];
        self.coeff_tw_dd[row] = h[0][probe + 2];
        self.coeff_lw_b[row] = h[1][probe];
        self.coeff_lw_d[row] = h[1][probe + 1];
        self.coeff_lw_dd[row] = h[1][probe + 2];
        self.coeff_ww_bb[row] = h[probe][probe];
        self.coeff_ww_bd[row] = h[probe][probe + 1];
        self.coeff_ww_bdd[row] = h[probe][probe + 2];
        self.coeff_ww_dd[row] = h[probe + 1][probe + 1];
    }

    pub(super) fn assemble_dense(
        &self,
        x_t: &Array2<f64>,
        x_ls: &Array2<f64>,
        basis: &[Array2<f64>],
    ) -> Result<Array2<f64>, String> {
        let pt = x_t.ncols();
        let pls = x_ls.ncols();
        let pw = basis[0].ncols();
        let total = pt + pls + pw;
        let mut out = Array2::zeros((total, total));
        out.slice_mut(s![0..pt, 0..pt])
            .assign(&xt_diag_x_dense(x_t, &self.coeff_tt)?);
        out.slice_mut(s![0..pt, pt..pt + pls])
            .assign(&xt_diag_y_dense(x_t, &self.coeff_tl, x_ls)?);
        out.slice_mut(s![pt..pt + pls, pt..pt + pls])
            .assign(&xt_diag_x_dense(x_ls, &self.coeff_ll)?);
        let h_tw = xt_diag_y_dense(x_t, &self.coeff_tw_b, &basis[0])?
            + xt_diag_y_dense(x_t, &self.coeff_tw_d, &basis[1])?
            + xt_diag_y_dense(x_t, &self.coeff_tw_dd, &basis[2])?
            + xt_diag_y_dense(x_t, &self.coeff_tw_d3, &basis[3])?;
        let h_lw = xt_diag_y_dense(x_ls, &self.coeff_lw_b, &basis[0])?
            + xt_diag_y_dense(x_ls, &self.coeff_lw_d, &basis[1])?
            + xt_diag_y_dense(x_ls, &self.coeff_lw_dd, &basis[2])?
            + xt_diag_y_dense(x_ls, &self.coeff_lw_d3, &basis[3])?;
        let h_ww = xt_diag_x_dense(&basis[0], &self.coeff_ww_bb)?
            + xt_diag_y_dense(&basis[0], &self.coeff_ww_bd, &basis[1])?
            + xt_diag_y_dense(&basis[1], &self.coeff_ww_bd, &basis[0])?
            + xt_diag_y_dense(&basis[0], &self.coeff_ww_bdd, &basis[2])?
            + xt_diag_y_dense(&basis[2], &self.coeff_ww_bdd, &basis[0])?
            + xt_diag_x_dense(&basis[1], &self.coeff_ww_dd)?;
        out.slice_mut(s![0..pt, pt + pls..]).assign(&h_tw);
        out.slice_mut(s![pt..pt + pls, pt + pls..]).assign(&h_lw);
        out.slice_mut(s![pt + pls.., pt + pls..]).assign(&h_ww);
        mirror_upper_to_lower(&mut out);
        Ok(out)
    }
}

impl BinomialLocationScaleWiggleFamily {
    /// The operator geometry at `block_states`: the row program's parts through
    /// `derivative_order`, and every design the operators read as a shared channel, with
    /// identities minted here. A workspace builds it once at fourth order and hands it to
    /// every directional operator it builds (#2940).
    pub(crate) fn bls_wiggle_operator_geometry(
        &self,
        block_states: &[ParameterBlockState],
        x_t_arc: Arc<Array2<f64>>,
        x_ls_arc: Arc<Array2<f64>>,
        derivative_order: usize,
    ) -> Result<BlsWiggleOperatorGeometry, String> {
        let parts = BinomialLocationScaleWiggleRowParts::new(self, block_states, derivative_order)?;
        // The operators' channels read B through B'''.
        let basis = parts
            .basis_derivatives
            .iter()
            .take(4)
            .map(|basis| SharedDesign::new(basis.clone()))
            .collect();
        Ok(BlsWiggleOperatorGeometry {
            parts,
            x_t: SharedDesign::from_arc(x_t_arc),
            x_ls: SharedDesign::from_arc(x_ls_arc),
            basis,
        })
    }

    /// Build a matrix-free `RowCoeffOperator` for the BLS Wiggle joint
    /// directional derivative `D_β H_L[u]`, at the states `operator_geometry`
    /// was built from. Channels (in order): X_t, X_ls, B (b0), B' (d0),
    /// B'' (dd0). The operator acts on the joint coefficient vector
    /// `(β_t, β_ls, β_w)`. `row_factor` is the outer-subsample
    /// Horvitz–Thompson row factor (`None` for all rows), so the operator
    /// differentiates the value Hessian on its own row measure.
    pub(crate) fn bls_wiggle_directional_operator(
        &self,
        block_states: &[ParameterBlockState],
        operator_geometry: &BlsWiggleOperatorGeometry,
        d_beta_flat: &Array1<f64>,
        row_factor: Option<&Array1<f64>>,
    ) -> Result<Option<Arc<dyn gam_problem::HyperOperator>>, String> {
        let x_t_arc = operator_geometry.x_t.matrix();
        let x_ls_arc = operator_geometry.x_ls.matrix();
        let pt = x_t_arc.ncols();
        let pls = x_ls_arc.ncols();
        let program = BinomialLocationScaleWiggleRowProgram::from_parts(
            self,
            block_states,
            &operator_geometry.parts,
            3,
        )?;
        let pw = program.beta_w.len();
        let beta_layout = GamlssBetaLayout::withwiggle(pt, pls, pw);
        let total = beta_layout.total();
        if d_beta_flat.len() != total {
            return Err(GamlssError::InvalidInput {
                reason: format!(
                    "BLS wiggle dH operator: d_beta length {} != {}",
                    d_beta_flat.len(),
                    total
                ),
            }
            .into());
        }
        let (u_t, u_ls, uw) =
            beta_layout.split_three(d_beta_flat, "wiggle joint dH operator d_beta")?;
        let d_eta_t = fast_av(x_t_arc.as_ref(), &u_t);
        let d_eta_ls = fast_av(x_ls_arc.as_ref(), &u_ls);
        let BinomialWiggleFirstDirectionalRows {
            coeff_tt,
            coeff_tl,
            coeff_ll,
            coeff_tw_b,
            coeff_tw_d,
            coeff_tw_dd,
            coeff_lw_b,
            coeff_lw_d,
            coeff_lw_dd,
            coeff_ww_bb,
            coeff_ww_bd,
        } = program.first_directional_rows(&d_eta_t, &d_eta_ls, uw.view())?;

        Ok(Some(Arc::new(RowCoeffOperator::from_directions(
            vec![pt, pls, pw],
            vec![
                (0, operator_geometry.x_t.clone()),
                (1, operator_geometry.x_ls.clone()),
                (2, operator_geometry.basis[0].clone()),
                (2, operator_geometry.basis[1].clone()),
                (2, operator_geometry.basis[2].clone()),
            ],
            vec![
                // (X_t, X_t)  ← `xt_diag_x_dense(&x_t, &coeff_tt)`
                (0, 0, coeff_tt),
                // (X_t, X_ls) ← `xt_diag_y_dense(&x_t, &coeff_tl, &x_ls)`
                (0, 1, coeff_tl),
                // (X_ls, X_ls) ← `xt_diag_x_dense(&x_ls, &coeff_ll)`
                (1, 1, coeff_ll),
                // (X_t, B / B' / B'') ← three sub-blocks of d_h_tw =
                // `xt_diag_y_dense(x_t, coeff_tw_b, b0) + xt_diag_y_dense(
                //  x_t, coeff_tw_d, d0) + xt_diag_y_dense(x_t, coeff_tw_dd, dd0)`
                (0, 2, coeff_tw_b),
                (0, 3, coeff_tw_d),
                (0, 4, coeff_tw_dd),
                // (X_ls, B / B' / B'') ← analogous d_h_lw triple
                (1, 2, coeff_lw_b),
                (1, 3, coeff_lw_d),
                (1, 4, coeff_lw_dd),
                // (B, B) and (B, B') are probe Hessian channels.
                (2, 2, coeff_ww_bb),
                // `d0^T diag(c) b0 + b0^T diag(c) d0` =
                // d0^T diag(c) b0 + b0^T diag(c) d0 (symmetric pair)
                (2, 3, coeff_ww_bd),
            ],
            self.y.len(),
        )
        .with_row_factor(row_factor))))
    }

    /// Build the matrix-free `D²H[u,v]` operator from the K=8 typed-probe
    /// instantiation of the canonical row expression, at the states
    /// `operator_geometry` was built from. Probe Hessian entries lower directly
    /// onto the B/B'/B''/B''' channel plan. `row_factor` puts it on the
    /// outer-subsample row measure, as for
    /// [`Self::bls_wiggle_directional_operator`].
    pub(crate) fn bls_wiggle_second_directional_operator(
        &self,
        block_states: &[ParameterBlockState],
        operator_geometry: &BlsWiggleOperatorGeometry,
        d_beta_u: &Array1<f64>,
        d_beta_v: &Array1<f64>,
        row_factor: Option<&Array1<f64>>,
    ) -> Result<Option<Arc<dyn gam_problem::HyperOperator>>, String> {
        let x_t_arc = operator_geometry.x_t.matrix();
        let x_ls_arc = operator_geometry.x_ls.matrix();
        let pt = x_t_arc.ncols();
        let pls = x_ls_arc.ncols();
        let program = BinomialLocationScaleWiggleRowProgram::from_parts(
            self,
            block_states,
            &operator_geometry.parts,
            4,
        )?;
        let pw = program.beta_w.len();
        let layout = GamlssBetaLayout::withwiggle(pt, pls, pw);
        let (u_t, u_ls, u_w) = layout.split_three(d_beta_u, "wiggle d2H operator u")?;
        let (v_t, v_ls, v_w) = layout.split_three(d_beta_v, "wiggle d2H operator v")?;
        let d_eta_t_u = fast_av(x_t_arc.as_ref(), &u_t);
        let d_eta_ls_u = fast_av(x_ls_arc.as_ref(), &u_ls);
        let d_eta_t_v = fast_av(x_t_arc.as_ref(), &v_t);
        let d_eta_ls_v = fast_av(x_ls_arc.as_ref(), &v_ls);
        let BinomialWiggleSecondDirectionalRows {
            coeff_tt,
            coeff_tl,
            coeff_ll,
            coeff_tw_b,
            coeff_tw_d,
            coeff_tw_dd,
            coeff_tw_d3,
            coeff_lw_b,
            coeff_lw_d,
            coeff_lw_dd,
            coeff_lw_d3,
            coeff_ww_bb,
            coeff_ww_bd,
            coeff_ww_bdd,
            coeff_ww_dd,
        } = program.second_directional_rows(
            &d_eta_t_u,
            &d_eta_ls_u,
            u_w.view(),
            &d_eta_t_v,
            &d_eta_ls_v,
            v_w.view(),
        )?;

        Ok(Some(Arc::new(RowCoeffOperator::from_directions(
            vec![pt, pls, pw],
            vec![
                (0, operator_geometry.x_t.clone()),
                (1, operator_geometry.x_ls.clone()),
                (2, operator_geometry.basis[0].clone()),
                (2, operator_geometry.basis[1].clone()),
                (2, operator_geometry.basis[2].clone()),
                (2, operator_geometry.basis[3].clone()),
            ],
            vec![
                (0, 0, coeff_tt),
                (0, 1, coeff_tl),
                (1, 1, coeff_ll),
                (0, 2, coeff_tw_b),
                (0, 3, coeff_tw_d),
                (0, 4, coeff_tw_dd),
                (0, 5, coeff_tw_d3),
                (1, 2, coeff_lw_b),
                (1, 3, coeff_lw_d),
                (1, 4, coeff_lw_dd),
                (1, 5, coeff_lw_d3),
                (2, 2, coeff_ww_bb),
                (2, 3, coeff_ww_bd),
                (2, 4, coeff_ww_bdd),
                (3, 3, coeff_ww_dd),
            ],
            self.y.len(),
        )
        .with_row_factor(row_factor))))
    }
}

#[cfg(test)]
mod test_support {
    use super::*;

    impl BinomialLocationScaleWiggleFamily {
        /// Build a turnkey wiggle block from a q-seed vector and knot settings.
        /// Returns both the block input and the generated knot vector.
        pub(crate) fn buildwiggle_block_input(
            q_seed: ArrayView1<'_, f64>,
            degree: usize,
            num_internal_knots: usize,
            penalty_order: usize,
            double_penalty: bool,
        ) -> Result<(ParameterBlockInput, Array1<f64>), String> {
            let knots =
                gam_terms::basis::initializewiggle_knots_from_seed(q_seed, degree, num_internal_knots)?;
            let block = crate::wiggle::buildwiggle_block_input_from_orders(
                q_seed,
                &knots,
                degree,
                &[penalty_order],
                double_penalty,
            )?;
            Ok((block, knots))
        }
    }
}
