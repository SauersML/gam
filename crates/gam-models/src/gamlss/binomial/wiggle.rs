// Real concern-organized submodule of the gamlss family stack.
// Cross-module items are re-exported flat through the parent (`gamlss.rs`),
// so `use super::*;` makes the sibling-concern symbols this module references
// resolve through the parent namespace.
use super::*;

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

/// Which outer scalar the canonical row program composes onto `q(β)`.
///
/// `Observed` composes the negative-log-likelihood derivative tower
/// `[0, φ', φ'', φ''', φ'''']`; because that IS the derivative stack of a
/// genuine scalar `φ∘q`, *every* jet channel of the composition — value,
/// gradient, Hessian, and the third/fourth channels read by the directional
/// lowerings — is an exact derivative of the observed penalized objective.
///
/// `ExpectedInformation` composes the *pseudo*-stack `[0, 0, f, f₁, f₂]`
/// (`f` = expected q-information, `f₁,f₂` its q-derivatives). Its **order-2**
/// channel `f·q_a·q_b` is exactly the Fisher information `M_ab = Σ f_i
/// (∇q_i)_a (∇q_i)_b`, which is what [`Self::order2_rows`] extracts. It is,
/// however, **NOT the second derivative of any scalar** — `M` has no `∂²q`
/// curvature term — so reading the next symmetric jet channel of this
/// composition to get `D_u M` injects a spurious `f·q_ab·(∇q·u)` term (the
/// `φ'` slot is zero only at the base point, not off it). That was the O(1)
/// analytic-vs-FD defect of gam#2353. The expected-information directional
/// derivatives must therefore be assembled by differentiating the bilinear
/// form directly ([`Self::expected_first_directional_rows`] /
/// [`Self::expected_second_directional_rows`]), and this variant is valid
/// ONLY for the order-2 build — the directional jet lowerings
/// ([`Self::first_directional_rows`]/[`Self::second_directional_rows`]) are
/// `Observed`-only by construction and do not accept it.
#[derive(Clone, Copy)]
pub(crate) enum BinomialWiggleRowOuter {
    Observed,
    ExpectedInformation,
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
        let (m1, m2, m3) = binomial_neglog_q_derivatives_dispatch(
            self.family.y[row],
            self.family.weights[row],
            q,
            self.core().mu[row],
            self.core().dmu_dq[row],
            self.core().d2mu_dq2[row],
            self.core().d3mu_dq3[row],
            &self.family.link_kind,
        );
        let m4 = if derivative_order >= 4 {
            binomial_neglog_q_fourth_derivative_dispatch(
                self.family.y[row],
                self.family.weights[row],
                q,
                self.core().mu[row],
                self.core().dmu_dq[row],
                self.core().d2mu_dq2[row],
                self.core().d3mu_dq3[row],
                &self.family.link_kind,
            )?
        } else {
            0.0
        };
        Ok([0.0, m1, m2, m3, m4])
    }

    #[inline]
    fn outer_stack(
        &self,
        row: usize,
        derivative_order: usize,
        outer: BinomialWiggleRowOuter,
    ) -> Result<[f64; 5], String> {
        match outer {
            BinomialWiggleRowOuter::Observed => self.objective_stack(row, derivative_order),
            BinomialWiggleRowOuter::ExpectedInformation => {
                let [information, first, second, ..] = binomial_expected_q_information(
                    self.family.weights[row],
                    self.core().q0[row] + self.etaw[row],
                    &self.family.link_kind,
                    self.core().mu[row],
                    self.core().dmu_dq[row],
                    self.core().d2mu_dq2[row],
                    self.core().d3mu_dq3[row],
                    false,
                )?;
                Ok([0.0, 0.0, information, first, second])
            }
        }
    }

    #[inline]
    fn eval_fixed<const K: usize, S: gam_math::jet_scalar::JetScalar<K>>(
        &self,
        row: usize,
        primaries: &[S; K],
        warp_stack: [f64; 5],
        terms: &[(usize, [f64; 5])],
        derivative_order: usize,
        outer: BinomialWiggleRowOuter,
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
        Ok(q.compose_unary(self.outer_stack(row, derivative_order, outer)?))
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
        outer: BinomialWiggleRowOuter,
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
            .eval_fixed(row, &primaries, warp, &probe_terms, 2, outer)?
            .into_channels()
            .2)
    }

    fn order2_rows(
        &self,
        outer: BinomialWiggleRowOuter,
    ) -> Result<BinomialWiggleOrder2Rows, String> {
        let n = self.family.y.len();
        let mut rows = BinomialWiggleOrder2Rows::zeros(
            n,
            self.basis_derivatives()[0].clone(),
            self.basis_derivatives()[1].clone(),
        );
        for row in 0..n {
            let h = self.order2_row(row, self.eta_t[row], self.eta_ls[row], outer)?;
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
    /// derivative `D H[u]`. This reads the *third* symmetric jet channel of a
    /// `φ∘q` composition, so it is exact ONLY for a genuine scalar outer —
    /// hence the hard-wired [`BinomialWiggleRowOuter::Observed`]. The expected
    /// Fisher information is not the Hessian of a scalar and must never be
    /// routed here (gam#2353); its directional derivative is assembled by
    /// [`Self::expected_first_directional_rows`].
    pub(super) fn first_directional_rows(
        &self,
        d_eta_t: &Array1<f64>,
        d_eta_ls: &Array1<f64>,
        u_w: ArrayView1<'_, f64>,
    ) -> Result<BinomialWiggleFirstDirectionalRows, String> {
        use gam_math::jet_scalar::OneSeed;
        let outer = BinomialWiggleRowOuter::Observed;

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
                .eval_fixed(row, &primaries, warp, &terms, 3, outer)?
                .contracted_third();
            rows.coeff_tt[row] = h[0][0];
            rows.coeff_tl[row] = h[0][1];
            rows.coeff_ll[row] = h[1][1];
            rows.coeff_tw_b[row] = h[0][3];
            rows.coeff_tw_d[row] = h[0][4];
            rows.coeff_tw_dd[row] = h[0][5];
            rows.coeff_lw_b[row] = h[1][3];
            rows.coeff_lw_d[row] = h[1][4];
            rows.coeff_lw_dd[row] = h[1][5];
            rows.coeff_ww_bb[row] = h[3][3];
            rows.coeff_ww_bd[row] = h[3][4];
        }
        Ok(rows)
    }

    /// Typed-probe lowering of the observed joint-Hessian second directional
    /// derivative `D² H[u, v]`. Reads the *fourth* symmetric jet channel of a
    /// `φ∘q` composition and is exact only for a genuine scalar outer — hence
    /// the hard-wired [`BinomialWiggleRowOuter::Observed`]. See the enum docs
    /// and [`Self::expected_second_directional_rows`] (gam#2353).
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
        let outer = BinomialWiggleRowOuter::Observed;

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
                .eval_fixed(row, &primaries, warp, &terms, 4, outer)?
                .contracted_fourth();
            rows.coeff_tt[row] = h[0][0];
            rows.coeff_tl[row] = h[0][1];
            rows.coeff_ll[row] = h[1][1];
            rows.coeff_tw_b[row] = h[0][4];
            rows.coeff_tw_d[row] = h[0][5];
            rows.coeff_tw_dd[row] = h[0][6];
            rows.coeff_tw_d3[row] = h[0][7];
            rows.coeff_lw_b[row] = h[1][4];
            rows.coeff_lw_d[row] = h[1][5];
            rows.coeff_lw_dd[row] = h[1][6];
            rows.coeff_lw_d3[row] = h[1][7];
            rows.coeff_ww_bb[row] = h[4][4];
            rows.coeff_ww_bd[row] = h[4][5];
            rows.coeff_ww_bdd[row] = h[4][6];
            rows.coeff_ww_dd[row] = h[5][5];
        }
        Ok(rows)
    }

    /// Exact directional derivative `D_u M` of the EXPECTED Fisher information
    /// for the 3-block binomial location-scale wiggle family.
    ///
    /// The expected information is the bilinear form
    ///
    ///   M_ab = sum_i f_i (∇q_i)_a (∇q_i)_b,     f_i = expected q-information,
    ///
    /// which — unlike the observed Hessian — has NO `∂²q` curvature term. It is
    /// therefore not the second derivative of any scalar, so its directional
    /// derivative cannot be taken as the next symmetric channel of a jet
    /// composition `φ∘q` with `φ''=f`, `φ'=0`: that identity injects a spurious
    /// `f·q_ab·(∇q·u)` term (the `φ'` slot is zero only at the base point, not
    /// off it), producing an O(1) analytic-vs-FD gap (gam#2353). Instead we
    /// differentiate the bilinear form directly,
    ///
    ///   D_u M_ab = f1 (∇q·u) g_a g_b + f (g_a^u g_b + g_a g_b^u),
    ///
    /// with `g = ∇q` and `g^u = D_u ∇q`. This is the wiggle generalization of
    /// the non-wiggle explicit formula (`expected_joint_information_directional_
    /// from_designs`): `q_t,q_ls` carry the full warp gradient `m·q0_t, m·q0_ls`
    /// and the wiggle block enters through `∂q/∂β_w[j] = B_j(q0)` with
    /// `D_u B_j = B'_j(q0)·(∇q0·u)`.
    pub(super) fn expected_first_directional_rows(
        &self,
        d_eta_t: &Array1<f64>,
        d_eta_ls: &Array1<f64>,
        u_w: ArrayView1<'_, f64>,
    ) -> Result<BinomialWiggleFirstDirectionalRows, String> {
        let n = self.family.y.len();
        assert_eq!(d_eta_t.len(), n);
        assert_eq!(d_eta_ls.len(), n);
        let mut rows = BinomialWiggleFirstDirectionalRows::zeros(n);
        for row in 0..n {
            let [f, f1, ..] = binomial_expected_q_information(
                self.family.weights[row],
                self.core().q0[row] + self.etaw[row],
                &self.family.link_kind,
                self.core().mu[row],
                self.core().dmu_dq[row],
                self.core().d2mu_dq2[row],
                self.core().d3mu_dq3[row],
                false,
            )?;
            // Row carries no expected information (weight 0 / saturated tail):
            // every coefficient below is a multiple of f or f1, so leave the
            // zero-initialized entries.
            if f == 0.0 && f1 == 0.0 {
                continue;
            }
            let q0g = nonwiggle_q_derivs(self.eta_t[row], self.core().sigma[row]);
            let ud = nonwiggle_q_directional(q0g, d_eta_t[row], d_eta_ls[row]);
            let warp = self.linear_basis_stack(row, self.beta_w.view(), Some(self.etaw[row]));
            let m = 1.0 + warp[1];
            let g2 = warp[2];
            let dir = self.linear_basis_stack(row, u_w, None);
            let s0_u = dir[0];
            let s1_u = dir[1];
            // Full warp gradient of q and its directional derivative along u.
            let q_t = m * q0g.q_t;
            let q_ls = m * q0g.q_ls;
            let delta_q0 = ud.delta_q;
            let delta_q = q_t * d_eta_t[row] + q_ls * d_eta_ls[row] + s0_u;
            let delta_m = g2 * delta_q0 + s1_u;
            let delta_q_t = delta_m * q0g.q_t + m * ud.delta_q_t;
            let delta_q_ls = delta_m * q0g.q_ls + m * ud.delta_q_ls;
            rows.coeff_tt[row] = f1 * delta_q * q_t * q_t + 2.0 * f * q_t * delta_q_t;
            rows.coeff_tl[row] =
                f1 * delta_q * q_t * q_ls + f * (delta_q_t * q_ls + q_t * delta_q_ls);
            rows.coeff_ll[row] = f1 * delta_q * q_ls * q_ls + 2.0 * f * q_ls * delta_q_ls;
            rows.coeff_tw_b[row] = f1 * delta_q * q_t + f * delta_q_t;
            rows.coeff_tw_d[row] = f * q_t * delta_q0;
            // coeff_tw_dd stays 0: the expected-info derivative has no B'' channel.
            rows.coeff_lw_b[row] = f1 * delta_q * q_ls + f * delta_q_ls;
            rows.coeff_lw_d[row] = f * q_ls * delta_q0;
            rows.coeff_ww_bb[row] = f1 * delta_q;
            rows.coeff_ww_bd[row] = f * delta_q0;
        }
        Ok(rows)
    }

    /// Exact second directional derivative `D_v D_u M` of the expected Fisher
    /// information (companion to [`Self::expected_first_directional_rows`]).
    ///
    /// Differentiating `D_u M_ab = f1 (∇q·u) g_a g_b + f(g_a^u g_b + g_a g_b^u)`
    /// once more along `v` gives
    ///
    ///   D_v D_u M_ab = f_uv g_a g_b
    ///                + f_u (g_a^v g_b + g_a g_b^v) + f_v (g_a^u g_b + g_a g_b^u)
    ///                + f (g_a^{uv} g_b + g_a^u g_b^v + g_a^v g_b^u + g_a g_b^{uv}),
    ///
    /// with `f_u = f1 (∇q·u)`, `f_uv = f2 (∇q·u)(∇q·v) + f1 D_v D_u q`, and the
    /// gradient/curvature directional derivatives assembled from the q0 warp
    /// geometry (`nonwiggle_q_derivs`/`nonwiggle_q_directional`) and the wiggle
    /// basis derivative stack. As in the first-order case the `∂²q` symmetric
    /// term never appears (gam#2353).
    pub(super) fn expected_second_directional_rows(
        &self,
        d_eta_t_u: &Array1<f64>,
        d_eta_ls_u: &Array1<f64>,
        u_w: ArrayView1<'_, f64>,
        d_eta_t_v: &Array1<f64>,
        d_eta_ls_v: &Array1<f64>,
        v_w: ArrayView1<'_, f64>,
    ) -> Result<BinomialWiggleSecondDirectionalRows, String> {
        let n = self.family.y.len();
        assert_eq!(d_eta_t_u.len(), n);
        assert_eq!(d_eta_ls_u.len(), n);
        assert_eq!(d_eta_t_v.len(), n);
        assert_eq!(d_eta_ls_v.len(), n);
        let mut rows = BinomialWiggleSecondDirectionalRows::zeros(n);
        for row in 0..n {
            let [f, f1, f2, ..] = binomial_expected_q_information(
                self.family.weights[row],
                self.core().q0[row] + self.etaw[row],
                &self.family.link_kind,
                self.core().mu[row],
                self.core().dmu_dq[row],
                self.core().d2mu_dq2[row],
                self.core().d3mu_dq3[row],
                false,
            )?;
            if f == 0.0 && f1 == 0.0 && f2 == 0.0 {
                continue;
            }
            let q0g = nonwiggle_q_derivs(self.eta_t[row], self.core().sigma[row]);
            let ud = nonwiggle_q_directional(q0g, d_eta_t_u[row], d_eta_ls_u[row]);
            let vd = nonwiggle_q_directional(q0g, d_eta_t_v[row], d_eta_ls_v[row]);
            let warp = self.linear_basis_stack(row, self.beta_w.view(), Some(self.etaw[row]));
            let m = 1.0 + warp[1];
            let g2 = warp[2];
            let g3 = warp[3];
            let du = self.linear_basis_stack(row, u_w, None);
            let dv = self.linear_basis_stack(row, v_w, None);
            let q_t = m * q0g.q_t;
            let q_ls = m * q0g.q_ls;
            let dq0u = ud.delta_q;
            let dq0v = vd.delta_q;
            // Second directional derivative of q0: D_v D_u q0 = (D_v q0_t) u_et
            // + (D_v q0_ls) u_el.
            let dq0uv = vd.delta_q_t * d_eta_t_u[row] + vd.delta_q_ls * d_eta_ls_u[row];
            let dm_u = g2 * dq0u + du[1];
            let dm_v = g2 * dq0v + dv[1];
            let dqu = q_t * d_eta_t_u[row] + q_ls * d_eta_ls_u[row] + du[0];
            let dqv = q_t * d_eta_t_v[row] + q_ls * d_eta_ls_v[row] + dv[0];
            // D_v D_u q through the warp: D_v(dm_u)·q0-part is folded via dm_v
            // acting on the u-direction q0 gradient.
            let dquv = dm_v * (q0g.q_t * d_eta_t_u[row] + q0g.q_ls * d_eta_ls_u[row])
                + m * dq0uv
                + du[1] * dq0v;
            // Gradient directional derivatives g^u, g^v (t and ls components).
            let gu_t = dm_u * q0g.q_t + m * ud.delta_q_t;
            let gu_ls = dm_u * q0g.q_ls + m * ud.delta_q_ls;
            let gv_t = dm_v * q0g.q_t + m * vd.delta_q_t;
            let gv_ls = dm_v * q0g.q_ls + m * vd.delta_q_ls;
            // Second directional derivative of the warp slope m and of the q0
            // gradient (third-order q0 geometry).
            let dmu_v = g3 * dq0u * dq0v + g2 * dq0uv + du[2] * dq0v + dv[2] * dq0u;
            let dtu_v = q0g.q_tl_ls * d_eta_ls_u[row] * d_eta_ls_v[row];
            let dlsu_v = q0g.q_tl_ls
                * (d_eta_t_u[row] * d_eta_ls_v[row] + d_eta_ls_u[row] * d_eta_t_v[row])
                + q0g.q_ll_ls * d_eta_ls_u[row] * d_eta_ls_v[row];
            let guv_t = dmu_v * q0g.q_t + dm_u * vd.delta_q_t + dm_v * ud.delta_q_t + m * dtu_v;
            let guv_ls =
                dmu_v * q0g.q_ls + dm_u * vd.delta_q_ls + dm_v * ud.delta_q_ls + m * dlsu_v;
            let fu = f1 * dqu;
            let fv = f1 * dqv;
            let fuv = f2 * dqu * dqv + f1 * dquv;
            rows.coeff_tt[row] = fuv * q_t * q_t
                + 2.0 * fu * gv_t * q_t
                + 2.0 * fv * gu_t * q_t
                + f * (2.0 * guv_t * q_t + 2.0 * gu_t * gv_t);
            rows.coeff_tl[row] = fuv * q_t * q_ls
                + fu * (gv_t * q_ls + q_t * gv_ls)
                + fv * (gu_t * q_ls + q_t * gu_ls)
                + f * (guv_t * q_ls + gu_t * gv_ls + gv_t * gu_ls + q_t * guv_ls);
            rows.coeff_ll[row] = fuv * q_ls * q_ls
                + 2.0 * fu * gv_ls * q_ls
                + 2.0 * fv * gu_ls * q_ls
                + f * (2.0 * guv_ls * q_ls + 2.0 * gu_ls * gv_ls);
            rows.coeff_tw_b[row] = fuv * q_t + fu * gv_t + fv * gu_t + f * guv_t;
            rows.coeff_tw_d[row] = fu * q_t * dq0v
                + fv * q_t * dq0u
                + f * (gu_t * dq0v + gv_t * dq0u + q_t * dq0uv);
            rows.coeff_tw_dd[row] = f * q_t * dq0u * dq0v;
            // coeff_tw_d3 stays 0.
            rows.coeff_lw_b[row] = fuv * q_ls + fu * gv_ls + fv * gu_ls + f * guv_ls;
            rows.coeff_lw_d[row] = fu * q_ls * dq0v
                + fv * q_ls * dq0u
                + f * (gu_ls * dq0v + gv_ls * dq0u + q_ls * dq0uv);
            rows.coeff_lw_dd[row] = f * q_ls * dq0u * dq0v;
            // coeff_lw_d3 stays 0.
            rows.coeff_ww_bb[row] = fuv;
            rows.coeff_ww_bd[row] = fu * dq0v + fv * dq0u + f * dq0uv;
            rows.coeff_ww_bdd[row] = f * dq0u * dq0v;
            rows.coeff_ww_dd[row] = 2.0 * f * dq0u * dq0v;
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

    pub(crate) fn wiggle_basiswith_options(
        &self,
        q0: ArrayView1<'_, f64>,
        basis_options: BasisOptions,
    ) -> Result<Array2<f64>, String> {
        monotone_wiggle_basis_with_derivative_order(
            q0,
            &self.wiggle_knots,
            self.wiggle_degree,
            basis_options.derivative_order,
        )
    }

    pub(crate) fn wiggle_design(&self, q0: ArrayView1<'_, f64>) -> Result<Array2<f64>, String> {
        self.wiggle_basiswith_options(q0, BasisOptions::value())
    }

    pub(crate) fn wiggle_dq_dq0(
        &self,
        q0: ArrayView1<'_, f64>,
        beta_link_wiggle: ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, String> {
        let d_constrained = self.wiggle_basiswith_options(q0, BasisOptions::first_derivative())?;
        if d_constrained.ncols() != beta_link_wiggle.len() {
            return Err(GamlssError::DimensionMismatch {
                reason: format!(
                    "wiggle derivative col mismatch: got {}, expected {}",
                    d_constrained.ncols(),
                    beta_link_wiggle.len()
                ),
            }
            .into());
        }
        Ok(d_constrained.dot(&beta_link_wiggle) + 1.0)
    }

    pub(crate) fn wiggle_d2q_dq02(
        &self,
        q0: ArrayView1<'_, f64>,
        beta_link_wiggle: ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, String> {
        let d2_constrained =
            self.wiggle_basiswith_options(q0, BasisOptions::second_derivative())?;
        if d2_constrained.ncols() != beta_link_wiggle.len() {
            return Err(GamlssError::DimensionMismatch {
                reason: format!(
                    "wiggle second-derivative col mismatch: got {}, expected {}",
                    d2_constrained.ncols(),
                    beta_link_wiggle.len()
                ),
            }
            .into());
        }
        Ok(d2_constrained.dot(&beta_link_wiggle))
    }

    pub(crate) fn wiggle_d3q_dq03(
        &self,
        q0: ArrayView1<'_, f64>,
        beta_link_wiggle: ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, String> {
        let d3_constrained = self.wiggle_d3basis_constrained(q0)?;
        if d3_constrained.ncols() != beta_link_wiggle.len() {
            return Err(GamlssError::DimensionMismatch {
                reason: format!(
                    "wiggle third-derivative col mismatch: got {}, expected {}",
                    d3_constrained.ncols(),
                    beta_link_wiggle.len()
                ),
            }
            .into());
        }
        Ok(d3_constrained.dot(&beta_link_wiggle))
    }

    pub(crate) fn wiggle_d3basis_constrained(
        &self,
        q0: ArrayView1<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        monotone_wiggle_basis_with_derivative_order(q0, &self.wiggle_knots, self.wiggle_degree, 3)
    }

    pub(crate) fn wiggle_d4q_dq04(
        &self,
        q0: ArrayView1<'_, f64>,
        beta_link_wiggle: ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, String> {
        let d4 = monotone_wiggle_basis_with_derivative_order(
            q0,
            &self.wiggle_knots,
            self.wiggle_degree,
            4,
        )?;
        if d4.ncols() != beta_link_wiggle.len() {
            return Err(GamlssError::DimensionMismatch {
                reason: format!(
                    "wiggle fourth-derivative col mismatch: got {}, expected {}",
                    d4.ncols(),
                    beta_link_wiggle.len()
                ),
            }
            .into());
        }
        Ok(d4.dot(&beta_link_wiggle))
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
        if self
            .exact_newton_joint_psi_direction(
                block_states,
                derivative_blocks,
                psi_index,
                x_t,
                x_ls,
                &self.policy,
            )?
            .is_none()
        {
            return Ok(None);
        }
        let n = self.y.len();
        let eta_t = &block_states[Self::BLOCK_T].eta;
        let eta_ls = &block_states[Self::BLOCK_LOG_SIGMA].eta;
        let etaw = &block_states[Self::BLOCK_WIGGLE].eta;
        let betaw = &block_states[Self::BLOCK_WIGGLE].beta;
        let core = binomial_location_scale_core(
            &self.y,
            &self.weights,
            eta_t,
            eta_ls,
            Some(etaw),
            &self.link_kind,
        )?;
        let base_core = binomial_location_scale_core(
            &self.y,
            &self.weights,
            eta_t,
            eta_ls,
            None,
            &self.link_kind,
        )?;
        let b0 = self.wiggle_design(base_core.q0.view())?;
        let d0 =
            self.wiggle_basiswith_options(base_core.q0.view(), BasisOptions::first_derivative())?;
        let dd0 =
            self.wiggle_basiswith_options(base_core.q0.view(), BasisOptions::second_derivative())?;
        let d3q = self.wiggle_d3q_dq03(base_core.q0.view(), betaw.view())?;
        let m = d0.dot(betaw) + 1.0;
        let g2 = self.wiggle_d2q_dq02(base_core.q0.view(), betaw.view())?;
        let g3 = d3q;
        let (sigma, ..) = exp_sigma_derivs_up_to_third(eta_ls.view());

        let pt = x_t.ncols();
        let pls = x_ls.ncols();
        let pw = b0.ncols();
        let total = pt + pls + pw;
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
        let (z_t_psi, z_ls_psi) = (&dir_a.z_primary_psi, &dir_a.z_ls_psi);
        let mut objective_psi = 0.0;

        let mut score_t_xa = Array1::<f64>::zeros(n);
        let mut score_t_x = Array1::<f64>::zeros(n);
        let mut score_ls_xa = Array1::<f64>::zeros(n);
        let mut score_ls_x = Array1::<f64>::zeros(n);
        let mut score_w_b = Array1::<f64>::zeros(n);
        let mut score_w_d1 = Array1::<f64>::zeros(n);

        let mut coeff_tt_w = Array1::<f64>::zeros(n);
        let mut coeff_tt_d = Array1::<f64>::zeros(n);
        let mut coeff_tl_w = Array1::<f64>::zeros(n);
        let mut coeff_tl_d = Array1::<f64>::zeros(n);
        let mut coeff_ll_w = Array1::<f64>::zeros(n);
        let mut coeff_ll_d = Array1::<f64>::zeros(n);
        let mut coeff_tw_b_w = Array1::<f64>::zeros(n);
        let mut coeff_tw_b_d = Array1::<f64>::zeros(n);
        let mut coeff_tw_d1_w = Array1::<f64>::zeros(n);
        let mut coeff_tw_d1_d = Array1::<f64>::zeros(n);
        let mut coeff_tw_d2_d = Array1::<f64>::zeros(n);
        let mut coeff_lw_b_w = Array1::<f64>::zeros(n);
        let mut coeff_lw_b_d = Array1::<f64>::zeros(n);
        let mut coeff_lw_d1_w = Array1::<f64>::zeros(n);
        let mut coeff_lw_d1_d = Array1::<f64>::zeros(n);
        let mut coeff_lw_d2_d = Array1::<f64>::zeros(n);
        let mut coeff_ww_bb = Array1::<f64>::zeros(n);
        let mut coeff_ww_db = Array1::<f64>::zeros(n);

        // Exact likelihood-only joint psi terms for the probit wiggle family.
        //
        // This helper is intentionally the same generic rowwise kernel as the
        // non-wiggle family. The only difference is the location-side row:
        //
        //   gamma = [beta_t; betaw],
        //   delta = beta_ls,
        //   z_r   = [x_{t,r}; B_r(q0)],
        //   x_r   = x_{ls,r},
        //   a_r   = z_r^T gamma,
        //   ell_r = x_r^T delta,
        //   q_r   = -a_r * exp(-ell_r).
        //
        // In this wiggle family we realize the same kernel through the chain
        //
        //   q = q0 + betaw^T B(q0),
        //   q0 = -eta_t * exp(-eta_ls),
        //   m  = dq/dq0   = 1 + betaw^T B'(q0),
        //   g2 = d²q/dq0² = betaw^T B''(q0),
        //   g3 = d³q/dq0³ = betaw^T B'''(q0).
        //
        // For a realized hyperdirection psi_a:
        //
        //   h_a     = q_{psi_a},
        //   c_a     = q_{beta psi_a},
        //   R_a     = q_{beta beta psi_a},
        //
        // and the generic scalar-loss identities are
        //
        //   D_a            = sum_r r_r h_{r,a},
        //   D_{beta a}     = sum_r [ w_r h_{r,a} b_r + r_r c_{r,a} ],
        //   D_{beta beta a}
        //                  = sum_r [ nu_r h_{r,a} b_r b_r^T
        //                              + w_r(c_{r,a} b_r^T + b_r c_{r,a}^T + h_{r,a} Q_r)
        //                              + r_r R_{r,a} ].
        //
        // Generic exact-joint code adds all realized penalty motion S_a after
        // the fact, so this family hook must stay likelihood-only.
        //
        // The rowwise objects below are the wiggle specialization of the same
        // q_r = -a_r exp(-ell_r) kernel. All wiggle-specific complexity is
        // localized to the realized row B_r(q0) and its q0-derivatives.
        for row in 0..n {
            let q0 = base_core.q0[row];
            let q = q0 + etaw[row];
            let q0_geom = nonwiggle_q_derivs(eta_t[row], sigma[row]);
            let r_sigma = 1.0 / sigma[row];
            let q0_a = -r_sigma * z_t_psi[row] - q0 * z_ls_psi[row];
            let q0_t_a = q0_geom.q_tl * z_ls_psi[row];
            let q0_ls_a = q0_geom.q_tl * z_t_psi[row] + q0_geom.q_ll * z_ls_psi[row];
            let q0_tl_a = q0_geom.q_tl_ls * z_ls_psi[row];
            let q0_ll_a = q0_geom.q_tl_ls * z_t_psi[row] + q0_geom.q_ll_ls * z_ls_psi[row];

            let q_t = m[row] * q0_geom.q_t;
            let q_ls = m[row] * q0_geom.q_ls;
            let q_tt = g2[row] * q0_geom.q_t * q0_geom.q_t;
            let q_tl = g2[row] * q0_geom.q_t * q0_geom.q_ls + m[row] * q0_geom.q_tl;
            let q_ll = g2[row] * q0_geom.q_ls * q0_geom.q_ls + m[row] * q0_geom.q_ll;
            let q_t_a = g2[row] * q0_a * q0_geom.q_t + m[row] * q0_t_a;
            let q_ls_a = g2[row] * q0_a * q0_geom.q_ls + m[row] * q0_ls_a;
            let q_tt_a =
                g3[row] * q0_a * q0_geom.q_t * q0_geom.q_t + g2[row] * (2.0 * q0_geom.q_t * q0_t_a);
            let q_tl_a = g3[row] * q0_a * q0_geom.q_t * q0_geom.q_ls
                + g2[row] * (q0_t_a * q0_geom.q_ls + q0_geom.q_t * q0_ls_a + q0_a * q0_geom.q_tl)
                + m[row] * q0_tl_a;
            let q_ll_a = g3[row] * q0_a * q0_geom.q_ls * q0_geom.q_ls
                + g2[row] * (2.0 * q0_geom.q_ls * q0_ls_a + q0_a * q0_geom.q_ll)
                + m[row] * q0_ll_a;

            let (loss_1, loss_2, loss_3) = binomial_neglog_q_derivatives_dispatch(
                self.y[row],
                self.weights[row],
                q,
                core.mu[row],
                core.dmu_dq[row],
                core.d2mu_dq2[row],
                core.d3mu_dq3[row],
                &self.link_kind,
            );
            let alpha = m[row] * q0_a;
            objective_psi += loss_1 * alpha;

            score_t_xa[row] = loss_1 * q_t;
            score_t_x[row] = loss_2 * alpha * q_t + loss_1 * q_t_a;
            score_ls_xa[row] = loss_1 * q_ls;
            score_ls_x[row] = loss_2 * alpha * q_ls + loss_1 * q_ls_a;
            score_w_b[row] = loss_2 * alpha;
            score_w_d1[row] = loss_1 * q0_a;

            coeff_tt_w[row] = loss_2 * q_t * q_t + loss_1 * q_tt;
            coeff_tt_d[row] = loss_3 * alpha * q_t * q_t
                + 2.0 * loss_2 * q_t * q_t_a
                + loss_2 * alpha * q_tt
                + loss_1 * q_tt_a;
            coeff_tl_w[row] = loss_2 * q_t * q_ls + loss_1 * q_tl;
            coeff_tl_d[row] = loss_3 * alpha * q_t * q_ls
                + loss_2 * (q_t_a * q_ls + q_t * q_ls_a)
                + loss_2 * alpha * q_tl
                + loss_1 * q_tl_a;
            coeff_ll_w[row] = loss_2 * q_ls * q_ls + loss_1 * q_ll;
            coeff_ll_d[row] = loss_3 * alpha * q_ls * q_ls
                + 2.0 * loss_2 * q_ls * q_ls_a
                + loss_2 * alpha * q_ll
                + loss_1 * q_ll_a;

            coeff_tw_b_w[row] = loss_2 * q_t;
            coeff_tw_b_d[row] = loss_3 * alpha * q_t + loss_2 * q_t_a;
            coeff_tw_d1_w[row] = loss_1 * q0_geom.q_t;
            coeff_tw_d1_d[row] = loss_2 * (q_t * q0_a + alpha * q0_geom.q_t) + loss_1 * q0_t_a;
            coeff_tw_d2_d[row] = loss_1 * q0_a * q0_geom.q_t;

            coeff_lw_b_w[row] = loss_2 * q_ls;
            coeff_lw_b_d[row] = loss_3 * alpha * q_ls + loss_2 * q_ls_a;
            coeff_lw_d1_w[row] = loss_1 * q0_geom.q_ls;
            coeff_lw_d1_d[row] = loss_2 * (q_ls * q0_a + alpha * q0_geom.q_ls) + loss_1 * q0_ls_a;
            coeff_lw_d2_d[row] = loss_1 * q0_a * q0_geom.q_ls;

            coeff_ww_bb[row] = loss_3 * alpha;
            coeff_ww_db[row] = loss_2 * q0_a;
        }
        let x_t_map = dir_a.x_primary_psi.as_linear_map_ref();
        let x_ls_map = dir_a.x_ls_psi.as_linear_map_ref();
        let score_t = x_t_map.transpose_mul(score_t_xa.view()) + fast_atv(x_t, &score_t_x);
        let score_ls = x_ls_map.transpose_mul(score_ls_xa.view()) + fast_atv(x_ls, &score_ls_x);
        let score_w = fast_atv(&b0, &score_w_b) + fast_atv(&d0, &score_w_d1);
        let mut score_psi = Array1::<f64>::zeros(total);
        score_psi.slice_mut(s![0..pt]).assign(&score_t);
        score_psi.slice_mut(s![pt..pt + pls]).assign(&score_ls);
        score_psi.slice_mut(s![pt + pls..total]).assign(&score_w);

        let x_t_action_opt = dir_a.x_primary_psi.cloned_first_action();
        let x_ls_action_opt = dir_a.x_ls_psi.cloned_first_action();
        if x_t_action_opt.is_some() || x_ls_action_opt.is_some() {
            let basis_arc = Arc::new(b0.clone());
            let basis_d1_arc = Arc::new(d0.clone());
            let basis_d2_arc = Arc::new(dd0.clone());
            let zeros = Array1::<f64>::zeros(n);
            let operator = CustomFamilyJointPsiOperator::new(
                total,
                vec![
                    CustomFamilyJointDesignChannel::new(
                        0..pt,
                        shared_dense_arc(x_t),
                        x_t_action_opt,
                    ),
                    CustomFamilyJointDesignChannel::new(
                        pt..pt + pls,
                        shared_dense_arc(x_ls),
                        x_ls_action_opt,
                    ),
                    CustomFamilyJointDesignChannel::new(
                        pt + pls..total,
                        Arc::clone(&basis_arc),
                        None,
                    ),
                    CustomFamilyJointDesignChannel::new(
                        pt + pls..total,
                        Arc::clone(&basis_d1_arc),
                        None,
                    ),
                    CustomFamilyJointDesignChannel::new(
                        pt + pls..total,
                        Arc::clone(&basis_d2_arc),
                        None,
                    ),
                ],
                vec![
                    CustomFamilyJointDesignPairContribution::new(
                        0,
                        0,
                        coeff_tt_w.clone(),
                        coeff_tt_d.clone(),
                    ),
                    CustomFamilyJointDesignPairContribution::new(
                        0,
                        1,
                        coeff_tl_w.clone(),
                        coeff_tl_d.clone(),
                    ),
                    CustomFamilyJointDesignPairContribution::new(
                        1,
                        0,
                        coeff_tl_w.clone(),
                        coeff_tl_d.clone(),
                    ),
                    CustomFamilyJointDesignPairContribution::new(
                        1,
                        1,
                        coeff_ll_w.clone(),
                        coeff_ll_d.clone(),
                    ),
                    CustomFamilyJointDesignPairContribution::new(
                        0,
                        2,
                        coeff_tw_b_w.clone(),
                        coeff_tw_b_d.clone(),
                    ),
                    CustomFamilyJointDesignPairContribution::new(
                        2,
                        0,
                        coeff_tw_b_w.clone(),
                        coeff_tw_b_d.clone(),
                    ),
                    CustomFamilyJointDesignPairContribution::new(
                        0,
                        3,
                        coeff_tw_d1_w.clone(),
                        coeff_tw_d1_d.clone(),
                    ),
                    CustomFamilyJointDesignPairContribution::new(
                        3,
                        0,
                        coeff_tw_d1_w.clone(),
                        coeff_tw_d1_d.clone(),
                    ),
                    CustomFamilyJointDesignPairContribution::new(
                        0,
                        4,
                        zeros.clone(),
                        coeff_tw_d2_d.clone(),
                    ),
                    CustomFamilyJointDesignPairContribution::new(
                        4,
                        0,
                        zeros.clone(),
                        coeff_tw_d2_d.clone(),
                    ),
                    CustomFamilyJointDesignPairContribution::new(
                        1,
                        2,
                        coeff_lw_b_w.clone(),
                        coeff_lw_b_d.clone(),
                    ),
                    CustomFamilyJointDesignPairContribution::new(
                        2,
                        1,
                        coeff_lw_b_w.clone(),
                        coeff_lw_b_d.clone(),
                    ),
                    CustomFamilyJointDesignPairContribution::new(
                        1,
                        3,
                        coeff_lw_d1_w.clone(),
                        coeff_lw_d1_d.clone(),
                    ),
                    CustomFamilyJointDesignPairContribution::new(
                        3,
                        1,
                        coeff_lw_d1_w.clone(),
                        coeff_lw_d1_d.clone(),
                    ),
                    CustomFamilyJointDesignPairContribution::new(
                        1,
                        4,
                        zeros.clone(),
                        coeff_lw_d2_d.clone(),
                    ),
                    CustomFamilyJointDesignPairContribution::new(
                        4,
                        1,
                        zeros.clone(),
                        coeff_lw_d2_d.clone(),
                    ),
                    CustomFamilyJointDesignPairContribution::new(
                        2,
                        2,
                        zeros.clone(),
                        coeff_ww_bb.clone(),
                    ),
                    CustomFamilyJointDesignPairContribution::new(
                        3,
                        2,
                        zeros.clone(),
                        coeff_ww_db.clone(),
                    ),
                    CustomFamilyJointDesignPairContribution::new(2, 3, zeros, coeff_ww_db.clone()),
                ],
            );
            return Ok(Some(gam_problem::ExactNewtonJointPsiTerms {
                objective_psi,
                score_psi,
                hessian_psi: Array2::zeros((0, 0)),
                hessian_psi_operator: Some(std::sync::Arc::new(operator)),
            }));
        }
        let h_tt_block = weighted_crossprod_psi_maps(
            x_t_map,
            coeff_tt_w.view(),
            CustomFamilyPsiLinearMapRef::Dense(x_t),
        ).map_err(|error| error.to_string())? + &weighted_crossprod_psi_maps(
            CustomFamilyPsiLinearMapRef::Dense(x_t),
            coeff_tt_w.view(),
            x_t_map,
        ).map_err(|error| error.to_string())? + &xt_diag_x_dense(x_t, &coeff_tt_d)?;
        let h_tl_block = weighted_crossprod_psi_maps(
            x_t_map,
            coeff_tl_w.view(),
            CustomFamilyPsiLinearMapRef::Dense(x_ls),
        ).map_err(|error| error.to_string())? + &weighted_crossprod_psi_maps(
            CustomFamilyPsiLinearMapRef::Dense(x_t),
            coeff_tl_w.view(),
            x_ls_map,
        ).map_err(|error| error.to_string())? + &xt_diag_y_dense(x_t, &coeff_tl_d, x_ls)?;
        let h_ll_block = weighted_crossprod_psi_maps(
            x_ls_map,
            coeff_ll_w.view(),
            CustomFamilyPsiLinearMapRef::Dense(x_ls),
        ).map_err(|error| error.to_string())? + &weighted_crossprod_psi_maps(
            CustomFamilyPsiLinearMapRef::Dense(x_ls),
            coeff_ll_w.view(),
            x_ls_map,
        ).map_err(|error| error.to_string())? + &xt_diag_x_dense(x_ls, &coeff_ll_d)?;
        let h_tw = weighted_crossprod_psi_maps(
            x_t_map,
            coeff_tw_b_w.view(),
            CustomFamilyPsiLinearMapRef::Dense(&b0),
        ).map_err(|error| error.to_string())? + &xt_diag_y_dense(x_t, &coeff_tw_b_d, &b0)?
            + &weighted_crossprod_psi_maps(
                x_t_map,
                coeff_tw_d1_w.view(),
                CustomFamilyPsiLinearMapRef::Dense(&d0),
            ).map_err(|error| error.to_string())?
            + &xt_diag_y_dense(x_t, &coeff_tw_d1_d, &d0)?
            + &xt_diag_y_dense(x_t, &coeff_tw_d2_d, &dd0)?;
        let h_lw = weighted_crossprod_psi_maps(
            x_ls_map,
            coeff_lw_b_w.view(),
            CustomFamilyPsiLinearMapRef::Dense(&b0),
        ).map_err(|error| error.to_string())? + &xt_diag_y_dense(x_ls, &coeff_lw_b_d, &b0)?
            + &weighted_crossprod_psi_maps(
                x_ls_map,
                coeff_lw_d1_w.view(),
                CustomFamilyPsiLinearMapRef::Dense(&d0),
            ).map_err(|error| error.to_string())?
            + &xt_diag_y_dense(x_ls, &coeff_lw_d1_d, &d0)?
            + &xt_diag_y_dense(x_ls, &coeff_lw_d2_d, &dd0)?;
        let a_ww = xt_diag_y_dense(&d0, &coeff_ww_db, &b0)?;
        let h_ww = xt_diag_x_dense(&b0, &coeff_ww_bb)? + &a_ww + a_ww.t();

        let mut hessian_psi = Array2::<f64>::zeros((total, total));
        hessian_psi.slice_mut(s![0..pt, 0..pt]).assign(&h_tt_block);
        hessian_psi
            .slice_mut(s![0..pt, pt..pt + pls])
            .assign(&h_tl_block);
        hessian_psi
            .slice_mut(s![pt..pt + pls, pt..pt + pls])
            .assign(&h_ll_block);
        hessian_psi
            .slice_mut(s![0..pt, pt + pls..total])
            .assign(&h_tw);
        hessian_psi
            .slice_mut(s![pt..pt + pls, pt + pls..total])
            .assign(&h_lw);
        hessian_psi
            .slice_mut(s![pt + pls..total, pt + pls..total])
            .assign(&h_ww);
        mirror_upper_to_lower(&mut hessian_psi);

        Ok(Some(gam_problem::ExactNewtonJointPsiTerms {
            objective_psi,
            score_psi,
            hessian_psi,
            hessian_psi_operator: None,
        }))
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
        validate_block_count::<GamlssError>(
            "BinomialLocationScaleWiggleFamily",
            3,
            block_states.len(),
        )?;
        if derivative_blocks.len() != 3 {
            return Err(GamlssError::DimensionMismatch { reason: format!(
                "BinomialLocationScaleWiggleFamily joint psi second-order terms expect 3 derivative block lists, got {}",
                derivative_blocks.len()
            ) }.into());
        }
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
        let n = self.y.len();
        let eta_t = &block_states[Self::BLOCK_T].eta;
        let eta_ls = &block_states[Self::BLOCK_LOG_SIGMA].eta;
        let etaw = &block_states[Self::BLOCK_WIGGLE].eta;
        let betaw = &block_states[Self::BLOCK_WIGGLE].beta;
        let core = binomial_location_scale_core(
            &self.y,
            &self.weights,
            eta_t,
            eta_ls,
            Some(etaw),
            &self.link_kind,
        )?;
        let base_core = binomial_location_scale_core(
            &self.y,
            &self.weights,
            eta_t,
            eta_ls,
            None,
            &self.link_kind,
        )?;
        let b0 = self.wiggle_design(base_core.q0.view())?;
        let d0 =
            self.wiggle_basiswith_options(base_core.q0.view(), BasisOptions::first_derivative())?;
        let dd0 =
            self.wiggle_basiswith_options(base_core.q0.view(), BasisOptions::second_derivative())?;
        let d3_basis = self.wiggle_d3basis_constrained(base_core.q0.view())?;
        let d3q = self.wiggle_d3q_dq03(base_core.q0.view(), betaw.view())?;
        let d4q = self.wiggle_d4q_dq04(base_core.q0.view(), betaw.view())?;
        if b0.ncols() != betaw.len()
            || d0.ncols() != betaw.len()
            || dd0.ncols() != betaw.len()
            || d3_basis.ncols() != betaw.len()
        {
            return Err(GamlssError::DimensionMismatch { reason: format!(
                "wiggle derivative/beta mismatch in joint psi psi terms: B={} B'={} B''={} B'''={} betaw={}",
                b0.ncols(),
                d0.ncols(),
                dd0.ncols(),
                d3_basis.ncols(),
                betaw.len()
            ) }.into());
        }
        let m = d0.dot(betaw) + 1.0;
        let g2 = dd0.dot(betaw);
        let g3 = d3q;
        let g4 = d4q;
        let (sigma, ds, d2s, d3s) = exp_sigma_derivs_up_to_third(eta_ls.view());

        let pt = x_t.ncols();
        let pls = x_ls.ncols();
        let pw = b0.ncols();
        let total = pt + pls + pw;
        let x_t_a_map = dir_a.x_primary_psi.as_linear_map_ref();
        let x_t_b_map = dir_b.x_primary_psi.as_linear_map_ref();
        let x_ls_a_map = dir_a.x_ls_psi.as_linear_map_ref();
        let x_ls_b_map = dir_b.x_ls_psi.as_linear_map_ref();
        let x_t_ab_map = second_psi_linear_map(
            second_drifts.x_primary_ab_action.as_ref(),
            second_drifts.x_primary_ab.as_ref(),
            n,
            pt,
        );
        let x_ls_ab_map = second_psi_linear_map(
            second_drifts.x_ls_ab_action.as_ref(),
            second_drifts.x_ls_ab.as_ref(),
            n,
            pls,
        );
        let mut objective_psi_psi = 0.0;
        let mut score_psi_psi = Array1::<f64>::zeros(total);
        let mut hessian_psi_psi = Array2::<f64>::zeros((total, total));

        // Likelihood-only exact psi/psi terms for the wiggle family.
        //
        // This is the same generic second-order kernel as the non-wiggle path,
        // still over the flattened coefficients beta = [beta_t; beta_ls; betaw].
        // The family provides only the likelihood-side fixed-beta objects
        //
        //   D_ab, D_{beta ab}, D_{beta beta ab},
        //
        // while generic exact-joint code in custom_family.rs adds all realized
        // penalty motion S_ab.
        //
        // Using the generic rowwise notation
        //
        //   h_a   = q_{psi_a},      h_b   = q_{psi_b},
        //   h_ab  = q_{psi_a psi_b},
        //   c_a   = q_{beta psi_a}, c_b   = q_{beta psi_b},
        //   c_ab  = q_{beta psi_a psi_b},
        //   R_a   = q_{beta beta psi_a},
        //   R_b   = q_{beta beta psi_b},
        //   R_ab  = q_{beta beta psi_a psi_b},
        //
        // the exact scalar-loss kernel is
        //
        //   D_ab
        //   = sum_r [ w_r h_{r,a} h_{r,b} + r_r h_{r,ab} ],
        //
        //   D_{beta ab}
        //   = sum_r [
        //       r_r c_{r,ab}
        //       + w_r h_{r,b} c_{r,a}
        //       + w_r h_{r,a} c_{r,b}
        //       + (w_r h_{r,ab} + nu_r h_{r,a} h_{r,b}) b_r
        //     ],
        //
        //   D_{beta beta ab}
        //   = sum_r [
        //       r_r R_{r,ab}
        //       + w_r h_{r,b} R_{r,a}
        //       + w_r h_{r,a} R_{r,b}
        //       + w_r(c_{r,ab} b_r^T + b_r c_{r,ab}^T
        //             + c_{r,a} c_{r,b}^T + c_{r,b} c_{r,a}^T
        //             + h_{r,ab} Q_r)
        //       + nu_r h_{r,b}(c_{r,a} b_r^T + b_r c_{r,a}^T)
        //       + nu_r h_{r,a}(c_{r,b} b_r^T + b_r c_{r,b}^T)
        //       + nu_r h_{r,a} h_{r,b} Q_r
        //       + (tau_r h_{r,a} h_{r,b} + nu_r h_{r,ab}) b_r b_r^T
        //     ].
        //
        // The wiggle specialization enters only through the rowwise q-objects
        // built below from the combined location-side row z_r = [x_{t,r}; B_r(q0)].
        let mut b = Array1::<f64>::zeros(total);
        let mut c_a = Array1::<f64>::zeros(total);
        let mut c_b = Array1::<f64>::zeros(total);
        let mut c_ab = Array1::<f64>::zeros(total);
        let mut q_mat = Array2::<f64>::zeros((total, total));
        let mut r_a = Array2::<f64>::zeros((total, total));
        let mut r_b = Array2::<f64>::zeros((total, total));
        let mut r_ab = Array2::<f64>::zeros((total, total));
        let mut qw_a = Array1::<f64>::zeros(pw);
        let mut qw_b = Array1::<f64>::zeros(pw);
        let mut qw_ab = Array1::<f64>::zeros(pw);
        let mut q_tw_a = Array1::<f64>::zeros(pw);
        let mut q_tw_b = Array1::<f64>::zeros(pw);
        let mut q_lw_a = Array1::<f64>::zeros(pw);
        let mut q_lw_b = Array1::<f64>::zeros(pw);
        let mut d0_ab = Array1::<f64>::zeros(pw);
        let mut q_tw_ab = Array1::<f64>::zeros(pw);
        let mut q_lw_ab = Array1::<f64>::zeros(pw);
        for row in 0..n {
            let q0 = base_core.q0[row];
            let q = q0 + etaw[row];
            let q0_geom = nonwiggle_q_derivs(eta_t[row], sigma[row]);
            let s_safe = sigma[row];
            let s2 = s_safe * s_safe;
            let s3 = s2 * s_safe;
            let s4 = s3 * s_safe;
            let q0_tl_ls_ls =
                d3s[row] / s2 - 6.0 * ds[row] * d2s[row] / s3 + 6.0 * ds[row].powi(3) / s4;
            let r_sigma = 1.0 / s_safe;

            let q0_a = -r_sigma * dir_a.z_primary_psi[row] - q0 * dir_a.z_ls_psi[row];
            let q0_b = -r_sigma * dir_b.z_primary_psi[row] - q0 * dir_b.z_ls_psi[row];
            let q0_ab = -r_sigma * second_drifts.z_primary_ab[row]
                + r_sigma
                    * (dir_a.z_primary_psi[row] * dir_b.z_ls_psi[row]
                        + dir_b.z_primary_psi[row] * dir_a.z_ls_psi[row])
                + q0 * (dir_a.z_ls_psi[row] * dir_b.z_ls_psi[row] - second_drifts.z_ls_ab[row]);

            let q0_t_a = q0_geom.q_tl * dir_a.z_ls_psi[row];
            let q0_t_b = q0_geom.q_tl * dir_b.z_ls_psi[row];
            let q0_t_ab = q0_geom.q_tl_ls * dir_a.z_ls_psi[row] * dir_b.z_ls_psi[row]
                + q0_geom.q_tl * second_drifts.z_ls_ab[row];
            let q0_ls_a =
                q0_geom.q_tl * dir_a.z_primary_psi[row] + q0_geom.q_ll * dir_a.z_ls_psi[row];
            let q0_ls_b =
                q0_geom.q_tl * dir_b.z_primary_psi[row] + q0_geom.q_ll * dir_b.z_ls_psi[row];
            let q0_ls_ab = -q0_ab;
            let q0_tl_a = q0_geom.q_tl_ls * dir_a.z_ls_psi[row];
            let q0_tl_b = q0_geom.q_tl_ls * dir_b.z_ls_psi[row];
            let q0_tl_ab = q0_tl_ls_ls * dir_a.z_ls_psi[row] * dir_b.z_ls_psi[row]
                + q0_geom.q_tl_ls * second_drifts.z_ls_ab[row];
            let q0_ll_a =
                q0_geom.q_tl_ls * dir_a.z_primary_psi[row] + q0_geom.q_ll_ls * dir_a.z_ls_psi[row];
            let q0_ll_b =
                q0_geom.q_tl_ls * dir_b.z_primary_psi[row] + q0_geom.q_ll_ls * dir_b.z_ls_psi[row];
            let q0_ll_ab = q0_ab;

            let m_a = g2[row] * q0_a;
            let m_b = g2[row] * q0_b;
            let m_ab = g3[row] * q0_a * q0_b + g2[row] * q0_ab;
            let g2_a = g3[row] * q0_a;
            let g2_b = g3[row] * q0_b;
            let g2_ab = g4[row] * q0_a * q0_b + g3[row] * q0_ab;

            let q_a = m[row] * q0_a;
            let q_b = m[row] * q0_b;
            let q_ab = m[row] * q0_ab + g2[row] * q0_a * q0_b;
            let q_t = m[row] * q0_geom.q_t;
            let q_ls = m[row] * q0_geom.q_ls;
            let q_tt = g2[row] * q0_geom.q_t * q0_geom.q_t;
            let q_tl = g2[row] * q0_geom.q_t * q0_geom.q_ls + m[row] * q0_geom.q_tl;
            let q_ll = g2[row] * q0_geom.q_ls * q0_geom.q_ls + m[row] * q0_geom.q_ll;
            let q_t_a = m_a * q0_geom.q_t + m[row] * q0_t_a;
            let q_t_b = m_b * q0_geom.q_t + m[row] * q0_t_b;
            let q_ls_a = m_a * q0_geom.q_ls + m[row] * q0_ls_a;
            let q_ls_b = m_b * q0_geom.q_ls + m[row] * q0_ls_b;
            let q_t_ab = m_ab * q0_geom.q_t + m_a * q0_t_b + m_b * q0_t_a + m[row] * q0_t_ab;
            let q_ls_ab = m_ab * q0_geom.q_ls + m_a * q0_ls_b + m_b * q0_ls_a + m[row] * q0_ls_ab;
            let q_tt_a = g2_a * q0_geom.q_t * q0_geom.q_t + g2[row] * 2.0 * q0_geom.q_t * q0_t_a;
            let q_tt_b = g2_b * q0_geom.q_t * q0_geom.q_t + g2[row] * 2.0 * q0_geom.q_t * q0_t_b;
            let q_tt_ab = g2_ab * q0_geom.q_t * q0_geom.q_t
                + g2_a * 2.0 * q0_geom.q_t * q0_t_b
                + g2_b * 2.0 * q0_geom.q_t * q0_t_a
                + g2[row] * (2.0 * q0_t_a * q0_t_b + 2.0 * q0_geom.q_t * q0_t_ab);
            let q_tl_a = g2_a * q0_geom.q_t * q0_geom.q_ls
                + g2[row] * (q0_t_a * q0_geom.q_ls + q0_geom.q_t * q0_ls_a)
                + m_a * q0_geom.q_tl
                + m[row] * q0_tl_a;
            let q_tl_b = g2_b * q0_geom.q_t * q0_geom.q_ls
                + g2[row] * (q0_t_b * q0_geom.q_ls + q0_geom.q_t * q0_ls_b)
                + m_b * q0_geom.q_tl
                + m[row] * q0_tl_b;
            let q_tl_ab = g2_ab * q0_geom.q_t * q0_geom.q_ls
                + g2_a * (q0_t_b * q0_geom.q_ls + q0_geom.q_t * q0_ls_b)
                + g2_b * (q0_t_a * q0_geom.q_ls + q0_geom.q_t * q0_ls_a)
                + g2[row]
                    * (q0_t_ab * q0_geom.q_ls
                        + q0_t_a * q0_ls_b
                        + q0_t_b * q0_ls_a
                        + q0_geom.q_t * q0_ls_ab)
                + m_ab * q0_geom.q_tl
                + m_a * q0_tl_b
                + m_b * q0_tl_a
                + m[row] * q0_tl_ab;
            let q_ll_a = g2_a * q0_geom.q_ls * q0_geom.q_ls
                + g2[row] * 2.0 * q0_geom.q_ls * q0_ls_a
                + m_a * q0_geom.q_ll
                + m[row] * q0_ll_a;
            let q_ll_b = g2_b * q0_geom.q_ls * q0_geom.q_ls
                + g2[row] * 2.0 * q0_geom.q_ls * q0_ls_b
                + m_b * q0_geom.q_ll
                + m[row] * q0_ll_b;
            let q_ll_ab = g2_ab * q0_geom.q_ls * q0_geom.q_ls
                + g2_a * 2.0 * q0_geom.q_ls * q0_ls_b
                + g2_b * 2.0 * q0_geom.q_ls * q0_ls_a
                + g2[row] * (2.0 * q0_ls_a * q0_ls_b + 2.0 * q0_geom.q_ls * q0_ls_ab)
                + m_ab * q0_geom.q_ll
                + m_a * q0_ll_b
                + m_b * q0_ll_a
                + m[row] * q0_ll_ab;

            let brow = b0.row(row);
            let drow = d0.row(row);
            let ddrow = dd0.row(row);
            let d3row = d3_basis.row(row);
            qw_a.fill(0.0);
            qw_a.scaled_add(q0_a, &drow);
            qw_b.fill(0.0);
            qw_b.scaled_add(q0_b, &drow);
            qw_ab.fill(0.0);
            qw_ab.scaled_add(q0_a * q0_b, &ddrow);
            qw_ab.scaled_add(q0_ab, &drow);
            q_tw_a.fill(0.0);
            q_tw_a.scaled_add(q0_a * q0_geom.q_t, &ddrow);
            q_tw_a.scaled_add(q0_t_a, &drow);
            q_tw_b.fill(0.0);
            q_tw_b.scaled_add(q0_b * q0_geom.q_t, &ddrow);
            q_tw_b.scaled_add(q0_t_b, &drow);
            q_lw_a.fill(0.0);
            q_lw_a.scaled_add(q0_a * q0_geom.q_ls, &ddrow);
            q_lw_a.scaled_add(q0_ls_a, &drow);
            q_lw_b.fill(0.0);
            q_lw_b.scaled_add(q0_b * q0_geom.q_ls, &ddrow);
            q_lw_b.scaled_add(q0_ls_b, &drow);
            d0_ab.fill(0.0);
            d0_ab.scaled_add(q0_a * q0_b, &d3row);
            d0_ab.scaled_add(q0_ab, &ddrow);
            q_tw_ab.fill(0.0);
            q_tw_ab.scaled_add(q0_geom.q_t, &d0_ab);
            q_tw_ab.scaled_add(q0_b * q0_t_a, &ddrow);
            q_tw_ab.scaled_add(q0_a * q0_t_b, &ddrow);
            q_tw_ab.scaled_add(q0_t_ab, &drow);
            q_lw_ab.fill(0.0);
            q_lw_ab.scaled_add(q0_geom.q_ls, &d0_ab);
            q_lw_ab.scaled_add(q0_b * q0_ls_a, &ddrow);
            q_lw_ab.scaled_add(q0_a * q0_ls_b, &ddrow);
            q_lw_ab.scaled_add(q0_ls_ab, &drow);

            let (loss_1, loss_2, loss_3) = binomial_neglog_q_derivatives_dispatch(
                self.y[row],
                self.weights[row],
                q,
                core.mu[row],
                core.dmu_dq[row],
                core.d2mu_dq2[row],
                core.d3mu_dq3[row],
                &self.link_kind,
            );
            let loss_4 = binomial_neglog_q_fourth_derivative_dispatch(
                self.y[row],
                self.weights[row],
                q,
                core.mu[row],
                core.dmu_dq[row],
                core.d2mu_dq2[row],
                core.d3mu_dq3[row],
                &self.link_kind,
            )?;
            objective_psi_psi += loss_2 * q_a * q_b + loss_1 * q_ab;

            let xtr = x_t.row(row);
            let xlsr = x_ls.row(row);
            let xta = x_t_a_map.row_vector(row).map_err(|error| error.to_string())?;
            let xtb = x_t_b_map.row_vector(row).map_err(|error| error.to_string())?;
            let xlsa = x_ls_a_map.row_vector(row).map_err(|error| error.to_string())?;
            let xlsb = x_ls_b_map.row_vector(row).map_err(|error| error.to_string())?;
            let xtab = x_t_ab_map.row_vector(row).map_err(|error| error.to_string())?;
            let xlsab = x_ls_ab_map.row_vector(row).map_err(|error| error.to_string())?;

            b.fill(0.0);
            b.slice_mut(s![0..pt]).scaled_add(q_t, &xtr);
            b.slice_mut(s![pt..pt + pls]).scaled_add(q_ls, &xlsr);
            b.slice_mut(s![pt + pls..]).assign(&brow);
            c_a.fill(0.0);
            c_a.slice_mut(s![0..pt]).scaled_add(q_t_a, &xtr);
            c_a.slice_mut(s![0..pt]).scaled_add(q_t, &xta.view());
            c_a.slice_mut(s![pt..pt + pls]).scaled_add(q_ls_a, &xlsr);
            c_a.slice_mut(s![pt..pt + pls])
                .scaled_add(q_ls, &xlsa.view());
            c_a.slice_mut(s![pt + pls..]).assign(&qw_a);
            c_b.fill(0.0);
            c_b.slice_mut(s![0..pt]).scaled_add(q_t_b, &xtr);
            c_b.slice_mut(s![0..pt]).scaled_add(q_t, &xtb.view());
            c_b.slice_mut(s![pt..pt + pls]).scaled_add(q_ls_b, &xlsr);
            c_b.slice_mut(s![pt..pt + pls])
                .scaled_add(q_ls, &xlsb.view());
            c_b.slice_mut(s![pt + pls..]).assign(&qw_b);
            c_ab.fill(0.0);
            c_ab.slice_mut(s![0..pt]).scaled_add(q_t_ab, &xtr);
            c_ab.slice_mut(s![0..pt]).scaled_add(q_t_b, &xta.view());
            c_ab.slice_mut(s![0..pt]).scaled_add(q_t_a, &xtb.view());
            c_ab.slice_mut(s![0..pt]).scaled_add(q_t, &xtab.view());
            c_ab.slice_mut(s![pt..pt + pls]).scaled_add(q_ls_ab, &xlsr);
            c_ab.slice_mut(s![pt..pt + pls])
                .scaled_add(q_ls_b, &xlsa.view());
            c_ab.slice_mut(s![pt..pt + pls])
                .scaled_add(q_ls_a, &xlsb.view());
            c_ab.slice_mut(s![pt..pt + pls])
                .scaled_add(q_ls, &xlsab.view());
            c_ab.slice_mut(s![pt + pls..]).assign(&qw_ab);

            score_psi_psi.scaled_add(loss_1, &c_ab);
            score_psi_psi.scaled_add(loss_2 * q_b, &c_a);
            score_psi_psi.scaled_add(loss_2 * q_a, &c_b);
            score_psi_psi.scaled_add(loss_2 * q_ab + loss_3 * q_a * q_b, &b);

            q_mat.fill(0.0);
            r_a.fill(0.0);
            r_b.fill(0.0);
            r_ab.fill(0.0);
            scaled_outer_add(q_mat.slice_mut(s![0..pt, 0..pt]), q_tt, xtr, xtr);
            scaled_outer_add(q_mat.slice_mut(s![0..pt, pt..pt + pls]), q_tl, xtr, xlsr);
            scaled_outer_add(
                q_mat.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                q_ll,
                xlsr,
                xlsr,
            );
            scaled_outer_add(
                q_mat.slice_mut(s![0..pt, pt + pls..]),
                q0_geom.q_t,
                xtr,
                drow,
            );
            scaled_outer_add(
                q_mat.slice_mut(s![pt..pt + pls, pt + pls..]),
                q0_geom.q_ls,
                xlsr,
                drow,
            );
            mirror_upper_to_lower(&mut q_mat);

            scaled_outer_add(r_a.slice_mut(s![0..pt, 0..pt]), q_tt_a, xtr, xtr);
            scaled_outer_add(r_a.slice_mut(s![0..pt, 0..pt]), q_tt, xta.view(), xtr);
            scaled_outer_add(r_a.slice_mut(s![0..pt, 0..pt]), q_tt, xtr, xta.view());
            scaled_outer_add(r_a.slice_mut(s![0..pt, pt..pt + pls]), q_tl_a, xtr, xlsr);
            scaled_outer_add(
                r_a.slice_mut(s![0..pt, pt..pt + pls]),
                q_tl,
                xta.view(),
                xlsr,
            );
            scaled_outer_add(
                r_a.slice_mut(s![0..pt, pt..pt + pls]),
                q_tl,
                xtr,
                xlsa.view(),
            );
            scaled_outer_add(
                r_a.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                q_ll_a,
                xlsr,
                xlsr,
            );
            scaled_outer_add(
                r_a.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                q_ll,
                xlsa.view(),
                xlsr,
            );
            scaled_outer_add(
                r_a.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                q_ll,
                xlsr,
                xlsa.view(),
            );
            scaled_outer_add(
                r_a.slice_mut(s![0..pt, pt + pls..]),
                q0_geom.q_t,
                xta.view(),
                drow,
            );
            scaled_outer_add(
                r_a.slice_mut(s![0..pt, pt + pls..]),
                1.0,
                xtr,
                q_tw_a.view(),
            );
            scaled_outer_add(
                r_a.slice_mut(s![pt..pt + pls, pt + pls..]),
                q0_geom.q_ls,
                xlsa.view(),
                drow,
            );
            scaled_outer_add(
                r_a.slice_mut(s![pt..pt + pls, pt + pls..]),
                1.0,
                xlsr,
                q_lw_a.view(),
            );
            mirror_upper_to_lower(&mut r_a);

            scaled_outer_add(r_b.slice_mut(s![0..pt, 0..pt]), q_tt_b, xtr, xtr);
            scaled_outer_add(r_b.slice_mut(s![0..pt, 0..pt]), q_tt, xtb.view(), xtr);
            scaled_outer_add(r_b.slice_mut(s![0..pt, 0..pt]), q_tt, xtr, xtb.view());
            scaled_outer_add(r_b.slice_mut(s![0..pt, pt..pt + pls]), q_tl_b, xtr, xlsr);
            scaled_outer_add(
                r_b.slice_mut(s![0..pt, pt..pt + pls]),
                q_tl,
                xtb.view(),
                xlsr,
            );
            scaled_outer_add(
                r_b.slice_mut(s![0..pt, pt..pt + pls]),
                q_tl,
                xtr,
                xlsb.view(),
            );
            scaled_outer_add(
                r_b.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                q_ll_b,
                xlsr,
                xlsr,
            );
            scaled_outer_add(
                r_b.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                q_ll,
                xlsb.view(),
                xlsr,
            );
            scaled_outer_add(
                r_b.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                q_ll,
                xlsr,
                xlsb.view(),
            );
            scaled_outer_add(
                r_b.slice_mut(s![0..pt, pt + pls..]),
                q0_geom.q_t,
                xtb.view(),
                drow,
            );
            scaled_outer_add(
                r_b.slice_mut(s![0..pt, pt + pls..]),
                1.0,
                xtr,
                q_tw_b.view(),
            );
            scaled_outer_add(
                r_b.slice_mut(s![pt..pt + pls, pt + pls..]),
                q0_geom.q_ls,
                xlsb.view(),
                drow,
            );
            scaled_outer_add(
                r_b.slice_mut(s![pt..pt + pls, pt + pls..]),
                1.0,
                xlsr,
                q_lw_b.view(),
            );
            mirror_upper_to_lower(&mut r_b);

            scaled_outer_add(r_ab.slice_mut(s![0..pt, 0..pt]), q_tt_ab, xtr, xtr);
            scaled_outer_add(r_ab.slice_mut(s![0..pt, 0..pt]), q_tt_b, xta.view(), xtr);
            scaled_outer_add(r_ab.slice_mut(s![0..pt, 0..pt]), q_tt_b, xtr, xta.view());
            scaled_outer_add(r_ab.slice_mut(s![0..pt, 0..pt]), q_tt_a, xtb.view(), xtr);
            scaled_outer_add(r_ab.slice_mut(s![0..pt, 0..pt]), q_tt_a, xtr, xtb.view());
            scaled_outer_add(r_ab.slice_mut(s![0..pt, 0..pt]), q_tt, xtab.view(), xtr);
            scaled_outer_add(r_ab.slice_mut(s![0..pt, 0..pt]), q_tt, xtr, xtab.view());
            scaled_outer_add(
                r_ab.slice_mut(s![0..pt, 0..pt]),
                q_tt,
                xta.view(),
                xtb.view(),
            );
            scaled_outer_add(
                r_ab.slice_mut(s![0..pt, 0..pt]),
                q_tt,
                xtb.view(),
                xta.view(),
            );

            scaled_outer_add(r_ab.slice_mut(s![0..pt, pt..pt + pls]), q_tl_ab, xtr, xlsr);
            scaled_outer_add(
                r_ab.slice_mut(s![0..pt, pt..pt + pls]),
                q_tl_b,
                xta.view(),
                xlsr,
            );
            scaled_outer_add(
                r_ab.slice_mut(s![0..pt, pt..pt + pls]),
                q_tl_b,
                xtr,
                xlsa.view(),
            );
            scaled_outer_add(
                r_ab.slice_mut(s![0..pt, pt..pt + pls]),
                q_tl_a,
                xtb.view(),
                xlsr,
            );
            scaled_outer_add(
                r_ab.slice_mut(s![0..pt, pt..pt + pls]),
                q_tl_a,
                xtr,
                xlsb.view(),
            );
            scaled_outer_add(
                r_ab.slice_mut(s![0..pt, pt..pt + pls]),
                q_tl,
                xtab.view(),
                xlsr,
            );
            scaled_outer_add(
                r_ab.slice_mut(s![0..pt, pt..pt + pls]),
                q_tl,
                xtr,
                xlsab.view(),
            );
            scaled_outer_add(
                r_ab.slice_mut(s![0..pt, pt..pt + pls]),
                q_tl,
                xta.view(),
                xlsb.view(),
            );
            scaled_outer_add(
                r_ab.slice_mut(s![0..pt, pt..pt + pls]),
                q_tl,
                xtb.view(),
                xlsa.view(),
            );

            scaled_outer_add(
                r_ab.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                q_ll_ab,
                xlsr,
                xlsr,
            );
            scaled_outer_add(
                r_ab.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                q_ll_b,
                xlsa.view(),
                xlsr,
            );
            scaled_outer_add(
                r_ab.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                q_ll_b,
                xlsr,
                xlsa.view(),
            );
            scaled_outer_add(
                r_ab.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                q_ll_a,
                xlsb.view(),
                xlsr,
            );
            scaled_outer_add(
                r_ab.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                q_ll_a,
                xlsr,
                xlsb.view(),
            );
            scaled_outer_add(
                r_ab.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                q_ll,
                xlsab.view(),
                xlsr,
            );
            scaled_outer_add(
                r_ab.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                q_ll,
                xlsr,
                xlsab.view(),
            );
            scaled_outer_add(
                r_ab.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                q_ll,
                xlsa.view(),
                xlsb.view(),
            );
            scaled_outer_add(
                r_ab.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                q_ll,
                xlsb.view(),
                xlsa.view(),
            );
            scaled_outer_add(
                r_ab.slice_mut(s![0..pt, pt + pls..]),
                q0_geom.q_t,
                xtab.view(),
                drow,
            );
            scaled_outer_add(
                r_ab.slice_mut(s![0..pt, pt + pls..]),
                1.0,
                xta.view(),
                q_tw_b.view(),
            );
            scaled_outer_add(
                r_ab.slice_mut(s![0..pt, pt + pls..]),
                1.0,
                xtb.view(),
                q_tw_a.view(),
            );
            scaled_outer_add(
                r_ab.slice_mut(s![0..pt, pt + pls..]),
                1.0,
                xtr,
                q_tw_ab.view(),
            );
            scaled_outer_add(
                r_ab.slice_mut(s![pt..pt + pls, pt + pls..]),
                q0_geom.q_ls,
                xlsab.view(),
                drow,
            );
            scaled_outer_add(
                r_ab.slice_mut(s![pt..pt + pls, pt + pls..]),
                1.0,
                xlsa.view(),
                q_lw_b.view(),
            );
            scaled_outer_add(
                r_ab.slice_mut(s![pt..pt + pls, pt + pls..]),
                1.0,
                xlsb.view(),
                q_lw_a.view(),
            );
            scaled_outer_add(
                r_ab.slice_mut(s![pt..pt + pls, pt + pls..]),
                1.0,
                xlsr,
                q_lw_ab.view(),
            );
            mirror_upper_to_lower(&mut r_ab);

            hessian_psi_psi.scaled_add(loss_1, &r_ab);
            hessian_psi_psi.scaled_add(loss_2 * q_b, &r_a);
            hessian_psi_psi.scaled_add(loss_2 * q_a, &r_b);
            scaled_outer_add(hessian_psi_psi.view_mut(), loss_2, c_ab.view(), b.view());
            scaled_outer_add(hessian_psi_psi.view_mut(), loss_2, b.view(), c_ab.view());
            scaled_outer_add(hessian_psi_psi.view_mut(), loss_2, c_a.view(), c_b.view());
            scaled_outer_add(hessian_psi_psi.view_mut(), loss_2, c_b.view(), c_a.view());
            hessian_psi_psi.scaled_add(loss_2 * q_ab, &q_mat);
            scaled_outer_add(
                hessian_psi_psi.view_mut(),
                loss_3 * q_b,
                c_a.view(),
                b.view(),
            );
            scaled_outer_add(
                hessian_psi_psi.view_mut(),
                loss_3 * q_b,
                b.view(),
                c_a.view(),
            );
            scaled_outer_add(
                hessian_psi_psi.view_mut(),
                loss_3 * q_a,
                c_b.view(),
                b.view(),
            );
            scaled_outer_add(
                hessian_psi_psi.view_mut(),
                loss_3 * q_a,
                b.view(),
                c_b.view(),
            );
            hessian_psi_psi.scaled_add(loss_3 * q_a * q_b, &q_mat);
            scaled_outer_add(
                hessian_psi_psi.view_mut(),
                loss_4 * q_a * q_b + loss_3 * q_ab,
                b.view(),
                b.view(),
            );
        }

        Ok(gam_problem::ExactNewtonJointPsiSecondOrderTerms {
            objective_psi_psi,
            score_psi_psi,
            hessian_psi_psi,
            hessian_psi_psi_operator: None,
        })
    }

    pub(crate) fn exact_newton_joint_psihessian_directional_derivative_from_parts(
        &self,
        block_states: &[ParameterBlockState],
        dir_a: &LocationScaleJointPsiDirection,
        d_beta_flat: &Array1<f64>,
        x_t: &Array2<f64>,
        x_ls: &Array2<f64>,
    ) -> Result<Array2<f64>, String> {
        let pt = x_t.ncols();
        let pls = x_ls.ncols();
        let n = self.y.len();
        let eta_t = &block_states[Self::BLOCK_T].eta;
        let eta_ls = &block_states[Self::BLOCK_LOG_SIGMA].eta;
        let etaw = &block_states[Self::BLOCK_WIGGLE].eta;
        let betaw = &block_states[Self::BLOCK_WIGGLE].beta;
        let core = binomial_location_scale_core(
            &self.y,
            &self.weights,
            eta_t,
            eta_ls,
            Some(etaw),
            &self.link_kind,
        )?;
        let base_core = binomial_location_scale_core(
            &self.y,
            &self.weights,
            eta_t,
            eta_ls,
            None,
            &self.link_kind,
        )?;
        let b0 = self.wiggle_design(base_core.q0.view())?;
        let d0 =
            self.wiggle_basiswith_options(base_core.q0.view(), BasisOptions::first_derivative())?;
        let dd0 =
            self.wiggle_basiswith_options(base_core.q0.view(), BasisOptions::second_derivative())?;
        let d3_basis = self.wiggle_d3basis_constrained(base_core.q0.view())?;
        let d4q = self.wiggle_d4q_dq04(base_core.q0.view(), betaw.view())?;
        let pw = b0.ncols();
        let layout = GamlssBetaLayout::withwiggle(pt, pls, pw);
        let (u_t, u_ls, uw) = layout.split_three(
            d_beta_flat,
            "wiggle joint psi hessian directional derivative",
        )?;
        let total = pt + pls + pw;
        if d0.ncols() != betaw.len()
            || dd0.ncols() != betaw.len()
            || d3_basis.ncols() != betaw.len()
        {
            return Err(GamlssError::DimensionMismatch { reason: format!(
                "wiggle derivative/beta mismatch in joint psi mixed drift: B'={} B''={} B'''={} betaw={}",
                d0.ncols(),
                dd0.ncols(),
                d3_basis.ncols(),
                betaw.len()
            ) }.into());
        }
        let xi_t = x_t.dot(&u_t);
        let xi_ls = x_ls.dot(&u_ls);
        let x_t_map = dir_a.x_primary_psi.as_linear_map_ref();
        let x_ls_map = dir_a.x_ls_psi.as_linear_map_ref();
        let m = d0.dot(betaw) + 1.0;
        let g2 = dd0.dot(betaw);
        let g3 = self.wiggle_d3q_dq03(base_core.q0.view(), betaw.view())?;
        let g4 = d4q;
        let (sigma, ds, d2s, d3s, d4s) = exp_sigma_derivs_up_to_fourth_array(eta_ls.view());

        // Exact likelihood-side mixed drift T_a[u] = D_beta H_{psi_a}^{(D)}[u].
        //
        // The unified outer Hessian in custom_family.rs uses
        //   ddot H_ij = H_ij + T_i[beta_j] + T_j[beta_i]
        //             + D_beta H[beta_ij] + D_beta^2 H[beta_i, beta_j].
        //
        // For wiggle we still use the same scalar-loss row kernel as non-wiggle;
        // only the location-side row changes to z_r = [x_{t,r}; B_r(q0)] with
        // q = q0 + betaw^T B(q0), q0 = -eta_t * exp(-eta_ls).
        let mut out = Array2::<f64>::zeros((total, total));
        let mut b = Array1::<f64>::zeros(total);
        let mut c_a = Array1::<f64>::zeros(total);
        let mut gamma = Array1::<f64>::zeros(total);
        let mut gamma_a = Array1::<f64>::zeros(total);
        let mut q_mat = Array2::<f64>::zeros((total, total));
        let mut r_a = Array2::<f64>::zeros((total, total));
        let mut c_u = Array2::<f64>::zeros((total, total));
        let mut delta_a = Array2::<f64>::zeros((total, total));
        let mut q_tw = Array1::<f64>::zeros(pw);
        let mut q_lw = Array1::<f64>::zeros(pw);
        let mut qw_a = Array1::<f64>::zeros(pw);
        let mut q_tw_a = Array1::<f64>::zeros(pw);
        let mut q_lw_a = Array1::<f64>::zeros(pw);
        let mut dq_tw_u = Array1::<f64>::zeros(pw);
        let mut dq_lw_u = Array1::<f64>::zeros(pw);
        let mut dq_tw_a_u = Array1::<f64>::zeros(pw);
        let mut dq_lw_a_u = Array1::<f64>::zeros(pw);
        for row in 0..n {
            let q = core.q0[row] + etaw[row];
            let (loss_1, loss_2, loss_3) = binomial_neglog_q_derivatives_dispatch(
                self.y[row],
                self.weights[row],
                q,
                core.mu[row],
                core.dmu_dq[row],
                core.d2mu_dq2[row],
                core.d3mu_dq3[row],
                &self.link_kind,
            );
            let loss_4 = binomial_neglog_q_fourth_derivative_dispatch(
                self.y[row],
                self.weights[row],
                q,
                core.mu[row],
                core.dmu_dq[row],
                core.d2mu_dq2[row],
                core.d3mu_dq3[row],
                &self.link_kind,
            )?;
            let q0 = nonwiggle_q_derivs(eta_t[row], sigma[row]);
            let s_safe = sigma[row];
            let s2 = s_safe * s_safe;
            let s3 = s2 * s_safe;
            let s4 = s3 * s_safe;
            let s5 = s4 * s_safe;
            let q0_tl_ls_ls = d3s[row] / s2 - 6.0 * ds[row] * d2s[row] / s3
                + 6.0 * ds[row] * ds[row] * ds[row] / s4;
            let q0_tl_ls_ls_ls =
                d4s[row] / s2 - 8.0 * ds[row] * d3s[row] / s3 - 6.0 * d2s[row] * d2s[row] / s3
                    + 36.0 * ds[row] * ds[row] * d2s[row] / s4
                    - 24.0 * ds[row] * ds[row] * ds[row] * ds[row] / s5;
            let q0_ll_ls_ls = eta_t[row] * q0_tl_ls_ls_ls;

            let xtr = x_t.row(row);
            let xlsr = x_ls.row(row);
            let xta = x_t_map.row_vector(row).map_err(|error| error.to_string())?;
            let xlsa = x_ls_map.row_vector(row).map_err(|error| error.to_string())?;
            let br = b0.row(row);
            let dr = d0.row(row);
            let ddr = dd0.row(row);
            let d3r = d3_basis.row(row);

            let xi_t_i = xi_t[row];
            let xi_ls_i = xi_ls[row];
            let xi_ta_i = xta.dot(&u_t);
            let xi_lsa_i = xlsa.dot(&u_ls);
            let d_dot_u = dr.dot(&uw);
            let dd_dot_u = ddr.dot(&uw);
            let d3_dot_u = d3r.dot(&uw);

            let dq0_u = q0.q_t * xi_t_i + q0.q_ls * xi_ls_i;
            let dq0_t_u = q0.q_tl * xi_ls_i;
            let dq0_ls_u = q0.q_tl * xi_t_i + q0.q_ll * xi_ls_i;
            let dq0_tl_u = q0.q_tl_ls * xi_ls_i;
            let dq0_ll_u = q0.q_tl_ls * xi_t_i + q0.q_ll_ls * xi_ls_i;
            let dq0_tl_ls_u = q0_tl_ls_ls * xi_ls_i;
            let dq0_ll_ls_u = q0_tl_ls_ls * xi_t_i + q0_ll_ls_ls * xi_ls_i;

            let q0_a = -q0.q_t * dir_a.z_primary_psi[row] - q0.q_ls * dir_a.z_ls_psi[row];
            let q0_t_a = q0.q_tl_ls * dir_a.z_ls_psi[row];
            let q0_ls_a = q0.q_tl_ls * dir_a.z_primary_psi[row] + q0.q_ll_ls * dir_a.z_ls_psi[row];
            let q0_tl_a = q0.q_tl_ls * dir_a.z_ls_psi[row];
            let q0_ll_a = q0.q_tl_ls * dir_a.z_primary_psi[row] + q0.q_ll_ls * dir_a.z_ls_psi[row];
            let dq0_a_u = q0_t_a * xi_t_i + q0_ls_a * xi_ls_i;
            let dq0_t_a_u = dq0_tl_ls_u * dir_a.z_ls_psi[row];
            let dq0_ls_a_u =
                dq0_tl_ls_u * dir_a.z_primary_psi[row] + dq0_ll_ls_u * dir_a.z_ls_psi[row];
            let dq0_tl_a_u = dq0_tl_ls_u * dir_a.z_ls_psi[row];
            let dq0_ll_a_u =
                dq0_tl_ls_u * dir_a.z_primary_psi[row] + dq0_ll_ls_u * dir_a.z_ls_psi[row];

            let q_t = m[row] * q0.q_t;
            let q_ls = m[row] * q0.q_ls;
            let q_tt = g2[row] * q0.q_t * q0.q_t;
            let q_tl = g2[row] * q0.q_t * q0.q_ls + m[row] * q0.q_tl;
            let q_ll = g2[row] * q0.q_ls * q0.q_ls + m[row] * q0.q_ll;
            q_tw.fill(0.0);
            q_tw.scaled_add(q0.q_t, &dr);
            q_lw.fill(0.0);
            q_lw.scaled_add(q0.q_ls, &dr);

            let dm_u = g2[row] * dq0_u + d_dot_u;
            let dg2_u = g3[row] * dq0_u + dd_dot_u;
            let dg3_u = g4[row] * dq0_u + d3_dot_u;

            let q_a = m[row] * q0_a;
            let q_t_a = g2[row] * q0_a * q0.q_t + m[row] * q0_t_a;
            let q_ls_a = g2[row] * q0_a * q0.q_ls + m[row] * q0_ls_a;
            let q_tt_a = g3[row] * q0_a * q0.q_t * q0.q_t + g2[row] * (2.0 * q0.q_t * q0_t_a);
            let q_tl_a = g3[row] * q0_a * q0.q_t * q0.q_ls
                + g2[row] * (q0_t_a * q0.q_ls + q0.q_t * q0_ls_a + q0_a * q0.q_tl)
                + m[row] * q0_tl_a;
            let q_ll_a = g3[row] * q0_a * q0.q_ls * q0.q_ls
                + g2[row] * (2.0 * q0.q_ls * q0_ls_a + q0_a * q0.q_ll)
                + m[row] * q0_ll_a;
            qw_a.fill(0.0);
            qw_a.scaled_add(q0_a, &dr);
            q_tw_a.fill(0.0);
            q_tw_a.scaled_add(q0_a * q0.q_t, &ddr);
            q_tw_a.scaled_add(q0_t_a, &dr);
            q_lw_a.fill(0.0);
            q_lw_a.scaled_add(q0_a * q0.q_ls, &ddr);
            q_lw_a.scaled_add(q0_ls_a, &dr);

            let dq_tt_u = dg2_u * q0.q_t * q0.q_t + g2[row] * (2.0 * q0.q_t * dq0_t_u);
            let dq_tl_u = dg2_u * q0.q_t * q0.q_ls
                + g2[row] * (dq0_t_u * q0.q_ls + q0.q_t * dq0_ls_u)
                + dm_u * q0.q_tl
                + m[row] * dq0_tl_u;
            let dq_ll_u = dg2_u * q0.q_ls * q0.q_ls
                + g2[row] * (2.0 * q0.q_ls * dq0_ls_u)
                + dm_u * q0.q_ll
                + m[row] * dq0_ll_u;
            dq_tw_u.fill(0.0);
            dq_tw_u.scaled_add(dq0_u * q0.q_t, &ddr);
            dq_tw_u.scaled_add(dq0_t_u, &dr);
            dq_lw_u.fill(0.0);
            dq_lw_u.scaled_add(dq0_u * q0.q_ls, &ddr);
            dq_lw_u.scaled_add(dq0_ls_u, &dr);

            let dq_tt_a_u = dg3_u * q0_a * q0.q_t * q0.q_t
                + g3[row] * (dq0_a_u * q0.q_t * q0.q_t + 2.0 * q0_a * q0.q_t * dq0_t_u)
                + dg2_u * (2.0 * q0.q_t * q0_t_a)
                + g2[row] * (2.0 * dq0_t_u * q0_t_a + 2.0 * q0.q_t * dq0_t_a_u);
            let dq_tl_a_u = dg3_u * q0_a * q0.q_t * q0.q_ls
                + g3[row]
                    * (dq0_a_u * q0.q_t * q0.q_ls
                        + q0_a * dq0_t_u * q0.q_ls
                        + q0_a * q0.q_t * dq0_ls_u)
                + dg2_u * (q0_t_a * q0.q_ls + q0.q_t * q0_ls_a + q0_a * q0.q_tl)
                + g2[row]
                    * (dq0_t_a_u * q0.q_ls
                        + q0_t_a * dq0_ls_u
                        + dq0_t_u * q0_ls_a
                        + q0.q_t * dq0_ls_a_u
                        + dq0_a_u * q0.q_tl
                        + q0_a * dq0_tl_u)
                + dm_u * q0_tl_a
                + m[row] * dq0_tl_a_u;
            let dq_ll_a_u = dg3_u * q0_a * q0.q_ls * q0.q_ls
                + g3[row] * (dq0_a_u * q0.q_ls * q0.q_ls + 2.0 * q0_a * q0.q_ls * dq0_ls_u)
                + dg2_u * (2.0 * q0.q_ls * q0_ls_a + q0_a * q0.q_ll)
                + g2[row]
                    * (2.0 * dq0_ls_u * q0_ls_a
                        + 2.0 * q0.q_ls * dq0_ls_a_u
                        + dq0_a_u * q0.q_ll
                        + q0_a * dq0_ll_u)
                + dm_u * q0_ll_a
                + m[row] * dq0_ll_a_u;
            dq_tw_a_u.fill(0.0);
            dq_tw_a_u.scaled_add(dq0_u * q0_a * q0.q_t, &d3r);
            dq_tw_a_u.scaled_add(dq0_a_u * q0.q_t + q0_a * dq0_t_u + dq0_u * q0_t_a, &ddr);
            dq_tw_a_u.scaled_add(dq0_t_a_u, &dr);
            dq_lw_a_u.fill(0.0);
            dq_lw_a_u.scaled_add(dq0_u * q0_a * q0.q_ls, &d3r);
            dq_lw_a_u.scaled_add(dq0_a_u * q0.q_ls + q0_a * dq0_ls_u + dq0_u * q0_ls_a, &ddr);
            dq_lw_a_u.scaled_add(dq0_ls_a_u, &dr);

            b.fill(0.0);
            b.slice_mut(s![0..pt]).scaled_add(q_t, &xtr);
            b.slice_mut(s![pt..pt + pls]).scaled_add(q_ls, &xlsr);
            b.slice_mut(s![pt + pls..]).assign(&br);

            c_a.fill(0.0);
            c_a.slice_mut(s![0..pt]).scaled_add(q_t_a, &xtr);
            c_a.slice_mut(s![0..pt]).scaled_add(q_t, &xta.view());
            c_a.slice_mut(s![pt..pt + pls]).scaled_add(q_ls_a, &xlsr);
            c_a.slice_mut(s![pt..pt + pls])
                .scaled_add(q_ls, &xlsa.view());
            c_a.slice_mut(s![pt + pls..]).assign(&qw_a);

            gamma.fill(0.0);
            gamma
                .slice_mut(s![0..pt])
                .scaled_add(q_tt * xi_t_i + q_tl * xi_ls_i + q0.q_t * d_dot_u, &xtr);
            gamma
                .slice_mut(s![pt..pt + pls])
                .scaled_add(q_tl * xi_t_i + q_ll * xi_ls_i + q0.q_ls * d_dot_u, &xlsr);
            gamma.slice_mut(s![pt + pls..]).scaled_add(dq0_u, &dr);

            let q_tw_a_dot_u = q_tw_a.dot(&uw);
            let q_lw_a_dot_u = q_lw_a.dot(&uw);
            gamma_a.fill(0.0);
            gamma_a.slice_mut(s![0..pt]).scaled_add(
                q_tt_a * xi_t_i
                    + q_tt * xi_ta_i
                    + q_tl_a * xi_ls_i
                    + q_tl * xi_lsa_i
                    + q_tw_a_dot_u,
                &xtr,
            );
            gamma_a.slice_mut(s![0..pt]).scaled_add(
                q_tt * xi_t_i + q_tl * xi_ls_i + q0.q_t * d_dot_u,
                &xta.view(),
            );
            gamma_a.slice_mut(s![pt..pt + pls]).scaled_add(
                q_tl_a * xi_t_i
                    + q_tl * xi_ta_i
                    + q_ll_a * xi_ls_i
                    + q_ll * xi_lsa_i
                    + q_lw_a_dot_u,
                &xlsr,
            );
            gamma_a.slice_mut(s![pt..pt + pls]).scaled_add(
                q_tl * xi_t_i + q_ll * xi_ls_i + q0.q_ls * d_dot_u,
                &xlsa.view(),
            );
            gamma_a
                .slice_mut(s![pt + pls..])
                .scaled_add(xi_t_i, &q_tw_a);
            gamma_a.slice_mut(s![pt + pls..]).scaled_add(xi_ta_i, &q_tw);
            gamma_a
                .slice_mut(s![pt + pls..])
                .scaled_add(xi_ls_i, &q_lw_a);
            gamma_a
                .slice_mut(s![pt + pls..])
                .scaled_add(xi_lsa_i, &q_lw);

            let alpha = b.dot(d_beta_flat);
            let alpha_a = c_a.dot(d_beta_flat);

            q_mat.fill(0.0);
            scaled_outer_add(q_mat.slice_mut(s![0..pt, 0..pt]), q_tt, xtr, xtr);
            scaled_outer_add(q_mat.slice_mut(s![0..pt, pt..pt + pls]), q_tl, xtr, xlsr);
            scaled_outer_add(
                q_mat.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                q_ll,
                xlsr,
                xlsr,
            );
            scaled_outer_add(
                q_mat.slice_mut(s![0..pt, pt + pls..]),
                1.0,
                xtr,
                q_tw.view(),
            );
            scaled_outer_add(
                q_mat.slice_mut(s![pt..pt + pls, pt + pls..]),
                1.0,
                xlsr,
                q_lw.view(),
            );
            mirror_upper_to_lower(&mut q_mat);

            r_a.fill(0.0);
            scaled_outer_add(r_a.slice_mut(s![0..pt, 0..pt]), q_tt_a, xtr, xtr);
            scaled_outer_add(r_a.slice_mut(s![0..pt, 0..pt]), q_tt, xta.view(), xtr);
            scaled_outer_add(r_a.slice_mut(s![0..pt, 0..pt]), q_tt, xtr, xta.view());
            scaled_outer_add(r_a.slice_mut(s![0..pt, pt..pt + pls]), q_tl_a, xtr, xlsr);
            scaled_outer_add(
                r_a.slice_mut(s![0..pt, pt..pt + pls]),
                q_tl,
                xta.view(),
                xlsr,
            );
            scaled_outer_add(
                r_a.slice_mut(s![0..pt, pt..pt + pls]),
                q_tl,
                xtr,
                xlsa.view(),
            );
            scaled_outer_add(
                r_a.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                q_ll_a,
                xlsr,
                xlsr,
            );
            scaled_outer_add(
                r_a.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                q_ll,
                xlsa.view(),
                xlsr,
            );
            scaled_outer_add(
                r_a.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                q_ll,
                xlsr,
                xlsa.view(),
            );
            scaled_outer_add(
                r_a.slice_mut(s![0..pt, pt + pls..]),
                1.0,
                xta.view(),
                q_tw.view(),
            );
            scaled_outer_add(
                r_a.slice_mut(s![0..pt, pt + pls..]),
                1.0,
                xtr,
                q_tw_a.view(),
            );
            scaled_outer_add(
                r_a.slice_mut(s![pt..pt + pls, pt + pls..]),
                1.0,
                xlsa.view(),
                q_lw.view(),
            );
            scaled_outer_add(
                r_a.slice_mut(s![pt..pt + pls, pt + pls..]),
                1.0,
                xlsr,
                q_lw_a.view(),
            );
            mirror_upper_to_lower(&mut r_a);

            c_u.fill(0.0);
            scaled_outer_add(c_u.slice_mut(s![0..pt, 0..pt]), dq_tt_u, xtr, xtr);
            scaled_outer_add(c_u.slice_mut(s![0..pt, pt..pt + pls]), dq_tl_u, xtr, xlsr);
            scaled_outer_add(
                c_u.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                dq_ll_u,
                xlsr,
                xlsr,
            );
            scaled_outer_add(
                c_u.slice_mut(s![0..pt, pt + pls..]),
                1.0,
                xtr,
                dq_tw_u.view(),
            );
            scaled_outer_add(
                c_u.slice_mut(s![pt..pt + pls, pt + pls..]),
                1.0,
                xlsr,
                dq_lw_u.view(),
            );
            mirror_upper_to_lower(&mut c_u);

            delta_a.fill(0.0);
            scaled_outer_add(delta_a.slice_mut(s![0..pt, 0..pt]), dq_tt_a_u, xtr, xtr);
            scaled_outer_add(
                delta_a.slice_mut(s![0..pt, 0..pt]),
                dq_tt_u,
                xta.view(),
                xtr,
            );
            scaled_outer_add(
                delta_a.slice_mut(s![0..pt, 0..pt]),
                dq_tt_u,
                xtr,
                xta.view(),
            );
            scaled_outer_add(
                delta_a.slice_mut(s![0..pt, pt..pt + pls]),
                dq_tl_a_u,
                xtr,
                xlsr,
            );
            scaled_outer_add(
                delta_a.slice_mut(s![0..pt, pt..pt + pls]),
                dq_tl_u,
                xta.view(),
                xlsr,
            );
            scaled_outer_add(
                delta_a.slice_mut(s![0..pt, pt..pt + pls]),
                dq_tl_u,
                xtr,
                xlsa.view(),
            );
            scaled_outer_add(
                delta_a.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                dq_ll_a_u,
                xlsr,
                xlsr,
            );
            scaled_outer_add(
                delta_a.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                dq_ll_u,
                xlsa.view(),
                xlsr,
            );
            scaled_outer_add(
                delta_a.slice_mut(s![pt..pt + pls, pt..pt + pls]),
                dq_ll_u,
                xlsr,
                xlsa.view(),
            );
            scaled_outer_add(
                delta_a.slice_mut(s![0..pt, pt + pls..]),
                1.0,
                xta.view(),
                dq_tw_u.view(),
            );
            scaled_outer_add(
                delta_a.slice_mut(s![0..pt, pt + pls..]),
                1.0,
                xtr,
                dq_tw_a_u.view(),
            );
            scaled_outer_add(
                delta_a.slice_mut(s![pt..pt + pls, pt + pls..]),
                1.0,
                xlsa.view(),
                dq_lw_u.view(),
            );
            scaled_outer_add(
                delta_a.slice_mut(s![pt..pt + pls, pt + pls..]),
                1.0,
                xlsr,
                dq_lw_a_u.view(),
            );
            mirror_upper_to_lower(&mut delta_a);

            out.scaled_add(loss_1, &delta_a);
            out.scaled_add(loss_2 * alpha, &r_a);
            out.scaled_add(loss_2 * q_a, &c_u);
            scaled_outer_add(out.view_mut(), loss_2, gamma_a.view(), b.view());
            scaled_outer_add(out.view_mut(), loss_2, b.view(), gamma_a.view());
            scaled_outer_add(out.view_mut(), loss_2, gamma.view(), c_a.view());
            scaled_outer_add(out.view_mut(), loss_2, c_a.view(), gamma.view());
            out.scaled_add(loss_2 * alpha_a, &q_mat);
            scaled_outer_add(out.view_mut(), loss_3 * alpha * q_a, b.view(), b.view());
            scaled_outer_add(out.view_mut(), loss_3 * q_a, gamma.view(), b.view());
            scaled_outer_add(out.view_mut(), loss_3 * q_a, b.view(), gamma.view());
            scaled_outer_add(out.view_mut(), loss_3 * alpha, c_a.view(), b.view());
            scaled_outer_add(out.view_mut(), loss_3 * alpha, b.view(), c_a.view());
            out.scaled_add(loss_3 * alpha * q_a, &q_mat);
            scaled_outer_add(
                out.view_mut(),
                loss_4 * alpha * q_a + loss_3 * alpha_a,
                b.view(),
                b.view(),
            );
        }
        mirror_upper_to_lower(&mut out);
        Ok(out)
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
            .order2_rows(BinomialWiggleRowOuter::Observed)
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
        let rows = program.order2_rows(BinomialWiggleRowOuter::ExpectedInformation)?;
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
        let rows = program.expected_first_directional_rows(&d_eta_t, &d_eta_ls, u_w.view())?;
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
        let rows = program.expected_second_directional_rows(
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
