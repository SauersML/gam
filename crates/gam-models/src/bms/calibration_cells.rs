//! The partition cells a standard-normal BMS FLEX row's third and fourth
//! contractions are summed over.
//!
//! The calibration `F(a, θ) = ∫ Φ(η(z; a, θ)) φ(z) dz − μ(q)` is split at the
//! row's partition cells. On each cell `η` is one cubic in `z`, so every
//! derivative of `F` is a sum over cells of `∫ W(η)·P(z) φ(z) dz`: a Hermite
//! weight of `η` times a product of the cell's coefficient polynomials, which is
//! a cubic per primary drawn from the score span at `z` and the link span at
//! `u = a + b·z`. The kernel evaluates those integrals from the cell's moments.
//! A finite latent law has no cells: `super::empirical_flex_row` sums its nodes.

use super::cell_moment_assembly::{fill_link_basis_cell_coeff_jet, fill_score_basis_cell_coeff_jet};
use super::exact_eval_cache::BernoulliMarginalSlopeExactEvalCache;
use super::family::BernoulliMarginalSlopeFamily;
use super::hessian_paths::{
    COEFF_SUPPORT_BHW, COEFF_SUPPORT_BW, CachedDenestedCellMoments, PrimarySlices,
};
use super::*;
use std::borrow::Cow;

/// The kernel's contractions over one cell: `r, s, t, u` are the coefficient
/// polynomials of the derivative's slots, and `rs`, `rst`, .. those of their
/// joint derivatives.
impl CachedDenestedCellMoments {
    #[inline]
    pub(super) fn first(&self, r: &[f64]) -> Result<f64, String> {
        exact_kernel::cell_first_derivative_from_moments(r, &self.state.moments)
    }

    #[inline]
    pub(super) fn second(&self, r: &[f64], s: &[f64], rs: &[f64]) -> Result<f64, String> {
        exact_kernel::cell_second_derivative_from_moments(
            self.partition_cell.cell,
            r,
            s,
            rs,
            &self.state.moments,
        )
    }

    #[inline]
    pub(super) fn third(
        &self,
        r: &[f64],
        s: &[f64],
        t: &[f64],
        rs: &[f64],
        rt: &[f64],
        st: &[f64],
        rst: &[f64],
    ) -> Result<f64, String> {
        exact_kernel::cell_third_derivative_from_moments(
            self.partition_cell.cell,
            r,
            s,
            t,
            rs,
            rt,
            st,
            rst,
            &self.state.moments,
        )
    }

    #[inline]
    pub(super) fn fourth(
        &self,
        r: &[f64],
        s: &[f64],
        t: &[f64],
        u: &[f64],
        rs: &[f64],
        rt: &[f64],
        ru: &[f64],
        st: &[f64],
        su: &[f64],
        tu: &[f64],
        rst: &[f64],
        rsu: &[f64],
        rtu: &[f64],
        stu: &[f64],
        rstu: &[f64],
    ) -> Result<f64, String> {
        exact_kernel::cell_fourth_derivative_from_moments(
            self.partition_cell.cell,
            r,
            s,
            t,
            u,
            rs,
            rt,
            ru,
            st,
            su,
            tu,
            rst,
            rsu,
            rtu,
            stu,
            rstu,
            &self.state.moments,
        )
    }

    /// The adjoints of [`Self::second`] on its free slot `s` and its joint slot
    /// `rs`.
    pub(super) fn second_direction_adjoint(
        &self,
        first_r: &[f64; 4],
        scalar_adjoint: f64,
        first_s_adjoint: &mut [f64; 4],
        second_adjoint: &mut [f64; 4],
    ) -> Result<(), String> {
        let cell = self.partition_cell.cell;
        let moments: &[f64] = &self.state.moments;
        if moments.len() < 10 {
            return Err(format!(
                "insufficient reduced moments for second-derivative adjoint: need 10, have {}",
                moments.len()
            ));
        }
        let scale = scalar_adjoint / std::f64::consts::TAU;
        let eta = [cell.c0, cell.c1, cell.c2, cell.c3];
        for k in 0..4 {
            second_adjoint[k] += scale * moments[k];
        }
        for s_idx in 0..4 {
            let mut eta_r_moment = 0.0;
            for (eta_idx, &eta_value) in eta.iter().enumerate() {
                for (r_idx, &r_value) in first_r.iter().enumerate() {
                    eta_r_moment += eta_value * r_value * moments[eta_idx + r_idx + s_idx];
                }
            }
            first_s_adjoint[s_idx] -= scale * eta_r_moment;
        }
        Ok(())
    }

    /// The adjoints of [`Self::third`] on its free slot `t` and the joint slots
    /// that hold it.
    pub(super) fn third_direction_adjoint(
        &self,
        first_r: &[f64; 4],
        first_s: &[f64; 4],
        second_rs: &[f64; 4],
        scalar_adjoint: f64,
        first_t_adjoint: &mut [f64; 4],
        second_rt_adjoint: &mut [f64; 4],
        second_st_adjoint: &mut [f64; 4],
        third_rst_adjoint: &mut [f64; 4],
    ) -> Result<(), String> {
        let cell = self.partition_cell.cell;
        let moments: &[f64] = &self.state.moments;
        if moments.len() < 16 {
            return Err(format!(
                "insufficient reduced moments for third-derivative adjoint: need 16, have {}",
                moments.len()
            ));
        }
        let scale = scalar_adjoint / std::f64::consts::TAU;
        let eta = [cell.c0, cell.c1, cell.c2, cell.c3];
        let mut eta_sq_minus_one = [0.0; 7];
        for (i, &eta_i) in eta.iter().enumerate() {
            for (j, &eta_j) in eta.iter().enumerate() {
                eta_sq_minus_one[i + j] += eta_i * eta_j;
            }
        }
        eta_sq_minus_one[0] -= 1.0;

        for k in 0..4 {
            third_rst_adjoint[k] += scale * moments[k];
        }
        for coeff_idx in 0..4 {
            let mut eta_s_moment = 0.0;
            let mut eta_r_moment = 0.0;
            for (eta_idx, &eta_value) in eta.iter().enumerate() {
                for basis_idx in 0..4 {
                    eta_s_moment +=
                        eta_value * first_s[basis_idx] * moments[eta_idx + coeff_idx + basis_idx];
                    eta_r_moment +=
                        eta_value * first_r[basis_idx] * moments[eta_idx + coeff_idx + basis_idx];
                }
            }
            second_rt_adjoint[coeff_idx] -= scale * eta_s_moment;
            second_st_adjoint[coeff_idx] -= scale * eta_r_moment;
        }
        for t_idx in 0..4 {
            let mut linear_second = 0.0;
            for (eta_idx, &eta_value) in eta.iter().enumerate() {
                for (second_idx, &second_value) in second_rs.iter().enumerate() {
                    linear_second +=
                        eta_value * second_value * moments[eta_idx + second_idx + t_idx];
                }
            }
            let mut cubic_product = 0.0;
            for (eta_idx, &eta_value) in eta_sq_minus_one.iter().enumerate() {
                for (r_idx, &r_value) in first_r.iter().enumerate() {
                    for (s_idx, &s_value) in first_s.iter().enumerate() {
                        cubic_product += eta_value
                            * r_value
                            * s_value
                            * moments[eta_idx + r_idx + s_idx + t_idx];
                    }
                }
            }
            first_t_adjoint[t_idx] += scale * (cubic_product - linear_second);
        }
        Ok(())
    }
}

impl BernoulliMarginalSlopeFamily {
    /// `row`'s partition cells at `(a, b, β)` with their moments through
    /// `degree`: a prebuilt bundle's where one covers them, else evaluated here.
    pub(super) fn standard_normal_row_cells<'c>(
        &self,
        cache: &'c BernoulliMarginalSlopeExactEvalCache,
        row: usize,
        a: f64,
        b: f64,
        beta_h: Option<&Array1<f64>>,
        beta_w: Option<&Array1<f64>>,
        degree: usize,
    ) -> Result<Cow<'c, [CachedDenestedCellMoments]>, String> {
        for built in [21usize, 15] {
            if built >= degree
                && let Some(cells) = self
                    .existing_bundle_for_degree(cache, built)?
                    .and_then(|bundle| bundle.row(row, degree))
            {
                return Ok(Cow::Borrowed(cells));
            }
        }
        self.denested_partition_cells(a, b, beta_h, beta_w)?
            .into_iter()
            .map(|partition_cell| {
                exact_kernel::evaluate_cell_derivative_moments_uncached(partition_cell.cell, degree)
                    .map(|state| CachedDenestedCellMoments {
                        partition_cell,
                        state,
                    })
            })
            .collect::<Result<Vec<_>, String>>()
            .map(Cow::Owned)
    }
}

/// The coefficient cubics of the row's index at one point of its score and link
/// spans: the intercept's derivatives `∂ⁱc/∂aⁱ` and, for every primary `p`, `∂c/∂θ_p`
/// with its derivatives in `(a, b)` through order three.
pub(super) struct IndexCoefficients {
    r: usize,
    h: Option<std::ops::Range<usize>>,
    w: Option<std::ops::Range<usize>>,
    pub(super) a: [f64; 4],
    pub(super) aa: [f64; 4],
    pub(super) aaa: [f64; 4],
    /// `r` cubics for each of `1, a, b, aa, ab, bb, aaa, aab, abb, bbb`.
    families: Vec<[f64; 4]>,
    /// The primaries whose cubics can be nonzero here, ascending: the slope, and
    /// the score and link columns whose spans hold the point. Every contraction
    /// with another primary in a slot is an exact zero, so a cell's work is
    /// quadratic in this set rather than in the row's primary width.
    pub(super) active: Vec<usize>,
}

impl IndexCoefficients {
    pub(super) fn view(&self) -> SparsePrimaryCoeffJetView<'_> {
        let family = |slot: usize| &self.families[slot * self.r..(slot + 1) * self.r];
        SparsePrimaryCoeffJetView::new(
            1,
            self.h.as_ref(),
            self.w.as_ref(),
            family(0),
            family(1),
            family(2),
            family(3),
            family(4),
            family(5),
            family(6),
            family(7),
            family(8),
            family(9),
        )
    }

    /// The cubics contracted with a direction of the primaries.
    pub(super) fn along(&self, direction: &Array1<f64>) -> DirectedCoefficients {
        let jet = self.view();
        let mut out = DirectedCoefficients {
            c: jet.directional_family(jet.first, direction, COEFF_SUPPORT_BHW),
            a: jet.directional_family(jet.a_first, direction, COEFF_SUPPORT_BW),
            aa: jet.directional_family(jet.aa_first, direction, COEFF_SUPPORT_BW),
            u: vec![[0.0; 4]; self.r],
            au: vec![[0.0; 4]; self.r],
        };
        for &p in &self.active {
            out.u[p] =
                jet.param_directional_from_b_family(jet.b_first, p, direction, COEFF_SUPPORT_BHW);
            out.au[p] =
                jet.param_directional_from_b_family(jet.ab_first, p, direction, COEFF_SUPPORT_BW);
        }
        out
    }
}

/// `∂c/∂d` along a direction `d`, with its derivatives in `a`, in each primary
/// (`u`) and in both (`au`).
pub(super) struct DirectedCoefficients {
    pub(super) c: [f64; 4],
    pub(super) a: [f64; 4],
    pub(super) aa: [f64; 4],
    pub(super) u: Vec<[f64; 4]>,
    pub(super) au: Vec<[f64; 4]>,
}

fn add_symmetric(out: &mut Array2<f64>, left: usize, right: usize, value: f64) {
    out[[left, right]] += value;
    if left != right {
        out[[right, left]] += value;
    }
}

/// The calibration's partials in the intercept and the primaries, each at the
/// others fixed, through second order in the primaries.
pub(super) struct CalibrationSums {
    pub(super) a: f64,
    pub(super) aa: f64,
    pub(super) aaa: f64,
    pub(super) u: Array1<f64>,
    pub(super) au: Array1<f64>,
    pub(super) aau: Array1<f64>,
    pub(super) uv: Array2<f64>,
    pub(super) auv: Array2<f64>,
}

impl CalibrationSums {
    pub(super) fn zero(r: usize) -> Self {
        Self {
            a: 0.0,
            aa: 0.0,
            aaa: 0.0,
            u: Array1::zeros(r),
            au: Array1::zeros(r),
            aau: Array1::zeros(r),
            uv: Array2::zeros((r, r)),
            auv: Array2::zeros((r, r)),
        }
    }

    pub(super) fn add_cell(
        &mut self,
        cell: &CachedDenestedCellMoments,
        at: &IndexCoefficients,
    ) -> Result<(), String> {
        let jet = at.view();
        self.a += cell.first(&at.a)?;
        self.aa += cell.second(&at.a, &at.a, &at.aa)?;
        self.aaa += cell.third(&at.a, &at.a, &at.a, &at.aa, &at.aa, &at.aa, &at.aaa)?;
        for (position, &left) in at.active.iter().enumerate() {
            let (c_l, c_al) = (&jet.first[left], &jet.a_first[left]);
            self.u[left] += cell.first(c_l)?;
            self.au[left] += cell.second(&at.a, c_l, c_al)?;
            self.aau[left] +=
                cell.third(&at.a, &at.a, c_l, &at.aa, c_al, c_al, &jet.aa_first[left])?;
            for &right in &at.active[position..] {
                let (c_r, c_ar) = (&jet.first[right], &jet.a_first[right]);
                let c_lr = jet.pair_from_b_family(jet.b_first, left, right, COEFF_SUPPORT_BHW);
                let c_alr = jet.pair_from_b_family(jet.ab_first, left, right, COEFF_SUPPORT_BW);
                add_symmetric(&mut self.uv, left, right, cell.second(c_l, c_r, &c_lr)?);
                let auv = cell.third(&at.a, c_l, c_r, c_al, c_ar, &c_lr, &c_alr)?;
                add_symmetric(&mut self.auv, left, right, auv);
            }
        }
        Ok(())
    }
}

/// The derivatives of [`CalibrationSums`]' `a`, `aa`, `au` and `uv` along
/// directions of the primaries, one block per direction.
pub(super) struct DirectedSums {
    pub(super) a: Vec<f64>,
    pub(super) aa: Vec<f64>,
    pub(super) au: Vec<f64>,
    pub(super) uv: Vec<f64>,
}

impl DirectedSums {
    pub(super) fn zero(directions: usize, r: usize) -> Self {
        Self {
            a: vec![0.0; directions],
            aa: vec![0.0; directions],
            au: vec![0.0; directions * r],
            uv: vec![0.0; directions * r * r],
        }
    }

    pub(super) fn add_cell(
        &mut self,
        index: usize,
        direction: &Array1<f64>,
        cell: &CachedDenestedCellMoments,
        at: &IndexCoefficients,
        along: &DirectedCoefficients,
    ) -> Result<(), String> {
        let (jet, r) = (at.view(), at.r);
        self.a[index] += cell.second(&at.a, &along.c, &along.a)?;
        self.aa[index] +=
            cell.third(&at.a, &at.a, &along.c, &at.aa, &along.a, &along.a, &along.aa)?;
        for (position, &left) in at.active.iter().enumerate() {
            let c_l = &jet.first[left];
            self.au[index * r + left] += cell.third(
                &at.a,
                c_l,
                &along.c,
                &jet.a_first[left],
                &along.a,
                &along.u[left],
                &along.au[left],
            )?;
            for &right in &at.active[position..] {
                let c_lr = jet.pair_from_b_family(jet.b_first, left, right, COEFF_SUPPORT_BHW);
                let c_lrd = jet.pair_directional_from_bb_family(
                    jet.bb_first,
                    left,
                    right,
                    direction,
                    COEFF_SUPPORT_BW,
                );
                let value = cell.third(
                    c_l,
                    &jet.first[right],
                    &along.c,
                    &c_lr,
                    &along.u[left],
                    &along.u[right],
                    &c_lrd,
                )?;
                self.uv[(index * r + left) * r + right] += value;
                if left != right {
                    self.uv[(index * r + right) * r + left] += value;
                }
            }
        }
        Ok(())
    }
}

impl BernoulliMarginalSlopeFamily {
    /// The index's coefficient cubics at score `z`, whose spans gave `partials`.
    pub(super) fn index_coefficients(
        &self,
        primary: &PrimarySlices,
        partials: &ObservedDenestedCellPartials,
        z: f64,
        a: f64,
        b: f64,
    ) -> Result<IndexCoefficients, String> {
        let r = primary.total;
        let scale = self.probit_frailty_scale();
        let mut families = vec![[0.0; 4]; 10 * r];
        let mut active = vec![1usize];
        let mut blocks = families.chunks_exact_mut(r);
        let [c, ca, cb, caa, cab, cbb, caaa, caab, cabb, cbbb]: [&mut [[f64; 4]]; 10] =
            std::array::from_fn(|_| blocks.next().expect("ten families of r cubics"));
        c[1] = partials.dc_db;
        ca[1] = partials.dc_dab;
        cb[1] = partials.dc_dbb;
        caa[1] = partials.dc_daab;
        cab[1] = partials.dc_dabb;
        cbb[1] = partials.dc_dbbb;
        if let (Some(range), Some(runtime)) = (primary.h.as_ref(), self.score_warp.as_ref()) {
            Self::for_each_deviation_basis_cubic_at(runtime, range, z, "score-warp", |_, p, span| {
                active.push(p);
                fill_score_basis_cell_coeff_jet(p, span, b, scale, c, cb);
                Ok(())
            })?;
        }
        if let (Some(range), Some(runtime)) = (primary.w.as_ref(), self.link_dev.as_ref()) {
            let u = a + b * z;
            Self::for_each_deviation_basis_cubic_at(runtime, range, u, "link-wiggle", |_, p, span| {
                active.push(p);
                fill_link_basis_cell_coeff_jet(p, span, a, b, scale, c, ca, cb, caa, cab, cbb);
                let (aaa, aab, abb, bbb) = exact_kernel::link_basis_cell_third_partials(span);
                caaa[p] = scale_coeff4(aaa, scale);
                caab[p] = scale_coeff4(aab, scale);
                cabb[p] = scale_coeff4(abb, scale);
                cbbb[p] = scale_coeff4(bbb, scale);
                Ok(())
            })?;
        }
        active.sort_unstable();
        active.dedup();
        Ok(IndexCoefficients {
            r,
            h: primary.h.clone(),
            w: primary.w.clone(),
            a: partials.dc_da,
            aa: partials.dc_daa,
            aaa: partials.dc_daaa,
            families,
            active,
        })
    }

    /// [`Self::index_coefficients`] on a partition cell.
    pub(super) fn cell_coefficients(
        &self,
        primary: &PrimarySlices,
        cell: &exact_kernel::DenestedPartitionCell,
        a: f64,
        b: f64,
    ) -> Result<IndexCoefficients, String> {
        let partials = ObservedDenestedCellPartials::on_spans(
            cell.score_span,
            cell.link_span,
            a,
            b,
            self.probit_frailty_scale(),
        );
        let z = exact_kernel::interval_probe_point(cell.cell.left, cell.cell.right)?;
        self.index_coefficients(primary, &partials, z, a, b)
    }
}
