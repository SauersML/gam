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

use super::family::BernoulliMarginalSlopeFamily;
use super::exact_eval_cache::BernoulliMarginalSlopeExactEvalCache;
use super::hessian_paths::CachedDenestedCellMoments;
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

/// The primaries a calibration cell's coefficient jet can be nonzero on: the
/// slope, always, then every score and link column whose span the cell's
/// probe point lands in, ascending. Every other primary's coefficient
/// polynomials are identically zero on the cell, so each contraction with it
/// in a slot is an exact zero, and a cell's work is quadratic in this set
/// rather than in the row's primary width.
pub(super) fn sorted_active_primaries(active: &mut Vec<usize>) {
    active.sort_unstable();
    active.dedup();
}
