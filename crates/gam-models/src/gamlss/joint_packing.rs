//! Pure dense block-assembly helpers that pack per-parameter score vectors and
//! symmetric Hessian blocks into the joint (location, scale) layout.
//! Each is a dependency-free `Array{1,2}` slice-assign kernel relocated verbatim
//! from `gamlss.rs`; the parent re-imports them so every call site is unchanged.

use super::mirror_upper_to_lower;
use ndarray::{Array1, Array2, s};

pub(crate) fn gaussian_pack_joint_score(
    scoremu: &Array1<f64>,
    score_ls: &Array1<f64>,
) -> Array1<f64> {
    let pmu = scoremu.len();
    let p_ls = score_ls.len();
    let mut out = Array1::<f64>::zeros(pmu + p_ls);
    out.slice_mut(s![0..pmu]).assign(scoremu);
    out.slice_mut(s![pmu..pmu + p_ls]).assign(score_ls);
    out
}

pub(crate) fn gaussian_pack_joint_symmetrichessian(
    hmumu: &Array2<f64>,
    hmu_ls: &Array2<f64>,
    h_ls_ls: &Array2<f64>,
) -> Array2<f64> {
    let pmu = hmumu.nrows();
    let p_ls = h_ls_ls.nrows();
    let total = pmu + p_ls;
    let mut out = Array2::<f64>::zeros((total, total));
    out.slice_mut(s![0..pmu, 0..pmu]).assign(hmumu);
    out.slice_mut(s![0..pmu, pmu..total]).assign(hmu_ls);
    out.slice_mut(s![pmu..total, pmu..total]).assign(h_ls_ls);
    mirror_upper_to_lower(&mut out);
    out
}
