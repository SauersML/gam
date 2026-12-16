//! What one row's primary-space calculus carries: the denested cells with their fixed partials, the
//! base of the flexible contractions, the timepoint derivatives and the location indices.

use super::*;

pub(crate) struct DenestedCellPrimaryFixedPartials {
    pub(crate) dc_da: [f64; 4],
    pub(crate) dc_daa: [f64; 4],
    pub(crate) dc_daaa: [f64; 4],
    pub(crate) coeff_u: Vec<[f64; 4]>,
    pub(crate) coeff_au: Vec<[f64; 4]>,
    pub(crate) coeff_bu: Vec<[f64; 4]>,
    pub(crate) coeff_aau: Vec<[f64; 4]>,
    pub(crate) coeff_abu: Vec<[f64; 4]>,
    pub(crate) coeff_bbu: Vec<[f64; 4]>,
    pub(crate) coeff_aaau: Vec<[f64; 4]>,
    pub(crate) coeff_aabu: Vec<[f64; 4]>,
    pub(crate) coeff_abbu: Vec<[f64; 4]>,
    pub(crate) coeff_bbbu: Vec<[f64; 4]>,
}

/// Pre-computed calibration data for a single timepoint evaluation, built once
/// per (a, b, β_h, β_w) and reused across the three passes (F, D, D_uv) that
/// previously each rebuilt it independently: the Gaussian law's partition cells,
/// or the nodes of the declared finite law the fit anchors on (gam#2948).
pub(crate) enum CachedPartitionCells {
    Gaussian(Vec<CachedCellEntry>),
    /// The law's nodes, with the probit-frailty scale `s` the index carries.
    Law {
        nodes: Vec<CachedLawNode>,
        scale: f64,
    },
}

/// Direction-independent per-row state for the flex third-order contraction.
///
/// Built once per row by `build_row_flex_third_base_with_states` and reused
/// across every coefficient axis of a Jeffreys all-axes sweep so the intercept
/// solves, cached partitions, and exact base timepoints are paid once instead
/// of `p` times. See `row_flex_third_contract_from_base`.
pub(crate) struct FlexThirdRowBase {
    pub(crate) row: usize,
    pub(crate) p: usize,
    pub(crate) qd1: f64,
    pub(crate) q0: f64,
    pub(crate) q1: f64,
    pub(crate) q0_index: usize,
    pub(crate) q1_index: usize,
    pub(crate) a0: f64,
    pub(crate) a1: f64,
    pub(crate) g: f64,
    /// The absorbed-influence index offset `o_infl[row]` that the directional
    /// timepoints read, exactly as the single-direction contraction reads it.
    pub(crate) o_infl: f64,
    pub(crate) beta_h: Option<Array1<f64>>,
    pub(crate) beta_w: Option<Array1<f64>>,
    pub(crate) entry_cached: CachedPartitionCells,
    pub(crate) exit_cached: CachedPartitionCells,
    pub(crate) entry_base:
        crate::survival::marginal_slope::timepoint_exact::flex_jet::FlexTimepointBasePack,
    pub(crate) exit_base:
        crate::survival::marginal_slope::timepoint_exact::flex_jet::FlexTimepointBasePack,
}

pub(crate) struct CachedCellEntry {
    pub(crate) partition_cell: exact_kernel::DenestedPartitionCell,
    pub(crate) state: exact_kernel::CellMomentState,
    pub(crate) fixed: DenestedCellPrimaryFixedPartials,
}

/// One node `u_k` of a declared finite law at a timepoint's solved intercept `a`
/// and slope `b` (gam#2948). The de-nested index there is
/// `η_k = s·(U + b·h(u_k) + w(U))` with `U = a + b·u_k`: the score warp is read at
/// the fixed node, the link deviation at `U`, and each basis function enters
/// linearly in its own coefficient.
pub(crate) struct CachedLawNode {
    pub(crate) node: f64,
    pub(crate) weight: f64,
    /// `h(u_k)`, zero without a score warp.
    pub(crate) score_value: f64,
    /// `(primary axis, H_j(u_k))` for each score-warp basis function not zero at the node.
    pub(crate) score_basis: Vec<(usize, f64)>,
    /// `[w, w′, w″, w‴]` at `U`, zero without a link deviation.
    pub(crate) link_stack: [f64; 4],
    /// `(primary axis, [W_j, W_j′, W_j″, W_j‴])` at `U` for each link basis function
    /// not identically zero there.
    pub(crate) link_basis: Vec<(usize, [f64; 4])>,
}

pub(crate) struct SurvivalFlexTimepointExact {
    pub(crate) eta: f64,
    pub(crate) chi: f64,
    pub(crate) d: f64,
    pub(crate) eta_u: Array1<f64>,
    pub(crate) eta_uv: Array2<f64>,
    pub(crate) chi_u: Array1<f64>,
    pub(crate) chi_uv: Array2<f64>,
    pub(crate) d_u: Array1<f64>,
    pub(crate) d_uv: Array2<f64>,
}

pub(crate) struct SurvivalFlexTimepointFirstOrderExact {
    pub(crate) eta: f64,
    pub(crate) chi: f64,
    pub(crate) d: f64,
    pub(crate) eta_u: Array1<f64>,
    pub(crate) chi_u: Array1<f64>,
    pub(crate) d_u: Array1<f64>,
}

#[derive(Clone)]
pub(crate) struct SurvivalMarginalSlopeDynamicRowValues {
    pub(crate) q0: f64,
    pub(crate) q1: f64,
    pub(crate) qd1: f64,
}
