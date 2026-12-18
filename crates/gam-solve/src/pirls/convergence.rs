/// The rounding band of a penalized objective `½·(s·D + βᵀSβ)` of magnitude
/// `magnitude`, evaluated over `n` rows and `p` coefficients.
///
/// The deviance accumulates `n` per-row terms and the penalty `p²` products, so
/// two evaluations that differ by less than `γ_{n+p²}·u·magnitude` differ by
/// arithmetic, not by progress (`γ_k` is Wilkinson's growth factor for a
/// `k`-term accumulation, `u` the unit roundoff). It is a LOWER bound: the
/// per-row terms of a likelihood can cancel (a survival log-density can be
/// positive), and so can the products in a predictor `xᵢ·β` and in `βᵀSβ`,
/// whose rounding goes into the value. That is the safe direction for a
/// certificate built on this band, which can refuse more, never certify more,
/// but a rise beyond the band is no proof that a step overshot. A Jeffreys term
/// is a `p`-term log-det on top and is covered by the `p²` count.
#[inline]
pub(super) fn objective_rounding_band(n: usize, p: usize, magnitude: f64) -> f64 {
    // `accumulation_growth` IS `γ_k = k·u/(1 − k·u)`: the unit roundoff is
    // already inside it. Multiplying by `u` again made the band `k·u²·|F|`,
    // sixteen orders below the arithmetic, so the LM rejection floor was
    // zero, every plateau step was judged on its noise, the damping climbed
    // past its ceiling and the shape-constrained and warm-started P-IRLS
    // fixtures exited with unpolished KKT residuals (#2668).
    gam_linalg::roundoff::accumulation_growth(n + p * p) * magnitude.abs()
}
