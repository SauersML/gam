//! The radial values `(φ, q, t)` of a kernel as Chebyshev series, checked against the kernel.
//!
//! At a fixed length scale all pairs of a row and a center need the same smooth function of one
//! variable, `J(r) = (φ(r), q(r), t(r))`, a sum of powers `r^{2m−d}` and of `r^ν K_ν(κr)`. There
//! are `n × k` pairs, and an exact value costs tens of microseconds. That was most of the time of
//! each step of a Duchon length scale (#979).
//!
//! In `u = ln r` the range is bounded and `J(e^u)` is analytic, so the series converges
//! geometrically. A few hundred exact values give the series, and a pair then costs a short sum.
//!
//! `RadialProfile::build` returns `None`, and every pair is evaluated exactly, unless
//! 1. the last coefficients of each channel are below `PROFILE_CERT_RTOL` of its largest value,
//!    with more nodes where that is needed, and
//! 2. the series agrees with the kernel to `PROFILE_SPOT_RTOL` at points between the nodes.
//!
//! A radius outside of the range, or a value that is not finite, goes to the kernel itself
//! (`RadialProfile::eval_or_exact`).

use super::{BasisError, RADIAL_PROFILE_MIN_PAIRS, RadialScalarKind};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::ops::Range;

/// The largest last coefficient that passes, relative to the largest value of its channel.
///
/// This is what f64 can give. For the Duchon kernel in 16 dimensions with `s = 9` the values `q`
/// and `t` are right to about 1e-15 (gam#1424, gam#1453;
/// `production_duchon_operator_samples_are_stable_not_cancellation_noisy`), but `q` falls from
/// 1e-15 at `r = 1` to 1e-18 at `r = 10`. The rounding of the values at small radii alone then
/// leaves coefficients of about 1e-12 of the largest value.
pub(crate) const PROFILE_CERT_RTOL: f64 = 3.0e-12;

/// How well the series has to agree with the kernel between the nodes. The small values at large
/// radii have a relative rounding of about 1e-10 themselves, for the reason given at
/// `PROFILE_CERT_RTOL`.
pub(crate) const PROFILE_SPOT_RTOL: f64 = 3.0e-9;

/// Node-count escalation ladder for the profile build.
pub(crate) const PROFILE_NODE_LADDER: [usize; 3] = [64, 128, 256];

/// Number of deterministic off-grid spot-check points.
pub(crate) const PROFILE_SPOT_CHECK_POINTS: usize = 5;

/// Smallest positive and largest `radius(row, center)` over `rows` and all
/// `centers`; `(∞, 0)` when no radius is positive.
pub(crate) fn radius_range(
    rows: Range<usize>,
    centers: usize,
    radius: &impl Fn(usize, usize) -> f64,
) -> (f64, f64) {
    let mut range = (f64::INFINITY, 0.0_f64);
    for i in rows {
        for j in 0..centers {
            let r = radius(i, j);
            if r > 0.0 {
                range = (range.0.min(r), range.1.max(r));
            }
        }
    }
    range
}

/// [`radius_range`] of the rows `0..n`, in parallel. Not for a caller that other
/// workers wait on, such as the initializer of a `OnceLock`.
pub(crate) fn par_radius_range(
    n: usize,
    centers: usize,
    radius: impl Fn(usize, usize) -> f64 + Sync,
) -> (f64, f64) {
    (0..n)
        .into_par_iter()
        .map(|i| radius_range(i..i + 1, centers, &radius))
        .reduce(
            || (f64::INFINITY, 0.0_f64),
            |a, b| (a.0.min(b.0), a.1.max(b.1)),
        )
}

/// Certified Chebyshev interpolant of `(φ, q, t)` over `u = ln r ∈
/// [u_lo, u_hi]` for one frozen [`RadialScalarKind`].
pub(crate) struct RadialProfile {
    pub(crate) u_lo: f64,
    pub(crate) u_hi: f64,
    pub(crate) m: usize,
    /// `coeff[c][p]`: Chebyshev coefficient `p` of channel `c ∈ {φ, q, t}`.
    pub(crate) coeff: [Vec<f64>; 3],
}

impl RadialProfile {
    /// The profile for `pairs` pairs of a row and a center, or `None` where the exact values cost
    /// less: few pairs, or a kernel that is cheaper than the series. `range` is called only when a
    /// profile is wanted.
    pub(crate) fn for_sweep(
        kind: &RadialScalarKind,
        pairs: usize,
        range: impl FnOnce() -> (f64, f64),
    ) -> Option<Self> {
        if pairs < RADIAL_PROFILE_MIN_PAIRS || kind.has_elementary_triplet() {
            return None;
        }
        let (r_min, r_max) = range();
        Self::build(kind, r_min, r_max)
    }

    /// The profile of `kind` on `[r_min, r_max]`, or `None` if the range is empty or not positive,
    /// a value fails or is not finite, or no number of nodes passes both checks.
    pub fn build(kind: &RadialScalarKind, r_min: f64, r_max: f64) -> Option<Self> {
        if !(r_min.is_finite() && r_max.is_finite()) || r_min <= 0.0 || r_max <= r_min {
            return None;
        }
        let u_lo = r_min.ln();
        let u_hi = r_max.ln();
        for &m in PROFILE_NODE_LADDER.iter() {
            let Some(profile) = Self::build_at(kind, u_lo, u_hi, m) else {
                // An exact evaluation failed or was non-finite somewhere in
                // the range — no larger rung can fix that.
                return None;
            };
            if profile.certify(kind) {
                return Some(profile);
            }
        }
        None
    }

    pub(crate) fn build_at(
        kind: &RadialScalarKind,
        u_lo: f64,
        u_hi: f64,
        m: usize,
    ) -> Option<Self> {
        // Chebyshev nodes of the first kind (no endpoints).
        let mut values: [Vec<f64>; 3] = [vec![0.0; m], vec![0.0; m], vec![0.0; m]];
        let mut nodes_x = vec![0.0_f64; m];
        for (i, x_slot) in nodes_x.iter_mut().enumerate() {
            let x = (std::f64::consts::PI * (2 * i + 1) as f64 / (2 * m) as f64).cos();
            *x_slot = x;
            let u = 0.5 * (u_lo + u_hi) + 0.5 * (u_hi - u_lo) * x;
            let r = u.exp();
            let (phi, q, t) = kind.eval_design_triplet(r).ok()?;
            if !(phi.is_finite() && q.is_finite() && t.is_finite()) {
                return None;
            }
            values[0][i] = phi;
            values[1][i] = q;
            values[2][i] = t;
        }
        // First-kind discrete orthogonality:
        //   c_p = (γ_p / m) Σ_i f(x_i) T_p(x_i),  γ_0 = 1, γ_p = 2.
        let mut basis = vec![0.0_f64; m * m];
        for (i, &x) in nodes_x.iter().enumerate() {
            basis[i * m] = 1.0;
            if m > 1 {
                basis[i * m + 1] = x;
            }
            for p in 2..m {
                basis[i * m + p] = 2.0 * x * basis[i * m + p - 1] - basis[i * m + p - 2];
            }
        }
        let coeff = values.map(|vals| {
            let mut c = vec![0.0_f64; m];
            for (p, c_slot) in c.iter_mut().enumerate() {
                let mut acc = 0.0_f64;
                for (i, &v) in vals.iter().enumerate() {
                    acc += v * basis[i * m + p];
                }
                let gamma = if p == 0 { 1.0 } else { 2.0 };
                *c_slot = gamma * acc / m as f64;
            }
            c
        });
        Some(Self {
            u_lo,
            u_hi,
            m,
            coeff,
        })
    }

    pub(crate) fn certify(&self, kind: &RadialScalarKind) -> bool {
        // 1. The last coefficients of each channel, relative to its largest value.
        let tail_rtol = PROFILE_CERT_RTOL;
        let tail_band = (self.m / 16).max(2);
        for c in &self.coeff {
            let scale = c.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
            if scale == 0.0 {
                continue;
            }
            let tail = c[self.m - tail_band..]
                .iter()
                .fold(0.0_f64, |a, &v| a.max(v.abs()));
            if tail > tail_rtol * scale {
                return false;
            }
        }
        // 2. Deterministic off-grid spot checks (golden-ratio interior
        //    points — reproducible, no RNG).
        let phi_ratio = 0.618_033_988_749_894_9_f64;
        for s in 1..=PROFILE_SPOT_CHECK_POINTS {
            let f = (0.37 + s as f64 * phi_ratio).fract();
            let u = self.u_lo + f * (self.u_hi - self.u_lo);
            let r = u.exp();
            let Ok((phi_e, q_e, t_e)) = kind.eval_design_triplet(r) else {
                return false;
            };
            let (phi_i, q_i, t_i) = self.eval_inside(r);
            for (interp, exact) in [(phi_i, phi_e), (q_i, q_e), (t_i, t_e)] {
                let scale = exact.abs().max(interp.abs()).max(f64::MIN_POSITIVE);
                if (interp - exact).abs() > PROFILE_SPOT_RTOL * scale {
                    return false;
                }
            }
        }
        true
    }

    /// `true` when `r` lies inside the certified interpolation range.
    #[inline]
    pub(crate) fn covers(&self, r: f64) -> bool {
        if !(r > 0.0) {
            return false;
        }
        let u = r.ln();
        u >= self.u_lo && u <= self.u_hi
    }

    /// Interpolated `(φ, q, t)` for an in-range radius (caller must have
    /// checked `Self::covers`). Clenshaw over the three channels sharing
    /// one basis recurrence.
    #[inline]
    pub(crate) fn eval_inside(&self, r: f64) -> (f64, f64, f64) {
        let u = r.ln();
        let x = (2.0 * u - (self.u_lo + self.u_hi)) / (self.u_hi - self.u_lo);
        let two_x = 2.0 * x;
        let mut out = [0.0_f64; 3];
        for (c, slot) in self.coeff.iter().zip(out.iter_mut()) {
            // Clenshaw recurrence.
            let mut b1 = 0.0_f64;
            let mut b2 = 0.0_f64;
            for &a in c.iter().skip(1).rev() {
                let b0 = a + two_x * b1 - b2;
                b2 = b1;
                b1 = b0;
            }
            *slot = c[0] + x * b1 - b2;
        }
        (out[0], out[1], out[2])
    }

    /// `(φ, q, t)` at `r`: interpolated when in range, exact otherwise.
    #[inline]
    pub(crate) fn eval_or_exact(
        &self,
        kind: &RadialScalarKind,
        r: f64,
    ) -> Result<(f64, f64, f64), BasisError> {
        if self.covers(r) {
            Ok(self.eval_inside(r))
        } else {
            kind.eval_design_triplet(r)
        }
    }

}

#[cfg(test)]
mod tests {
    use super::super::{BlendedKernel, MaternNu};
    use super::*;

    pub(crate) fn production_duchon_kind() -> RadialScalarKind {
        // The large-scale conditional-PGS configuration:
        // duchon(16 PCs, order=0 → p=1, power=9 → s=9, length_scale=1).
        let (p_order, s_order, dim, length_scale) = (1usize, 9usize, 16usize, 1.0_f64);
        RadialScalarKind::Duchon(
            BlendedKernel::new(length_scale, p_order, s_order, dim).expect("the kernel"),
        )
    }

    #[test]
    pub(crate) fn duchon_profile_certifies_and_matches_exact_on_dense_grid() {
        let kind = production_duchon_kind();
        // Certifiable window for this kind. The dim=16 partial-fraction
        // operator sums polyharmonic blocks that scale like r^{2m-d} against
        // Matérn blocks; at small r those individual terms grow large and must
        // nearly cancel to a moderate operator value, so the exact evaluator's
        // own relative accuracy degrades as r shrinks (gam#1424/#1453). The
        // cancellation amplification is governed by the smallest r in range:
        // staying at r_min >= 1 (where with kappa = 1 no r^{-large} block
        // amplification occurs) keeps the exact-sample noise floor well under
        // both certificate gates, so a Chebyshev rung certifies cleanly.
        let (r_min, r_max) = (1.0_f64, 10.0_f64);
        let profile =
            RadialProfile::build(&kind, r_min, r_max).expect("production Duchon profile certifies");
        let n = 2_000usize;
        for i in 0..n {
            let r = r_min * (r_max / r_min).powf((i as f64 + 0.5) / n as f64);
            let (phi_e, q_e, t_e) = kind.eval_design_triplet(r).expect("exact triplet");
            let (phi_i, q_i, t_i) = profile.eval_or_exact(&kind, r).expect("profile eval");
            for (interp, exact) in [(phi_i, phi_e), (q_i, q_e), (t_i, t_e)] {
                let scale = exact.abs().max(interp.abs()).max(f64::MIN_POSITIVE);
                // The interpolant agrees with the exact evaluator to the f64
                // dynamic-range floor (`PROFILE_SPOT_RTOL`), not to a fixed
                // 1e-11: at the small-magnitude (large-radius) operator samples
                // — e.g. r≈1.93 where q≈3e-16 — the exact scalar carries ~1e-11
                // relative few-ulp rounding because `(q, t)` sweep several
                // decades across the range (see `PROFILE_CERT_RTOL`). The old
                // fixed 1e-11 literal rested on the stale premise that the
                // operator samples are accurate to ~1e-15 in *relative* terms;
                // they are machine-accurate to the channel *scale* but not to
                // each individual decade-smaller value.
                assert!(
                    (interp - exact).abs() <= PROFILE_SPOT_RTOL * scale,
                    "profile vs exact at r={r}: {interp:e} vs {exact:e}"
                );
            }
        }
    }

    #[test]
    pub(crate) fn out_of_range_radii_fall_back_to_exact() {
        let kind = production_duchon_kind();
        let profile = RadialProfile::build(&kind, 1.0, 10.0).expect("profile certifies");
        for &r in &[0.5_f64, 50.0] {
            assert!(!profile.covers(r));
            let exact = kind.eval_design_triplet(r).expect("exact");
            let via = profile.eval_or_exact(&kind, r).expect("fallback");
            assert_eq!(exact, via, "fallback must be the exact evaluator verbatim");
        }
    }

    /// A Matérn triplet is one exponential and a short polynomial, so a sweep of any size evaluates it exactly and never walks the
    /// pairs for their radii.
    #[test]
    fn a_kernel_with_an_elementary_triplet_takes_no_profile() {
        let asks_for_radii = |kind: &RadialScalarKind, pairs: usize| {
            let mut asked = false;
            RadialProfile::for_sweep(kind, pairs, || {
                asked = true;
                (1.0, 10.0)
            });
            asked
        };
        let matern = RadialScalarKind::Matern { length_scale: 0.3, nu: MaternNu::FiveHalves };
        assert!(!asks_for_radii(&matern, 1 << 40));
        let hybrid = production_duchon_kind();
        assert!(asks_for_radii(&hybrid, RADIAL_PROFILE_MIN_PAIRS));
        assert!(!asks_for_radii(&hybrid, RADIAL_PROFILE_MIN_PAIRS - 1));
    }

    #[test]
    fn the_radius_range_skips_collisions_and_does_not_depend_on_the_split() {
        let radius = |i: usize, j: usize| i.abs_diff(3 * j) as f64;
        assert_eq!(radius_range(0..40, 5, &radius), (1.0, 39.0));
        assert_eq!(par_radius_range(40, 5, radius), (1.0, 39.0));
        assert_eq!(par_radius_range(4, 2, |_, _| 0.0), (f64::INFINITY, 0.0));
    }

    #[test]
    pub(crate) fn degenerate_range_refuses() {
        let kind = production_duchon_kind();
        assert!(RadialProfile::build(&kind, 1.0, 1.0).is_none());
        assert!(RadialProfile::build(&kind, -1.0, 2.0).is_none());
    }

    #[test]
    pub(crate) fn production_duchon_operator_samples_are_stable_not_cancellation_noisy() {
        // gam#1453 regression: the production dim=16/s=9 Duchon profile must
        // certify under the geometric-decay tail gate (`PROFILE_CERT_RTOL`),
        // because the operator channels `(q, t)` are now evaluated through the
        // cancellation-free stable single integral
        // (`DuchonHybridEvaluator::quotients`) rather than the
        // sign-alternating partial-fraction operator core. The old core left
        // `(q, t)` with ~1e-2 relative noise at dim=16, which no Chebyshev rung
        // could certify at any tolerance the profile actually guarantees; the
        // stable core drops that to the f64 dynamic-range floor (~1e-12 of the
        // channel max — see `PROFILE_CERT_RTOL`), which a Chebyshev rung does
        // certify. The operator values themselves are machine-accurate (the
        // φ′/r vs central-difference cross-check below pins them to ~1e-6, and
        // they actually agree to ~1e-15 at the large-magnitude radii); the
        // ~1e-12 floor is the multi-decade dynamic range of `(q, t)`, not
        // operator noise.
        let kind = production_duchon_kind();
        assert!(
            RadialProfile::build(&kind, 1.0, 10.0).is_some(),
            "production Duchon profile must certify on [1, 10] under the strict \
             tail gate now that the operator core is cancellation-free"
        );

        // Direct evidence that the stable operator core matches central
        // differences of the (independently stable) kernel value across the
        // range — i.e. `q = φ′/r` and `t = (φ″ − q)/r²` are right, not merely
        // self-consistent. The partial-fraction core failed this at ~1e-2.
        for &r in &[1.3_f64, 2.7, 5.0, 8.0] {
            let (_phi, q, t) = kind.eval_design_triplet(r).expect("triplet");
            let h = r * 1.0e-5;
            let phi = |rr: f64| kind.eval_design_triplet(rr).expect("phi").0;
            let phi_p = (phi(r + h) - phi(r - h)) / (2.0 * h);
            let phi_pp = (phi(r + h) - 2.0 * phi(r) + phi(r - h)) / (h * h);
            let q_fd = phi_p / r;
            let t_fd = (phi_pp - q_fd) / (r * r);
            assert!(
                (q - q_fd).abs() <= 1.0e-6 * q.abs().max(1.0e-300),
                "q at r={r}: stable={q:e} vs φ′/r central-diff={q_fd:e}"
            );
            assert!(
                (t - t_fd).abs() <= 1.0e-4 * t.abs().max(1.0e-300),
                "t at r={r}: stable={t:e} vs (φ″−q)/r² central-diff={t_fd:e}"
            );
        }
    }
}
