//! #932: the dispersion members' row programs against the hand derivatives they
//! replaced.
//!
//! The `retired_*` functions are the closed forms production ran from `bf64d52d8`
//! and `de14c2367` until the row programs replaced them, copied verbatim: the
//! η-space score and observed Hessian, the third-derivative tensor, and the row
//! kernel's working sets, and the plain row log-likelihoods. The one departure is the Tweedie positive-row arm:
//! production moved from the saddlepoint density to the exact series density
//! (#3511), so that arm carries the same closed forms with the series `ln W`'s
//! `η_d`-derivatives from `tweedie_series` in place of the saddlepoint's
//! `0.5 − κ·dev/2`. The first test holds every production surface to them on
//! randomized rows of every member and shows the band resolves a
//! one-part-per-million change in the supplied stacks. The second races production's entry points against them.
#![cfg(test)]

use super::*;
use crate::gamlss::test_support::{
    dispersion_row_observed_hessian_directional, dispersion_row_observed_hessian_weights,
};
use gam_math::paired_timing::{SpeedGate, paired_interleaved};
use gam_math::special::stirling_gap;
use statrs::function::gamma::ln_gamma;

#[inline]
fn retired_nb_loglik(yi: f64, mu: f64, theta: f64, wi: f64) -> f64 {
    let log_theta_share = log_positive_share(theta, mu);
    let log_mu_share = log_positive_share(mu, theta);
    let s = gam_math::special::ln_gamma_shift_gap(theta, yi) - ln_gamma(yi + 1.0)
        + theta * log_theta_share
        + yi * log_mu_share;
    -(s * -wi)
}

#[inline]
fn retired_gamma_loglik(yi: f64, mu: f64, nu: f64, wi: f64) -> f64 {
    let (_, excess) = gamma_response_ratio(yi, mu);
    let s = stirling_gap(nu) + nu * log1p_minus_x(excess) - yi.ln();
    -(s * -wi)
}

#[inline]
fn retired_beta_divergence(yi: f64, mu: f64, one_minus_mu: f64) -> f64 {
    let (t, s) = beta_divergence_ratios(yi, mu, one_minus_mu);
    -mu * log1p_minus_x(t) - one_minus_mu * log1p_minus_x(s)
}

#[inline]
fn retired_beta_loglik(yi: f64, mu: f64, phi: f64, wi: f64) -> f64 {
    let one_minus_mu = 1.0 - mu;
    let a = mu * phi;
    let b = one_minus_mu * phi;
    let s = stirling_gap(a) + stirling_gap(b) - stirling_gap(phi)
        - phi * retired_beta_divergence(yi, mu, one_minus_mu)
        - (yi.ln() + (-yi).ln_1p());
    -(s * -wi)
}

#[inline]
fn retired_tweedie_loglik_with_series(
    yi: f64,
    eta_mu: f64,
    eta_d: f64,
    p: f64,
    wi: f64,
    series: Option<TweedieSeries>,
) -> f64 {
    let two_minus_p = 2.0 - p;
    let mu = eta_mu.exp();
    let kappa = eta_d.exp();
    let mean_term = mu.powf(two_minus_p) * (1.0 / two_minus_p);
    let s = match series {
        Some(series) if yi > 0.0 => {
            let one_minus_p = 1.0 - p;
            let response_term = mu.powf(one_minus_p) * (yi / one_minus_p);
            -(kappa * (mean_term - response_term)) + series.log_series - yi.ln()
        }
        _ => -(mean_term * kappa),
    };
    -(s * -wi)
}

#[inline]
fn retired_row_loglik(kind: DispersionFamilyKind, yi: f64, em: f64, ed: f64, wi: f64) -> f64 {
    if wi <= 0.0 {
        return 0.0;
    }
    match kind {
        DispersionFamilyKind::NegativeBinomial => retired_nb_loglik(yi, em.exp(), ed.exp(), wi),
        DispersionFamilyKind::Gamma => retired_gamma_loglik(yi, em.exp(), ed.exp(), wi),
        DispersionFamilyKind::Beta => {
            retired_beta_loglik(yi, gam_math::special::logistic(em), ed.exp(), wi)
        }
        DispersionFamilyKind::Tweedie { p } => {
            retired_tweedie_loglik_with_series(yi, em, ed, p, wi, tweedie_row_series(yi, p, ed))
        }
    }
}

fn retired_eta_loglik_second(
    kind: DispersionFamilyKind,
    yi: f64,
    em: f64,
    ed: f64,
) -> ([f64; 2], [f64; 3]) {
    use gam_math::special::{digamma, trigamma};
    match kind {
        DispersionFamilyKind::NegativeBinomial => {
            let mu = em.exp();
            let theta = ed.exp();
            let q = positive_share(mu, theta);
            let r = positive_share(theta, mu);
            let s = q * r;
            let log_r = log_positive_share(theta, mu);
            let psi_gap = digamma(theta + yi) - digamma(theta);
            let tri_gap = trigamma(theta + yi) - trigamma(theta);
            let total = theta + yi;
            let l_m = yi * r - theta * q;
            let l_d = theta * (psi_gap + log_r + q) - yi * r;
            let l_dd = theta * (psi_gap + log_r) + theta * theta * tri_gap + 2.0 * theta * q
                - total * s;
            ([l_m, l_d], [-total * s, total * s - theta * q, l_dd])
        }
        DispersionFamilyKind::Gamma => {
            let mu = em.exp();
            let nu = ed.exp();
            let ratio = (1.0 / mu) * yi;
            let shape_score = ed + 1.0 - em - digamma(nu) + yi.ln() - ratio;
            let l_m = nu * (ratio - 1.0);
            let l_d = nu * shape_score;
            (
                [l_m, l_d],
                [-nu * ratio, l_m, l_d + nu - nu * nu * trigamma(nu)],
            )
        }
        DispersionFamilyKind::Beta => {
            let logit = gam_solve::mixture_link::logit_inverse_link_jet5(em);
            let (mu, d1, d2) = (logit.mu, logit.d1, logit.d2);
            let phi = ed.exp();
            let one_minus_mu = 1.0 - mu;
            let a = mu * phi;
            let b = one_minus_mu * phi;
            let psi_a = digamma(a);
            let psi_b = digamma(b);
            let tri_a = trigamma(a);
            let tri_b = trigamma(b);
            let ln_y = yi.ln();
            let ln_one_minus_y = (-yi).ln_1p();
            let k = psi_b - psi_a + ln_y - ln_one_minus_y;
            let cross = one_minus_mu * tri_b - mu * tri_a;
            let l_mu = phi * k;
            let l_phi = digamma(phi) - mu * psi_a - one_minus_mu * psi_b
                + mu * ln_y
                + one_minus_mu * ln_one_minus_y;
            let l_mumu = -phi * phi * (tri_a + tri_b);
            let l_muphi = k + phi * cross;
            let l_phiphi =
                trigamma(phi) - mu * mu * tri_a - one_minus_mu * one_minus_mu * tri_b;
            (
                [l_mu * d1, l_phi * phi],
                [
                    l_mumu * d1 * d1 + l_mu * d2,
                    l_muphi * d1 * phi,
                    l_phiphi * phi * phi + l_phi * phi,
                ],
            )
        }
        DispersionFamilyKind::Tweedie { p } => {
            let one_minus_p = 1.0 - p;
            let two_minus_p = 2.0 - p;
            let mu = em.exp();
            let kappa = ed.exp();
            let mu_two = mu.powf(two_minus_p);
            if yi > 0.0 {
                // Exact density (#3511): ℓ = −κ K(μ) + ln W(η_d) − ln y with
                // K = μ^{2−p}/(2−p) − y μ^{1−p}/(1−p) and the series ln W's
                // η_d-derivatives its index cumulants over (p−1)^k.
                let mu_one = mu.powf(one_minus_p);
                let series = tweedie_series(yi, p, ed);
                let kernel = mu_two / two_minus_p - yi * mu_one / one_minus_p;
                let l_m = -kappa * (mu_two - yi * mu_one);
                let l_mm = -kappa * (two_minus_p * mu_two - one_minus_p * yi * mu_one);
                (
                    [l_m, -kappa * kernel + series.derivatives[0]],
                    [l_mm, l_m, -kappa * kernel + series.derivatives[1]],
                )
            } else {
                let c = mu_two / two_minus_p;
                (
                    [-kappa * mu_two, -kappa * c],
                    [-kappa * two_minus_p * mu_two, -kappa * mu_two, -kappa * c],
                )
            }
        }
    }
}

fn retired_eta_loglik_third(kind: DispersionFamilyKind, yi: f64, em: f64, ed: f64) -> [f64; 4] {
    use gam_math::special::{digamma, tetragamma, trigamma};
    match kind {
        DispersionFamilyKind::NegativeBinomial => {
            let mu = em.exp();
            let theta = ed.exp();
            let q = positive_share(mu, theta);
            let r = positive_share(theta, mu);
            let s = q * r;
            let log_r = log_positive_share(theta, mu);
            let psi_gap = digamma(theta + yi) - digamma(theta);
            let tri_gap = trigamma(theta + yi) - trigamma(theta);
            let tetra_gap = tetragamma(theta + yi) - tetragamma(theta);
            let total = theta + yi;
            let spread = total * s * (q - r);
            [
                spread,
                -theta * s - spread,
                -theta * q + 2.0 * theta * s + spread,
                theta * (psi_gap + log_r)
                    + 3.0 * theta * theta * tri_gap
                    + theta.powi(3) * tetra_gap
                    + 3.0 * theta * q
                    - 3.0 * theta * s
                    - spread,
            ]
        }
        DispersionFamilyKind::Gamma => {
            let mu = em.exp();
            let nu = ed.exp();
            let ratio = (1.0 / mu) * yi;
            let shape_score = ed + 1.0 - em - digamma(nu) + yi.ln() - ratio;
            [
                nu * ratio,
                -nu * ratio,
                nu * (ratio - 1.0),
                nu * shape_score + 2.0 * nu
                    - 3.0 * nu * nu * trigamma(nu)
                    - nu.powi(3) * tetragamma(nu),
            ]
        }
        DispersionFamilyKind::Beta => {
            let logit = gam_solve::mixture_link::logit_inverse_link_jet5(em);
            let (mu, d1, d2, d3) = (logit.mu, logit.d1, logit.d2, logit.d3);
            let phi = ed.exp();
            let one_minus_mu = 1.0 - mu;
            let a = mu * phi;
            let b = one_minus_mu * phi;
            let psi_a = digamma(a);
            let psi_b = digamma(b);
            let tri_a = trigamma(a);
            let tri_b = trigamma(b);
            let tetra_a = tetragamma(a);
            let tetra_b = tetragamma(b);
            let ln_y = yi.ln();
            let ln_one_minus_y = (-yi).ln_1p();
            let k = psi_b - psi_a + ln_y - ln_one_minus_y;
            let cross = one_minus_mu * tri_b - mu * tri_a;
            let l_mu = phi * k;
            let l_phi = digamma(phi) - mu * psi_a - one_minus_mu * psi_b
                + mu * ln_y
                + one_minus_mu * ln_one_minus_y;
            let l_mumu = -phi * phi * (tri_a + tri_b);
            let l_muphi = k + phi * cross;
            let l_phiphi =
                trigamma(phi) - mu * mu * tri_a - one_minus_mu * one_minus_mu * tri_b;
            let l_mumumu = -phi.powi(3) * (tetra_a - tetra_b);
            let l_mumuphi =
                -2.0 * phi * (tri_a + tri_b) - phi * phi * (mu * tetra_a + one_minus_mu * tetra_b);
            let l_muphiphi = 2.0 * cross
                + phi * (one_minus_mu * one_minus_mu * tetra_b - mu * mu * tetra_a);
            let l_phiphiphi =
                tetragamma(phi) - mu.powi(3) * tetra_a - one_minus_mu.powi(3) * tetra_b;
            [
                l_mumumu * d1.powi(3) + 3.0 * l_mumu * d1 * d2 + l_mu * d3,
                (l_mumuphi * d1 * d1 + l_muphi * d2) * phi,
                (l_muphiphi * phi * phi + l_muphi * phi) * d1,
                l_phiphiphi * phi.powi(3) + 3.0 * l_phiphi * phi * phi + l_phi * phi,
            ]
        }
        DispersionFamilyKind::Tweedie { p } => {
            let one_minus_p = 1.0 - p;
            let two_minus_p = 2.0 - p;
            let mu = em.exp();
            let kappa = ed.exp();
            let mu_two = mu.powf(two_minus_p);
            if yi > 0.0 {
                let mu_one = mu.powf(one_minus_p);
                let series = tweedie_series(yi, p, ed);
                let kernel = mu_two / two_minus_p - yi * mu_one / one_minus_p;
                [
                    -kappa
                        * (two_minus_p * two_minus_p * mu_two
                            - one_minus_p * one_minus_p * yi * mu_one),
                    -kappa * (two_minus_p * mu_two - one_minus_p * yi * mu_one),
                    -kappa * (mu_two - yi * mu_one),
                    -kappa * kernel + series.derivatives[2],
                ]
            } else {
                let c = mu_two / two_minus_p;
                [
                    -kappa * two_minus_p * two_minus_p * mu_two,
                    -kappa * two_minus_p * mu_two,
                    -kappa * mu_two,
                    -kappa * c,
                ]
            }
        }
    }
}

fn retired_observed_hessian_weights(
    kind: DispersionFamilyKind,
    yi: f64,
    eta_mu: f64,
    eta_d: f64,
    prior_weight: f64,
) -> (f64, f64, f64) {
    if prior_weight <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let (_, [l_mm, l_md, l_dd]) = retired_eta_loglik_second(kind, yi, eta_mu, eta_d);
    (
        -prior_weight * l_mm,
        -prior_weight * l_md,
        -prior_weight * l_dd,
    )
}

fn retired_observed_hessian_directional(
    kind: DispersionFamilyKind,
    yi: f64,
    eta_mu: f64,
    eta_d: f64,
    prior_weight: f64,
    du_mu: f64,
    du_d: f64,
) -> (f64, f64, f64) {
    if prior_weight <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let [l_mmm, l_mmd, l_mdd, l_ddd] = retired_eta_loglik_third(kind, yi, eta_mu, eta_d);
    let scale = -prior_weight;
    (
        scale * (l_mmm * du_mu + l_mmd * du_d),
        scale * (l_mmd * du_mu + l_mdd * du_d),
        scale * (l_mdd * du_mu + l_ddd * du_d),
    )
}

fn retired_row_kernel(
    kind: DispersionFamilyKind,
    yi: f64,
    eta_mu: f64,
    eta_d: f64,
    prior_weight: f64,
) -> DispersionRowKernel {
    let em = eta_mu;
    let ed = eta_d;
    if prior_weight <= 0.0 {
        return DispersionRowKernel {
            loglik: 0.0,
            mean_weight: 0.0,
            mean_response: em,
            disp_weight: 0.0,
            disp_response: ed,
        };
    }
    let wi = prior_weight;
    match kind {
        DispersionFamilyKind::NegativeBinomial => {
            let mu = em.exp();
            let theta = ed.exp();
            let loglik = retired_nb_loglik(yi, mu, theta, wi);
            let mean_eta_information = if mu >= theta {
                theta / (1.0 + theta / mu)
            } else {
                mu / (1.0 + mu / theta)
            };
            let mean_weight = wi * mean_eta_information;
            let mean_response = em + (yi - mu) / mu;
            let theta_fraction = if theta >= mu {
                (mu / theta - yi / theta) / (1.0 + mu / theta)
            } else {
                (1.0 - yi / mu) / (1.0 + theta / mu)
            };
            let score_theta = gam_math::special::digamma(theta + yi)
                - gam_math::special::digamma(theta)
                + log_positive_share(theta, mu)
                + theta_fraction;
            let score_eta = theta * score_theta;
            // The helper evaluated ψ′(θ) itself when this was production.
            let eta_information =
                nb_log_precision_fisher_jensen(mu, theta, gam_math::special::trigamma(theta));
            let disp_weight = wi * eta_information;
            let disp_response = ed + score_eta / eta_information;
            DispersionRowKernel {
                loglik,
                mean_weight,
                mean_response,
                disp_weight,
                disp_response,
            }
        }
        DispersionFamilyKind::Gamma => {
            let mu = em.exp();
            let nu = ed.exp();
            let loglik = retired_gamma_loglik(yi, mu, nu, wi);
            let s_nu = nu.ln() + 1.0 - mu.ln() - gam_math::special::digamma(nu) + yi.ln()
                - (1.0 / mu) * yi;
            let info_nu = gam_math::special::trigamma(nu) - nu.recip();
            let mean_weight = wi * nu;
            let mean_response = em + (yi - mu) / mu;
            let disp_weight = wi * nu * nu * info_nu;
            let disp_response = ed + s_nu / (nu * info_nu);
            DispersionRowKernel {
                loglik,
                mean_weight,
                mean_response,
                disp_weight,
                disp_response,
            }
        }
        DispersionFamilyKind::Beta => {
            let logit = gam_solve::mixture_link::logit_inverse_link_jet5(em);
            let mu = logit.mu;
            let phi = ed.exp();
            let q = logit.d1;
            let loglik = retired_beta_loglik(yi, mu, phi, wi);
            let one_minus_mu = 1.0 - mu;
            let a = mu * phi;
            let b = one_minus_mu * phi;
            let psi_a = gam_math::special::digamma(a);
            let psi_b = gam_math::special::digamma(b);
            let ln_y = yi.ln();
            let ln_one_minus_y = (-yi).ln_1p();
            let score_mu = phi * (psi_b - psi_a + ln_y - ln_one_minus_y);
            let s_phi = gam_math::special::digamma(phi) - mu * psi_a - one_minus_mu * psi_b
                + mu * ln_y
                + one_minus_mu * ln_one_minus_y;
            let tri_a = gam_math::special::trigamma(a);
            let tri_b = gam_math::special::trigamma(b);
            let tri_phi = gam_math::special::trigamma(phi);
            let info_mu = phi * phi * (tri_a + tri_b);
            let info_phi = mu * mu * tri_a + one_minus_mu * one_minus_mu * tri_b - tri_phi;
            let mean_weight = wi * q * q * info_mu;
            let mean_response = em + score_mu / (q * info_mu);
            let disp_weight = wi * phi * phi * info_phi;
            let disp_response = ed + s_phi / (phi * info_phi);
            DispersionRowKernel {
                loglik,
                mean_weight,
                mean_response,
                disp_weight,
                disp_response,
            }
        }
        DispersionFamilyKind::Tweedie { p } => {
            let mu = em.exp();
            let phi = (-ed).exp();
            let two_minus_p = 2.0 - p;
            let mean_weight = wi * mu.powf(two_minus_p) / phi;
            let mean_response = em + (yi - mu) / mu;
            let series = tweedie_row_series(yi, p, ed);
            let loglik = retired_tweedie_loglik_with_series(yi, em, ed, p, wi, series);
            let one_minus_p = 1.0 - p;
            let (s_eta, curvature_eta) = if let Some(series) = series {
                let kernel = mu.powf(two_minus_p) * (1.0 / two_minus_p)
                    - mu.powf(one_minus_p) * (yi / one_minus_p);
                (-kernel / phi + series.derivatives[0], 0.5)
            } else {
                let info = mu.powf(two_minus_p) * (1.0 / two_minus_p) / phi;
                (-info, info)
            };
            let disp_weight = wi * curvature_eta;
            let disp_response = ed + s_eta / curvature_eta;
            DispersionRowKernel {
                loglik,
                mean_weight,
                mean_response,
                disp_weight,
                disp_response,
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Member {
    NegativeBinomial,
    Gamma,
    Beta,
    Tweedie,
}

const MEMBERS: [Member; 4] = [
    Member::NegativeBinomial,
    Member::Gamma,
    Member::Beta,
    Member::Tweedie,
];

impl Member {
    fn label(self) -> &'static str {
        match self {
            Member::NegativeBinomial => "negative_binomial",
            Member::Gamma => "gamma",
            Member::Beta => "beta",
            Member::Tweedie => "tweedie",
        }
    }
}

#[derive(Clone, Copy)]
struct Row {
    kind: DispersionFamilyKind,
    y: f64,
    eta_mu: f64,
    eta_d: f64,
    weight: f64,
    direction: [f64; 2],
}

/// Deterministic rows over the ranges the tower oracle tests draw
/// (`eta_space_row_program_derivatives_match_the_towers`); about three Tweedie
/// rows in ten are the point mass.
fn fixture(member: Member, count: usize, seed: u64) -> Vec<Row> {
    let mut state = seed;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };
    (0..count)
        .map(|_| {
            let eta_mu = -2.5 + 5.0 * next();
            let eta_d = -2.0 + 4.0 * next();
            let weight = 0.25 + 3.0 * next();
            let direction = [-1.0 + 2.0 * next(), -1.0 + 2.0 * next()];
            let (kind, y) = match member {
                Member::NegativeBinomial => (
                    DispersionFamilyKind::NegativeBinomial,
                    (12.0 * next()).floor(),
                ),
                Member::Gamma => (DispersionFamilyKind::Gamma, 0.01 + 8.0 * next()),
                Member::Beta => (DispersionFamilyKind::Beta, 0.005 + 0.99 * next()),
                Member::Tweedie => {
                    let p = 1.1 + 0.8 * next();
                    let point_mass = next() < 0.3;
                    let positive = 0.01 + 9.0 * next();
                    (
                        DispersionFamilyKind::Tweedie { p },
                        if point_mass { 0.0 } else { positive },
                    )
                }
            };
            Row {
                kind,
                y,
                eta_mu,
                eta_d,
                weight,
                direction,
            }
        })
        .collect()
}

/// `|a − b|` in units of the agreement band `1e-12 · max(1, |a|, |b|)`; a
/// non-finite side is infinitely far outside it.
fn in_bands(a: f64, b: f64) -> f64 {
    if !(a.is_finite() && b.is_finite()) {
        return f64::INFINITY;
    }
    (a - b).abs() / (1e-12 * a.abs().max(b.abs()).max(1.0))
}

const STACK_CHANNELS: [&str; 9] = [
    "score_mu",
    "score_d",
    "hessian_mm",
    "hessian_md",
    "hessian_dd",
    "drift_mm",
    "drift_md",
    "drift_dm",
    "drift_dd",
];

/// The unweighted log-likelihood surfaces of one row program: score, observed
/// Hessian, and the third derivative contracted along the row's direction.
fn program_surfaces(stacks: DispersionRowStacks, direction: &[f64; 2]) -> [f64; 9] {
    let (_, score, hessian) = stacks.order2();
    let drift = stacks.third_contracted(direction);
    [
        score[0],
        score[1],
        hessian[0][0],
        hessian[0][1],
        hessian[1][1],
        drift[0][0],
        drift[0][1],
        drift[1][0],
        drift[1][1],
    ]
}

fn retired_surfaces(row: Row) -> [f64; 9] {
    let ([l_m, l_d], [l_mm, l_md, l_dd]) =
        retired_eta_loglik_second(row.kind, row.y, row.eta_mu, row.eta_d);
    let [t_mmm, t_mmd, t_mdd, t_ddd] =
        retired_eta_loglik_third(row.kind, row.y, row.eta_mu, row.eta_d);
    let [u, v] = row.direction;
    [
        l_m,
        l_d,
        l_mm,
        l_md,
        l_dd,
        t_mmm * u + t_mmd * v,
        t_mmd * u + t_mdd * v,
        t_mmd * u + t_mdd * v,
        t_mdd * u + t_ddd * v,
    ]
}

/// The row's stacks with every entry the surfaces read moved by one part per
/// million: the smallest stack error the agreement band has to resolve. The Beta
/// mean and second-shape gap stay, so its two shapes don't move alike.
fn corrupted(mut stacks: DispersionRowStacks) -> DispersionRowStacks {
    let bump = |stack: &mut [f64]| stack.iter_mut().for_each(|entry| *entry *= 1.0 + 1e-6);
    match &mut stacks {
        DispersionRowStacks::NegativeBinomial { ln_gamma_gap, theta_gap, mu_gap, .. } => {
            for stack in [ln_gamma_gap, theta_gap, mu_gap] {
                bump(stack);
            }
        }
        DispersionRowStacks::Gamma { response_fit, shape_gap, .. } => {
            for stack in [response_fit, shape_gap] {
                bump(stack);
            }
        }
        DispersionRowStacks::Beta { mean, divergence, gaps: [precision, first, _], .. } => {
            bump(&mut mean[1..]);
            for stack in [divergence, precision, first] {
                bump(stack);
            }
        }
        DispersionRowStacks::TweediePositive { mean_term, response_term, log_series, .. } => {
            for stack in [mean_term, response_term, log_series] {
                bump(stack);
            }
        }
        DispersionRowStacks::TweedieZero { mean_term, .. } => bump(mean_term),
    }
    stacks
}

const ENTRY_CHANNELS: [&str; 17] = [
    "weights_mm",
    "weights_md",
    "weights_dd",
    "directional_mm",
    "directional_md",
    "directional_dd",
    "alo_score_mu",
    "alo_score_d",
    "alo_hessian_mm",
    "alo_hessian_md",
    "alo_hessian_dd",
    "kernel_loglik",
    "kernel_mean_weight",
    "kernel_mean_response",
    "kernel_disp_weight",
    "kernel_disp_response",
    "row_loglik",
];

/// Worst disagreement, in bands, between production's entry points and the
/// retired hand ones over `rows`, per entry channel.
fn entry_point_worst(rows: &[Row]) -> [f64; 17] {
    let mut worst = [0.0_f64; 17];
    for row in rows {
        let Row {
            kind,
            y,
            eta_mu,
            eta_d,
            weight,
            direction: [du_mu, du_d],
        } = *row;
        let weights = dispersion_row_observed_hessian_weights(kind, y, eta_mu, eta_d, weight);
        let retired_weights = retired_observed_hessian_weights(kind, y, eta_mu, eta_d, weight);
        let directional =
            dispersion_row_observed_hessian_directional(kind, y, eta_mu, eta_d, weight, du_mu, du_d);
        let retired_directional =
            retired_observed_hessian_directional(kind, y, eta_mu, eta_d, weight, du_mu, du_d);
        let geometry = dispersion_alo_row_geometry(kind, 0, y, eta_mu, eta_d, weight)
            .expect("fixture rows are representable");
        let ([l_m, l_d], [l_mm, l_md, l_dd]) = retired_eta_loglik_second(kind, y, eta_mu, eta_d);
        let kernel = dispersion_row_kernel(kind, y, eta_mu, eta_d, weight);
        let retired_kernel = retired_row_kernel(kind, y, eta_mu, eta_d, weight);
        let pairs = [
            (weights.0, retired_weights.0),
            (weights.1, retired_weights.1),
            (weights.2, retired_weights.2),
            (directional.0, retired_directional.0),
            (directional.1, retired_directional.1),
            (directional.2, retired_directional.2),
            (geometry.nll_score[0], -weight * l_m),
            (geometry.nll_score[1], -weight * l_d),
            (geometry.observed_hessian[0][0], -weight * l_mm),
            (geometry.observed_hessian[0][1], -weight * l_md),
            (geometry.observed_hessian[1][1], -weight * l_dd),
            (kernel.loglik, retired_kernel.loglik),
            (kernel.mean_weight, retired_kernel.mean_weight),
            (kernel.mean_response, retired_kernel.mean_response),
            (kernel.disp_weight, retired_kernel.disp_weight),
            (kernel.disp_response, retired_kernel.disp_response),
            (
                dispersion_row_loglik(row.kind, row.y, row.eta_mu, row.eta_d, row.weight),
                retired_row_loglik(row.kind, row.y, row.eta_mu, row.eta_d, row.weight),
            ),
        ];
        for (channel, (production, retired)) in pairs.into_iter().enumerate() {
            worst[channel] = worst[channel].max(in_bands(production, retired));
        }
    }
    worst
}

/// Every production surface of every member reproduces the retired hand
/// derivatives and log-likelihood to roundoff, and the band that says so resolves
/// a one-part-per-million stack error.
#[test]
fn dispersion_row_programs_match_the_retired_hand_derivatives_932() {
    let mut failures = Vec::new();
    for (index, member) in MEMBERS.into_iter().enumerate() {
        let rows = fixture(member, 400, 0x932_D15_0000 + index as u64);
        let name = member.label();
        let mut agreement = [0.0_f64; 9];
        let mut corruption = [0.0_f64; 9];
        for row in &rows {
            let stacks = DispersionRowStacks::at(row.kind, row.y, row.eta_mu, row.eta_d, 3);
            let retired = retired_surfaces(*row);
            let program = program_surfaces(stacks, &row.direction);
            let corrupt = program_surfaces(corrupted(stacks), &row.direction);
            for channel in 0..9 {
                agreement[channel] = agreement[channel].max(in_bands(program[channel], retired[channel]));
                corruption[channel] =
                    corruption[channel].max(in_bands(corrupt[channel], retired[channel]));
            }
        }
        let entry = entry_point_worst(&rows);
        for (channel, label) in STACK_CHANNELS.into_iter().enumerate() {
            eprintln!(
                "DISPERSION-ROW-PROGRAM-932 member={name} channel={label} \
                 worst_in_bands={:.3e} one_ppm_corruption_in_bands={:.3e}",
                agreement[channel], corruption[channel]
            );
            if !(agreement[channel] <= 1.0) {
                failures.push(format!("{name} {label}: {:.3e} bands", agreement[channel]));
            }
            if !(corruption[channel] > 1.0) {
                failures.push(format!(
                    "{name} {label}: a one-ppm stack corruption stayed inside the band \
                     ({:.3e} bands)",
                    corruption[channel]
                ));
            }
        }
        for (channel, label) in ENTRY_CHANNELS.into_iter().enumerate() {
            eprintln!(
                "DISPERSION-ROW-PROGRAM-932 member={name} entry={label} worst_in_bands={:.3e}",
                entry[channel]
            );
            if !(entry[channel] <= 1.0) {
                failures.push(format!("{name} {label}: {:.3e} bands", entry[channel]));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// #4252: at the σ→0 boundary (shape or precision `10¹⁰ … 10¹⁴`) the Gamma and
/// Beta rows keep full precision in every production channel. The references
/// are 80-digit mpmath evaluations of the lnΓ-form density, its η-space score,
/// observed curvature and Fisher information at these exact `f64` inputs
/// (`η_μ = 0`, so `μ = 1` for Gamma and `μ = ½` for Beta are exact, and `y` sits
/// 0.7 standard deviations above the mean). The retired lnΓ/ψ′ forms, which
/// difference `O(ν ln ν)` and `O(1/ν)` terms, are printed alongside for scale.
#[test]
fn gamma_and_beta_rows_are_accurate_at_large_shape_4252() {
    struct Reference {
        kind: DispersionFamilyKind,
        eta_d: f64,
        y: f64,
        loglik: f64,
        score_mu: f64,
        score_d: f64,
        hessian_dd: f64,
        fisher_d: f64,
        step_d: f64,
    }
    let gamma = DispersionFamilyKind::Gamma;
    let beta = DispersionFamilyKind::Beta;
    let references = [
        Reference { kind: gamma, eta_d: 23.025850929940457, y: 1.000007, loglik: 10.348981075102735, score_mu: 70000.0000009027, score_d: 0.2550011433293454, hessian_dd: -0.24499885668732124, fisher_d: 0.5000000000166667, step_d: 0.5100022866416908 },
        Reference { kind: gamma, eta_d: 27.631021115928547, y: 1.0000007, loglik: 12.651571439117804, score_mu: 699999.9999646172, score_d: 0.25500011435812436, hessian_dd: -0.24499988564204228, fisher_d: 0.5000000000001666, step_d: 0.5100002287160788 },
        Reference { kind: gamma, eta_d: 32.23619130191664, y: 1.00000007, loglik: 14.954157059056318, score_mu: 7000000.001866633, score_d: 0.2550000113026696, hessian_dd: -0.24499998869733208, fisher_d: 0.5000000000000017, step_d: 0.5100000226053375 },
        Reference { kind: beta, eta_d: 23.025850929940457, y: 0.5000035, loglik: 11.04213411233718, score_mu: 35000.000001023014, score_d: 0.2550000000126787, hessian_dd: -0.2450000000373213, fisher_d: 0.50000000005, step_d: 0.5099999999743574 },
        Reference { kind: beta, eta_d: 27.631021115928547, y: 0.50000035, loglik: 13.344719205344495, score_mu: 349999.99998236576, score_d: 0.25500000002495776, hessian_dd: -0.24499999997554225, fisher_d: 0.5000000000005, step_d: 0.5100000000494055 },
        Reference { kind: beta, eta_d: 32.23619130191664, y: 0.500000035, loglik: 15.647304298182931, score_mu: 3500000.000933322, score_d: 0.2549999998693379, hessian_dd: -0.2450000001306671, fisher_d: 0.500000000000005, step_d: 0.5099999997386707 },
    ];
    let mut failures = Vec::new();
    for reference in &references {
        let Reference { kind, eta_d, y, .. } = *reference;
        let name = if matches!(kind, DispersionFamilyKind::Gamma) { "gamma" } else { "beta" };
        let (_, score, hessian) = DispersionRowStacks::at(kind, y, 0.0, eta_d, 3).order2();
        let kernel = dispersion_row_kernel(kind, y, 0.0, eta_d, 1.0);
        let retired = retired_row_kernel(kind, y, 0.0, eta_d, 1.0);
        let ([_, retired_score_d], _) = retired_eta_loglik_second(kind, y, 0.0, eta_d);
        let channels = [
            ("row_loglik", dispersion_row_loglik(kind, y, 0.0, eta_d, 1.0), reference.loglik, retired.loglik),
            ("kernel_loglik", kernel.loglik, reference.loglik, retired.loglik),
            ("score_mu", score[0], reference.score_mu, f64::NAN),
            ("score_d", score[1], reference.score_d, retired_score_d),
            ("hessian_dd", hessian[1][1], reference.hessian_dd, f64::NAN),
            ("kernel_disp_weight", kernel.disp_weight, reference.fisher_d, retired.disp_weight),
            (
                "kernel_disp_step",
                kernel.disp_response - eta_d,
                reference.step_d,
                retired.disp_response - eta_d,
            ),
        ];
        for (label, production, exact, retired) in channels {
            let bands = in_bands(production, exact);
            eprintln!(
                "LARGE-SHAPE-4252 member={name} eta_d={eta_d} channel={label} \
                 production_err={:.3e} retired_err={:.3e} bands={bands:.3e}",
                (production - exact).abs(),
                (retired - exact).abs(),
            );
            if !(bands <= 1.0) {
                failures.push(format!(
                    "{name} eta_d={eta_d} {label}: {production:e} vs exact {exact:e} ({bands:.3e} bands)"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// The passes are outlined and generic over the entry point, so each arm's entry
// inlines into its own row loop as it does in production's, and neither arm pays an
// indirect call the other does not.
#[inline(never)]
fn weights_pass<F>(rows: &[Row], nudge: f64, entry: F) -> f64
where
    F: Fn(DispersionFamilyKind, f64, f64, f64, f64) -> (f64, f64, f64),
{
    let mut fold = 0.0;
    for row in rows {
        let (mm, md, dd) = entry(row.kind, row.y, row.eta_mu + nudge, row.eta_d, row.weight);
        fold += mm + md + dd;
    }
    fold
}

#[inline(never)]
fn loglik_pass<F>(rows: &[Row], nudge: f64, entry: F) -> f64
where
    F: Fn(DispersionFamilyKind, f64, f64, f64, f64) -> f64,
{
    rows.iter()
        .map(|row| entry(row.kind, row.y, row.eta_mu + nudge, row.eta_d, row.weight))
        .sum()
}

#[inline(never)]
fn directional_pass<F>(rows: &[Row], nudge: f64, entry: F) -> f64
where
    F: Fn(DispersionFamilyKind, f64, f64, f64, f64, f64, f64) -> (f64, f64, f64),
{
    let mut fold = 0.0;
    for row in rows {
        let [du_mu, du_d] = row.direction;
        let (mm, md, dd) = entry(
            row.kind,
            row.y,
            row.eta_mu + nudge,
            row.eta_d,
            row.weight,
            du_mu,
            du_d,
        );
        fold += mm + md + dd;
    }
    fold
}

#[inline(never)]
fn kernel_pass<F>(rows: &[Row], nudge: f64, entry: F) -> f64
where
    F: Fn(DispersionFamilyKind, f64, f64, f64, f64) -> DispersionRowKernel,
{
    let mut fold = 0.0;
    for row in rows {
        let kernel = entry(row.kind, row.y, row.eta_mu + nudge, row.eta_d, row.weight);
        fold += kernel.loglik
            + kernel.mean_weight
            + kernel.mean_response
            + kernel.disp_weight
            + kernel.disp_response;
    }
    fold
}

/// SPEC rule 1: production's generated dispersion lowerings must match or beat the
/// hand derivatives they replaced. Each cell races one production entry point
/// against its retired twin over 64 rows per pass, consuming every channel. The
/// contract is `not_slower`: a loss is a median ratio below one by more than the
/// measurement's own resolution.
///
/// The arms are the two shipped paths, not the same stacks. Production reads each
/// argument's polygamma entries from one recurrence (`polygamma_stack`), and the
/// row kernel reads its Fisher information's `ψ′` from the score's stack. The
/// retired forms call the per-order scalars, which walk the recurrence once per
/// order. The Tweedie cells evaluate no polygamma; both arms read the same
/// `tweedie_series` for a positive row, so they race the generated arithmetic
/// against the hand arithmetic on equal transcendental calls.
///
/// Last timed 2026-12-18 on a Xeon 6975P-C, µs per 64 rows, generated / by hand:
///
/// | | observed Hessian | along a direction | row kernel | log-likelihood |
/// |---|---|---|---|---|
/// | negative binomial | 4.5 / 4.7 | 5.5 / 6.5 | 13.0 / 13.4 | 8.7 / 9.0 |
/// | gamma | 5.6 / 3.0 | 6.3 / 4.1 | 5.7 / 7.0 | 4.2 / 4.3 |
/// | beta | 18.5 / 7.7 | 20.6 / 11.3 | 16.5 / 18.5 | 15.5 / 11.9 |
/// | Tweedie | 112.4 / 112.1 | 112.8 / 112.6 | 112.3 / 112.4 | 111.8 / 112.1 |
///
/// Gamma and beta lose five of their eight.
#[test]
fn dispersion_row_programs_are_not_slower_than_the_retired_hand_932() {
    let fixtures: Vec<(Member, Vec<Row>)> = MEMBERS
        .into_iter()
        .enumerate()
        .map(|(index, member)| (member, fixture(member, 64, 0x932_D15_1000 + index as u64)))
        .collect();
    // Parity on the timed rows runs in every build, before the gate opens.
    for (member, rows) in &fixtures {
        let name = member.label();
        let worst = entry_point_worst(rows);
        assert!(
            worst.iter().all(|bands| *bands <= 1.0),
            "{name}: timed rows disagree with the retired hand ({worst:?} bands)"
        );
    }
    if cfg!(debug_assertions) {
        return;
    }
    let mut gate = SpeedGate::open("DISPERSION-ROW-PROGRAM-932");
    let reps = 15usize;
    let passes = 256usize;
    for (index, (member, rows)) in fixtures.iter().enumerate() {
        let name = member.label();
        let seed = 0x932_D15_2000 + 16 * index as u64;
        for (surface, timing) in [
            (
                "observed_hessian",
                paired_interleaved(
                    reps,
                    passes,
                    seed,
                    |nudge| weights_pass(rows, nudge, dispersion_row_observed_hessian_weights),
                    |nudge| weights_pass(rows, nudge, retired_observed_hessian_weights),
                ),
            ),
            (
                "hessian_directional",
                paired_interleaved(
                    reps,
                    passes,
                    seed + 1,
                    |nudge| {
                        directional_pass(rows, nudge, dispersion_row_observed_hessian_directional)
                    },
                    |nudge| directional_pass(rows, nudge, retired_observed_hessian_directional),
                ),
            ),
            (
                "row_kernel",
                paired_interleaved(
                    reps,
                    passes,
                    seed + 2,
                    |nudge| kernel_pass(rows, nudge, dispersion_row_kernel),
                    |nudge| kernel_pass(rows, nudge, retired_row_kernel),
                ),
            ),
            (
                "row_loglik",
                paired_interleaved(
                    reps,
                    passes,
                    seed + 3,
                    |nudge| loglik_pass(rows, nudge, dispersion_row_loglik),
                    |nudge| loglik_pass(rows, nudge, retired_row_loglik),
                ),
            ),
        ] {
            // `median_ratio` is retired / production: above 1 means the row
            // program is faster.
            gate.not_slower(
                &format!("member={name} surface={surface} rows={}", rows.len()),
                &timing,
                "row_program",
                "retired_hand",
            );
        }
    }
    gate.finish();
}
