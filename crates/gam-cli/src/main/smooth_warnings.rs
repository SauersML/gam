use super::*;

/// Implied continuous order from a measure-jet raw-form per-scale λ spectrum:
/// ŝ = −½ · (least-squares slope of ln λ̂_ℓ on ln ε_ℓ). `None` unless at
/// least two scales carry finite positive (ε_ℓ, λ̂_ℓ) and the band has
/// nonzero log-spread.
pub(crate) fn measure_jet_implied_order(per_scale: &[(f64, f64)]) -> Option<f64> {
    let pts: Vec<(f64, f64)> = per_scale
        .iter()
        .filter(|&&(eps, lam)| eps.is_finite() && eps > 0.0 && lam.is_finite() && lam > 0.0)
        .map(|&(eps, lam)| (eps.ln(), lam.ln()))
        .collect();
    if pts.len() < 2 {
        return None;
    }
    let n = pts.len() as f64;
    let xbar = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let ybar = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let sxx = pts.iter().map(|p| (p.0 - xbar).powi(2)).sum::<f64>();
    if sxx <= 0.0 {
        return None;
    }
    let sxy = pts.iter().map(|p| (p.0 - xbar) * (p.1 - ybar)).sum::<f64>();
    let s_hat = -0.5 * (sxy / sxx);
    s_hat.is_finite().then_some(s_hat)
}

/// Print learned per-axis spatial anisotropy for spatial terms to stdout.
pub(crate) fn print_spatial_aniso_scales(spec: &TermCollectionSpec) {
    for row in gam::families::inference::saved_summary::anisotropic_scales_rows(spec) {
        let name = row.term_name;
        match row.global_length_scale {
            Some(scale) => cli_out!(
                "[spatial-kappa] term \"{name}\": anisotropic length scales (global length_scale={scale:.4})"
            ),
            None => cli_out!("[spatial-kappa] term \"{name}\": pure Duchon shape anisotropy"),
        }
        for (axis, eta, length, kappa) in row.axes {
            match length.zip(kappa) {
                Some((length, kappa)) => {
                    cli_out!("  axis {axis}: eta={eta:+.4}, length={length:.4}, kappa={kappa:.4}")
                }
                None => cli_out!("  axis {axis}: eta={eta:+.4}"),
            }
        }
    }
}
