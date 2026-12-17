use super::*;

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
