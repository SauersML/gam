use super::*;
use gam_math::probability::{normal_cdf, normal_logcdf_derivatives};

// Layer 2 defense (canonical implementation lives beside the σ-link in
// `crate::sigma_link` so the fit engine and the prediction
// crates share one guarded product): q0 = -eta_t · exp(-eta_ls) with exact
// log-space overflow detection, saturating only past f64 representability.
pub(crate) use crate::sigma_link::survival_q0_from_eta;

#[inline]
pub(crate) fn probit_survival_value(eta: f64) -> f64 {
    if eta.is_nan() {
        f64::NAN
    } else if eta == f64::INFINITY {
        0.0
    } else if eta == f64::NEG_INFINITY {
        1.0
    } else {
        normal_cdf(-eta)
    }
}

#[inline]
pub(crate) fn probit_log_survival_and_ratio_derivatives(eta: f64) -> (f64, f64, f64, f64, f64) {
    // log S(eta) = log Phi(-eta). If d_k is the kth derivative of log Phi at
    // -eta, the hazard ratio and its first three eta derivatives are
    // d_1, -d_2, d_3, -d_4. The shared stack owns all tail cancellation and
    // representability policy, including the exact infinite limits.
    let d = normal_logcdf_derivatives(-eta);
    (d[0], d[1], -d[2], d[3], -d[4])
}

#[cfg(test)]
mod probit_tail_tests {
    use super::probit_log_survival_and_ratio_derivatives;

    #[test]
    fn probit_survival_derivatives_have_exact_infinite_limits() {
        assert_eq!(
            probit_log_survival_and_ratio_derivatives(f64::NEG_INFINITY),
            (0.0, 0.0, -0.0, 0.0, -0.0)
        );
        assert_eq!(
            probit_log_survival_and_ratio_derivatives(f64::INFINITY),
            (f64::NEG_INFINITY, f64::INFINITY, 1.0, 0.0, -0.0)
        );
        let nan_derivatives = probit_log_survival_and_ratio_derivatives(f64::NAN);
        assert!(
            [
                nan_derivatives.0,
                nan_derivatives.1,
                nan_derivatives.2,
                nan_derivatives.3,
                nan_derivatives.4,
            ]
            .into_iter()
            .all(f64::is_nan)
        );
    }

    #[test]
    fn probit_survival_derivatives_preserve_both_extreme_tails() {
        let (_, ratio, dr, ddr, dddr) = probit_log_survival_and_ratio_derivatives(1.0e100);
        assert_eq!(ratio, 1.0e100);
        assert_eq!(dr, 1.0);
        assert!(ddr > 0.0 && ddr.is_finite());
        assert_eq!(dddr, -0.0);

        let (_, ratio, dr, ddr, dddr) = probit_log_survival_and_ratio_derivatives(-38.6);
        assert_eq!(ratio, 0.0);
        assert!(dr > 0.0 && dr.is_subnormal());
        assert!(ddr > 0.0 && ddr.is_subnormal());
        assert!(dddr > 0.0 && dddr.is_subnormal());
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ResidualDistribution {
    Gaussian,
    Gumbel,
    Logistic,
}

/// The standard inverse link whose CDF is this residual law.
#[inline]
pub fn residual_distribution_inverse_link(distribution: ResidualDistribution) -> InverseLink {
    InverseLink::Standard(match distribution {
        ResidualDistribution::Gaussian => StandardLink::Probit,
        ResidualDistribution::Gumbel => StandardLink::CLogLog,
        ResidualDistribution::Logistic => StandardLink::Logit,
    })
}

/// Maps an `InverseLink` to its `ResidualDistribution` counterpart when the
/// link is one of the three standard survival residual-distribution links
/// (Probit/Logit/CLogLog). Returns `None` for stateful / mixture links (Sas,
/// BetaLogistic, Mixture, LatentCLogLog) and for non-residual-distribution
/// standard links — those carry their full state via `payload.link` and have
/// no `ResidualDistribution` representation.
#[inline]
pub fn residual_distribution_from_inverse_link(link: &InverseLink) -> Option<ResidualDistribution> {
    match link {
        InverseLink::Standard(StandardLink::Probit) => Some(ResidualDistribution::Gaussian),
        InverseLink::Standard(StandardLink::CLogLog) => Some(ResidualDistribution::Gumbel),
        InverseLink::Standard(StandardLink::Logit) => Some(ResidualDistribution::Logistic),
        _ => None,
    }
}

#[cfg(test)]
mod shared_residual_jet_tests {
    use super::*;

    /// The law and its derivatives under the names the tests use, read from the
    /// inverse-link functions the row kernel calls.
    impl ResidualDistribution {
        fn jet(self, z: f64) -> gam_solve::mixture_link::InverseLinkJet {
            inverse_link_jet_for_inverse_link(&residual_distribution_inverse_link(self), z)
                .expect("a standard inverse link is defined everywhere")
        }

        pub(crate) fn cdf(self, z: f64) -> f64 {
            self.jet(z).mu
        }

        pub(crate) fn pdf(self, z: f64) -> f64 {
            self.jet(z).d1
        }

        pub(crate) fn pdf_derivative(self, z: f64) -> f64 {
            self.jet(z).d2
        }

        pub(crate) fn pdfsecond_derivative(self, z: f64) -> f64 {
            self.jet(z).d3
        }

        pub(crate) fn pdfthird_derivative(self, z: f64) -> f64 {
            inverse_link_pdfthird_derivative_for_inverse_link(
                &residual_distribution_inverse_link(self),
                z,
            )
            .expect("a standard inverse link is defined everywhere")
        }

        pub(crate) fn pdffourth_derivative(self, z: f64) -> f64 {
            inverse_link_pdffourth_derivative_for_inverse_link(
                &residual_distribution_inverse_link(self),
                z,
            )
            .expect("a standard inverse link is defined everywhere")
        }
    }

    #[test]
    fn gaussian_residual_derivatives_match_hermite_formulas() {
        for z in [-7.0_f64, -2.0, -0.25, 0.0, 0.8, 3.0, 7.0] {
            let density = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
            let expected = [density, -z * density, (z * z - 1.0) * density,
                -(z.powi(3) - 3.0 * z) * density,
                (z.powi(4) - 6.0 * z * z + 3.0) * density];
            let law = ResidualDistribution::Gaussian;
            let actual = [law.pdf(z), law.pdf_derivative(z), law.pdfsecond_derivative(z),
                law.pdfthird_derivative(z), law.pdffourth_derivative(z)];
            for (got, want) in actual.into_iter().zip(expected) {
                assert!((got - want).abs() <= 2e-14 * density.max(want.abs()),
                    "z={z}: got={got}, want={want}");
            }
        }
    }

    #[test]
    fn residual_derivatives_preserve_infinite_and_nan_limits() {
        for law in [ResidualDistribution::Gaussian, ResidualDistribution::Gumbel,
            ResidualDistribution::Logistic] {
            for z in [f64::NEG_INFINITY, -1e200, 1e200, f64::INFINITY] {
                assert_eq!(law.cdf(z), if z < 0.0 { 0.0 } else { 1.0 });
                for derivative in [law.pdf(z), law.pdf_derivative(z), law.pdfsecond_derivative(z),
                    law.pdfthird_derivative(z), law.pdffourth_derivative(z)] {
                    assert_eq!(derivative, 0.0, "{law:?} at {z}");
                }
            }
            for derivative in [law.cdf(f64::NAN), law.pdf(f64::NAN), law.pdf_derivative(f64::NAN),
                law.pdfsecond_derivative(f64::NAN), law.pdfthird_derivative(f64::NAN),
                law.pdffourth_derivative(f64::NAN)] {
                assert!(derivative.is_nan(), "{law:?} must preserve NaN");
            }
        }
    }

    #[test]
    fn gaussian_derivatives_survive_when_the_density_underflows() {
        let law = ResidualDistribution::Gaussian;
        for z in [-38.6, 38.6] {
            assert_eq!(law.pdf(z), 0.0);
            let first = law.pdf_derivative(z);
            let second = law.pdfsecond_derivative(z);
            let third = law.pdfthird_derivative(z);
            let fourth = law.pdffourth_derivative(z);
            assert!(first.is_subnormal() && first.signum() == -z.signum());
            assert!(second.is_subnormal() && second > 0.0);
            assert!(third.is_subnormal() && third.signum() == -z.signum());
            assert!(fourth.is_subnormal() && fourth > 0.0);
        }
    }
}
