/// An interval `[lo, hi]` of `ρ = log λ` in which outer seeds are placed: finite, with `lo ≤ hi`.
///
/// Its two ends come from different places, the outer lower wall (`options.rho_lower_bound`) and an
/// over-smoothing ceiling (such as an effective-df crossing), so they can cross. Swapping them
/// would fit a different box than the one asked for and say nothing. [`OrderedRhoBounds::new`]
/// refuses instead (#2370, #2379), and [`Self::clamp`] can then never meet `f64::clamp`'s panic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrderedRhoBounds {
    lo: f64,
    hi: f64,
}

impl OrderedRhoBounds {
    /// `lo == hi` is a valid box of one point.
    ///
    /// # Errors
    ///
    /// `InvalidInput`, naming both ends, when one is not finite or `lo > hi`.
    pub fn new(lo: f64, hi: f64) -> Result<Self, crate::estimation_error::EstimationError> {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(crate::estimation_error::EstimationError::InvalidInput(
                format!(
                    "seed ρ-box is inverted or non-finite: lower={lo}, upper={hi}; an \
                 inverted box means the ρ lower wall and the over-smoothing ceiling \
                 have drifted apart (cf. #2370) — refusing rather than silently \
                 reordering the interval (#2379)"
                ),
            ));
        }
        Ok(Self { lo, hi })
    }

    #[inline]
    pub fn lower(self) -> f64 {
        self.lo
    }

    #[inline]
    pub fn upper(self) -> f64 {
        self.hi
    }

    /// `value`, moved into `[lo, hi]`.
    #[inline]
    pub fn clamp(self, value: f64) -> f64 {
        value.clamp(self.lo, self.hi)
    }

    /// The smallest interval that holds every coordinate's domain. Seeds placed in this one box are
    /// never moved onto a bound that their own coordinate does not have; the caller then projects
    /// each seed per coordinate (#2902). Without coordinates it is the supported log-strength
    /// domain.
    pub fn envelope(
        lower: impl IntoIterator<Item = f64>,
        upper: impl IntoIterator<Item = f64>,
    ) -> Result<Self, crate::estimation_error::EstimationError> {
        let lo = lower.into_iter().fold(f64::INFINITY, f64::min);
        let hi = upper.into_iter().fold(f64::NEG_INFINITY, f64::max);
        if lo == f64::INFINITY && hi == f64::NEG_INFINITY {
            return Self::new(crate::LOG_STRENGTH_MIN, crate::LOG_STRENGTH_MAX);
        }
        Self::new(lo, hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_rho_bounds_clamp_respects_both_ends() {
        let b = OrderedRhoBounds::new(-3.0, 5.0).unwrap();
        assert_eq!([1.0, -10.0, 100.0].map(|rho| b.clamp(rho)), [1.0, -3.0, 5.0]);
        // A single point is a valid box.
        let b = OrderedRhoBounds::new(2.0, 2.0).expect("point interval is valid");
        assert_eq!([5.0, -5.0].map(|rho| b.clamp(rho)), [2.0, 2.0]);
    }

    /// #2379: an inverted box is a typed refusal that names both endpoints,
    /// never a reordered interval. The endpoints are those of #2370.
    #[test]
    fn ordered_rho_bounds_refuses_an_inverted_or_non_finite_interval_2379() {
        let err = OrderedRhoBounds::new(-10.0, -11.855)
            .expect_err("an inverted box must be refused, not swapped");
        let crate::estimation_error::EstimationError::InvalidInput(msg) = &err else {
            panic!("expected InvalidInput, got {err:?}");
        };
        for words in ["-10", "-11.855", "invert"] {
            assert!(msg.contains(words), "missing {words:?} in: {msg}");
        }
        assert!(OrderedRhoBounds::new(f64::NAN, 12.0).is_err());
        assert!(OrderedRhoBounds::new(-12.0, f64::INFINITY).is_err());
        assert!(OrderedRhoBounds::new(f64::NEG_INFINITY, 12.0).is_err());
    }

    /// #2902 row 9: the seed box is the envelope of every coordinate's declared
    /// domain, a domain with no coordinates is the representable log-strength
    /// domain, and an envelope that inverts is still a typed refusal (#2379).
    #[test]
    fn ordered_rho_bounds_envelope_spans_every_coordinate_domain_2902() {
        let b = OrderedRhoBounds::envelope([-3.0, -7.5, 1.0], [4.0, 9.0, 2.5])
            .expect("ordered envelope");
        assert_eq!((b.lower(), b.upper()), (-7.5, 9.0));
        let empty = OrderedRhoBounds::envelope(std::iter::empty(), std::iter::empty())
            .expect("representable log-strength domain");
        assert_eq!(
            (empty.lower(), empty.upper()),
            (crate::LOG_STRENGTH_MIN, crate::LOG_STRENGTH_MAX)
        );
        assert!(OrderedRhoBounds::envelope([2.0], [1.0]).is_err());
    }
}
