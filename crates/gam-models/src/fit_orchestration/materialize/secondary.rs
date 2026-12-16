use super::*;

/// Cap the default number of centers of the radial smooths in a *secondary*
/// predictor, such as the log-scale of a location-scale fit.
///
/// The mean is seen in the responses themselves, but a scale only in noisy squared
/// residuals, and a basis sized for the mean lets REML overfit it (#501). A count the
/// formula gives is kept, and the capped default may still be reduced by the fit. The
/// other bases do not read [`SECONDARY_CENTER_CAP_OPTION`]: their defaults are small.
pub(super) fn apply_secondary_predictor_basis_parsimony(terms: &mut [ParsedTerm], n_rows: usize) {
    for term in terms {
        if let ParsedTerm::Smooth { vars, options, .. } = term {
            let cap = gam_terms::basis::conservative_secondary_centers(n_rows, vars.len());
            options.insert(SECONDARY_CENTER_CAP_OPTION.to_string(), cap.to_string());
        }
    }
}
