//! From a fitted design back to a specification that rebuilds it on any rows.
use super::*;

/// The specification with everything that `design` chose from its data: knots, centers, charts,
/// function masses and the levels of random effects. It passes `validate_frozen`, and a saved
/// model holds it.
pub fn freeze_term_collection_from_design(
    spec: &TermCollectionSpec,
    design: &TermCollectionDesign,
) -> Result<TermCollectionSpec, EstimationError> {
    if spec.smooth_terms.len() != design.smooth.terms.len() {
        crate::bail_invalid_estim!(
            "freeze mismatch: smooth spec count {} != design smooth term count {}",
            spec.smooth_terms.len(),
            design.smooth.terms.len()
        );
    }
    if spec.random_effect_terms.len() != design.random_effect_cells.len() {
        crate::bail_invalid_estim!(
            "freeze mismatch: random-effect spec count {} != design random-effect term count {}",
            spec.random_effect_terms.len(),
            design.random_effect_cells.len()
        );
    }

    let mut frozen = spec.clone();

    // The penalty of a linear term is scaled by the mass of its column over the rows of the fit.
    // A few new rows may well hold it constant, and would call the term zero (#1561).
    for (j, term) in frozen.linear_terms.iter_mut().enumerate() {
        if let Some(mass) = design.linear_function_masses.get(j).copied().flatten() {
            term.frozen_function_mass = Some(mass);
        }
    }

    for (term, fitted) in frozen
        .smooth_terms
        .iter_mut()
        .zip(design.smooth.terms.iter())
    {
        let chart = fitted.collection_gauge.as_ref().map(|gauge| &gauge.chart);
        // The spec of a replayed term is already frozen, and freezing it again would put `T` into
        // its basis. Its `R` is the one of this design, which a search may have moved (#3171).
        if let Some(frozen) = &mut term.frozen_parametric_residualization {
            if let Some(chart) = chart {
                frozen.clone_from(chart);
            }
            continue;
        }
        // The replay applies the smooth's own chart and `T` one after another, as the fit did
        // (#3001). A prediction takes nothing from its own rows (#704).
        term.basis.clone_from(&fitted.basis);
        term.frozen_parametric_residualization = chart.cloned();
    }

    for (term, cells) in frozen.random_effect_terms.iter_mut().zip(&design.random_effect_cells) {
        term.frozen = Some(cells.clone());
    }

    Ok(frozen)
}
