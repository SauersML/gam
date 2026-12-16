use super::*;

/// The response side of a standard or location-scale fit: its values, prior
/// weights, family and link, resolved and checked against each other.
pub(super) struct ResponseModel {
    pub(super) y: Array1<f64>,
    pub(super) weights: Array1<f64>,
    pub(super) family: LikelihoodSpec,
    pub(super) link_choice: Option<LinkChoice>,
    /// The link wiggle the formula or a flexible link asks for. Only a binomial
    /// family or a location-scale mean fits one.
    pub(super) linkwiggle: Option<LinkWiggleFormulaSpec>,
}

pub(super) fn resolve_response_model(
    parsed: &ParsedFormula,
    data: &Dataset,
    col_map: &HashMap<String, usize>,
    config: &FitConfig,
    notes: &mut FitNotes,
) -> Result<ResponseModel, WorkflowError> {
    let y_col = resolve_role_col(col_map, &parsed.response, "response")?;
    let mut y = resolve_continuous_column(data, col_map, &parsed.response, "response")?;
    let y_kind = response_column_kind(data, y_col);
    let weights = resolve_fit_weight_column(data, col_map, config.weight_column.as_deref())?;
    reject_too_few_rows_for_formula(parsed, weights.view())?;

    let link_choice = effective_link_choice_for_materialize(parsed, config)?;
    let family = resolve_family(
        config.family.as_deref(),
        config.negative_binomial_theta,
        link_choice.as_ref(),
        y.view(),
        y_kind.clone(),
        &parsed.response,
    )?;
    code_two_level_label_response(&family, &y_kind, &mut y, &parsed.response, notes);
    // The family owns its support rule, and only positive-weight rows are
    // judged: a zero weight excludes its row from the likelihood.
    validate_response_against_family(&family, y.view(), weights.view(), &parsed.response)?;
    // A link wiggle the fit would not read is refused, not dropped (#371).
    reject_explicit_linkwiggle_for_nonbinomial(parsed, &family)?;
    reject_flexible_link_for_nonbinomial(link_choice.as_ref(), &family)?;
    let linkwiggle =
        effectivelinkwiggle_formulaspec(parsed.linkwiggle.as_ref(), link_choice.as_ref());
    Ok(ResponseModel {
        y,
        weights,
        family,
        link_choice,
        linkwiggle,
    })
}
