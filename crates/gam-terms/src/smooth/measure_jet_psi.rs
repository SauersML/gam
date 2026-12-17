// The outer coordinates ("dials") of a measure-jet smooth: which ones a term has, where the
// search starts and ends, and how a trial value gets back into the spec.

/// A property of a measure-jet smooth that REML searches.
#[derive(Clone, Copy)]
enum MeasureJetDial {
    /// `ln ℓ`, the range of the representers. It moves the design.
    LogRange,
    /// `α`, the density exponent of the multiscale penalty. It moves the penalty only.
    Alpha,
}

/// The dials of a term, in the order in which `build_measure_jet_basis_psi_derivatives`
/// returns their derivatives. The order `s` is not one of them, since the amplitudes of the
/// scales absorb it, nor is the ridge `τ`, which moves nothing (#1116, #2902).
fn measure_jet_dials(mj: &crate::basis::MeasureJetBasisSpec) -> Vec<MeasureJetDial> {
    let range = mj.learn_length_scale.then_some(MeasureJetDial::LogRange);
    let alpha = mj.multiscale.then_some(MeasureJetDial::Alpha);
    range.into_iter().chain(alpha).collect()
}

impl MeasureJetDial {
    /// The value the spec has now, or `None` for a range the design build has yet to choose.
    fn incumbent(self, mj: &crate::basis::MeasureJetBasisSpec) -> Option<f64> {
        match self {
            Self::LogRange => (mj.length_scale > 0.0).then(|| mj.length_scale.ln()),
            Self::Alpha => Some(mj.alpha),
        }
    }

    /// The interval to search, measured on the term's own centers in the frame its basis is
    /// built in (#2750, #2902) and widened to contain the incumbent (#2454).
    fn window(
        self,
        columns: ArrayView2<'_, f64>,
        mj: &crate::basis::MeasureJetBasisSpec,
    ) -> Result<(f64, f64), BasisError> {
        let (lower, upper) = match self {
            Self::LogRange => crate::basis::measure_jet_ln_range_window(columns, mj)?,
            Self::Alpha => crate::basis::measure_jet_alpha_window(columns, mj)?,
        };
        Ok(match self.incumbent(mj).filter(|value| value.is_finite()) {
            Some(value) => (lower.min(value), upper.max(value)),
            None => (lower, upper),
        })
    }
}

/// The spec of term `term_idx` if it is a measure-jet smooth.
pub fn measure_jet_term_spec(
    spec: &TermCollectionSpec,
    term_idx: usize,
) -> Option<&crate::basis::MeasureJetBasisSpec> {
    match &spec.smooth_terms.get(term_idx)?.basis {
        SmoothBasisSpec::MeasureJet { spec, .. } => Some(spec),
        _ => None,
    }
}

/// Fix the range of every measure-jet smooth at its present value, and count them.
pub fn freeze_measure_jet_length_scale_learning(spec: &mut TermCollectionSpec) -> usize {
    let mut frozen = 0;
    for term in &mut spec.smooth_terms {
        if let SmoothBasisSpec::MeasureJet { spec: mj, .. } = &mut term.basis {
            frozen += usize::from(std::mem::take(&mut mj.learn_length_scale));
        }
    }
    frozen
}

/// The number of outer coordinates of a measure-jet term.
pub fn measure_jet_psi_dim(mj: &crate::basis::MeasureJetBasisSpec) -> usize {
    measure_jet_dials(mj).len()
}

/// Where the outer search starts. A range that is not chosen yet starts at one, and the first
/// reseed from the data moves it.
pub(crate) fn measure_jet_psi_seed(mj: &crate::basis::MeasureJetBasisSpec) -> Vec<f64> {
    measure_jet_dials(mj).into_iter().map(|dial| dial.incumbent(mj).unwrap_or(0.0)).collect()
}

/// The interval each outer coordinate of a measure-jet term is searched over.
pub(crate) fn measure_jet_psi_windows(
    data: ArrayView2<'_, f64>,
    basis: &SmoothBasisSpec,
) -> Result<Vec<(f64, f64)>, BasisError> {
    let SmoothBasisSpec::MeasureJet { feature_cols, spec: mj, input_scale } = basis else {
        crate::bail_invalid_basis!(
            "measure-jet ψ bounds requested for a {} term",
            basis.structural_kind()
        );
    };
    let dials = measure_jet_dials(mj);
    if dials.is_empty() {
        return Ok(Vec::new());
    }
    let mut columns = select_columns(data, feature_cols)?;
    if let Some(scale) = input_scale {
        scale.standardize(&mut columns);
    }
    dials.into_iter().map(|dial| dial.window(columns.view(), mj)).collect()
}

/// Write trial values into term `term_idx`. Returns whether anything moved.
pub fn set_measure_jet_psi_dials(
    spec: &mut TermCollectionSpec,
    term_idx: usize,
    psi: &[f64],
) -> Result<bool, EstimationError> {
    let length_scale = measure_jet_term_spec(spec, term_idx).map(|jet| jet.length_scale);
    let Some(term) = spec.smooth_terms.get_mut(term_idx) else {
        crate::bail_invalid_estim!("measure-jet ψ write-back: term index {term_idx} out of range");
    };
    let changed = set_single_term_measure_jet_psi_dials(term, psi)?;
    // The other dial, α, moves only the penalty.
    if measure_jet_term_spec(spec, term_idx).map(|jet| jet.length_scale) != length_scale {
        spec.basis_moved(term_idx);
    }
    Ok(changed)
}

/// Write trial values into a measure-jet term. Returns whether anything moved. Everything
/// else about its geometry stays, so a rebuild has the same penalties at the new values.
pub fn set_single_term_measure_jet_psi_dials(
    term: &mut SmoothTermSpec,
    psi: &[f64],
) -> Result<bool, EstimationError> {
    let SmoothBasisSpec::MeasureJet { spec: mj, .. } = &mut term.basis else {
        crate::bail_invalid_estim!("measure-jet ψ write-back targeted a non-measure-jet term");
    };
    let dials = measure_jet_dials(mj);
    if psi.len() != dials.len() {
        crate::bail_invalid_estim!(
            "measure-jet ψ write-back dimension mismatch: got {} values for a {}-dial term",
            psi.len(),
            dials.len()
        );
    }
    let mut moved = false;
    for (dial, &value) in dials.into_iter().zip(psi) {
        let (name, field, next, least) = match dial {
            MeasureJetDial::LogRange => {
                ("length_scale", &mut mj.length_scale, value.exp(), f64::MIN_POSITIVE)
            }
            MeasureJetDial::Alpha => ("alpha", &mut mj.alpha, value, f64::MIN),
        };
        if !(next.is_finite() && next >= least) {
            crate::bail_invalid_estim!("measure-jet ψ write-back produced {name} = {next}");
        }
        moved |= std::mem::replace(field, next) != next;
    }
    Ok(moved)
}
