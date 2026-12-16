use super::*;

/// The `rows` of a latent's `field` as a matrix with one row for each of the `n` rows that are
/// fitted: a row of weight zero is not among them.
fn latent_matrix(field: &str, rows: &[Vec<f64>], n: usize) -> Result<Array2<f64>, String> {
    let columns = rows.first().map_or(0, Vec::len);
    if rows.len() != n || columns == 0 || rows.iter().any(|row| row.len() != columns) {
        return Err(format!(
            "{field} must have one row for each of the {n} rows of the table with a weight above \
             zero, all of one length"
        ));
    }
    Array2::from_shape_vec((n, columns), rows.concat())
        .map_err(|error| format!("{field}: {error}"))
}

fn deterministic_unit(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
}

/// Where the points start by default: their first coordinate at the standardized response, the
/// others at fixed draws from `[-0.5, 0.5)`.
fn default_start(y: ArrayView1<'_, f64>, d: usize) -> Array2<f64> {
    let n = y.len();
    let mean = y.sum() / n as f64;
    let sd = (y.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
    // A response whose spread is within the rounding of its mean has no axis to follow.
    let magnitude = y.iter().fold(0.0_f64, |largest, value| largest.max(value.abs()));
    let resolvable = sd > gam_linalg::roundoff::accumulation_growth(n + 1) * magnitude;
    let mut seed = 0xD1B54A32D192ED03_u64 ^ ((n as u64) << 16) ^ d as u64;
    Array2::from_shape_fn((n, d), |(row, axis)| {
        if axis > 0 {
            deterministic_unit(&mut seed) - 0.5
        } else if resolvable {
            (y[row] - mean) / sd
        } else {
            0.0
        }
    })
}

pub(super) fn prepare_standard_latent_coord(
    parsed: &ParsedFormula,
    data: &Dataset,
    y: ArrayView1<'_, f64>,
    config: &FitConfig,
) -> Result<Option<(Dataset, ParsedFormula, StandardLatentCoordConfig)>, String> {
    let mut latents = config.latents.iter();
    let Some((name, latent)) = latents.next() else {
        if config.analytic_penalties.is_empty() {
            return Ok(None);
        }
        return Err("penalties act on the points of a latent, and latents names none".to_string());
    };
    if let Some((other, _)) = latents.next() {
        return Err(format!(
            "a fit estimates the points of one latent, but latents has '{name}' and '{other}'"
        ));
    }
    if data.headers.contains(name) {
        return Err(format!("latents['{name}'] has the name of a column of the table"));
    }
    let (n, d) = (data.values.nrows(), latent.d);
    let field = |field: &str| format!("latents['{name}'].{field}");
    let block = descriptors::LatentBlock::new(name.clone(), n, d)?;
    let start = match &latent.init {
        Some(rows) => latent_matrix(&field("init"), rows, n)?,
        None => default_start(y, d),
    };
    if start.ncols() != d {
        return Err(format!("{} has {} columns, but d is {d}", field("init"), start.ncols()));
    }
    if latent.aux_strength.is_some_and(|strength| !(strength.is_finite() && strength > 0.0)) {
        return Err(format!("{} must be a positive number", field("aux_strength")));
    }
    let prior = match &latent.aux_u {
        Some(rows) => Some(LatentPrior {
            aux: AuxPrior {
                u: latent_matrix(&field("aux_u"), rows, n)?,
                strength: latent.aux_strength,
            },
            dim_selection: latent.dim_selection,
        }),
        None if latent.aux_strength.is_some() => {
            return Err(format!("{} needs aux_u", field("aux_strength")));
        }
        None if latent.dim_selection => {
            return Err(format!(
                "{} needs aux_u: alone it leaves the points free to rotate",
                field("dim_selection")
            ));
        }
        None => None,
    };
    let analytic_penalties =
        descriptors::build_analytic_penalties(&[block], &config.analytic_penalties)?;
    if prior.is_none() && analytic_penalties.penalties.is_empty() {
        return Err(format!(
            "latents['{name}'] needs aux_u or a penalty: the smooth can absorb any change of the \
             coordinates, so the data alone cannot fix the points"
        ));
    }
    // This route evaluates the analytic penalties on the latent coordinates alone
    // and installs no decoder jets, so an isometry penalty, a function of the
    // decoder Jacobian, has no value here and is refused by name.
    analytic_penalties
        .isometry_evaluation_precondition(gam_terms::IsometryEvaluationOrder::Hessian, n * d)
        .map_err(|reason| {
            format!(
                "latent '{name}': the latent-coordinate REML route supplies no decoder jets for an \
                 isometry penalty ({reason})"
            )
        })?;

    let base_cols = data.values.ncols();
    let mut values = Array2::<f64>::zeros((n, base_cols + d));
    values.slice_mut(s![.., ..base_cols]).assign(&data.values);
    values.slice_mut(s![.., base_cols..]).assign(&start);
    let mut headers = data.headers.clone();
    let mut columns = data.schema.columns.clone();
    let mut column_kinds = data.column_kinds.clone();
    let axes: Vec<String> = (0..d).map(|axis| format!("{name}__latent{axis}")).collect();
    for axis in &axes {
        headers.push(axis.clone());
        columns.push(SchemaColumn {
            name: axis.clone(),
            kind: ColumnKindTag::Continuous,
            levels: Vec::new(),
        });
        column_kinds.push(ColumnKindTag::Continuous);
    }
    let augmented = Dataset {
        headers,
        values,
        schema: DataSchema { columns },
        column_kinds,
    };

    let mut rewritten = parsed.clone();
    let mut smooths = 0;
    for term in &mut rewritten.terms {
        if let ParsedTerm::Smooth { vars, .. } = term
            && vars.len() == 1
            && vars[0] == *name
        {
            *vars = axes.clone();
            smooths += 1;
        }
    }
    // The search moves the points along the gradient of one term.
    if smooths != 1 {
        return Err(format!(
            "latents['{name}'] moves the points of one smooth s({name}, ...), and the formula has {smooths}"
        ));
    }

    Ok(Some((
        augmented,
        rewritten,
        StandardLatentCoordConfig {
            values: Arc::new(LatentCoordValues::new(start.view(), prior)),
            term_index: gam_problem::SmoothTermIdx::placeholder(),
            feature_cols: (base_cols..base_cols + d).collect(),
            analytic_penalties: (!analytic_penalties.penalties.is_empty())
                .then(|| Arc::new(analytic_penalties)),
        },
    )))
}

#[cfg(test)]
mod latent_request_tests {
    use super::*;
    use crate::fit_request::LatentCoordinateDocument;

    fn prepare(
        latents: serde_json::Value,
        penalties: serde_json::Value,
    ) -> Result<StandardLatentCoordConfig, String> {
        let data = Dataset {
            headers: vec!["y".to_string()],
            values: ndarray::array![[1.0], [3.0], [2.0]],
            schema: DataSchema {
                columns: vec![SchemaColumn {
                    name: "y".to_string(),
                    kind: ColumnKindTag::Continuous,
                    levels: Vec::new(),
                }],
            },
            column_kinds: vec![ColumnKindTag::Continuous],
        };
        let config = FitConfig {
            latents: serde_json::from_value(latents).expect("latent documents"),
            analytic_penalties: serde_json::from_value(penalties).expect("a list"),
            ..FitConfig::default()
        };
        let parsed = parse_formula("y ~ s(t)").expect("a formula");
        prepare_standard_latent_coord(&parsed, &data, data.values.column(0), &config)
            .map(|prepared| prepared.expect("a latent").2)
    }

    #[test]
    fn a_latent_reads_its_prior_and_starts_at_the_response() {
        let latents = serde_json::json!({
            "t": { "d": 2, "aux_u": [[0.0], [1.0], [2.0]], "dim_selection": true }
        });
        let config = prepare(latents, serde_json::json!([])).expect("a latent");
        let prior = config.values.prior().expect("a prior");
        assert_eq!((prior.aux.strength, prior.dim_selection), (None, true));
        assert_eq!(prior.aux.u, ndarray::array![[0.0], [1.0], [2.0]]);
        let start = config.values.as_matrix();
        let sd = (2.0_f64 / 3.0).sqrt();
        for (&point, y) in start.column(0).iter().zip([1.0, 3.0, 2.0]) {
            assert!((point - (y - 2.0) / sd).abs() < 1e-14);
        }
        assert!(start.column(1).iter().all(|point| (-0.5..0.5).contains(point)));
        assert_eq!(config.feature_cols, [1, 2]);
        assert!(config.analytic_penalties.is_none());
    }

    #[test]
    fn a_penalty_on_the_points_stands_in_for_the_prior() {
        let latents = serde_json::json!({ "t": { "d": 1, "init": [[0.0], [1.0], [2.0]] } });
        let config = prepare(latents, serde_json::json!([{ "kind": "ard" }])).expect("a latent");
        assert!(config.values.prior().is_none());
        assert!(config.analytic_penalties.is_some());
        assert_eq!(config.values.as_flat().to_vec(), [0.0, 1.0, 2.0]);
    }

    #[test]
    fn a_latent_that_cannot_be_fitted_is_refused_with_its_reason() {
        let u = serde_json::json!([[0.0], [1.0], [2.0]]);
        for (latent, reason) in [
            (serde_json::json!({ "d": 1 }), "needs aux_u or a penalty"),
            (serde_json::json!({ "d": 0, "aux_u": u }), "must have at least one coordinate"),
            (serde_json::json!({ "d": 1, "aux_u": [[0.0], [1.0]] }), "each of the 3 rows"),
            (serde_json::json!({ "d": 1, "aux_u": [[0.0], [1.0, 2.0], [3.0]] }), "all of one length"),
            (serde_json::json!({ "d": 2, "aux_u": u, "init": u }), "has 1 columns, but d is 2"),
            (serde_json::json!({ "d": 1, "aux_u": u, "aux_strength": 0.0 }), "a positive number"),
            (serde_json::json!({ "d": 1, "aux_strength": 1.0 }), "aux_strength needs aux_u"),
            (serde_json::json!({ "d": 1, "dim_selection": true }), "free to rotate"),
        ] {
            let error = prepare(serde_json::json!({ "t": latent }), serde_json::json!([]))
                .err()
                .expect("the latent must be refused");
            assert!(error.starts_with("latents['t']") && error.contains(reason), "{error}");
        }
        let two = serde_json::json!({ "t": { "d": 1, "aux_u": u }, "v": { "d": 1, "aux_u": u } });
        let error = prepare(two, serde_json::json!([])).err().expect("two latents");
        assert!(error.contains("'t' and 'v'"), "{error}");
        let error = prepare(serde_json::json!({}), serde_json::json!([{ "kind": "ard" }]));
        assert!(error.is_err_and(|error| error.contains("latents names none")));
        // The rows come from the table, so a request cannot give their number.
        let counted = serde_json::json!({ "n": 3, "d": 1 });
        assert!(serde_json::from_value::<LatentCoordinateDocument>(counted).is_err());
    }
}

/// The columns that a smooth reads its points from. A `by=` variable multiplies the smooth or
/// splits it into one for each level, and then the design does not move with its points as the
/// basis does, so such a smooth has none.
pub(super) fn smooth_basis_feature_cols_for_latent(
    basis: &gam_terms::smooth::SmoothBasisSpec,
) -> Option<Vec<usize>> {
    match basis {
        gam_terms::smooth::SmoothBasisSpec::BSpline1D { feature_col, .. } => {
            Some(vec![*feature_col])
        }
        gam_terms::smooth::SmoothBasisSpec::ThinPlate { feature_cols, .. }
        | gam_terms::smooth::SmoothBasisSpec::Sphere { feature_cols, .. }
        | gam_terms::smooth::SmoothBasisSpec::ConstantCurvature { feature_cols, .. }
        | gam_terms::smooth::SmoothBasisSpec::Matern { feature_cols, .. }
        | gam_terms::smooth::SmoothBasisSpec::MeasureJet { feature_cols, .. }
        | gam_terms::smooth::SmoothBasisSpec::Duchon { feature_cols, .. }
        | gam_terms::smooth::SmoothBasisSpec::Pca { feature_cols, .. }
        | gam_terms::smooth::SmoothBasisSpec::TensorBSpline { feature_cols, .. } => {
            Some(feature_cols.clone())
        }
        gam_terms::smooth::SmoothBasisSpec::BySmooth { .. }
        | gam_terms::smooth::SmoothBasisSpec::ByVariable { .. }
        | gam_terms::smooth::SmoothBasisSpec::FactorSumToZero { .. }
        | gam_terms::smooth::SmoothBasisSpec::FactorSmooth { .. } => None,
    }
}
