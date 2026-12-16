//! Term construction: bridge from parsed formula terms to `TermCollectionSpec`.
//!
//! This module takes the AST produced by `inference::formula_dsl` and a loaded
//! dataset, resolves column references, infers knot counts and center strategies,
//! and produces a `TermCollectionSpec` ready for `build_term_collection_design`.

mod bases;
mod periodicity;

use std::collections::{BTreeMap, BTreeSet, HashMap};

use ndarray::{ArrayView1, ArrayView2};

use crate::basis::{
    BSplineBasisSpec, BSplineBoundaryConditions, BSplineEndpointBoundaryCondition,
    BSplineIdentifiability, BSplineKnotSpec, CenterStrategy, DuchonBasisSpec, DuchonNullspaceOrder,
    DuchonOperatorPenaltySpec, MaternLengthScale, MaternNu, OneDimensionalBoundary,
    count_unique_coordinate_rows, default_num_centers, default_spatial_center_strategy,
    minimal_embedding_order, penalized_resolution_rank, starting_num_centers,
    thin_plate_penalty_order,
};
use crate::fit_notes::FitNoteSink;
use crate::inference::formula_dsl::{
    ParsedTerm, SmoothKind, option_entries, option_f64, option_list, option_usize,
    parsed_term_column_names, strip_quotes,
};
use crate::smooth::{
    ByVariableSpec, FactorSmoothFlavour, FactorSmoothSpec, LinearCoefficientGeometry,
    LinearTermSpec, ModelLevel, RandomEffectTermSpec, ShapeSpec, SmoothBasisSpec, SmoothTermSpec,
    TermCollectionSpec,
};
use gam_data::{ColumnKindTag, DataError, EncodedDataset as Dataset};
use gam_problem::ErrorCategory;

use bases::build_smooth_basis;

/// The degree of a B-spline that gives none.
pub(crate) const DEFAULT_BSPLINE_DEGREE: usize = 3;

/// The derivative a roughness penalty takes when the formula gives none.
pub(crate) const DEFAULT_PENALTY_ORDER: usize = 2;

// ---------------------------------------------------------------------------
// Typed errors
// ---------------------------------------------------------------------------

/// Why a formula cannot become a design.
#[derive(Clone, Debug)]
pub enum TermBuilderError {
    /// The dataset has no kind for a column it maps: an internal error. A formula that
    /// names an unknown column gets [`Self::ColumnNotFound`].
    MissingColumn { reason: String },
    /// A formula names a column that is not in the data, as
    /// [`DataError::ColumnNotFound`].
    ColumnNotFound {
        name: String,
        role: Option<String>,
        available: Vec<String>,
        similar: Vec<String>,
        tsv_hint: bool,
    },
    /// User-specified configuration is internally inconsistent (e.g. too few
    /// variables for a smooth type, conflicting size options, requested basis
    /// dimension below the polynomial nullspace).
    IncompatibleConfig { reason: String },
    /// Option parsing failure: malformed numeric expression, unknown option
    /// key, out-of-range integer, list-length mismatch, etc.
    InvalidOption { reason: String },
    /// User requested a feature that is intentionally not supported (unknown
    /// smooth type / method / kernel / identifiability, non-zero anchor,
    /// internal-only token, etc.).
    UnsupportedFeature { reason: String },
    /// Input data is degenerate for the requested term (constant column,
    /// non-finite categorical entries, ...).
    DegenerateData { reason: String },
    /// A term that needs a numeric coordinate (`s(...)`, `te(...)`, the
    /// continuous operand of `fs`/`sz`, an explicit `linear(...)`) names a
    /// categorical column. Fitting it would smooth over the arbitrary level
    /// codes, so the term is refused at formula resolution and the categorical
    /// alternatives are named instead.
    CategoricalCoordinate {
        /// The term as written in the formula.
        term: String,
        /// The categorical column the term names.
        column: String,
        /// The number of levels the column carries.
        level_count: usize,
        /// The first cell whose text is not a number, when the column is
        /// categorical because of one: a stray string in an otherwise numeric
        /// column is the common way this happens by accident.
        first_non_numeric: Option<NonNumericCell>,
    },
    /// A data-layer failure met while resolving the terms' columns, carried
    /// whole so its category and text reach the front end unchanged.
    Data(DataError),
}

/// A categorical cell whose text does not parse as a number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NonNumericCell {
    /// The cell's text.
    pub value: String,
    /// The 1-based data row holding it.
    pub row: usize,
}

impl std::fmt::Display for TermBuilderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TermBuilderError::MissingColumn { reason }
            | TermBuilderError::IncompatibleConfig { reason }
            | TermBuilderError::InvalidOption { reason }
            | TermBuilderError::UnsupportedFeature { reason }
            | TermBuilderError::DegenerateData { reason } => f.write_str(reason),
            TermBuilderError::Data(source) => std::fmt::Display::fmt(source, f),
            TermBuilderError::CategoricalCoordinate {
                term,
                column,
                level_count,
                first_non_numeric,
            } => {
                write!(
                    f,
                    "term `{term}` uses column '{column}' as a numeric coordinate, but '{column}' \
                     is categorical ({level_count} levels"
                )?;
                if let Some(cell) = first_non_numeric {
                    write!(
                        f,
                        "; first non-numeric value '{}' at row {}",
                        cell.value, cell.row
                    )?;
                }
                write!(
                    f,
                    "), so the term would be fit over arbitrary level codes. For a per-level \
                     effect use factor({column}) (fixed) or group({column}) (random); for a smooth \
                     that varies by level use s(x, by={column}), fs(x, {column}) or sz(x, {column}); \
                     for a random-effect smooth use s({column}, bs=\"re\")"
                )?;
                if first_non_numeric.is_some() {
                    write!(
                        f,
                        ". If '{column}' is meant to be numeric, fix or remove its non-numeric values"
                    )?;
                }
                Ok(())
            }
            TermBuilderError::ColumnNotFound {
                name,
                role,
                available,
                similar,
                tsv_hint,
            } => {
                let canonical = DataError::ColumnNotFound {
                    name: name.clone(),
                    role: role.clone(),
                    available: available.clone(),
                    similar: similar.clone(),
                    tsv_hint: *tsv_hint,
                };
                std::fmt::Display::fmt(&canonical, f)
            }
        }
    }
}

impl From<TermBuilderError> for String {
    fn from(err: TermBuilderError) -> String {
        err.to_string()
    }
}

/// The option parsers return text.
impl From<String> for TermBuilderError {
    fn from(reason: String) -> Self {
        Self::IncompatibleConfig { reason }
    }
}

impl From<DataError> for TermBuilderError {
    fn from(err: DataError) -> Self {
        match err {
            DataError::ColumnNotFound {
                name,
                role,
                available,
                similar,
                tsv_hint,
            } => Self::ColumnNotFound {
                name,
                role,
                available,
                similar,
                tsv_hint,
            },
            other @ (DataError::SchemaMismatch { .. }
            | DataError::ParseError { .. }
            | DataError::EncodingFailure { .. }
            | DataError::EmptyInput { .. }
            | DataError::InvalidValue { .. }
            | DataError::InvalidCell { .. }) => Self::Data(other),
            DataError::DegenerateColumn { column, problem } => Self::DegenerateData {
                reason: format!("column '{column}' {problem}"),
            },
        }
    }
}

impl TermBuilderError {
    /// The user-facing category every front end classifies this failure by.
    #[must_use]
    pub fn error_category(&self) -> ErrorCategory {
        match self {
            Self::ColumnNotFound { .. }
            | Self::IncompatibleConfig { .. }
            | Self::InvalidOption { .. }
            | Self::UnsupportedFeature { .. }
            | Self::CategoricalCoordinate { .. } => ErrorCategory::Formula,
            Self::DegenerateData { .. } => ErrorCategory::Data,
            // The column-kind table disagreeing with the column map it was
            // built alongside.
            Self::MissingColumn { .. } => ErrorCategory::Internal,
            Self::Data(source) => source.error_category(),
        }
    }

    /// The `Enum::Variant` name a front end prints beside the message.
    #[must_use]
    pub fn variant_name(&self) -> &'static str {
        match self {
            Self::MissingColumn { .. } => "TermBuilderError::MissingColumn",
            Self::ColumnNotFound { .. } => "TermBuilderError::ColumnNotFound",
            Self::IncompatibleConfig { .. } => "TermBuilderError::IncompatibleConfig",
            Self::InvalidOption { .. } => "TermBuilderError::InvalidOption",
            Self::UnsupportedFeature { .. } => "TermBuilderError::UnsupportedFeature",
            Self::DegenerateData { .. } => "TermBuilderError::DegenerateData",
            Self::CategoricalCoordinate { .. } => "TermBuilderError::CategoricalCoordinate",
            Self::Data(source) => source.variant_name(),
        }
    }
}

impl std::error::Error for TermBuilderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            // Renders exactly its source, so it is transparent to the chain.
            Self::Data(source) => std::error::Error::source(source),
            _ => None,
        }
    }
}

impl TermBuilderError {
    #[inline]
    fn missing_column(reason: impl Into<String>) -> Self {
        TermBuilderError::MissingColumn {
            reason: reason.into(),
        }
    }
    #[inline]
    fn incompatible_config(reason: impl Into<String>) -> Self {
        TermBuilderError::IncompatibleConfig {
            reason: reason.into(),
        }
    }
    #[inline]
    fn invalid_option(reason: impl Into<String>) -> Self {
        TermBuilderError::InvalidOption {
            reason: reason.into(),
        }
    }
    #[inline]
    fn unsupported_feature(reason: impl Into<String>) -> Self {
        TermBuilderError::UnsupportedFeature {
            reason: reason.into(),
        }
    }
    #[inline]
    fn degenerate_data(reason: impl Into<String>) -> Self {
        TermBuilderError::DegenerateData {
            reason: reason.into(),
        }
    }
}

// ---------------------------------------------------------------------------
// Column resolution
// ---------------------------------------------------------------------------

/// The index of a column.
pub(crate) fn resolve_col(
    col_map: &HashMap<String, usize>,
    name: &str,
) -> Result<usize, DataError> {
    col_map
        .get(name)
        .copied()
        .ok_or_else(|| DataError::column_not_found(col_map, name, None))
}

/// The index of a column with a role in the model (`response`, `entry`, `event`, `z`, ...),
/// which the error names.
pub fn resolve_role_col(
    col_map: &HashMap<String, usize>,
    name: &str,
    role: &str,
) -> Result<usize, DataError> {
    col_map
        .get(name)
        .copied()
        .ok_or_else(|| DataError::column_not_found(col_map, name, Some(role)))
}

/// The levels of a categorical column that occur in the data, and their labels.
fn encoded_levels_for_column(ds: &Dataset, col: usize) -> Vec<(u64, String)> {
    let mut seen = BTreeSet::<u64>::new();
    for value in ds.values.column(col) {
        if value.is_finite() {
            seen.insert(gam_data::canonical_level_bits(*value));
        }
    }
    let schema_levels = ds
        .schema
        .columns
        .get(col)
        .map(|column| column.levels.as_slice())
        .unwrap_or(&[]);
    // The rows need not hold every level, so a label belongs to the code of its level
    // and not to its place among those present.
    seen.into_iter()
        .map(|bits| {
            let code = f64::from_bits(bits);
            let label = level_code_index(code).and_then(|index| schema_levels.get(index));
            (bits, label.cloned().unwrap_or_else(|| format!("level{code}")))
        })
        .collect()
}

/// What the default size of a smooth is chosen by.
#[derive(Clone, Copy)]
pub(crate) struct DefaultSize {
    /// The rows a curve is fitted to. Each level of a factor `by=` has a curve of its own,
    /// so these are the rows of the smallest level. Sized for all rows, a thin plate got half
    /// as many centers as a level has rows, and no smoothing parameter could make up for it
    /// (#1561).
    pub(crate) rows: usize,
    /// The most centers of a radial smooth in a secondary predictor
    /// ([`ParsedTerm::Smooth`]).
    pub(crate) center_cap: Option<usize>,
}

impl DefaultSize {
    /// For a smooth of the rows of `ds`, multiplied by the column `by` if there is one.
    pub(crate) fn of(ds: &Dataset, by: Option<usize>) -> Self {
        let factor = by.filter(|col| {
            matches!(ds.column_kinds.get(*col), Some(ColumnKindTag::Categorical))
        });
        let smallest_level = factor.and_then(|col| {
            let mut counts = BTreeMap::<u64, usize>::new();
            for value in ds.values.column(col).iter().filter(|value| value.is_finite()) {
                *counts.entry(gam_data::canonical_level_bits(*value)).or_insert(0) += 1;
            }
            counts.into_values().min()
        });
        Self { rows: smallest_level.unwrap_or(ds.values.nrows()), center_cap: None }
    }
}

pub fn column_map_with_alias(
    col_map: &HashMap<String, usize>,
    alias: &str,
    target_column: &str,
) -> HashMap<String, usize> {
    let mut aliased = col_map.clone();
    if let Some(idx) = col_map.get(target_column).copied() {
        aliased.entry(alias.to_string()).or_insert(idx);
    }
    aliased
}

/// The canonical marginal-slope alias: `z` in a formula binds to the column
/// named by `z_column`.
pub(crate) const MARGINAL_SLOPE_Z_ALIAS: &str = "z";

/// Whether writing `z` in a formula would resolve to `z_column` for this frame.
///
/// `column_map_with_alias` inserts with `or_insert`, so a frame that carries its
/// own real `z` column keeps it and the alias is inert — writing `z` there means
/// that column, which is legitimate. The alias is live only when `z_column`
/// exists and `z` does not, and only then does `z` silently denote the score.
pub(crate) fn marginal_slope_z_alias_is_live(
    col_map: &HashMap<String, usize>,
    z_column: &str,
) -> bool {
    col_map.contains_key(z_column) && !col_map.contains_key(MARGINAL_SLOPE_Z_ALIAS)
}

fn column_kind(ds: &Dataset, col: usize, name: &str) -> Result<ColumnKindTag, TermBuilderError> {
    ds.column_kinds.get(col).copied().ok_or_else(|| {
        TermBuilderError::missing_column(format!("internal column-kind lookup failed for '{name}'"))
    })
}

/// A parametric term: one coefficient on the product of `feature_cols`.
fn linear_term(
    name: String,
    feature_cols: Vec<usize>,
    double_penalty: bool,
) -> LinearTermSpec {
    LinearTermSpec {
        name,
        feature_cols,
        categorical_levels: vec![],
        double_penalty,
        coefficient_geometry: LinearCoefficientGeometry::Unconstrained,
        coefficient_min: None,
        coefficient_max: None,
        frozen_function_mass: None,
    }
}

// ---------------------------------------------------------------------------
// ParsedTerm[] + Dataset → TermCollectionSpec
// ---------------------------------------------------------------------------

/// A factor of a `:` interaction and the levels that get a column.
struct InteractionFactor {
    col: usize,
    levels: Vec<(u64, String)>,
    coded_against_reference: bool,
}

/// The combinations of levels in whose rows the numeric columns are not all zero. No other
/// combination has an effect that the data could tell.
fn observed_cells(
    ds: &Dataset,
    factors: &[InteractionFactor],
    numeric_cols: &[usize],
) -> BTreeSet<Vec<u64>> {
    ds.values
        .rows()
        .into_iter()
        .filter(|row| numeric_cols.iter().all(|col| row[*col] != 0.0))
        .map(|row| {
            factors.iter().map(|factor| gam_data::canonical_level_bits(row[factor.col])).collect()
        })
        .collect()
}

pub fn build_termspec(
    terms: &[ParsedTerm],
    ds: &Dataset,
    col_map: &HashMap<String, usize>,
    inference_notes: &mut impl FitNoteSink,
) -> Result<TermCollectionSpec, TermBuilderError> {
    // Generic ingestion deliberately preserves missing cells because it runs
    // before a formula exists. This is the first layer that knows the complete
    // set of columns consumed by term construction (including `by=` and nested
    // slope surfaces), so completeness is enforced here and nowhere wider.
    let mut consumed_columns = BTreeSet::new();
    parsed_term_column_names(terms, &mut consumed_columns);
    for name in consumed_columns {
        let column = resolve_col(col_map, &name)?;
        if let Some(row) = ds
            .values
            .column(column)
            .iter()
            .position(|value| !value.is_finite())
        {
            return Err(TermBuilderError::degenerate_data(format!(
                "model term column '{name}' contains a non-finite value at row {}",
                row + 1
            )));
        }
    }

    let mut linear_terms = Vec::<LinearTermSpec>::new();
    let mut random_terms = Vec::<RandomEffectTermSpec>::new();
    let mut smooth_terms = Vec::<SmoothTermSpec>::new();
    // Intercept removal (`0 + …`, `… - 1`) removes the constant only when no
    // term spans it (see `ModelLevel` and docs/formulas.md "Removing the
    // intercept"). A fixed factor block, a pure-indicator interaction over the
    // full level cross, or a B-spline smooth whose own gauge would keep the
    // constant all span it, and then the model keeps its intercept: the column
    // space is the one the formula asked for, the constant is the one free
    // direction, and every other direction keeps its default penalty. A
    // genuine random effect (`group(g)`) never spans it: its levels
    // are deviations with mean zero.
    let no_intercept = terms.iter().any(|t| matches!(t, ParsedTerm::NoIntercept));
    let is_categorical = |name: &str| {
        col_map
            .get(name)
            .and_then(|c| ds.column_kinds.get(*c).copied())
            .is_some_and(|kind| matches!(kind, ColumnKindTag::Categorical))
    };
    // Every term matched here lowers to a `RandomEffectTermSpec` with
    // `lenient_unseen: false` (a fixed factor) coded over its full level set.
    // The first term found to span the constant is named in the inference
    // note that keeps the intercept.
    let mut constant_spanning_term: Option<String> = terms.iter().find_map(|t| match t {
        ParsedTerm::RandomEffect {
            name,
            lenient_unseen: false,
        } => Some(format!("factor `{name}`")),
        ParsedTerm::Linear {
            name,
            explicit: false,
            ..
        } if is_categorical(name) => Some(format!("factor `{name}`")),
        _ => None,
    });

    for t in terms {
        match t {
            ParsedTerm::Linear {
                name,
                explicit,
                double_penalty,
                coefficient_min,
                coefficient_max,
            } => {
                let col = resolve_col(col_map, name)?;
                match column_kind(ds, col, name)? {
                    ColumnKindTag::Continuous | ColumnKindTag::Binary => {
                        linear_terms.push(LinearTermSpec {
                            coefficient_min: *coefficient_min,
                            coefficient_max: *coefficient_max,
                            ..linear_term(name.clone(), vec![col], *double_penalty)
                        });
                    }
                    ColumnKindTag::Categorical if *explicit => {
                        return Err(categorical_coordinate_error(
                            format!("linear({name})"),
                            name,
                            col,
                            ds,
                        ));
                    }
                    ColumnKindTag::Categorical => {
                        if coefficient_min.is_some() || coefficient_max.is_some() {
                            return Err(TermBuilderError::incompatible_config(format!(
                                "coefficient constraints are not supported for categorical auto-random-effect term '{name}'; use group({name}) or an unconstrained numeric term"
                            )));
                        }
                        random_terms.push(RandomEffectTermSpec {
                            name: name.clone(),
                            feature_col: col,
                            frozen_levels: None,
                            // A bare `+ g` is a fixed factor: a level the fit never saw
                            // has no effect to predict with (#2102).
                            lenient_unseen: false,
                        });
                    }
                }
            }
            ParsedTerm::BoundedLinear {
                name,
                min,
                max,
                prior,
                double_penalty,
            } => {
                let col = resolve_col(col_map, name)?;
                if column_kind(ds, col, name)? == ColumnKindTag::Categorical {
                    return Err(TermBuilderError::incompatible_config(format!(
                        "bounded() currently supports only numeric columns, got categorical '{name}'"
                    )));
                }
                linear_terms.push(LinearTermSpec {
                    coefficient_geometry: LinearCoefficientGeometry::Bounded {
                        min: *min,
                        max: *max,
                        prior: prior.clone(),
                    },
                    ..linear_term(name.clone(), vec![col], *double_penalty)
                });
            }
            ParsedTerm::RandomEffect {
                name,
                lenient_unseen,
            } => {
                let col = resolve_col(col_map, name)?;
                random_terms.push(RandomEffectTermSpec {
                    name: name.clone(),
                    feature_col: col,
                    frozen_levels: None,
                    // A random effect predicts the population mean for a level it never
                    // saw; `factor(g)` refuses it (#2137).
                    lenient_unseen: *lenient_unseen,
                });
            }
            ParsedTerm::Smooth {
                label,
                vars,
                kind,
                options,
                center_cap,
            } => {
                let by = match options.get("by") {
                    Some(name) => {
                        let col = resolve_col(col_map, name)?;
                        Some((name, col, column_kind(ds, col, name)?))
                    }
                    None => None,
                };
                let cols = vars
                    .iter()
                    .map(|v| resolve_col(col_map, v))
                    .collect::<Result<Vec<_>, _>>()?;
                let mut inner_options = options.clone();
                inner_options.remove("by");
                // The shape belongs to the term and not to its basis, which decides only
                // whether there is one shape or one per margin.
                let shape = inner_options.remove("shape");
                if let Some(raw) = &shape {
                    default_shaped_tensor_margins(*kind, vars.len(), raw, &mut inner_options);
                }
                reject_categorical_smooth_coordinates(
                    label,
                    *kind,
                    vars,
                    &cols,
                    &inner_options,
                    ds,
                )?;
                let inner_basis = build_smooth_basis(
                    *kind,
                    vars,
                    &cols,
                    &inner_options,
                    ds,
                    DefaultSize {
                        center_cap: *center_cap,
                        ..DefaultSize::of(ds, by.map(|(_, col, _)| col))
                    },
                    inference_notes,
                )
                // Name the term: an option error ("penalty_order=3 exceeds
                // ...") is ambiguous in a formula with several smooths.
                .map_err(|e| format!("in term {label}: {e}"))?;
                let shape = match shape {
                    None => ShapeSpec::None,
                    Some(raw) => crate::smooth::parse_shape_spec(
                        &raw,
                        crate::smooth::shape_tensor_margin_count(&inner_basis),
                    )
                    .map_err(|error| {
                        TermBuilderError::invalid_option(format!("in term {label}: {error}"))
                    })?,
                };
                if let Some((by_name, by_col, by_kind)) = by {
                    match by_kind {
                        ColumnKindTag::Categorical => {
                            // The factor's main effect, the penalized block of a bare
                            // `+ g` that REML can shrink to nothing, unless the formula
                            // has the factor already (#1457) or an anchored end sets the
                            // level of every curve, which it would float off the pin.
                            let has_main_effect = random_terms.iter().any(|t| &t.name == by_name)
                                || terms.iter().any(|other| {
                                    matches!(
                                        other,
                                        ParsedTerm::RandomEffect { name, .. }
                                        | ParsedTerm::Linear { name, explicit: false, .. }
                                            if name == by_name
                                    )
                                });
                            if !has_main_effect
                                && !crate::smooth::anchored_end_sets_the_level(&inner_basis)
                            {
                                constant_spanning_term.get_or_insert_with(|| {
                                    format!("factor `{by_name}` (the main effect of `{label}`)")
                                });
                                random_terms.push(RandomEffectTermSpec {
                                    name: by_name.clone(),
                                    feature_col: by_col,
                                    frozen_levels: None,
                                    lenient_unseen: false,
                                });
                            }
                            // One independent smooth per level.
                            for (level_bits, level_label) in encoded_levels_for_column(ds, by_col) {
                                smooth_terms.push(SmoothTermSpec {
                                    frozen_parametric_residualization: None,
                                    name: format!("{label}:by={by_name}[{level_label}]"),
                                    basis: SmoothBasisSpec::ByVariable {
                                        inner: Box::new(inner_basis.clone()),
                                        by_col,
                                        by: ByVariableSpec::Level {
                                            value_bits: level_bits,
                                            label: level_label,
                                        },
                                    },
                                    shape: shape.clone(),
                                });
                            }
                        }
                        ColumnKindTag::Binary | ColumnKindTag::Continuous => {
                            let mut inner_basis = inner_basis;
                            // A continuous by-variable makes a varying
                            // coefficient `f(x)·z` whose constant direction is
                            // `z` itself, not the intercept, so the inner
                            // smooth's default centring would delete the
                            // coefficient's average and force it into a
                            // separate unpenalised `z` term. Keep the constant
                            // in the penalised block; an explicit
                            // `identifiability=` still wins. A binary
                            // by-variable is a factor in disguise and keeps
                            // the factor convention (`s(x, by=g) + g`).
                            if by_kind == ColumnKindTag::Continuous
                                && !options.contains_key("identifiability")
                            {
                                crate::smooth::keep_constant_in_numeric_by_smooth(&mut inner_basis);
                            }
                            smooth_terms.push(SmoothTermSpec {
                                frozen_parametric_residualization: None,
                                name: label.clone(),
                                basis: SmoothBasisSpec::ByVariable {
                                    inner: Box::new(inner_basis),
                                    by_col,
                                    by: ByVariableSpec::Numeric,
                                },
                                shape,
                            });
                        }
                    }
                } else {
                    // A B-spline smooth spans the constant before its default
                    // centring removes it, and keeps it under an explicit
                    // `identifiability=none`.
                    let spans_constant = if options.contains_key("identifiability") {
                        crate::smooth::bspline_smooth_spans_constant(&inner_basis)
                    } else {
                        crate::smooth::bspline_smooth_is_default_centred(&inner_basis)
                    };
                    if spans_constant && constant_spanning_term.is_none() {
                        constant_spanning_term = Some(format!("smooth `{label}`"));
                    }
                    smooth_terms.push(SmoothTermSpec {
                        frozen_parametric_residualization: None,
                        name: label.clone(),
                        basis: inner_basis,
                        shape,
                    });
                }
            }
            ParsedTerm::NoIntercept => {
                // Model-level switch, resolved into `spec.level` below once
                // every term is known.
            }
            ParsedTerm::Interaction {
                vars,
                double_penalty,
            } => {
                // The product of numeric variables is one column. A factor splits it into
                // one column per level, or per cell of several factors.
                //
                // A factor `g` loses its first level when the term without `g` is in the
                // model, which then describes that level (#1158, #1159). Without it all
                // levels stay: `x:g` alone gives every group its own slope, and `g:h`
                // alone gives every cell its own mean, but for one that the intercept has.
                let main_effect_present = |target: &str| -> bool {
                    terms.iter().any(|other| match other {
                        ParsedTerm::Linear { name, .. }
                        | ParsedTerm::BoundedLinear { name, .. }
                        | ParsedTerm::RandomEffect { name, .. } => name == target,
                        _ => false,
                    })
                };
                // The parent of `x:g:h` without `g` is the term `x:h`, not the main
                // effects `x` and `h`: only `x:h` carries the reference level of
                // `g` in every level of `h`.
                let parent_present = |drop_var: &str| -> bool {
                    let parent: BTreeSet<&str> =
                        vars.iter().map(String::as_str).filter(|v| *v != drop_var).collect();
                    match parent.first() {
                        None => true,
                        Some(var) if parent.len() == 1 => main_effect_present(var),
                        Some(_) => terms.iter().any(|other| {
                            matches!(other, ParsedTerm::Interaction { vars, .. }
                                if vars.iter().map(String::as_str).collect::<BTreeSet<_>>() == parent)
                        }),
                    }
                };

                let mut numeric_cols = Vec::<usize>::new();
                let mut factors = Vec::<InteractionFactor>::new();
                for var in vars {
                    let col = resolve_col(col_map, var)?;
                    if column_kind(ds, col, var)? != ColumnKindTag::Categorical {
                        numeric_cols.push(col);
                        continue;
                    }
                    let mut levels = encoded_levels_for_column(ds, col);
                    if levels.is_empty() {
                        return Err(TermBuilderError::incompatible_config(format!(
                            "interaction `{}` references categorical column `{var}` with no usable levels",
                            vars.join(":")
                        )));
                    }
                    let coded_against_reference = levels.len() > 1 && parent_present(var);
                    if coded_against_reference {
                        levels.remove(0);
                    }
                    factors.push(InteractionFactor {
                        col,
                        levels,
                        coded_against_reference,
                    });
                }

                let label = vars.join(":");
                let mut cells = vec![Vec::<(usize, u64, String)>::new()];
                for factor in &factors {
                    cells = cells
                        .iter()
                        .flat_map(|cell| {
                            factor.levels.iter().map(move |(bits, level)| {
                                let mut cell = cell.clone();
                                cell.push((factor.col, *bits, level.clone()));
                                cell
                            })
                        })
                        .collect();
                }
                let observed = observed_cells(ds, &factors, &numeric_cols);
                let (mut cells, unseen): (Vec<_>, Vec<_>) = cells.into_iter().partition(|cell| {
                    observed.contains(&cell.iter().map(|(_, bits, _)| *bits).collect::<Vec<_>>())
                });
                if cells.is_empty() {
                    return Err(TermBuilderError::degenerate_data(format!(
                        "interaction `{label}` is zero in every row, so the data say nothing \
                         about its effect; drop the term or check the data"
                    )));
                }
                if !unseen.is_empty() {
                    const NAMED: usize = 5;
                    let mut names: Vec<String> = unseen
                        .iter()
                        .take(NAMED)
                        .map(|cell| {
                            let levels: Vec<&str> =
                                cell.iter().map(|(_, _, level)| level.as_str()).collect();
                            format!("`{}`", levels.join(":"))
                        })
                        .collect();
                    if unseen.len() > NAMED {
                        names.push(format!("{} more", unseen.len() - NAMED));
                    }
                    inference_notes.advise(format!(
                        "`{label}` has no effect at {}: no row of the data could tell it. A \
                         prediction there uses the other terms alone",
                        names.join(", ")
                    ));
                }
                // Indicators of all cells sum to the constant, which stays in the
                // intercept: the first cell then has no column.
                if numeric_cols.is_empty()
                    && factors.iter().all(|factor| !factor.coded_against_reference)
                {
                    constant_spanning_term
                        .get_or_insert_with(|| format!("interaction `{label}`"));
                    cells.remove(0);
                }
                for cell in cells {
                    let mut name = label.clone();
                    for (_, _, level) in &cell {
                        name.push(':');
                        name.push_str(level);
                    }
                    linear_terms.push(LinearTermSpec {
                        categorical_levels: cell.iter().map(|(col, bits, _)| (*col, *bits)).collect(),
                        ..linear_term(name, numeric_cols.clone(), *double_penalty)
                    });
                }
            }
        }
    }

    push_factor_level_slope_terms(ds, &linear_terms, &mut smooth_terms)?;

    // Freeing the constant any other way would leave a penalty on it or strip
    // one from a direction that is not the constant: the intercept is exactly
    // the constant, unpenalized, and a full-level ridge beside it profiles to
    // the ridge on the level contrasts alone.
    let level = match (no_intercept, constant_spanning_term) {
        (true, None) => ModelLevel::NoIntercept,
        (true, Some(term)) => {
            inference_notes.inform(format!(
                "kept the intercept although the formula removes it: {term} spans the \
                 constant, so the constant stays in the model as its one unpenalized \
                 direction and every other direction keeps its penalty"
            ));
            ModelLevel::Intercept
        }
        (false, _) => ModelLevel::Intercept,
    };
    let spec = TermCollectionSpec {
        linear_terms,
        random_effect_terms: random_terms,
        smooth_terms,
        level,
    };
    // Structural advisories — several 1-D spatial smooths where one surface was
    // meant, a feature carried by both a smooth and a linear term, nested
    // smooths under hierarchical ownership — change what a term MEANS, so they
    // are inference notes: recorded here, once, for every front end and every
    // model class that lowers a formula (the CLI prints them, Python raises
    // them as `GamInferenceWarning`s, and the saved model carries them).
    for warning in crate::smooth::collect_smooth_structure_warnings(&spec, &ds.headers, "model") {
        inference_notes.advise(warning);
    }
    Ok(spec)
}

/// Carry the per-level slope deviations of every factor-by smooth `s(x, by=g)`
/// beside a linear `x` in ONE term per `(g, x)`.
///
/// Each level smooth hands its linear direction `x·1_g` off (see
/// `factor_by_level_slope_axes`); what the `G` levels handed off is the span
/// `{x·1_g}`, of which the linear `x` main effect already carries the common
/// slope. The remaining `G − 1` directions are the slope deviations `b_g − b̄`,
/// and they are exchangeable across levels, so they share one strength: the
/// `LevelSlopes` block `(x − c)·Q[g, ·]` with `Q` orthonormal Helmert contrasts
/// and penalty `I_{G−1}`, i.e. `Σ_g (b_g − b̄)²`.
fn push_factor_level_slope_terms(
    ds: &Dataset,
    linear_terms: &[LinearTermSpec],
    smooth_terms: &mut Vec<SmoothTermSpec>,
) -> Result<(), TermBuilderError> {
    let mut pairs = Vec::<(usize, usize)>::new();
    for term in smooth_terms.iter() {
        let SmoothBasisSpec::ByVariable { by_col, .. } = &term.basis else {
            continue;
        };
        for axis in crate::smooth::factor_by_level_slope_axes(linear_terms, term) {
            if !pairs.contains(&(*by_col, axis)) {
                pairs.push((*by_col, axis));
            }
        }
    }
    for (by_col, axis) in pairs {
        let n_levels = ds
            .values
            .column(by_col)
            .iter()
            .map(|&value| gam_data::canonical_level_bits(value))
            .collect::<BTreeSet<_>>()
            .len();
        if n_levels < 2 {
            continue;
        }
        let (minv, maxv) = col_minmax(ds.values.column(axis))?;
        let header = |col: usize| {
            ds.headers
                .get(col)
                .cloned()
                .unwrap_or_else(|| format!("col{col}"))
        };
        smooth_terms.push(SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: format!("level_slopes({},{})", header(axis), header(by_col)),
            basis: SmoothBasisSpec::FactorSmooth {
                spec: FactorSmoothSpec {
                    feature_col: axis,
                    group_col: by_col,
                    marginal: BSplineBasisSpec {
                        degree: 1,
                        penalty_order: 1,
                        knotspec: BSplineKnotSpec::Generate {
                            data_range: (minv, maxv),
                            num_internal_knots: 0,
                        },
                        double_penalty: false,
                        identifiability: BSplineIdentifiability::None,
                        boundary: OneDimensionalBoundary::Open,
                        boundary_conditions: BSplineBoundaryConditions::default(),
                    },
                    flavour: FactorSmoothFlavour::LevelSlopes,
                    group_frozen_levels: None,
                    // A level slope is one linear piece per level by construction.
                    adaptive: false,
                },
            },
            shape: ShapeSpec::None,
        });
    }
    Ok(())
}

/// A product of numbers and of `pi` or `tau`, such as `24`, `2*pi`, `-pi` or `0.5tau`.
fn parse_numeric_expr(raw: &str) -> Result<f64, String> {
    use std::f64::consts::{PI, TAU};
    let mut product = 1.0;
    for factor in raw.split('*') {
        let factor = factor.trim().to_ascii_lowercase();
        let constant = [("pi", PI), ("π", PI), ("tau", TAU), ("τ", TAU)]
            .into_iter()
            .find_map(|(name, value)| Some((factor.strip_suffix(name)?.trim(), value)));
        product *= match constant {
            Some(("", value)) => value,
            Some(("-", value)) => -value,
            constant => {
                let (number, value) = constant.unwrap_or((factor.as_str(), 1.0));
                let number: f64 = number
                    .parse()
                    .map_err(|err| format!("invalid numeric expression '{raw}': {err}"))?;
                number * value
            }
        };
    }
    Ok(product)
}

/// The value named by `key=`, one of the `choices` this smooth has for it.
fn parse_choice<T: Clone>(
    options: &BTreeMap<String, String>,
    key: &str,
    choices: &[(&str, T)],
) -> Result<Option<T>, String> {
    let Some(raw) = options.get(key) else {
        return Ok(None);
    };
    let name = strip_quotes(raw.trim()).trim().to_ascii_lowercase();
    match choices.iter().find(|(choice, _)| *choice == name) {
        Some((_, value)) => Ok(Some(value.clone())),
        None => {
            let names: Vec<&str> = choices.iter().map(|(choice, _)| *choice).collect();
            Err(TermBuilderError::invalid_option(format!(
                "option `{key}={raw}` must be one of: {}",
                names.join(", ")
            ))
            .to_string())
        }
    }
}

/// What the rest of a spline leaves open to its `identifiability=`.
#[derive(Debug, Clone, Copy, Default)]
struct BSplineIdentifiabilityContext {
    /// An endpoint is pinned to a value, so the smooth already carries its own
    /// level gauge and the global intercept is suppressed.
    has_anchor: bool,
    /// The basis wraps, so no aperiodic (constant + linear) chart applies.
    periodic: bool,
    /// The basis is a natural cubic regression spline indexed by value-at-knot
    /// (`bs="cr"`), which carries no B-spline knot/degree geometry for a
    /// Greville-abscissae chart to be built from.
    natural_cubic_regression: bool,
}

/// The `identifiability=` of a spline of one variable, or `structural_default`.
///
/// Centring a spline with a pinned end would force every curve in the model through
/// mean zero as well (#1867, #2297). Removing the linear trend needs the knots of an
/// open B-spline: a periodic function has no trend, and the coefficients of a cubic
/// regression spline are its values.
fn resolve_bspline_identifiability(
    options: &BTreeMap<String, String>,
    structural_default: BSplineIdentifiability,
    context: BSplineIdentifiabilityContext,
) -> Result<BSplineIdentifiability, String> {
    let choices = [
        ("none", BSplineIdentifiability::None),
        ("sum_tozero", BSplineIdentifiability::WeightedSumToZero { weights: None }),
        ("linear", BSplineIdentifiability::RemoveLinearTrend),
    ];
    let Some(explicit) = parse_choice(options, "identifiability", &choices)? else {
        return Ok(structural_default);
    };
    if context.has_anchor && !matches!(explicit, BSplineIdentifiability::None) {
        return Err(TermBuilderError::incompatible_config(
            "an anchored endpoint already fixes the smooth's level (the global intercept is \
             suppressed), so it cannot also carry a centering identifiability constraint; \
             drop the anchor or use identifiability='none'",
        )
        .to_string());
    }
    if matches!(explicit, BSplineIdentifiability::RemoveLinearTrend) {
        if context.periodic {
            return Err(TermBuilderError::incompatible_config(
                "identifiability='linear' removes the constant and linear directions using \
                 open-knot Greville geometry, which a periodic basis does not span; use 'none' \
                 or 'sum_tozero' on a periodic smooth",
            )
            .to_string());
        }
        if context.natural_cubic_regression {
            return Err(TermBuilderError::incompatible_config(
                "identifiability='linear' needs B-spline knot/degree geometry, which the natural \
                 cubic regression basis (bs='cr') does not carry; use 'none' or 'sum_tozero', \
                 or switch to bs='ps'",
            )
            .to_string());
        }
    }
    Ok(explicit)
}

/// `domain=` on an axis that wraps: the period already is its interval.
const DOMAIN_ON_A_WRAP: &str = "domain= fixes the interval of an open spline; an axis that wraps \
     takes its interval from period= and origin= instead";

/// A tensor option with one value for every margin, or one per margin, where
/// `none` leaves a margin at its default.
fn parse_per_margin<T: Clone>(
    options: &BTreeMap<String, String>,
    key: &str,
    dim: usize,
    parse: impl Fn(&str) -> Result<T, String>,
) -> Result<Vec<Option<T>>, String> {
    let Some(raw) = options.get(key) else {
        return Ok(vec![None; dim]);
    };
    let refuse = |reason: String| {
        TermBuilderError::invalid_option(format!("tensor smooth `{key}={raw}`: {reason}"))
            .to_string()
    };
    let mut values = Vec::with_capacity(dim);
    for entry in option_entries(raw) {
        values.push(if entry.eq_ignore_ascii_case("none") {
            None
        } else {
            Some(parse(entry).map_err(&refuse)?)
        });
    }
    match values.len() {
        1 => Ok(vec![values.remove(0); dim]),
        n if n == dim => Ok(values),
        n => Err(refuse(format!(
            "{n} entries for {dim} margins; pass one value per margin or a single value for all \
             of them"
        ))),
    }
}

/// The conditions at the two ends of an open B-spline: `bc=` sets both, `bc_left=`
/// and `bc_right=` one, and `anchor=`, `anchor_left=` and `anchor_right=` give the
/// value an anchored end is pinned to, 0 unless given.
fn parse_endpoint_conditions(
    options: &BTreeMap<String, String>,
) -> Result<BSplineBoundaryConditions, String> {
    let end = |bc_key: &str, anchor_key: &str| {
        let (key, raw) = match options.get(bc_key) {
            Some(raw) => (bc_key, raw.as_str()),
            None => ("bc", options.get("bc").map_or("free", String::as_str)),
        };
        let anchor = option_f64(options, anchor_key)?;
        let condition = match raw.to_ascii_lowercase().as_str() {
            "free" => BSplineEndpointBoundaryCondition::Free,
            "clamped" => BSplineEndpointBoundaryCondition::Clamped,
            "anchored" => BSplineEndpointBoundaryCondition::Anchored {
                value: anchor.or(option_f64(options, "anchor")?).unwrap_or(0.0),
            },
            "periodic" => {
                return Err(TermBuilderError::invalid_option(format!(
                    "`{key}=` sets the condition at an end, and a smooth that wraps has none; \
                     write period=<length> instead"
                ))
                .to_string());
            }
            _ => {
                return Err(TermBuilderError::invalid_option(format!(
                    "option `{key}={raw}` is not an endpoint condition; use free, clamped or \
                     anchored"
                ))
                .to_string());
            }
        };
        if anchor.is_some() && !matches!(condition, BSplineEndpointBoundaryCondition::Anchored { .. })
        {
            return Err(anchor_without_an_anchored_end(anchor_key, bc_key));
        }
        Ok(condition)
    };
    let conditions = BSplineBoundaryConditions {
        left: end("bc_left", "anchor_left")?,
        right: end("bc_right", "anchor_right")?,
    };
    if options.contains_key("anchor") && !conditions.has_anchor() {
        return Err(anchor_without_an_anchored_end("anchor", "bc"));
    }
    Ok(conditions)
}

fn anchor_without_an_anchored_end(anchor_key: &str, bc_key: &str) -> String {
    TermBuilderError::invalid_option(format!(
        "`{anchor_key}=` is the value an anchored end is pinned to, but that end is not anchored; \
         add {bc_key}=anchored or drop it"
    ))
    .to_string()
}

/// The interior positions of `knots=[...]`, or `None` when `knots=` is absent or a
/// count.
fn explicit_knots(options: &BTreeMap<String, String>) -> Option<Vec<&str>> {
    option_list(options.get("knots")?)
}

/// Give a shaped `te()` or `ti()` without a `bs=` B-spline margins.
///
/// The default margin is a cubic regression spline. Its coefficients are values and
/// its functions turn negative, so no cone of coefficients gives it, or a margin it
/// multiplies, a shape.
fn default_shaped_tensor_margins(
    kind: SmoothKind,
    dim: usize,
    shape: &str,
    options: &mut BTreeMap<String, String>,
) {
    if !matches!(kind, SmoothKind::Te | SmoothKind::Ti)
        || options.contains_key("bs")
    {
        return;
    }
    let Some(margins) = option_list(shape) else {
        return;
    };
    let is_free = |margin: &&str| {
        option_entries(margin).iter().all(|shape| shape.eq_ignore_ascii_case("none"))
    };
    if margins.len() != dim || margins.iter().all(is_free) {
        return;
    }
    options.insert("bs".to_string(), format!("[{}]", vec!["ps"; dim].join(", ")));
}

/// The `(continuous, factor)` operand indices of a two-variable `fs`/`sz`/`re`
/// factor smooth. `fs`/`sz` need a categorical operand and prefer the second
/// (`fs(x, g)`); `re` prefers the first, following mgcv's random-slope
/// spelling `s(g, x, bs="re")`, and treats the first operand as the grouping
/// variable when neither is categorical. `None` when `fs`/`sz` has no
/// categorical operand.
fn factor_smooth_operands(type_name: &str, cols: [usize; 2], ds: &Dataset) -> Option<(usize, usize)> {
    let categorical =
        cols.map(|col| matches!(ds.column_kinds.get(col), Some(ColumnKindTag::Categorical)));
    if type_name == "re" {
        Some(if !categorical[0] && categorical[1] { (0, 1) } else { (1, 0) })
    } else if categorical[1] {
        Some((0, 1))
    } else if categorical[0] {
        Some((1, 0))
    } else {
        None
    }
}

/// Refuse a smooth that would use a categorical column as a numeric
/// coordinate.
///
/// A categorical column holds level codes whose order and spacing are
/// arbitrary, so a smooth over it is meaningless. The only smooths that take
/// a categorical operand are the factor smooths (`fs`, `sz`, `re`), and only
/// in their factor slot; a categorical `by=` is removed from `vars` before
/// this runs and stays valid.
fn reject_categorical_smooth_coordinates(
    term: &str,
    kind: SmoothKind,
    vars: &[String],
    cols: &[usize],
    options: &BTreeMap<String, String>,
    ds: &Dataset,
) -> Result<(), TermBuilderError> {
    let type_name = bases::smooth_basis_name(kind, cols.len(), options);
    let factor_slot = match cols {
        [first, second] if matches!(type_name.as_str(), "fs" | "sz" | "re") => {
            factor_smooth_operands(&type_name, [*first, *second], ds).map(|(_, factor)| factor)
        }
        _ => None,
    };
    for (idx, (var, &col)) in vars.iter().zip(cols).enumerate() {
        if Some(idx) != factor_slot
            && matches!(ds.column_kinds.get(col), Some(ColumnKindTag::Categorical))
        {
            return Err(categorical_coordinate_error(term.to_string(), var, col, ds));
        }
    }
    Ok(())
}

/// The [`TermBuilderError::CategoricalCoordinate`] refusal for `column`,
/// naming the first cell whose text is not a number when there is one.
fn categorical_coordinate_error(
    term: String,
    column: &str,
    col: usize,
    ds: &Dataset,
) -> TermBuilderError {
    let levels = ds
        .schema
        .columns
        .get(col)
        .map(|schema_column| schema_column.levels.as_slice())
        .unwrap_or(&[]);
    let first_non_numeric = ds
        .values
        .column(col)
        .iter()
        .enumerate()
        .find_map(|(row, &code)| {
            let level = levels.get(level_code_index(code)?)?;
            level.trim().parse::<f64>().is_err().then(|| NonNumericCell {
                value: level.clone(),
                row: row + 1,
            })
        });
    TermBuilderError::CategoricalCoordinate {
        term,
        column: column.to_string(),
        level_count: levels.len(),
        first_non_numeric,
    }
}

/// The level index a categorical cell encodes, or `None` for a missing cell.
fn level_code_index(code: f64) -> Option<usize> {
    (code.is_finite() && code >= 0.0 && code.fract() == 0.0).then_some(code as usize)
}

/// Initialise per-axis anisotropic log-scales on eligible spatial smooth specs.
///
/// A term whose kernel scale the user pinned (`length_scale=<number>`, i.e.
/// `MaternLengthScale::Fixed`) is not eligible: per-axis scales are learned
/// through ψ_a = log κ + η_a with κ one of the coordinates, and a pinned κ is
/// never searched (gam#3020), so such a term stays isotropic exactly as written.
pub fn enable_scale_dimensions(spec: &mut TermCollectionSpec) {
    for smooth in spec.smooth_terms.iter_mut() {
        promote_thin_plate_for_scale_dimensions(&mut smooth.basis);
        match &mut smooth.basis {
            SmoothBasisSpec::Matern {
                feature_cols,
                spec: matern,
                ..
            } => {
                if matern.aniso_log_scales.is_none() && !matern.length_scale.is_fixed() {
                    let d = feature_cols.len();
                    matern.aniso_log_scales = Some(vec![0.0; d]);
                }
            }
            SmoothBasisSpec::Duchon {
                feature_cols,
                spec: duchon,
                ..
            } => {
                if duchon.aniso_log_scales.is_none() && !duchon.length_scale_is_fixed() {
                    let d = feature_cols.len();
                    duchon.aniso_log_scales = Some(vec![0.0; d]);
                }
            }
            // One axis, or a scale for each already. Listed, so that a new basis has to
            // answer the question.
            SmoothBasisSpec::ByVariable { .. }
            | SmoothBasisSpec::BSpline1D { .. }
            | SmoothBasisSpec::FactorSmooth { .. }
            | SmoothBasisSpec::ThinPlate { .. }
            | SmoothBasisSpec::Sphere { .. }
            | SmoothBasisSpec::ConstantCurvature { .. }
            | SmoothBasisSpec::MeasureJet { .. }
            | SmoothBasisSpec::Pca { .. }
            | SmoothBasisSpec::TensorBSpline { .. } => {}
        }
    }
}

/// Rewrite a thin plate of several axes as the Duchon spline with the same kernel, so
/// that `scale_dimensions` can act on it (gam#1676).
///
/// The one curvature penalty of a thin plate treats all axes alike. Its kernel
/// `r^(2m - d)` is the Duchon kernel of power 0 with the same polynomials, and a Duchon
/// spline has a gradient penalty that splits into one per axis.
fn promote_thin_plate_for_scale_dimensions(basis: &mut SmoothBasisSpec) {
    let SmoothBasisSpec::ThinPlate {
        feature_cols,
        spec,
        input_scale,
    } = &*basis
    else {
        return;
    };
    let d = feature_cols.len();
    if d <= 1 {
        return;
    }
    // A Duchon null space of degree `m - 1` belongs to a penalty of order `m`.
    let m = thin_plate_penalty_order(d);
    let nullspace_order = match m {
        0 | 1 => DuchonNullspaceOrder::Zero,
        2 => DuchonNullspaceOrder::Linear,
        _ => DuchonNullspaceOrder::Degree(m - 1),
    };
    let duchon_spec = DuchonBasisSpec {
        center_strategy: spec.center_strategy.clone(),
        periodic: spec.periodic.clone(),
        length_scale: None,
        power: 0.0,
        nullspace_order,
        identifiability: spec.identifiability.clone(),
        aniso_log_scales: Some(vec![0.0; d]),
        operator_penalties: DuchonOperatorPenaltySpec::default(),
        boundary: OneDimensionalBoundary::Open,
        radial_reparam: None,
    };
    let feature_cols = feature_cols.clone();
    let input_scale = *input_scale;
    *basis = SmoothBasisSpec::Duchon {
        feature_cols,
        spec: duchon_spec,
        input_scale,
    };
}

// ---------------------------------------------------------------------------
// Data-aware helpers
// ---------------------------------------------------------------------------

/// The centers of an open Duchon smooth.
///
/// On one axis they are equally spaced, which leaves the smallest gaps. Farthest-point
/// sampling halves intervals instead, and leaves wide ones unless the count is a power
/// of two. Several axes have no such grid that turns with the data.
pub(crate) fn duchon_center_strategy(
    num_centers: usize,
    d: usize,
    automatic: bool,
) -> CenterStrategy {
    let realized = if d == 1 {
        CenterStrategy::UniformGrid {
            points_per_dim: num_centers,
        }
    } else {
        default_spatial_center_strategy(num_centers, d)
    };
    if automatic {
        CenterStrategy::Auto(Box::new(realized))
    } else {
        realized
    }
}

pub(crate) fn col_minmax(col: ArrayView1<'_, f64>) -> Result<(f64, f64), String> {
    let min = col.iter().fold(f64::INFINITY, |a, &b| a.min(b));
    let max = col.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    if !min.is_finite() || !max.is_finite() {
        return Err(TermBuilderError::degenerate_data(
            "non-finite data encountered while inferring knot range",
        )
        .to_string());
    }
    // A covariate with no spread supports no smooth: the basis builders refuse a
    // zero-width knot range, and boxing it to a made-up width would ship a smooth
    // whose every row sits at one end of its own basis. Any real spread, however
    // small in absolute units, is the covariate's range.
    if max == min {
        return Err(TermBuilderError::degenerate_data(
            "a smooth needs a covariate with spread, but this column is constant",
        )
        .to_string());
    }
    Ok((min, max))
}

pub(crate) fn unique_count_column(col: ArrayView1<'_, f64>) -> usize {
    use std::collections::HashSet;
    let mut set = HashSet::<u64>::with_capacity(col.len());
    for &v in col {
        set.insert(gam_data::canonical_level_bits(v));
    }
    set.len().max(1)
}

/// The fewest knots of a cubic regression spline: the two ends and one between.
pub(crate) const CR_MIN_KNOTS: usize = 3;

/// The knots of a cubic regression spline of `k_cr_requested` functions, or of as many
/// as `col` has distinct values, since each function sits at a value of its own. `None`
/// when that is fewer than [`CR_MIN_KNOTS`] (#1541, #1542).
fn capped_cr_marginal_knotspec(
    col: ArrayView1<'_, f64>,
    k_cr_requested: usize,
    label: &str,
    inference_notes: &mut dyn FitNoteSink,
) -> Result<Option<BSplineKnotSpec>, String> {
    let n_distinct = unique_count_column(col);
    let k_cr = k_cr_requested.min(n_distinct);
    if k_cr < CR_MIN_KNOTS {
        inference_notes.advise(format!(
            "Smooth '{label}': the covariate has only {n_distinct} distinct value(s), and a cubic \
             regression spline needs {CR_MIN_KNOTS}. Degraded to the linear B-spline the default \
             basis builds on the same data."
        ));
        return Ok(None);
    }
    if k_cr < k_cr_requested {
        inference_notes.advise(format!(
            "Smooth '{label}': cubic regression spline reduced from k={k_cr_requested} to k={k_cr}, \
             the number of distinct values of the covariate (data-support cap)."
        ));
    }
    let cr_knots = crate::basis::select_cr_knots(col, k_cr).map_err(|e| e.to_string())?;
    Ok(Some(BSplineKnotSpec::NaturalCubicRegression {
        knots: cr_knots,
    }))
}

/// The fewest distinct values of a covariate within one group, which is the largest
/// basis the curve of that group can identify.
fn min_per_group_unique_count(
    feature_col: ArrayView1<'_, f64>,
    group_col: ArrayView1<'_, f64>,
) -> usize {
    use std::collections::{HashMap, HashSet};
    let mut per_group: HashMap<u64, HashSet<u64>> = HashMap::new();
    for (xi, gi) in feature_col.iter().zip(group_col.iter()) {
        per_group
            .entry(gam_data::canonical_level_bits(*gi))
            .or_default()
            .insert(gam_data::canonical_level_bits(*xi));
    }
    per_group
        .values()
        .map(|s| s.len())
        .min()
        .unwrap_or(1)
        .max(1)
}

/// The rows of the smallest group (at least 1).
fn min_per_group_row_count(group_col: ArrayView1<'_, f64>) -> usize {
    use std::collections::HashMap;
    let mut per_group: HashMap<u64, usize> = HashMap::new();
    for gi in group_col.iter() {
        *per_group.entry(gam_data::canonical_level_bits(*gi)).or_default() += 1;
    }
    per_group.values().copied().min().unwrap_or(1).max(1)
}

/// Internal-knot cap of the provisioned default univariate B-spline
/// ([`provisioned_internal_knots_for_column`]).
const PROVISIONED_INTERNAL_KNOTS_CAP: usize = 8;

/// Internal-knot floor of the provisioned default univariate B-spline, so a
/// non-trivial smooth is representable at all.
const PROVISIONED_INTERNAL_KNOTS_FLOOR: usize = 4;

/// Provisioned default basis dimension of a one-dimensional cyclic cubic
/// P-spline. Periodic smooths spend no coefficients on free endpoints, so they
/// do not inherit the larger open B-spline count.
const CYCLIC_PROVISIONED_BASIS_DIM: usize = 12;

/// Provisioned default shared-marginal basis dimension of a `bs="fs"`/`"sz"`
/// factor smooth: a factor smooth shares one marginal across all levels, and a
/// modest marginal recovers the shared signal without fitting each group's
/// within-group noise (gam#903).
const FACTOR_SMOOTH_PROVISIONED_BASIS_DIM: usize = 10;

/// Provisioned default center floor of an order-4 Wahba sphere penalty.
const WAHBA_ORDER4_PROVISIONED_CENTERS: usize = 30;

/// The internal knots of a default `s(x)`: a quarter of the distinct values of `x`,
/// within [`PROVISIONED_INTERNAL_KNOTS_FLOOR`] and [`PROVISIONED_INTERNAL_KNOTS_CAP`].
///
/// A fit that can grow its basis starts from a smaller pilot instead
/// (`smooth::starting_resolution`). The others keep the basis they are given, so this
/// one has to be large enough as it stands (#3149).
pub(crate) fn provisioned_internal_knots_for_column(col: ArrayView1<'_, f64>) -> usize {
    let unique = unique_count_column(col);
    (unique / 4).clamp(PROVISIONED_INTERNAL_KNOTS_FLOOR, PROVISIONED_INTERNAL_KNOTS_CAP)
}

/// The provisioned default basis dimension of a degree-`degree` cyclic
/// B-spline on `col`: its open counterpart's
/// [`provisioned_internal_knots_for_column`] basis, capped at
/// [`CYCLIC_PROVISIONED_BASIS_DIM`] (never below `degree + 1`).
pub(crate) fn provisioned_cyclic_basis_dim(col: ArrayView1<'_, f64>, degree: usize) -> usize {
    (provisioned_internal_knots_for_column(col) + degree + 1)
        .min(CYCLIC_PROVISIONED_BASIS_DIM.max(degree + 1))
}

/// Provisioned default center cap of a Duchon smooth of dimension `d`,
/// `10 · 3^(d - 1)` (30 in 2-D): Duchon fits rotate their constrained radial
/// block through its center Gram and several operator penalties, so a default
/// that no loop grows is held to this low-rank size (#1757).
fn provisioned_duchon_center_cap(d: usize) -> usize {
    let exponent = u32::try_from(d.saturating_sub(1)).unwrap_or(u32::MAX);
    10usize.saturating_mul(3usize.saturating_pow(exponent))
}

/// Pilot internal-knot count of a factor smooth's shared degree-`degree`
/// marginal on `feature_col` grouped by `group_col`: the univariate `s()`
/// pilot of the least-populated group's row count (every group's curve is fit
/// from its own rows alone), held to the least per-group distinct-value
/// support by the rank bound (#3264).
pub(crate) fn factor_smooth_pilot_internal_knots(
    feature_col: ArrayView1<'_, f64>,
    group_col: ArrayView1<'_, f64>,
    degree: usize,
    penalty_order: usize,
) -> usize {
    let pilot = pilot_internal_knots(min_per_group_row_count(group_col), degree, penalty_order.max(1));
    match min_per_group_unique_count(feature_col, group_col) {
        support if support >= 2 => pilot.min(support.saturating_sub(degree + 1)),
        _ => pilot,
    }
}

/// The size a growing spline of one variable starts at on `n` rows: its unpenalized
/// functions and `⌈n^(1/3)⌉` more.
///
/// An optimal fit of a function with `s` derivatives keeps about `n^(1/(2s+1))`
/// penalized directions, and `s` is not known before the fit. The pilot is sized for the
/// roughest continuous case, `s = 1`: at the penalty's own order it was too small for a
/// rougher function, and the basis rather than REML decided the fit (#3331). A basis
/// that is too large does no harm, since the penalty shrinks what the data do not need.
pub(crate) fn pilot_spline_basis_dim(n: usize, nullspace_dim: usize) -> usize {
    nullspace_dim.saturating_add(penalized_resolution_rank(n, 1, minimal_embedding_order(1)))
}

/// Pilot internal-knot count of a default open degree-`degree` B-spline smooth
/// with an order-`penalty_order` difference/derivative penalty on `n` rows: the
/// knot count whose basis dimension `internal + degree + 1` is
/// [`pilot_spline_basis_dim`] with the penalty's `penalty_order`-dimensional
/// polynomial null space, never below the zero-knot (single-polynomial) basis.
pub(crate) fn pilot_internal_knots(n: usize, degree: usize, penalty_order: usize) -> usize {
    pilot_spline_basis_dim(n, penalty_order).saturating_sub(degree + 1)
}

/// Hold a default open B-spline to `unique` functions, one per distinct value of the
/// covariate (at least 2). The penalty alone would decide any more. With `unique` at
/// most the degree, the degree becomes `unique - 1`.
pub(crate) fn support_capped_bspline_dimension(
    internal_knots: usize,
    degree: usize,
    unique: usize,
) -> (usize, usize) {
    if internal_knots + degree + 1 <= unique {
        return (internal_knots, degree);
    }
    let degree = degree.min(unique.saturating_sub(1)).max(1);
    (unique.saturating_sub(degree + 1), degree)
}

/// #1867: the basis dimension the provisioned default open cubic `s(x)` gets
/// on `col`, the floor under a 1-D radial smooth's default so it is not
/// dimensioned coarser than the spline it competes with on the same data.
pub(crate) fn univariate_spline_basis_dim(col: ArrayView1<'_, f64>) -> usize {
    provisioned_internal_knots_for_column(col).saturating_add(DEFAULT_BSPLINE_DEGREE + 1)
}

/// #1867 on a route whose loop grows the basis: the pilot open cubic `s(x)`
/// dimension on `col` (after its distinct-value support cap), the floor under
/// a 1-D radial smooth's pilot. `sizing_rows` is the row count the competing
/// `s(x)` pilot is sized from — a by-level's own rows, otherwise every row
/// (#3179) — so the floor tracks that spline's pilot exactly.
pub(crate) fn pilot_univariate_spline_basis_dim(
    col: ArrayView1<'_, f64>,
    sizing_rows: usize,
) -> usize {
    let dim = pilot_internal_knots(
        sizing_rows,
        DEFAULT_BSPLINE_DEGREE,
        DEFAULT_PENALTY_ORDER.min(DEFAULT_BSPLINE_DEGREE),
    )
    .saturating_add(DEFAULT_BSPLINE_DEGREE + 1);
    match unique_count_column(col) {
        unique if unique >= 2 => dim.min(unique),
        _ => dim,
    }
}

/// Default margin sizes of a tensor product of the columns `cols`, for `sizing_rows`
/// observations.
///
/// The product gets as many functions as any other smooth of these variables, but no
/// more than the data have distinct points: the penalty sets the smoothness, not the
/// size. [`tensor_margin_sizes`] splits them, and a margin with few distinct values
/// leaves its share to the others.
pub(crate) fn default_tensor_margin_sizes(
    data: ArrayView2<'_, f64>,
    cols: &[usize],
    sizing_rows: usize,
) -> Vec<usize> {
    let caps: Vec<usize> = cols
        .iter()
        .map(|&c| tensor_margin_support(data.column(c)))
        .collect();
    let budget = default_num_centers(sizing_rows, cols.len().max(1))
        .min(count_unique_coordinate_rows(data, cols));
    tensor_margin_sizes(&caps, budget)
}

/// Smallest default tensor margin that carries a roughness penalty beyond its
/// null space: a cubic margin with one interior degree of freedom.
fn tensor_margin_min_k() -> usize {
    DEFAULT_BSPLINE_DEGREE + 2
}

/// The largest basis a default tensor margin on `col` can identify: one
/// function per distinct covariate value (a cr margin places one value-knot per
/// function, and a function observed at `u` distinct values has at most `u`
/// identifiable values), floored at the 2-function linear margin every tensor
/// axis carries.
pub(crate) fn tensor_margin_support(col: ArrayView1<'_, f64>) -> usize {
    unique_count_column(col).max(2)
}

/// Per-margin basis sizes `k_d` whose product stays within `budget`, each
/// margin inside `[min(min_k, cap_d), cap_d]` (`cap_d` is the margin's
/// identifiable support, [`tensor_margin_support`]).
///
/// The budget is split geometrically (the integer `d`-th root), then any
/// headroom left by a margin whose support is below the geometric share goes
/// to the margins that can still grow, one function at a time toward the axis
/// with the most remaining support, while `∏ k_d ≤ budget`. The only way the
/// product exceeds the budget is the per-margin floor, which a tensor margin
/// cannot go below.
pub(crate) fn tensor_margin_sizes(caps: &[usize], budget: usize) -> Vec<usize> {
    let d = caps.len().max(1);
    let min_k = tensor_margin_min_k();
    let product = |k: &[usize]| -> usize { k.iter().fold(1usize, |p, &k| p.saturating_mul(k)) };
    let mut geo = ((budget.max(1) as f64).powf(1.0 / d as f64).round() as usize).max(1);
    while geo > 1 && geo.saturating_pow(d as u32) > budget {
        geo -= 1;
    }
    while (geo + 1).saturating_pow(d as u32) <= budget {
        geo += 1;
    }
    let mut k_list: Vec<usize> = caps
        .iter()
        .map(|&cap| geo.min(cap).max(min_k.min(cap)))
        .collect();
    loop {
        let current = product(&k_list);
        let Some(idx) = k_list
            .iter()
            .zip(caps.iter())
            .enumerate()
            .filter(|&(_, (&k, &cap))| k < cap && current / k * (k + 1) <= budget)
            .max_by_key(|&(_, (&k, &cap))| (cap - k, cap))
            .map(|(i, _)| i)
        else {
            break;
        };
        k_list[idx] += 1;
    }
    k_list
}

/// Pilot basis dimension of a default degree-`degree` cyclic B-spline on `n`
/// rows.
///
/// A periodic spline has no polynomial null space beyond the constant — the
/// wrap removes every other polynomial — so its pilot is
/// [`pilot_spline_basis_dim`] with a one-dimensional null space, never below
/// the `degree + 1` functions a periodic degree-`degree` basis needs to wrap.
pub(crate) fn pilot_cyclic_basis_dim(n: usize, degree: usize) -> usize {
    pilot_spline_basis_dim(n, 1).max(degree + 1)
}

// ---------------------------------------------------------------------------
// Smooth option parsers
// ---------------------------------------------------------------------------

/// The internal knots of an open B-spline, whether nobody chose them, and its degree.
///
/// `k` functions of degree `d` have `k - d - 1` internal knots. A `k` of at most `d`
/// lowers the degree to `k - 1`, as in mgcv. `knots=[...]` gives the positions
/// themselves ([`parse_explicit_internal_knots`]); the count returned beside it is
/// not used, and is never marked as inferred, or the fit would resize it.
fn parse_ps_internal_knots(
    options: &BTreeMap<String, String>,
    degree: usize,
    default_internal_knots: usize,
) -> Result<(usize, bool, usize), String> {
    validate_spline_degree("degree", degree)?;
    let given = options.contains_key("knots");
    let Some(k) = option_usize(options, "k")? else {
        let knots = match explicit_knots(options) {
            Some(_) => None,
            None => option_usize(options, "knots")?,
        };
        return Ok((knots.unwrap_or(default_internal_knots), !given, degree));
    };
    if given {
        return Err(TermBuilderError::incompatible_config(
            "give knots= or k=<basis_dim>, not both: the knots fix the size of the basis",
        )
        .to_string());
    }
    if k < 2 {
        return Err(TermBuilderError::invalid_option(format!(
            "k={k} too small; a B-spline basis requires k >= 2"
        ))
        .to_string());
    }
    let degree = degree.min(k - 1);
    Ok((k - degree - 1, false, degree))
}

/// Parse `knots=[k0, k1, ...]` (or `c(...)` / `(...)`) into explicit internal
/// knot positions. Returns `Ok(None)` when `knots` is absent or a scalar count
/// (handled by [`parse_ps_internal_knots`]); `Ok(Some(positions))` when it is a
/// non-empty numeric list; and an error for an empty or unparseable list.
fn parse_explicit_internal_knots(
    options: &BTreeMap<String, String>,
) -> Result<Option<Vec<f64>>, String> {
    let Some(tokens) = explicit_knots(options) else {
        return Ok(None);
    };
    let raw = &options["knots"];
    if tokens.is_empty() {
        return Err(TermBuilderError::invalid_option(format!(
            "knots={raw} is an empty list; supply at least one internal knot position \
             (e.g. knots=[0.2, 0.5, 0.8]) or a scalar count (e.g. knots=8)"
        ))
        .to_string());
    }
    let mut positions = Vec::with_capacity(tokens.len());
    for tok in &tokens {
        let value = parse_numeric_expr(tok).map_err(|err| {
            TermBuilderError::invalid_option(format!(
                "knots list entry '{tok}' is not a numeric position: {err}"
            ))
            .to_string()
        })?;
        positions.push(value);
    }
    Ok(Some(positions))
}

/// The polynomial degree of the natural cubic regression margin. It is not a
/// parameter of that basis — a "cubic regression spline" IS cubic — so a margin
/// that asks for any other degree cannot be realized as one.
pub(crate) const CR_MARGIN_DEGREE: usize = 3;

/// The derivative order the natural cubic regression penalty integrates. Like
/// [`CR_MARGIN_DEGREE`], this is definitional rather than adjustable: the cr
/// penalty is the exact integrated squared SECOND derivative of the
/// interpolating cubic.
pub(crate) const CR_MARGIN_PENALTY_ORDER: usize = 2;

/// `knot_placement=`, or `None`: a tensor margin without one is a cubic regression
/// spline, whose knots cannot be uniform (#2782).
fn explicit_knot_placement(
    options: &BTreeMap<String, String>,
) -> Result<Option<crate::basis::BSplineKnotPlacement>, String> {
    use crate::basis::BSplineKnotPlacement::{Quantile, Uniform};
    parse_choice(options, "knot_placement", &[("uniform", Uniform), ("quantile", Quantile)])
}

/// Build the non-periodic 1D B-spline knot spec for the `ps`/`bspline` and
/// factor-smooth marginal paths, honoring (in priority order):
///   1. `knots=[...]` explicit internal positions  → [`BSplineKnotSpec::Provided`]
///   2. an adaptive formula default                → [`BSplineKnotSpec::Automatic`]`{ adaptive: true }`
///   3. `knot_placement="quantile"`                 → [`BSplineKnotSpec::Automatic`]
///   4. uniform generation                          → [`BSplineKnotSpec::Generate`]
///
/// `data` is the covariate column (used to drive quantile placement);
/// `data_range` is its observed range and `domain` the declared `domain=`
/// interval, which when present replaces the data range as the span of the
/// clamped boundary knots. `n_knots` is the resolved internal-knot count from
/// [`parse_ps_internal_knots`] used for the automatic strategies. `adaptive`
/// marks the formula default `s(x)`: nobody chose the count, so it is only the
/// starting resolution that the standard formula workflow refines from the
/// converged fit's own adequacy evidence. A declared `domain=` pins the knot
/// span the adaptive spec cannot carry, so it keeps the count fixed. Undeclared
/// placement is uniform either way.
fn resolve_nonperiodic_bspline_knotspec(
    options: &BTreeMap<String, String>,
    data: ArrayView1<'_, f64>,
    data_range: (f64, f64),
    domain: Option<(f64, f64)>,
    degree: usize,
    n_knots: usize,
    adaptive: bool,
) -> Result<BSplineKnotSpec, String> {
    use crate::basis::{BSplineKnotPlacement, clamped_knot_vector_from_internal_positions};
    let knot_range = domain.unwrap_or(data_range);
    if let Some(positions) = parse_explicit_internal_knots(options)? {
        if explicit_knot_placement(options)?.is_some() {
            return Err(TermBuilderError::incompatible_config(
                "knot_placement= generates knots and cannot be combined with explicit \
                 knots=[...] positions",
            )
            .to_string());
        }
        let knots = clamped_knot_vector_from_internal_positions(knot_range, &positions, degree)
            .map_err(|e| e.to_string())?;
        return Ok(BSplineKnotSpec::Provided(knots));
    }
    let placement = explicit_knot_placement(options)?.unwrap_or(BSplineKnotPlacement::Uniform);
    if adaptive && domain.is_none() {
        if placement == BSplineKnotPlacement::Quantile {
            // Validate the column up-front so an unfittable request surfaces a
            // user-correctable error at parse time rather than deep in basis
            // construction. The same data drives the eventual quantile knots.
            crate::basis::auto_knot_vector_1d_quantile(data, n_knots, degree)
                .map_err(|e| e.to_string())?;
        }
        return Ok(BSplineKnotSpec::Automatic {
            num_internal_knots: n_knots,
            placement,
            adaptive: true,
        });
    }
    if placement == BSplineKnotPlacement::Quantile {
        // Building the quantile vector up-front also validates the column, so
        // an unfittable request surfaces a user-correctable error at parse
        // time rather than deep in basis construction.
        quantile_bspline_knotspec(data, n_knots, degree, domain)
    } else {
        // `knot_placement=` parses to uniform or quantile only.
        Ok(BSplineKnotSpec::Generate {
            data_range: knot_range,
            num_internal_knots: n_knots,
        })
    }
}

pub(crate) fn validate_known_options(
    term_name: &str,
    options: &BTreeMap<String, String>,
    known: &[&str],
) -> Result<(), String> {
    let known_set: std::collections::BTreeSet<&&str> = known.iter().collect();
    for key in options.keys() {
        if !known_set.contains(&key.as_str()) {
            // Suggest near-matches (substring or shared prefix ≥ 3).
            let key_l = key.to_ascii_lowercase();
            let mut suggestions: Vec<&str> = known
                .iter()
                .filter(|k| {
                    let kl = k.to_ascii_lowercase();
                    kl.contains(&key_l) || key_l.contains(&kl) || {
                        let n = kl
                            .chars()
                            .zip(key_l.chars())
                            .take_while(|(a, b)| a == b)
                            .count();
                        n >= 3
                    }
                })
                .copied()
                .collect();
            suggestions.sort_unstable();
            suggestions.dedup();
            let hint = if suggestions.is_empty() {
                String::new()
            } else {
                format!(" — did you mean one of [{}]?", suggestions.join(", "))
            };
            return Err(TermBuilderError::invalid_option(format!(
                "{term_name}() does not accept option `{key}`{hint}. Valid options: [{}]",
                {
                    // `by=` belongs to the term and is taken off before the
                    // basis reads its own options.
                    let mut sorted = known.to_vec();
                    sorted.push("by");
                    sorted.sort_unstable();
                    sorted.join(", ")
                }
            ))
            .to_string());
        }
    }
    Ok(())
}

/// Centers of a default Matern smooth. One of a single variable gets no fewer functions
/// than `s(x)` would on the same data (`univariate_floor`, #1867).
fn default_matern_center_count(
    n: usize,
    d: usize,
    planned_count: usize,
    univariate_floor: usize,
) -> usize {
    // Fewer centers leave a kernel block of two columns.
    let low_n_floor = (d + 4).min(n);
    planned_count
        .max(low_n_floor)
        .max(univariate_floor.min(n))
        .max(1)
}

/// Centers of a default Duchon smooth: as many as any smooth of `d` variables gets, but
/// at most [`provisioned_duchon_center_cap`], and no fewer than `univariate_floor`.
pub(crate) fn default_duchon_center_count(
    n: usize,
    d: usize,
    polynomial_cols: usize,
    univariate_floor: usize,
) -> usize {
    // The basis has to hold more than its polynomials.
    let low_n_floor = (polynomial_cols + 1).min(n).max(1);
    default_num_centers(n, d)
        .min(provisioned_duchon_center_cap(d))
        .max(low_n_floor)
        .max(univariate_floor.min(n))
}

/// The pilot center count of a default Duchon smooth the standard workflow
/// grows: the rate-derived `starting_num_centers(n, d, polynomial_cols)`, the
/// polynomial null space plus the penalized resolution rank of the minimal
/// embedding order at `n` rows, under the same identifiability and #1867
/// floors as [`default_duchon_center_count`] (`univariate_floor` is the pilot
/// `s(x)`'s, [`pilot_univariate_spline_basis_dim`]).
pub(crate) fn pilot_duchon_center_count(
    n: usize,
    d: usize,
    polynomial_cols: usize,
    univariate_floor: usize,
) -> usize {
    let low_n_floor = (polynomial_cols + 1).min(n).max(1);
    starting_num_centers(n, d, polynomial_cols)
        .max(low_n_floor)
        .max(univariate_floor.min(n))
}

pub(crate) fn parse_countwith_basis_alias(
    options: &BTreeMap<String, String>,
    primarykey: &str,
    default_count: usize,
) -> Result<usize, String> {
    let primary = option_usize(options, primarykey)?;
    let basis_dim = option_usize(options, "k")?;
    if primary.is_some() && basis_dim.is_some() {
        return Err(TermBuilderError::incompatible_config(format!(
            "specify either {}=<count> or k=<basis_dim> (not both)",
            primarykey
        ))
        .to_string());
    }
    Ok(primary.or(basis_dim).unwrap_or(default_count))
}

/// The wiggliness penalty's derivative/difference order, `penalty_order=`.
///
/// Parsed strictly so `penalty_order=1.5` is a user mistake rather than "not
/// specified".
pub(crate) fn parse_penalty_order(
    options: &BTreeMap<String, String>,
) -> Result<Option<usize>, String> {
    option_usize(options, "penalty_order")
}

/// Reject a B-spline-family degree that cannot carry a roughness penalty.
///
/// Every B-spline smooth (1-D P-spline, cyclic, factor-smooth marginal,
/// tensor margin) is penalized by the integrated squared `m`-th derivative of
/// the fitted function with `m >= 1`. A degree-0 spline is piecewise
/// constant, so every such derivative is zero almost everywhere and the
/// smooth would be unpenalized; `degree=0` used to be accepted and then
/// either collapse the penalty order to 0 or be silently raised to 1.
pub(crate) fn validate_spline_degree(option: &str, degree: usize) -> Result<(), String> {
    if degree == 0 {
        return Err(TermBuilderError::invalid_option(format!(
            "{option}=0 requests a piecewise-constant spline, which has no derivative for \
             the roughness penalty to act on; use {option} >= 1"
        ))
        .to_string());
    }
    Ok(())
}

/// Why a B-spline basis was built at a lower degree than requested; see
/// [`resolve_spline_penalty_order`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum DegreeReduction {
    /// An explicit basis dimension `k` holds at most degree `k - 1`.
    BasisDimension { requested: usize, k: usize },
    /// The inferred basis was capped to the covariate's `unique` support.
    DataSupport { requested: usize, unique: usize },
}

/// Resolve and validate the roughness-penalty order of a B-spline-family
/// smooth against the degree of the basis actually built.
///
/// The penalty is the integrated squared `m`-th derivative of the function
/// (`bspline_derivative_penalty_factor`), which exists only for
/// `1 <= m <= degree`: `m = 0` penalizes the function's size rather than its
/// roughness, and the `m`-th derivative of a degree-`d` spline is identically
/// zero for `m > d`. An explicit order outside that range is therefore a user
/// error; it used to be clamped to the degree without a word, so
/// `s(x, degree=1, penalty_order=2)` silently fit a first-derivative penalty.
/// The default is [`DEFAULT_PENALTY_ORDER`] capped at the degree, so a linear
/// spline gets the first-derivative penalty.
///
/// `reduced` says why the built degree sits below the requested one, so the
/// error can name what actually caused the conflict.
pub(crate) fn resolve_spline_penalty_order(
    requested_order: Option<usize>,
    degree: usize,
    reduced: Option<DegreeReduction>,
) -> Result<usize, String> {
    let Some(order) = requested_order else {
        return Ok(DEFAULT_PENALTY_ORDER.min(degree));
    };
    if order == 0 {
        return Err(TermBuilderError::invalid_option(
            "penalty_order=0 is not a roughness penalty; the penalty acts on the m-th \
             derivative of the function, so penalty_order must be >= 1",
        )
        .to_string());
    }
    if order > degree {
        let cause = match reduced {
            Some(DegreeReduction::BasisDimension { requested, k }) if requested != degree => {
                format!(
                    "degree={requested} was reduced to {degree} because a basis of k={k} \
                     functions holds at most degree k-1; raise k or lower penalty_order"
                )
            }
            Some(DegreeReduction::DataSupport { requested, unique }) if requested != degree => {
                format!(
                    "degree={requested} was reduced to {degree} because the covariate has \
                     only {unique} unique values; set k explicitly or lower penalty_order"
                )
            }
            _ => format!("use penalty_order <= {degree} or raise degree"),
        };
        return Err(TermBuilderError::invalid_option(format!(
            "penalty_order={order} exceeds the spline degree {degree}: the {order}-th \
             derivative of a degree-{degree} spline is identically zero ({cause})"
        ))
        .to_string());
    }
    Ok(order)
}

fn has_explicit_countwith_basis_alias(
    options: &BTreeMap<String, String>,
    primarykey: &str,
) -> bool {
    options.contains_key(primarykey) || options.contains_key("k")
}

/// Parse one `[lower, upper]` domain interval. `key` is the option spelling
/// the error names (`domain` or `domain[axis]`).
fn parse_domain_interval(raw: &str, key: &str) -> Result<(f64, f64), String> {
    let shape_error = || {
        TermBuilderError::invalid_option(format!(
            "{key}={raw} must be an interval [lower, upper], e.g. {key}=[0, 1]"
        ))
        .to_string()
    };
    let parts = option_list(raw).ok_or_else(shape_error)?;
    let [lower, upper] = parts.as_slice() else {
        return Err(shape_error());
    };
    let bound = |text: &str| {
        parse_numeric_expr(text).map_err(|err| {
            TermBuilderError::invalid_option(format!(
                "{key}={raw}: bound '{text}' is not a number: {err}"
            ))
            .to_string()
        })
    };
    let (lower, upper) = (bound(lower)?, bound(upper)?);
    if !(lower.is_finite() && upper.is_finite() && lower < upper) {
        return Err(TermBuilderError::invalid_option(format!(
            "{key}={raw} must satisfy lower < upper with finite bounds, got [{lower}, {upper}]"
        ))
        .to_string());
    }
    Ok((lower, upper))
}

/// Parse the `domain=` option of a B-spline smooth over `dim` coordinates.
///
/// `domain` fixes the interval the basis is built on instead of the observed
/// data range: the clamped boundary knots of a B-spline (and the end
/// value-knots of a cubic regression spline) sit at its bounds, so the basis,
/// its roughness penalty and uniform interior knots are the same for every
/// sample drawn from that interval. A one-dimensional smooth takes
/// `domain=[lower, upper]`; a tensor smooth takes one interval per margin, with
/// `none` for a margin that keeps its data range (`domain=[[0, 1], none]`).
///
/// It is not `bc=`, which sets the conditions at the two ends.
fn parse_smooth_domain(
    options: &BTreeMap<String, String>,
    dim: usize,
) -> Result<Vec<Option<(f64, f64)>>, String> {
    let Some(raw) = options.get("domain") else {
        return Ok(vec![None; dim]);
    };
    if dim == 1 {
        return Ok(vec![Some(parse_domain_interval(raw, "domain")?)]);
    }
    let per_margin_error = |got: usize| {
        TermBuilderError::invalid_option(format!(
            "domain={raw} on a {dim}-margin tensor smooth needs one [lower, upper] interval \
             (or none) per margin, got {got} entries; e.g. domain=[[0, 1], none]"
        ))
        .to_string()
    };
    let entries = option_list(raw).ok_or_else(|| per_margin_error(1))?;
    if entries.len() != dim || entries.iter().all(|entry| option_list(entry).is_none()) {
        return Err(per_margin_error(entries.len()));
    }
    entries
        .iter()
        .enumerate()
        .map(|(axis, entry)| {
            if entry.eq_ignore_ascii_case("none") {
                Ok(None)
            } else {
                parse_domain_interval(entry, &format!("domain[{axis}]")).map(Some)
            }
        })
        .collect()
}

/// A declared `domain=` must contain the data the smooth is fitted on.
///
/// Fitting rows outside it would put observations where the basis is only
/// its linear extrapolation and the penalty does not reach, so it is an error
/// rather than a silent widening. Prediction outside the domain is allowed and
/// extrapolates linearly, the same rule as predicting past the training range
/// of a smooth without a domain.
fn check_data_inside_domain(
    domain: (f64, f64),
    data_range: (f64, f64),
    column: &str,
) -> Result<(), String> {
    if data_range.0 < domain.0 || data_range.1 > domain.1 {
        return Err(TermBuilderError::invalid_option(format!(
            "domain=[{}, {}] does not contain the data: column '{column}' spans [{}, {}]. \
             Fitted rows must lie inside the declared domain; widen domain= or drop the \
             rows outside it (prediction outside the domain extrapolates linearly)",
            domain.0, domain.1, data_range.0, data_range.1
        ))
        .to_string());
    }
    Ok(())
}

/// Move the end value-knots of a cubic regression spline to a declared domain.
/// The interior knots stay at the data quantiles; the data-inside-domain check
/// has already guaranteed `domain.0 <= knots[0]` and `knots[k-1] <= domain.1`.
fn widen_cr_knots_to_domain(knotspec: &mut BSplineKnotSpec, domain: Option<(f64, f64)>) {
    if let (Some((lower, upper)), BSplineKnotSpec::NaturalCubicRegression { knots }) =
        (domain, knotspec)
    {
        let last = knots.len() - 1;
        knots[0] = lower;
        knots[last] = upper;
    }
}

/// Quantile-placed B-spline knots. Without a domain the placement stays
/// automatic (resolved from the data at basis construction); with one the
/// interior knots are the data quantiles and the clamped boundary knots are the
/// domain bounds.
fn quantile_bspline_knotspec(
    data: ArrayView1<'_, f64>,
    num_internal_knots: usize,
    degree: usize,
    domain: Option<(f64, f64)>,
) -> Result<BSplineKnotSpec, String> {
    use crate::basis::{BSplineKnotPlacement, clamped_knot_vector_from_internal_positions};
    let auto = crate::basis::auto_knot_vector_1d_quantile(data, num_internal_knots, degree)
        .map_err(|e| e.to_string())?;
    let Some(domain) = domain else {
        return Ok(BSplineKnotSpec::Automatic {
            num_internal_knots,
            placement: BSplineKnotPlacement::Quantile,
            adaptive: false,
        });
    };
    if auto.shrunk {
        return Err(TermBuilderError::invalid_option(format!(
            "knot_placement=quantile with domain=: the data has too few rows for \
             {num_internal_knots} quantile knots of a degree-{degree} basis"
        ))
        .to_string());
    }
    let interior = auto
        .knots
        .slice(ndarray::s![degree + 1..auto.knots.len() - degree - 1])
        .to_vec();
    clamped_knot_vector_from_internal_positions(domain, &interior, degree)
        .map(BSplineKnotSpec::Provided)
        .map_err(|e| e.to_string())
}

/// The smoothness of a Matern kernel, as a fraction or a decimal: one of the
/// half-integers with a closed-form kernel, all of which `f64` represents exactly.
fn parse_matern_nu(raw: &str) -> Result<MaternNu, String> {
    let number = |text: &str| text.trim().parse::<f64>();
    let value = match raw.split_once('/') {
        Some((numerator, denominator)) => {
            number(numerator).and_then(|n| Ok(n / number(denominator)?))
        }
        None => number(raw),
    };
    [
        (0.5, MaternNu::Half),
        (1.5, MaternNu::ThreeHalves),
        (2.5, MaternNu::FiveHalves),
        (3.5, MaternNu::SevenHalves),
        (4.5, MaternNu::NineHalves),
    ]
    .into_iter()
    .find(|(nu, _)| value == Ok(*nu))
    .map(|(_, nu)| nu)
    .ok_or_else(|| {
        TermBuilderError::unsupported_feature(format!(
            "unsupported Matern nu '{raw}'; supported half-integer values are 1/2, 3/2, 5/2, 7/2, \
             and 9/2"
        ))
        .to_string()
    })
}

#[cfg(test)]
mod tests;
