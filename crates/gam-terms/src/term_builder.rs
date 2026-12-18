//! From the terms of a parsed formula (`inference::formula_dsl`) and a dataset to a
//! [`TermCollectionSpec`]: columns are looked up, and knots and centers chosen.

mod bases;
mod periodicity;

use std::collections::{BTreeMap, BTreeSet, HashMap};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::basis::{
    BSplineBasisSpec, BSplineBoundaryConditions, BSplineEndpointBoundaryCondition,
    BSplineIdentifiability, BSplineKnotSpec, CenterStrategy, DuchonBasisSpec, DuchonNullspaceOrder,
    DuchonOperatorPenaltySpec, MaternLengthScale, MaternNu, OneDimensionalBoundary,
    count_unique_coordinate_rows, default_num_centers, default_spatial_center_strategy,
    minimal_embedding_order, penalized_resolution_rank, starting_num_centers,
    ThinPlateOrder,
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

/// The smoothness of a Matérn smooth without a `nu=`.
pub(crate) const DEFAULT_MATERN_NU: MaternNu = MaternNu::FiveHalves;

// ---------------------------------------------------------------------------
// Typed errors
// ---------------------------------------------------------------------------

/// Why a formula cannot become a design.
#[derive(Clone, Debug)]
pub enum TermBuilderError {
    /// A term cannot be built as it is written: an option it does not have or cannot read,
    /// options that contradict one another, too few variables, or too small a basis.
    InvalidTerm { reason: String },
    /// The data say nothing about the term, such as a covariate that never changes.
    DegenerateData { reason: String },
    /// A term that needs numbers (`s(...)`, `te(...)`, the numeric operand of `fs` and `sz`,
    /// `linear(...)`) names a column of categories. A fit would smooth over the codes of the
    /// levels, so it is refused, and the message names the terms for categories.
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
    /// A column of the formula that the data do not have, or a cell of one that is missing,
    /// carried whole so its fields, category and text reach the front end unchanged.
    Data(DataError),
    /// The dataset has no kind for a column it maps: an internal error. A formula that
    /// names an unknown column gets [`DataError::ColumnNotFound`].
    MissingColumn { reason: String },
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
            TermBuilderError::InvalidTerm { reason }
            | TermBuilderError::DegenerateData { reason }
            | TermBuilderError::MissingColumn { reason } => f.write_str(reason),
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
        }
    }
}

impl From<TermBuilderError> for String {
    fn from(err: TermBuilderError) -> String {
        err.to_string()
    }
}

/// What reads the options says in words what is wrong with them.
impl From<String> for TermBuilderError {
    fn from(reason: String) -> Self {
        Self::InvalidTerm { reason }
    }
}

impl From<DataError> for TermBuilderError {
    fn from(err: DataError) -> Self {
        Self::Data(err)
    }
}

impl TermBuilderError {
    /// The user-facing category every front end classifies this failure by.
    #[must_use]
    pub fn error_category(&self) -> ErrorCategory {
        match self {
            Self::InvalidTerm { .. } | Self::CategoricalCoordinate { .. } => {
                ErrorCategory::Formula
            }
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
            Self::InvalidTerm { .. } => "TermBuilderError::InvalidTerm",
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
    /// The same error with the term it is about: with several smooths in a formula,
    /// "penalty_order=3 exceeds ..." needs it.
    fn in_term(self, label: &str) -> Self {
        let named = |reason: String| format!("in term {label}: {reason}");
        match self {
            Self::InvalidTerm { reason } => Self::InvalidTerm { reason: named(reason) },
            Self::DegenerateData { reason } => Self::DegenerateData { reason: named(reason) },
            other @ (Self::CategoricalCoordinate { .. }
            | Self::Data(_)
            | Self::MissingColumn { .. }) => other,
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

/// Whether `z` in a formula means `z_column`. A frame with a column `z` of its own keeps it, and
/// then `z` means that one. The alias only stands where `z_column` exists and `z` doesn't.
pub(crate) fn marginal_slope_z_alias_is_live(
    col_map: &HashMap<String, usize>,
    z_column: &str,
) -> bool {
    col_map.contains_key(z_column) && !col_map.contains_key(MARGINAL_SLOPE_Z_ALIAS)
}

fn column_kind(ds: &Dataset, col: usize, name: &str) -> Result<ColumnKindTag, TermBuilderError> {
    ds.column_kinds.get(col).copied().ok_or_else(|| TermBuilderError::MissingColumn {
        reason: format!("internal column-kind lookup failed for '{name}'"),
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

/// The model that the terms of a formula describe on a data set.
pub fn build_termspec(
    terms: &[ParsedTerm],
    ds: &Dataset,
    col_map: &HashMap<String, usize>,
    inference_notes: &mut impl FitNoteSink,
) -> Result<TermCollectionSpec, TermBuilderError> {
    refuse_missing_cells(terms, ds, col_map)?;
    let mut reader = TermReader {
        terms,
        ds,
        col_map,
        notes: &mut *inference_notes,
        linear_terms: vec![],
        random_terms: vec![],
        interactions: vec![],
        smooth_terms: vec![],
        constant_in: None,
    };
    for term in terms {
        reader.read(term)?;
    }
    reader.complete_interactions();
    let TermReader { linear_terms, random_terms, smooth_terms, constant_in, .. } = reader;

    let removed = terms.iter().any(|term| matches!(term, ParsedTerm::NoIntercept));
    let level = match constant_in {
        None if removed => ModelLevel::NoIntercept,
        Some(term) if removed => {
            inference_notes.inform(format!(
                "kept the intercept although the formula removes it: {term} spans the \
                 constant, so the constant stays in the model as its one unpenalized \
                 direction and every other direction keeps its penalty"
            ));
            ModelLevel::Intercept
        }
        _ => ModelLevel::Intercept,
    };
    let spec = TermCollectionSpec {
        linear_terms,
        random_effect_terms: random_terms,
        smooth_terms,
        level,
    };
    // A feature in both a smooth and a linear term, nested smooths, or several curves where one
    // surface was meant change what a term means.
    for warning in crate::smooth::collect_smooth_structure_warnings(&spec, &ds.headers) {
        inference_notes.advise(warning);
    }
    Ok(spec)
}

/// Refuse a missing or infinite value in a column of the formula. Reading the data keeps them,
/// since a column that the model doesn't use may have them.
fn refuse_missing_cells(
    terms: &[ParsedTerm],
    ds: &Dataset,
    col_map: &HashMap<String, usize>,
) -> Result<(), DataError> {
    let mut names = BTreeSet::new();
    parsed_term_column_names(terms, &mut names);
    for name in names {
        let col = resolve_col(col_map, &name)?;
        if let Some(row) = ds.values.column(col).iter().position(|value| !value.is_finite()) {
            let missing = match ds.column_kinds.get(col) {
                Some(ColumnKindTag::Categorical) => DataError::missing_level_cell,
                _ => DataError::non_finite_cell,
            };
            return Err(missing(&name, row + 1));
        }
    }
    Ok(())
}

/// The terms of a formula, read one after the other.
struct TermReader<'a, Notes> {
    terms: &'a [ParsedTerm],
    ds: &'a Dataset,
    col_map: &'a HashMap<String, usize>,
    notes: &'a mut Notes,
    linear_terms: Vec<LinearTermSpec>,
    random_terms: Vec<RandomEffectTermSpec>,
    /// The interactions with factors, until [`Self::complete_interactions`].
    interactions: Vec<RandomEffectTermSpec>,
    smooth_terms: Vec<SmoothTermSpec>,
    /// The first term whose columns span the constant. With one, a formula that removes the
    /// intercept describes the same model as without that ([`ModelLevel`]).
    constant_in: Option<String>,
}

impl<Notes: FitNoteSink> TermReader<'_, Notes> {
    fn read(&mut self, term: &ParsedTerm) -> Result<(), TermBuilderError> {
        match term {
            ParsedTerm::Linear {
                name,
                explicit,
                double_penalty,
                coefficient_min,
                coefficient_max,
            } => {
                let (col, kind) = self.column(name)?;
                if kind != ColumnKindTag::Categorical {
                    self.linear_terms.push(LinearTermSpec {
                        coefficient_min: *coefficient_min,
                        coefficient_max: *coefficient_max,
                        ..linear_term(name.clone(), vec![col], *double_penalty)
                    });
                } else if *explicit {
                    let term = format!("linear({name})");
                    return Err(categorical_coordinate_error(term, name, col, self.ds));
                } else if coefficient_min.is_some() || coefficient_max.is_some() {
                    return Err(format!(
                        "coefficient constraints are not supported for categorical auto-random-effect term '{name}'; use group({name}) or an unconstrained numeric term"
                    )
                    .into());
                } else {
                    self.push_factor(name, col, false);
                }
            }
            ParsedTerm::BoundedLinear { name, min, max, prior, double_penalty } => {
                let (col, kind) = self.column(name)?;
                if kind == ColumnKindTag::Categorical {
                    return Err(format!(
                        "bounded() currently supports only numeric columns, got categorical '{name}'"
                    )
                    .into());
                }
                self.linear_terms.push(LinearTermSpec {
                    coefficient_geometry: LinearCoefficientGeometry::Bounded {
                        min: *min,
                        max: *max,
                        prior: prior.clone(),
                    },
                    ..linear_term(name.clone(), vec![col], *double_penalty)
                });
            }
            ParsedTerm::RandomEffect { name, lenient_unseen } => {
                let (col, _) = self.column(name)?;
                self.push_factor(name, col, *lenient_unseen);
            }
            ParsedTerm::Smooth { label, vars, kind, options, center_cap } => {
                self.read_smooth(label, vars, *kind, options, *center_cap)?;
            }
            ParsedTerm::Interaction { vars, double_penalty } => {
                self.read_interaction(vars, *double_penalty)?;
            }
            ParsedTerm::NoIntercept => {}
        }
        Ok(())
    }

    fn column(&self, name: &str) -> Result<(usize, ColumnKindTag), TermBuilderError> {
        let col = resolve_col(self.col_map, name)?;
        Ok((col, column_kind(self.ds, col, name)?))
    }

    /// An effect for each level of a column. `group(g)` is a random effect: its levels are
    /// deviations with mean zero, so it does not span the constant and gives a level that the fit
    /// never saw the population mean. `factor(g)` or a bare `g` refuses such a level (#2102,
    /// #2137).
    fn push_factor(&mut self, name: &str, feature_col: usize, lenient_unseen: bool) {
        if !lenient_unseen {
            self.constant_in.get_or_insert_with(|| format!("factor `{name}`"));
        }
        self.random_terms.push(RandomEffectTermSpec::of_factor(name, feature_col, lenient_unseen));
    }

    fn push_smooth(&mut self, name: String, basis: SmoothBasisSpec, shape: ShapeSpec) {
        self.smooth_terms.push(SmoothTermSpec {
            frozen_parametric_residualization: None,
            name,
            basis,
            shape,
        });
    }

    fn read_smooth(
        &mut self,
        label: &str,
        vars: &[String],
        kind: SmoothKind,
        options: &BTreeMap<String, String>,
        center_cap: Option<usize>,
    ) -> Result<(), TermBuilderError> {
        let cols = vars
            .iter()
            .map(|name| resolve_col(self.col_map, name))
            .collect::<Result<Vec<_>, _>>()?;
        if bases::smooth_basis_name(kind, cols.len(), options) == "re" {
            return self.read_random_line(label, vars, &cols, options);
        }
        let by = match options.get("by") {
            Some(name) => Some((name, self.column(name)?)),
            None => None,
        };
        let mut options = options.clone();
        options.remove("by");
        // The shape belongs to the term and not to its basis, which decides only whether there
        // is one shape or one per margin.
        let shape = options.remove("shape");
        if let Some(raw) = &shape {
            default_shaped_tensor_margins(kind, vars.len(), raw, &mut options);
        }
        reject_categorical_smooth_coordinates(label, kind, vars, &cols, &options, self.ds)?;
        let size = DefaultSize {
            center_cap,
            ..DefaultSize::of(self.ds, by.map(|(_, (col, _))| col))
        };
        let mut basis =
            build_smooth_basis(kind, vars, &cols, &options, self.ds, size, &mut *self.notes)
                .map_err(|error| error.in_term(label))?;
        let shape = match shape {
            None => ShapeSpec::None,
            Some(raw) => {
                let margins = crate::smooth::shape_tensor_margin_count(&basis);
                crate::smooth::parse_shape_spec(&raw, margins)
                    .map_err(|error| format!("in term {label}: {error}"))?
            }
        };
        let default_centring = !options.contains_key("identifiability");
        match by {
            None => {
                // The default centring takes the constant out of a B-spline smooth that spans it.
                let spans_constant = if default_centring {
                    crate::smooth::bspline_smooth_is_default_centred(&basis)
                } else {
                    crate::smooth::bspline_smooth_spans_constant(&basis)
                };
                if spans_constant {
                    self.constant_in.get_or_insert_with(|| format!("smooth `{label}`"));
                }
                self.push_smooth(label.to_string(), basis, shape);
            }
            Some((name, (by_col, ColumnKindTag::Categorical))) => {
                self.push_curve_per_level(label, name, by_col, &basis, &shape);
            }
            Some((name, (by_col, kind))) => {
                self.refuse_numbers_of_a_group(label, name)?;
                // In `f(x)·z` a constant `f` is a slope of `z` and not the intercept, so it stays
                // in the smooth. A binary `z` is a factor, as in `s(x, by=g) + g`.
                if kind == ColumnKindTag::Continuous && default_centring {
                    crate::smooth::keep_constant_in_numeric_by_smooth(&mut basis);
                }
                let inner = Box::new(basis);
                let by = ByVariableSpec::Numeric;
                let basis = SmoothBasisSpec::ByVariable { inner, by_col, by };
                self.push_smooth(label.to_string(), basis, shape);
            }
        }
        Ok(())
    }

    /// `s(x, g, bs="re")`: a random intercept for every level of `g`, which is `group(g)`, and a
    /// random slope in `x`.
    fn read_random_line(
        &mut self,
        label: &str,
        vars: &[String],
        cols: &[usize],
        options: &BTreeMap<String, String>,
    ) -> Result<(), TermBuilderError> {
        let shapes_a_curve =
            |key: &&String| *key != "bs" && bases::FACTOR_SMOOTH_OPTION_KEYS.contains(&key.as_str());
        if let Some(key) = options.keys().find(shapes_a_curve) {
            return Err(format!(
                "bs='re' is a random intercept and slope, the line [1, x] of each level, so {key}= \
                 has nothing to shape; bs='fs' fits a random curve and takes {key}="
            )
            .into());
        }
        validate_known_options("re", options, &["bs"])?;
        let &[first, second] = cols else {
            return Err(format!("in term {label}: bs=re takes one numeric variable and one factor")
            .into());
        };
        let is_text =
            |col: usize| matches!(self.ds.column_kinds.get(col), Some(ColumnKindTag::Categorical));
        let is_random = |var: &String| {
            self.terms.iter().any(|term| {
                matches!(term, ParsedTerm::RandomEffect { name, lenient_unseen: true } if name == var)
            })
        };
        let group = match (is_text(first), is_text(second)) {
            (true, false) => 0,
            (false, true) => 1,
            (true, true) => {
                let error = categorical_coordinate_error(label.to_string(), &vars[0], first, self.ds);
                return Err(error);
            }
            // Read as in mgcv, the first is the group, and `s(time, subject, bs="re")` with numbered
            // subjects would fit a line in `subject` for every time.
            (false, false) => vars.iter().position(is_random).ok_or_else(|| {
                format!(
                    "in term {label}: `{0}` and `{1}` are both columns of numbers, so it is not clear \
                     which one is the group; add group({1}) to the formula if it is `{1}`, or write \
                     its levels as text",
                    vars[0], vars[1]
                )
            })?,
        };
        let x = 1 - group;
        if !self.has_effects_of(&vars[group]) {
            self.push_factor(&vars[group], cols[group], true);
        }
        let slopes = slopes_per_level((&vars[group], cols[group]), (&vars[x], cols[x]));
        self.push_interaction(RandomEffectTermSpec { lenient_unseen: true, ..slopes });
        Ok(())
    }

    /// Whether the model has an effect for every level of the factor `name`, or will have one when
    /// the whole formula is read.
    fn has_effects_of(&self, name: &str) -> bool {
        self.random_terms.iter().any(|term| term.name == name)
            || self.terms.iter().any(|term| match term {
                ParsedTerm::RandomEffect { name: other, .. }
                | ParsedTerm::Linear { name: other, explicit: false, .. } => other == name,
                _ => false,
            })
    }

    /// Refuses `term`, which would multiply by the numbers in `name`, if the formula also has an
    /// effect for each of them: whoever writes `group(year)` may mean a curve per year by
    /// `s(x, by=year)`, and a curve times the year is another model.
    fn refuse_numbers_of_a_group(&self, term: &str, name: &str) -> Result<(), TermBuilderError> {
        let written = self.terms.iter().find_map(|other| match other {
            ParsedTerm::RandomEffect { name: group, lenient_unseen } if group == name => {
                Some(if *lenient_unseen { "group" } else { "factor" })
            }
            _ => None,
        });
        let Some(wrapper) = written else { return Ok(()) };
        Err(format!(
            "`{name}` is a column of numbers here, so `{term}` would multiply by them, while \
             {wrapper}({name}) has an effect for each. If `{term}` should have one for each as \
             well, add a column with the levels of `{name}` as text and use it in both terms. If \
             it should multiply, use that column in {wrapper}() only"
        )
        .into())
    }

    /// Adds an interaction with a factor once, however many terms ask for it. Its effects are
    /// draws if one of them says so.
    fn push_interaction(&mut self, term: RandomEffectTermSpec) {
        match self.interactions.iter_mut().find(|other| other.name == term.name) {
            Some(other) => other.lenient_unseen |= term.lenient_unseen,
            None => self.interactions.push(term),
        }
    }

    /// `s(x, by=g)`: a curve for every level of `g`, and the levels' own effects unless the
    /// formula has them (#1457) or an anchored end sets the level of every curve.
    fn push_curve_per_level(
        &mut self,
        label: &str,
        by_name: &str,
        by_col: usize,
        curve: &SmoothBasisSpec,
        shape: &ShapeSpec,
    ) {
        let has_levels = self.has_effects_of(by_name);
        if !has_levels && !crate::smooth::anchored_end_sets_the_level(curve) {
            self.constant_in.get_or_insert_with(|| {
                format!("factor `{by_name}` (the main effect of `{label}`)")
            });
            self.push_factor(by_name, by_col, false);
        }
        for (value_bits, level) in encoded_levels_for_column(self.ds, by_col) {
            let name = format!("{label}:by={by_name}[{level}]");
            let inner = Box::new(curve.clone());
            let by = ByVariableSpec::Level { value_bits, label: level };
            let basis = SmoothBasisSpec::ByVariable { inner, by_col, by };
            self.push_smooth(name, basis, shape.clone());
        }
    }

    /// The product of numeric variables is one column. With a factor every level has an effect of
    /// its own, and with several every combination of levels that occurs.
    fn read_interaction(
        &mut self,
        vars: &[String],
        double_penalty: bool,
    ) -> Result<(), TermBuilderError> {
        let label = vars.join(":");
        let (mut factor_cols, mut numeric_cols) = (Vec::new(), Vec::new());
        for var in vars {
            let (col, kind) = self.column(var)?;
            let cols = match kind {
                ColumnKindTag::Categorical => &mut factor_cols,
                _ => {
                    self.refuse_numbers_of_a_group(&label, var)?;
                    &mut numeric_cols
                }
            };
            cols.push(col);
        }
        let mut rows = self.ds.values.outer_iter();
        if rows.all(|row| numeric_cols.iter().any(|&col| row[col] == 0.0)) {
            return Err(TermBuilderError::DegenerateData {
                reason: format!(
                    "interaction `{label}` is zero in every row, so the data say nothing about \
                     its effect; drop the term or check the data"
                ),
            });
        }
        if factor_cols.is_empty() {
            self.linear_terms.push(linear_term(label, numeric_cols, double_penalty));
            return Ok(());
        }
        if !double_penalty {
            return Err(format!(
                "`{label}` has an effect for every level of a factor, and one ridge finds out how \
                 much they differ. double_penalty=false is only for a product of numeric columns"
            )
            .into());
        }
        self.push_interaction(RandomEffectTermSpec::interaction(label, factor_cols, numeric_cols));
        Ok(())
    }

    /// Adds `x:g` for the slopes that the curves of `s(x, by=g)` leave to it beside a linear `x`.
    ///
    /// No penalty on the curvature of a curve charges its slope. A ridge of its own on the slope
    /// of each level would give strengths that the data cannot tell apart, and a singular outer
    /// Hessian (docs/convergence_theory, Thm 4.1). The slopes of all levels share one instead.
    fn add_slopes_of_curves_per_level(&mut self) {
        let mut slopes = Vec::new();
        for smooth in &self.smooth_terms {
            let SmoothBasisSpec::ByVariable { by_col, .. } = &smooth.basis else {
                continue;
            };
            let named = |col: usize| (self.ds.headers[col].as_str(), col);
            for axis in crate::smooth::factor_by_level_slope_axes(&self.linear_terms, smooth) {
                slopes.push(slopes_per_level(named(*by_col), named(axis)));
            }
        }
        for term in slopes {
            self.push_interaction(term);
        }
    }

    /// Adds the interactions with factors to the model. What such a term describes depends on the
    /// other terms, those included that a smooth brings along.
    fn complete_interactions(&mut self) {
        let written = self.interactions.len();
        self.add_slopes_of_curves_per_level();
        let interactions = std::mem::take(&mut self.interactions);
        let linear = self.linear_terms.iter().map(|term| (vec![], term.feature_cols.clone()));
        let with_factors = self.random_terms.iter().chain(&interactions);
        let columns: Vec<(Vec<usize>, Vec<usize>)> = linear
            .chain(with_factors.map(|term| (term.factor_cols.clone(), term.numeric_cols.clone())))
            .collect();
        for (at, mut term) in interactions.into_iter().enumerate() {
            // For `x:g:h` the parents are `x:g`, `x:h` and `x`, but not `g`: it has no slope in `x`.
            let place_of = |col: &usize| term.factor_cols.iter().position(|other| other == col);
            let parents: Vec<Vec<usize>> = columns
                .iter()
                .filter(|(factors, numeric)| {
                    *numeric == term.numeric_cols && factors.len() < term.factor_cols.len()
                })
                .filter_map(|(factors, _)| factors.iter().map(place_of).collect())
                .collect();
            term.beside_levels = !term.numeric_cols.is_empty()
                && columns.contains(&(term.factor_cols.clone(), Vec::new()));
            // Draws have the mean that the other terms give them. They do not sum to zero.
            if !term.lenient_unseen {
                term.parents = parents;
            }
            let observed = term.observed_cells(self.ds.values.view());
            let cells: Vec<Vec<u64>> = observed.iter().cloned().collect();
            let empty = term.named_cells(&cells).is_empty();
            if at < written && empty {
                self.notes.advise(format!(
                    "`{}` is left out: the other terms describe all of it on these data",
                    term.name
                ));
            } else if at < written {
                self.advise_of_unseen_cells(&term, &observed);
            }
            if empty {
                continue;
            }
            if term.numeric_cols.is_empty() && term.parents.is_empty() {
                self.constant_in.get_or_insert_with(|| format!("interaction `{}`", term.name));
            }
            self.random_terms.push(term);
        }
    }

    /// Says which combinations of levels have no effect because no row could tell it.
    fn advise_of_unseen_cells(
        &mut self,
        term: &RandomEffectTermSpec,
        observed: &BTreeSet<Vec<u64>>,
    ) {
        const NAMED: usize = 5;
        let levels: Vec<Vec<(u64, String)>> =
            term.factor_cols.iter().map(|&col| encoded_levels_for_column(self.ds, col)).collect();
        let cells = levels.iter().fold(1_usize, |cells, levels| cells.saturating_mul(levels.len()));
        // The levels of the last factor move fastest.
        let cell_at = |mut at: usize| {
            let mut cell = Vec::with_capacity(levels.len());
            for levels in levels.iter().rev() {
                cell.push(&levels[at % levels.len()]);
                at /= levels.len();
            }
            cell.reverse();
            cell
        };
        let mut names: Vec<String> = (0..cells)
            .map(cell_at)
            .filter(|cell| {
                !observed.contains(&cell.iter().map(|(bits, _)| *bits).collect::<Vec<u64>>())
            })
            .take(NAMED)
            .map(|cell| {
                let names: Vec<&str> = cell.iter().map(|(_, name)| name.as_str()).collect();
                format!("`{}`", names.join(":"))
            })
            .collect();
        if names.is_empty() {
            return;
        }
        let missing = cells - observed.len();
        if missing > NAMED {
            names.push(format!("{} more", missing - NAMED));
        }
        self.notes.advise(format!(
            "`{}` has no effect at {}: no row of the data could tell it. A prediction there uses \
             the other terms alone",
            term.name,
            names.join(", ")
        ));
    }
}

/// The interaction `x:g`: a slope in the column of `x` for every level of `g`. Each is given by its
/// name and its place.
fn slopes_per_level(
    (group, group_col): (&str, usize),
    (x, col): (&str, usize),
) -> RandomEffectTermSpec {
    let mut names = [group, x];
    names.sort();
    RandomEffectTermSpec::interaction(names.join(":"), vec![group_col], vec![col])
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

/// A matrix written as the list of its rows, such as `[[0, 1], [2, 3]]`.
fn parse_number_rows(key: &str, raw: &str) -> Result<Array2<f64>, String> {
    let number = |text: &str| parse_numeric_expr(text).ok().filter(|value| value.is_finite());
    let row = |text: &str| -> Option<Vec<f64>> { option_list(text)?.into_iter().map(number).collect() };
    let rows: Option<Vec<Vec<f64>>> =
        option_list(raw).and_then(|rows| rows.into_iter().map(row).collect());
    let width = rows.as_ref().and_then(|rows| rows.first()).map_or(0, Vec::len);
    match rows {
        Some(rows) if width > 0 && rows.iter().all(|row| row.len() == width) => {
            Ok(Array2::from_shape_fn((rows.len(), width), |(i, j)| rows[i][j]))
        }
        _ => Err(format!(
            "{key}= must be a list with one list of numbers per row, such as [[0, 1], [2, 3]]"
        )),
    }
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
            Err(format!(
                "option `{key}={raw}` must be one of: {}",
                names.join(", ")
            ))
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
        return Err(
            "an anchored endpoint already fixes the smooth's level (the global intercept is \
             suppressed), so it cannot also carry a centering identifiability constraint; \
             drop the anchor or use identifiability='none'"
                .to_string(),
        );
    }
    if matches!(explicit, BSplineIdentifiability::RemoveLinearTrend) {
        if context.periodic {
            return Err(
                "identifiability='linear' removes the constant and linear directions using \
                 open-knot Greville geometry, which a periodic basis does not span; use 'none' \
                 or 'sum_tozero' on a periodic smooth"
                    .to_string(),
            );
        }
        if context.natural_cubic_regression {
            return Err(
                "identifiability='linear' needs B-spline knot/degree geometry, which the natural \
                 cubic regression basis (bs='cr') does not carry; use 'none' or 'sum_tozero', \
                 or switch to bs='ps'"
                    .to_string(),
            );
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
    let refuse = |reason: String| format!("tensor smooth `{key}={raw}`: {reason}");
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
                return Err(format!(
                    "`{key}=` sets the condition at an end, and a smooth that wraps has none; \
                     write period=<length> instead"
                ));
            }
            _ => {
                return Err(format!(
                    "option `{key}={raw}` is not an endpoint condition; use free, clamped or \
                     anchored"
                ));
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
    format!(
        "`{anchor_key}=` is the value an anchored end is pinned to, but that end is not anchored; \
         add {bc_key}=anchored or drop it"
    )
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

/// The `(continuous, factor)` operand indices of a two-variable `fs` or `sz`
/// factor smooth, or `None` when neither variable is categorical. When both
/// are, the second is the factor, as in `fs(x, g)`.
fn factor_smooth_operands(cols: [usize; 2], ds: &Dataset) -> Option<(usize, usize)> {
    let is_factor =
        |col: usize| matches!(ds.column_kinds.get(col), Some(ColumnKindTag::Categorical));
    if is_factor(cols[1]) {
        Some((0, 1))
    } else if is_factor(cols[0]) {
        Some((1, 0))
    } else {
        None
    }
}

/// Refuse a smooth over the codes of a categorical column, whose order and distances mean nothing.
/// `fs` and `sz` take one as their factor. A `by=` is no longer in `vars` here.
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
        [first, second] if matches!(type_name.as_str(), "fs" | "sz") => {
            factor_smooth_operands([*first, *second], ds).map(|(_, factor)| factor)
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

/// Give each spatial smooth that can have them a scale for every axis.
///
/// One with a fixed length scale (`length_scale=<number>`) keeps one scale for all axes: the search
/// moves `ψ_a = log κ + η_a`, and κ is fixed there (gam#3020).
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
            | SmoothBasisSpec::Pca { .. }
            | SmoothBasisSpec::TensorBSpline { .. } => {}
        }
    }
}

/// Rewrite a thin plate of several axes as the Duchon spline with the same kernel, so
/// that `scale_dimensions` can act on it (gam#1676).
///
/// The one curvature penalty of a thin plate treats all axes alike. A Duchon spline has
/// a gradient penalty that splits into one per axis, and the kernel and the polynomials of
/// the thin plate on as many centers.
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
    let centers = spec.center_strategy.planned_num_centers(d);
    let (nullspace_order, power) = ThinPlateOrder::on_centers(d, centers).duchon();
    let duchon_spec = DuchonBasisSpec {
        center_strategy: spec.center_strategy.clone(),
        periodic: spec.periodic.clone(),
        length_scale: None,
        power,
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

/// The least and the greatest value of the covariate `name`.
pub(crate) fn col_minmax(
    name: &str,
    col: ArrayView1<'_, f64>,
) -> Result<(f64, f64), TermBuilderError> {
    let min = col.iter().fold(f64::INFINITY, |a, &b| a.min(b));
    let max = col.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    if !min.is_finite() || !max.is_finite() {
        return Err(TermBuilderError::DegenerateData {
            reason: format!(
                "`{name}` has missing or infinite values, so a smooth of it has no range"
            ),
        });
    }
    // A column with one value supports no smooth, and a range made up for it would put every row at
    // one end of the basis. Any spread at all, however small, is a range.
    if max == min {
        return Err(TermBuilderError::DegenerateData {
            reason: format!(
                "`{name}` is constant, and a smooth needs a covariate that varies; take it out of \
                 the term or check the data"
            ),
        });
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

/// The functions of the curves of `bs="fs"` and `"sz"` by default. All levels share them, and few
/// are enough for what the levels have in common without fitting the noise in each (gam#903).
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

/// The most centers of a Duchon smooth of `d` variables by default, `10 · 3^(d − 1)`, 30 for two.
/// Its work grows with the cube of them, and nothing makes this default grow (#1757).
fn provisioned_duchon_center_cap(d: usize) -> usize {
    let exponent = u32::try_from(d.saturating_sub(1)).unwrap_or(u32::MAX);
    10usize.saturating_mul(3usize.saturating_pow(exponent))
}

/// The internal knots that the curves of a factor smooth start with: those of an `s()` on the rows
/// of the smallest level, since each curve is fitted to its own rows, and no more than the level
/// with the fewest distinct values supports (#3264).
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

/// The size at which a growing spline of one variable starts on `n` rows: its free functions and
/// `⌈n^(1/3)⌉` more.
///
/// An optimal fit of a function with `s` derivatives keeps about `n^(1/(2s+1))` penalized
/// directions, and `s` is unknown. `s = 1` is the roughest continuous case. With the penalty's own
/// order the start was too small for rougher functions, and the basis decided the fit and not REML
/// (#3331). One that is too large does no harm, since the penalty shrinks what the data don't need.
pub(crate) fn pilot_spline_basis_dim(n: usize, nullspace_dim: usize) -> usize {
    nullspace_dim.saturating_add(penalized_resolution_rank(n, 1, minimal_embedding_order(1)))
}

/// The internal knots at which an open B-spline of this degree starts on `n` rows: those that give
/// [`pilot_spline_basis_dim`] functions, and none where that is less than one polynomial has.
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

/// The functions at which `s(x)` starts on `col`, no more than its distinct values support. A
/// radial smooth of one variable starts with at least as many (#1867). `sizing_rows` are the rows
/// that this `s(x)` would be sized for, those of the level for a factor `by=` (#3179).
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

/// The default sizes of the margins of a tensor product of `cols` for `sizing_rows` rows.
///
/// The product gets as many functions as any other smooth of these variables, and no more than the
/// data have distinct points. [`tensor_margin_sizes`] splits them, and a margin with few distinct
/// values leaves its share to the others.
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

/// The most functions that a tensor margin on `col` can have: one for each distinct value, and at
/// least the 2 of a line.
pub(crate) fn tensor_margin_support(col: ArrayView1<'_, f64>) -> usize {
    unique_count_column(col).max(2)
}

/// Sizes `k_d` of the margins with a product within `budget`, each in `[min(min_k, cap_d), cap_d]`
/// with the support `cap_d` of the margin ([`tensor_margin_support`]).
///
/// Each gets the integer `d`-th root. What a margin with less support leaves goes to the others,
/// one function at a time to the one with the most support left. Only the lower limits can take the
/// product over the budget.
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

/// The functions at which a cyclic B-spline of this degree starts on `n` rows. Only the constant is
/// free there, as no other polynomial closes, and it takes `degree + 1` functions to go around.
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
        return Err(
            "give knots= or k=<basis_dim>, not both: the knots fix the size of the basis"
                .to_string(),
        );
    }
    if k < 2 {
        return Err(format!("k={k} too small; a B-spline basis requires k >= 2"));
    }
    let degree = degree.min(k - 1);
    Ok((k - degree - 1, false, degree))
}

/// The positions in `knots=[k0, k1, ...]`, also as `c(...)` or `(...)`. `None` without `knots` or
/// with a count ([`parse_ps_internal_knots`]). An empty list, or one that isn't of numbers, is an
/// error.
fn parse_explicit_internal_knots(
    options: &BTreeMap<String, String>,
) -> Result<Option<Vec<f64>>, String> {
    let Some(tokens) = explicit_knots(options) else {
        return Ok(None);
    };
    let raw = &options["knots"];
    if tokens.is_empty() {
        return Err(format!(
            "knots={raw} is an empty list; supply at least one internal knot position \
             (e.g. knots=[0.2, 0.5, 0.8]) or a scalar count (e.g. knots=8)"
        ));
    }
    let mut positions = Vec::with_capacity(tokens.len());
    for tok in &tokens {
        let value = parse_numeric_expr(tok).map_err(|err| {
            format!("knots list entry '{tok}' is not a numeric position: {err}")
        })?;
        positions.push(value);
    }
    Ok(Some(positions))
}

/// The polynomial degree of the natural cubic regression margin. It is not a
/// parameter of that basis — a "cubic regression spline" IS cubic — so a margin
/// that asks for any other degree cannot be realized as one.
pub(crate) const CR_MARGIN_DEGREE: usize = 3;

/// The penalty of a natural cubic regression spline is the integral of its squared second
/// derivative, by definition.
pub(crate) const CR_MARGIN_PENALTY_ORDER: usize = 2;

/// `knot_placement=`, or `None`: a tensor margin without one is a cubic regression
/// spline, whose knots cannot be uniform (#2782).
fn explicit_knot_placement(
    options: &BTreeMap<String, String>,
) -> Result<Option<crate::basis::BSplineKnotPlacement>, String> {
    use crate::basis::BSplineKnotPlacement::{Quantile, Uniform};
    parse_choice(options, "knot_placement", &[("uniform", Uniform), ("quantile", Quantile)])
}

/// What a formula leaves to the rows of a smooth's knots.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LeftToRows {
    Nothing,
    /// Where a given number of knots goes.
    Places,
    /// How many there are as well.
    NumberAndPlaces,
}

/// The knots of an open B-spline smooth, or of the curves of a factor smooth. The first of these
/// that holds:
/// 1. `knots=[...]`: those positions, [`BSplineKnotSpec::Provided`].
/// 2. Nobody chose a count: [`BSplineKnotSpec::Automatic`] with `adaptive: true`, where `n_knots`
///    is only the start of a search for the size.
/// 3. `knot_placement="quantile"`: [`BSplineKnotSpec::Automatic`].
/// 4. A count and no placement: [`BSplineKnotSpec::Automatic`], and the fit compares two of them.
/// 5. Evenly spaced: [`BSplineKnotSpec::Generate`].
///
/// `data` is the column and `data_range` its range. A `domain`, from `domain=`, takes the place of
/// the range. An automatic spec has no place for it, so it fixes the count, and the knots are evenly
/// spaced unless the formula says otherwise.
fn resolve_nonperiodic_bspline_knotspec(
    options: &BTreeMap<String, String>,
    names: &str,
    data: ArrayView1<'_, f64>,
    data_range: (f64, f64),
    domain: Option<(f64, f64)>,
    degree: usize,
    n_knots: usize,
    left: LeftToRows,
    notes: &mut dyn FitNoteSink,
) -> Result<BSplineKnotSpec, String> {
    use crate::basis::{BSplineKnotPlacement, clamped_knot_vector_from_internal_positions};
    let knot_range = domain.unwrap_or(data_range);
    if let Some(positions) = parse_explicit_internal_knots(options)? {
        if explicit_knot_placement(options)?.is_some() {
            return Err(
                "knot_placement= generates knots and cannot be combined with explicit \
                 knots=[...] positions"
                    .to_string(),
            );
        }
        let knots = clamped_knot_vector_from_internal_positions(knot_range, &positions, degree)
            .map_err(|e| e.to_string())?;
        return Ok(BSplineKnotSpec::Provided(knots));
    }
    let declared = explicit_knot_placement(options)?;
    let automatic = |placement, adaptive| {
        Ok(BSplineKnotSpec::Automatic { num_internal_knots: n_knots, placement, adaptive })
    };
    match (declared, left) {
        (_, LeftToRows::NumberAndPlaces) if domain.is_none() => {
            automatic(declared.unwrap_or(BSplineKnotPlacement::Refined { root: None }), true)
        }
        (Some(BSplineKnotPlacement::Quantile), _) => {
            quantile_bspline_knotspec(names, data, n_knots, degree, domain, notes)
        }
        (None, LeftToRows::Places) if domain.is_none() => {
            automatic(BSplineKnotPlacement::QuantileOrUniform, false)
        }
        // `knot_placement=` parses to uniform or quantile only.
        _ => Ok(BSplineKnotSpec::Generate {
            data_range: knot_range,
            num_internal_knots: n_knots,
        }),
    }
}

pub(crate) fn validate_known_options(
    term_name: &str,
    options: &BTreeMap<String, String>,
    known: &[&str],
) -> Result<(), String> {
    let Some(key) = options.keys().find(|key| !known.contains(&key.as_str())) else {
        return Ok(());
    };
    let typed = key.to_ascii_lowercase();
    // One name in the other, or three letters in common at the start. A single letter is in
    // half of all names and hints at none.
    fn within(part: &str, whole: &str) -> bool {
        part.len() > 1 && whole.contains(part)
    }
    let near: Vec<String> = known
        .iter()
        .filter(|name| {
            let common = typed.bytes().zip(name.bytes()).take_while(|(a, b)| a == b).count();
            common >= 3 || within(&typed, name) || within(name, &typed)
        })
        .map(|name| format!("`{name}`"))
        .collect();
    let hint = if near.is_empty() {
        String::new()
    } else {
        format!(" Did you mean {}?", near.join(" or "))
    };
    // `by=` belongs to the term and is taken off before the basis reads its own options.
    let mut valid = [known, &["by"]].concat();
    valid.sort_unstable();
    Err(format!(
        "{term_name}() does not accept option `{key}`.{hint} Valid options: [{}]",
        valid.join(", ")
    ))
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

/// The centers at which a growing Duchon smooth starts:
/// `starting_num_centers(n, d, polynomial_cols)`, with the lower limits of
/// [`default_duchon_center_count`]. `univariate_floor` is [`pilot_univariate_spline_basis_dim`].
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
        return Err(format!(
            "specify either {}=<count> or k=<basis_dim> (not both)",
            primarykey
        ));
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

/// Refuse a B-spline of degree 0. Every B-spline smooth is penalized by the square of a derivative,
/// and those of a step function are 0 almost everywhere.
pub(crate) fn validate_spline_degree(option: &str, degree: usize) -> Result<(), String> {
    if degree == 0 {
        return Err(format!(
            "{option}=0 requests a piecewise-constant spline, which has no derivative for \
             the roughness penalty to act on; use {option} >= 1"
        ));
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

/// The order `m` of the roughness penalty of a B-spline smooth of the degree that is built.
///
/// The penalty is the integral of the squared `m`-th derivative, so `1 <= m <= degree`: with 0 it
/// would charge the size of the function, and above the degree the derivative is 0. An order
/// outside is an error. The default is [`DEFAULT_PENALTY_ORDER`], or the degree if that is less.
///
/// `reduced` says why the degree is lower than the one asked for, so that the error can name it.
pub(crate) fn resolve_spline_penalty_order(
    requested_order: Option<usize>,
    degree: usize,
    reduced: Option<DegreeReduction>,
) -> Result<usize, String> {
    let Some(order) = requested_order else {
        return Ok(DEFAULT_PENALTY_ORDER.min(degree));
    };
    if order == 0 {
        return Err(
            "penalty_order=0 is not a roughness penalty; the penalty acts on the m-th \
             derivative of the function, so penalty_order must be >= 1"
                .to_string(),
        );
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
        return Err(format!(
            "penalty_order={order} exceeds the spline degree {degree}: the {order}-th \
             derivative of a degree-{degree} spline is identically zero ({cause})"
        ));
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
        format!("{key}={raw} must be an interval [lower, upper], e.g. {key}=[0, 1]")
    };
    let parts = option_list(raw).ok_or_else(shape_error)?;
    let [lower, upper] = parts.as_slice() else {
        return Err(shape_error());
    };
    let bound = |text: &str| {
        parse_numeric_expr(text).map_err(|err| {
            format!("{key}={raw}: bound '{text}' is not a number: {err}")
        })
    };
    let (lower, upper) = (bound(lower)?, bound(upper)?);
    if !(lower.is_finite() && upper.is_finite() && lower < upper) {
        return Err(format!(
            "{key}={raw} must satisfy lower < upper with finite bounds, got [{lower}, {upper}]"
        ));
    }
    Ok((lower, upper))
}

/// The `domain=` of a B-spline smooth of `dim` variables: the interval on which its basis is built,
/// in place of the range of the data. The outer knots sit at its ends, so all samples from that
/// interval have the same basis and penalty.
///
/// A smooth of one variable takes `domain=[lower, upper]`, a tensor product one interval for each
/// margin, or `none` to keep the range (`domain=[[0, 1], none]`). The conditions at the ends are
/// `bc=`.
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
        format!(
            "domain={raw} on a {dim}-margin tensor smooth needs one [lower, upper] interval \
             (or none) per margin, got {got} entries; e.g. domain=[[0, 1], none]"
        )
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

/// The data of a fit must lie within `domain=`: outside it the basis only goes on as a line, and
/// the penalty doesn't reach. A prediction may go outside, along that line, as it may for any
/// smooth.
fn check_data_inside_domain(
    domain: (f64, f64),
    data_range: (f64, f64),
    column: &str,
) -> Result<(), String> {
    if data_range.0 < domain.0 || data_range.1 > domain.1 {
        return Err(format!(
            "domain=[{}, {}] does not contain the data: column '{column}' spans [{}, {}]. \
             Fitted rows must lie inside the declared domain; widen domain= or drop the \
             rows outside it (prediction outside the domain extrapolates linearly)",
            domain.0, domain.1, data_range.0, data_range.1
        ));
    }
    Ok(())
}

/// Move the end value-knots of a cubic regression spline to a declared domain.
/// The interior knots stay at the data quantiles; the data-inside-domain check
/// has already guaranteed `domain.0 <= knots[0]` and `knots[k-1] <= domain.1`.
fn widen_cr_knots_to_domain(knots: &mut Array1<f64>, domain: Option<(f64, f64)>) {
    if let Some((lower, upper)) = domain {
        let last = knots.len() - 1;
        knots[0] = lower;
        knots[last] = upper;
    }
}

/// B-spline knots at quantiles, at most one for each distinct value of `data` between its extremes.
/// With a domain the outer ones are at its ends. Without one they are placed when the basis is
/// built.
fn quantile_bspline_knotspec(
    names: &str,
    data: ArrayView1<'_, f64>,
    requested: usize,
    degree: usize,
    domain: Option<(f64, f64)>,
    notes: &mut dyn FitNoteSink,
) -> Result<BSplineKnotSpec, String> {
    use crate::basis::{BSplineKnotPlacement, clamped_knot_vector_from_internal_positions};
    let knots = crate::basis::generate_full_knot_vector_quantile(data, requested, degree)
        .map_err(|e| e.to_string())?;
    let interior = knots.slice(ndarray::s![degree + 1..knots.len() - degree - 1]);
    let num_internal_knots = interior.len();
    if num_internal_knots < requested {
        notes.advise(format!(
            "Smooth '{names}': knot_placement=quantile has at most one internal knot for each \
             distinct value of the covariate between its extremes. That makes \
             {num_internal_knots}, not the {requested} asked for."
        ));
    }
    let Some(domain) = domain else {
        return Ok(BSplineKnotSpec::Automatic {
            num_internal_knots,
            placement: BSplineKnotPlacement::Quantile,
            adaptive: false,
        });
    };
    clamped_knot_vector_from_internal_positions(domain, &interior.to_vec(), degree)
        .map(BSplineKnotSpec::Provided)
        .map_err(|e| e.to_string())
}

/// The smoothness of a Matern kernel, as a fraction or a decimal: one of the
/// half-integers with a closed-form kernel, all of which `f64` represents exactly.
pub(crate) fn parse_matern_nu(raw: &str) -> Result<MaternNu, String> {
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
        format!(
            "unsupported Matern nu '{raw}'; supported half-integer values are 1/2, 3/2, 5/2, 7/2, \
             and 9/2"
        )
    })
}

#[cfg(test)]
mod tests;
