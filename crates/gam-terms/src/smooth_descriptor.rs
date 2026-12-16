//! A smooth given as data, `{"Duchon": {"centers": 12}}`, instead of in a formula.
//!
//! In a fit it only writes the options of its formula term, so the formula builder is the one
//! place that gives them a meaning. Outside a fit it is a [`FixedBasis`].

use std::collections::BTreeMap;

use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};

use crate::basis::{
    BasisError, CenterStrategy, FixedBasis, FixedDuchonBasis, SphereMethod, SphereWahbaKernel,
    SphericalSplineBasisSpec, SphericalSplineIdentifiability,
};
use crate::inference::formula_dsl::{ParsedTerm, SmoothKind};
use crate::term_builder::{
    DEFAULT_BSPLINE_DEGREE, DEFAULT_MATERN_NU, DEFAULT_PENALTY_ORDER, parse_matern_nu,
    resolve_spline_penalty_order,
};

/// The settings of the formula terms that smooth `columns`.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SmoothOverride {
    /// The columns in the order in which the term names them.
    pub columns: Vec<String>,
    pub smooth: SmoothDescriptor,
}

/// A field that is `None` is left to the formula's default.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub enum SmoothDescriptor {
    BSpline(BSpline),
    TensorBSpline(TensorBSpline),
    Duchon(Duchon),
    Matern(Matern),
    MeasureJet(MeasureJet),
    Pca(Pca),
    Sphere(Sphere),
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct BSpline {
    pub knots: Option<Knots>,
    pub degree: Option<usize>,
    pub penalty_order: Option<usize>,
    /// The length of the circle, for a closed spline.
    pub period: Option<f64>,
    /// Where the circle starts.
    pub origin: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TensorBSpline {
    pub marginals: Vec<BSpline>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Duchon {
    pub centers: Option<Centers>,
    /// Polynomials of degree below `m` have no penalty.
    pub m: Option<usize>,
    pub length_scale: Option<f64>,
    pub periods: Option<Vec<Option<f64>>>,
    pub power: Option<f64>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Matern {
    pub centers: Option<Centers>,
    pub nu: Option<f64>,
    pub length_scale: Option<f64>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct MeasureJet {
    pub centers: Option<Centers>,
    pub s: Option<f64>,
    pub alpha: Option<f64>,
    pub scales: Option<usize>,
    pub length_scale: Option<f64>,
    pub learn_length_scale: Option<bool>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Pca {
    /// One row per column of the data, one column per component.
    pub basis: Vec<Vec<f64>>,
    #[serde(default)]
    pub centered: Option<bool>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Sphere {
    pub centers: Option<Centers>,
    /// The highest degree of the spherical harmonics, which have no centers.
    pub degree: Option<usize>,
    pub penalty_order: Option<usize>,
    pub radians: Option<bool>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(untagged, expecting = "expected a number of knots or a list of knots")]
pub enum Knots {
    /// Between the ends of an open spline, or around a closed one.
    Count(usize),
    /// The whole knot vector of an open spline, with the ends repeated `degree + 1` times.
    At(Vec<f64>),
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(
    untagged,
    expecting = "expected a number of centers or an array with one row per center"
)]
pub enum Centers {
    Count(usize),
    Line(Vec<f64>),
    At(Vec<Vec<f64>>),
}

/// `terms` with the settings of each smooth written into the terms on its columns.
pub fn apply(terms: &[ParsedTerm], smooths: &[SmoothOverride]) -> Result<Vec<ParsedTerm>, String> {
    let mut terms = terms.to_vec();
    for term in &mut terms {
        let ParsedTerm::Smooth {
            vars,
            kind,
            options,
            ..
        } = term
        else {
            continue;
        };
        for SmoothOverride { columns, smooth } in smooths {
            if columns == vars {
                smooth
                    .write_options(*kind, options)
                    .map_err(|reason| format!("the smooth of {}: {reason}", columns.join(", ")))?;
            }
        }
    }
    Ok(terms)
}

/// Refuses a smooth whose columns are not those of any smooth in `terms`.
pub fn check_columns(smooths: &[SmoothOverride], terms: &[&[ParsedTerm]]) -> Result<(), String> {
    let mut smoothed = Vec::new();
    for terms in terms {
        smoothed_columns(terms, &mut smoothed);
    }
    for (index, SmoothOverride { columns, .. }) in smooths.iter().enumerate() {
        let name = columns.join(", ");
        if smooths[..index].iter().any(|other| other.columns == *columns) {
            return Err(format!("smooths has two entries for {name}"));
        }
        if smoothed.contains(&columns.as_slice()) {
            continue;
        }
        let present: Vec<String> = smoothed
            .iter()
            .map(|columns| format!("({})", columns.join(", ")))
            .collect();
        return Err(format!(
            "smooths has an entry for ({name}), but no smooth of the formula has exactly these \
             columns in this order; it has {}",
            if present.is_empty() {
                "no smooths".to_string()
            } else {
                present.join(", ")
            }
        ));
    }
    Ok(())
}

fn smoothed_columns<'a>(terms: &'a [ParsedTerm], out: &mut Vec<&'a [String]>) {
    for term in terms {
        if let ParsedTerm::Smooth { vars, .. } = term {
            out.push(vars);
        } else if let ParsedTerm::SlopeSurface { terms, .. } = term {
            smoothed_columns(terms, out);
        }
    }
}

/// The options of a formula term, as their text.
#[derive(Default)]
struct Options(Vec<(&'static str, String)>);

impl Options {
    fn set(mut self, key: &'static str, value: Option<impl ToString>) -> Self {
        self.0.extend(value.map(|value| (key, value.to_string())));
        self
    }
}

fn list(entries: impl IntoIterator<Item = String>) -> String {
    let entries: Vec<String> = entries.into_iter().collect();
    format!("[{}]", entries.join(", "))
}

fn numbers(values: &[f64]) -> String {
    list(values.iter().map(f64::to_string))
}

fn rows(rows: &[Vec<f64>]) -> String {
    list(rows.iter().map(|row| numbers(row)))
}

/// One entry for each axis, or nothing if no axis has one.
fn per_axis<T: ToString>(entries: impl IntoIterator<Item = Option<T>>) -> Option<String> {
    let entries: Vec<Option<T>> = entries.into_iter().collect();
    entries.iter().any(Option::is_some).then(|| {
        let text = |entry: Option<T>| entry.map_or("none".to_string(), |entry| entry.to_string());
        list(entries.into_iter().map(text))
    })
}

/// The options that give a term its size; a term has at most one of them.
const SIZES: [&str; 3] = ["k", "knots", "centers"];

impl SmoothDescriptor {
    /// Sets this smooth in the options of a formula term of the given kind.
    pub fn write_options(
        &self,
        kind: SmoothKind,
        options: &mut BTreeMap<String, String>,
    ) -> Result<(), String> {
        let (types, own) = self.options()?;
        let tensor_term = !matches!(kind, SmoothKind::S);
        if tensor_term != matches!(self, Self::TensorBSpline(_)) {
            return Err(format!(
                "a {} does not fit this term; TensorBSpline is the smooth of te(), ti() and t2() \
                 terms, and of no others",
                self.name()
            ));
        }
        if !tensor_term {
            let given = options
                .entry("bs".to_string())
                .or_insert_with(|| types[0].to_string());
            if !types.iter().any(|name| given.eq_ignore_ascii_case(name)) {
                return Err(format!(
                    "a {} has bs={}, but the formula asks for bs={given}",
                    self.name(),
                    types[0]
                ));
            }
        }
        for (key, value) in own.0 {
            let rivals = if SIZES.contains(&key) { &SIZES[..] } else { &[key] };
            if let Some(given) = rivals.iter().find(|rival| options.contains_key(**rival)) {
                return Err(format!(
                    "the formula already sets `{given}`, so the smooth cannot set `{key}`"
                ));
            }
            options.insert(key.to_string(), value);
        }
        Ok(())
    }

    fn name(&self) -> &'static str {
        match self {
            Self::BSpline(_) => "BSpline",
            Self::TensorBSpline(_) => "TensorBSpline",
            Self::Duchon(_) => "Duchon",
            Self::Matern(_) => "Matern",
            Self::MeasureJet(_) => "MeasureJet",
            Self::Pca(_) => "Pca",
            Self::Sphere(_) => "Sphere",
        }
    }

    /// The names that `bs=` can have for this smooth, its own first, and the other options.
    fn options(&self) -> Result<(&'static [&'static str], Options), String> {
        let options = Options::default();
        let written: (&'static [&'static str], Options) = match self {
            Self::BSpline(spline) => {
                let options = options
                    .set("degree", spline.degree)
                    .set("penalty_order", spline.penalty_order)
                    .set("period", spline.period)
                    .set("origin", spline.origin);
                match (&spline.knots, spline.period) {
                    (Some(Knots::At(knots)), None) => {
                        let (interior, ends) = spline.interior_knots(knots)?;
                        let options = options
                            .set("knots", Some(numbers(interior)))
                            .set("domain", Some(numbers(&ends)));
                        (&["ps", "bspline"], options)
                    }
                    (None | Some(Knots::Count(_)), None) => {
                        let count = spline.count("a spline")?;
                        (&["ps", "bspline"], options.set("knots", count))
                    }
                    (_, Some(_)) => (&["cyclic"], options.set("k", spline.count("a closed spline")?)),
                }
            }
            Self::TensorBSpline(TensorBSpline { marginals }) => {
                let sizes = marginals.iter().map(|margin| {
                    let count = margin.count("an axis of a tensor product")?;
                    Ok(count.map(|count| match margin.period {
                        Some(_) => count,
                        None => count + margin.degree() + 1,
                    }))
                });
                let sizes = sizes.collect::<Result<Vec<_>, String>>()?;
                let types = marginals.iter().map(|margin| match margin.period {
                    Some(_) => "cyclic".to_string(),
                    None => "ps".to_string(),
                });
                let options = options
                    .set("bs", Some(list(types)))
                    .set("k", per_axis(sizes))
                    .set("degree", per_axis(marginals.iter().map(|axis| axis.degree)))
                    .set(
                        "penalty_order",
                        per_axis(marginals.iter().map(|axis| axis.penalty_order)),
                    )
                    .set("period", per_axis(marginals.iter().map(|axis| axis.period)))
                    .set("origin", per_axis(marginals.iter().map(|axis| axis.origin)));
                (&[], options)
            }
            Self::Duchon(duchon) => {
                let order = match duchon.m {
                    Some(0) => return Err("the order m starts at 1".to_string()),
                    m => m.map(|m| m - 1),
                };
                let options = options
                    .set("centers", duchon.centers.as_ref())
                    .set("order", order)
                    .set("length_scale", duchon.length_scale)
                    .set("power", duchon.power)
                    .set("period", per_axis(duchon.periods.iter().flatten().copied()));
                (&["duchon", "ds"], options)
            }
            Self::Matern(matern) => {
                let options = options
                    .set("centers", matern.centers.as_ref())
                    .set("nu", matern.nu)
                    .set("length_scale", matern.length_scale);
                (&["matern"], options)
            }
            Self::MeasureJet(jet) => {
                let options = options
                    .set("centers", jet.centers.as_ref())
                    .set("s", jet.s)
                    .set("alpha", jet.alpha)
                    .set("scales", jet.scales)
                    .set("length_scale", jet.length_scale)
                    .set("learn_length_scale", jet.learn_length_scale);
                (&["mjs"], options)
            }
            Self::Pca(pca) => {
                let options = options
                    .set("basis", Some(rows(&pca.basis)))
                    .set("centered", pca.centered);
                (&["pca"], options)
            }
            Self::Sphere(sphere) => {
                sphere.check()?;
                let options = options
                    .set("centers", sphere.centers.as_ref())
                    .set("degree", sphere.degree)
                    .set("penalty_order", sphere.penalty_order)
                    .set("radians", sphere.radians);
                (&["sphere", "s2", "sos"], options)
            }
        };
        Ok(written)
    }

    /// The basis outside a fit, where there are no data to place knots or centers on.
    pub fn fixed(&self) -> Result<FixedBasis, BasisError> {
        match self {
            Self::BSpline(spline) => spline.fixed(),
            Self::TensorBSpline(TensorBSpline { marginals }) => {
                if marginals.is_empty() {
                    crate::bail_invalid_basis!("a tensor product needs at least one axis");
                }
                let margins = marginals.iter().map(BSpline::fixed).collect::<Result<_, _>>()?;
                Ok(FixedBasis::Tensor(margins))
            }
            Self::Duchon(duchon) => {
                let centers = given_centers(duchon.centers.as_ref())?;
                let open;
                let periods = match &duchon.periods {
                    Some(periods) => periods,
                    None => {
                        open = vec![None; centers.ncols()];
                        &open
                    }
                };
                FixedDuchonBasis::new(
                    centers.view(),
                    duchon.m.unwrap_or(2),
                    periods,
                    duchon.length_scale,
                    duchon.power,
                )
                .map(FixedBasis::Duchon)
            }
            Self::Matern(matern) => {
                let nu = match matern.nu {
                    Some(nu) => parse_matern_nu(&nu.to_string()).map_err(BasisError::InvalidInput)?,
                    None => DEFAULT_MATERN_NU,
                };
                let Some(length_scale) = matern.length_scale else {
                    crate::bail_invalid_basis!(
                        "only a fit can choose the length_scale; give the basis one"
                    );
                };
                FixedBasis::matern(given_centers(matern.centers.as_ref())?, nu, length_scale)
            }
            Self::Sphere(sphere) => {
                sphere.check().map_err(BasisError::InvalidInput)?;
                let (method, centers) = match sphere.degree {
                    Some(_) => (SphereMethod::Harmonic, Array2::zeros((0, 2))),
                    None => (SphereMethod::Wahba, given_centers(sphere.centers.as_ref())?),
                };
                FixedBasis::sphere(SphericalSplineBasisSpec {
                    center_strategy: CenterStrategy::UserProvided(centers),
                    penalty_order: sphere.penalty_order.unwrap_or(DEFAULT_PENALTY_ORDER),
                    double_penalty: false,
                    radians: sphere.radians.unwrap_or(false),
                    method,
                    max_degree: sphere.degree,
                    wahba_kernel: SphereWahbaKernel::Sobolev,
                    identifiability: SphericalSplineIdentifiability::CenterSumToZero,
                    adaptive_degree: false,
                })
            }
            Self::MeasureJet(_) | Self::Pca(_) => crate::bail_invalid_basis!(
                "a {} basis depends on the data, so it exists only in a fit",
                self.name()
            ),
        }
    }
}

impl BSpline {
    fn degree(&self) -> usize {
        self.degree.unwrap_or(DEFAULT_BSPLINE_DEGREE)
    }

    fn count(&self, what: &str) -> Result<Option<usize>, String> {
        match &self.knots {
            None => Ok(None),
            Some(Knots::Count(count)) => Ok(Some(*count)),
            Some(Knots::At(_)) => Err(format!("{what} takes a number of knots, not a list")),
        }
    }

    /// The knots between the ends of a knot vector, and its two ends.
    fn interior_knots<'a>(&self, knots: &'a [f64]) -> Result<(&'a [f64], [f64; 2]), String> {
        let repeats = self.degree() + 1;
        let ends = knots.split_at_checked(repeats).and_then(|(start, rest)| {
            let (interior, end) = rest.split_at_checked(rest.len().checked_sub(repeats)?)?;
            let same = |knots: &[f64]| knots.iter().all(|knot| *knot == knots[0]);
            (same(start) && same(end)).then_some((interior, [start[0], end[0]]))
        });
        ends.ok_or_else(|| {
            format!(
                "a list of knots is the whole knot vector: at a degree of {}, it starts and ends \
                 with {repeats} equal knots",
                self.degree()
            )
        })
    }

    fn fixed(&self) -> Result<FixedBasis, BasisError> {
        let degree = self.degree();
        let penalty_order = resolve_spline_penalty_order(self.penalty_order, degree, None)
            .map_err(BasisError::InvalidInput)?;
        match (&self.knots, self.period) {
            (Some(Knots::At(knots)), None) => {
                FixedBasis::bspline(Array1::from(knots.clone()), degree, penalty_order)
            }
            (Some(Knots::Count(functions)), Some(period)) => match self.origin {
                Some(start) => FixedBasis::closed_bspline(
                    (start, start + period),
                    *functions,
                    degree,
                    penalty_order,
                ),
                None => crate::bail_invalid_basis!(
                    "a fit starts the circle of a closed spline at the smallest value of its data; \
                     outside a fit it needs its origin"
                ),
            },
            (_, Some(_)) => crate::bail_invalid_basis!(
                "a closed spline has evenly spaced knots; outside a fit it needs their number"
            ),
            (_, None) => crate::bail_invalid_basis!(
                "only a fit can place knots on the data; give the spline its whole knot vector, or \
                 a period and an origin"
            ),
        }
    }
}

impl Sphere {
    fn check(&self) -> Result<(), String> {
        if self.degree.is_some() && self.centers.is_some() {
            return Err("spherical harmonics up to a degree have no centers; give one of them".into());
        }
        Ok(())
    }
}

impl std::fmt::Display for Centers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Count(count) => write!(f, "{count}"),
            Self::Line(centers) => f.write_str(&list(centers.iter().map(|x| numbers(&[*x])))),
            Self::At(centers) => f.write_str(&rows(centers)),
        }
    }
}

fn given_centers(centers: Option<&Centers>) -> Result<Array2<f64>, BasisError> {
    match centers {
        None | Some(Centers::Count(_)) => crate::bail_invalid_basis!(
            "only a fit can place centers on the data; give the basis an array with one row per \
             center"
        ),
        Some(Centers::Line(centers)) => Ok(Array2::from_shape_fn((centers.len(), 1), |(i, _)| {
            centers[i]
        })),
        Some(Centers::At(centers)) => matrix(centers).map_err(BasisError::InvalidInput),
    }
}

/// The matrix with these rows.
pub(crate) fn matrix(rows: &[Vec<f64>]) -> Result<Array2<f64>, String> {
    let columns = rows.first().map_or(0, Vec::len);
    if columns == 0 || rows.iter().any(|row| row.len() != columns) {
        return Err("expected an array with rows of one length".to_string());
    }
    Ok(Array2::from_shape_fn((rows.len(), columns), |(i, j)| rows[i][j]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::formula_dsl::parse_formula;
    use crate::smooth::SmoothBasisSpec;
    use crate::term_builder::build_termspec;
    use gam_data::{ColumnKindTag, DataSchema, EncodedDataset, SchemaColumn};
    use serde_json::{Value, json};

    fn smooth(columns: &[&str], smooth: Value) -> SmoothOverride {
        serde_json::from_value(json!({"columns": columns, "smooth": smooth})).expect("a smooth")
    }

    fn terms(formula: &str) -> Vec<ParsedTerm> {
        parse_formula(formula).expect("a formula").terms
    }

    fn options(terms: &[ParsedTerm]) -> Vec<BTreeMap<String, String>> {
        let options = terms.iter().filter_map(|term| match term {
            ParsedTerm::Smooth { options, .. } => Some(options.clone()),
            _ => None,
        });
        options.collect()
    }

    #[test]
    fn a_smooth_is_the_term_with_its_options_written_out() {
        let cases = [
            ("s(x)", json!({"BSpline": {}}), "s(x, bs=ps)"),
            (
                "s(x, bs=ps, shape=convex)",
                json!({"BSpline": {"knots": 7, "degree": 4, "penalty_order": 3}}),
                "s(x, bs=ps, shape=convex, knots=7, degree=4, penalty_order=3)",
            ),
            (
                "s(x)",
                json!({"BSpline": {"knots": [0, 0, 0, 0.25, 0.5, 2, 2, 2], "degree": 2}}),
                "s(x, bs=ps, degree=2, knots=[0.25, 0.5], domain=[0, 2])",
            ),
            (
                "cyclic(x)",
                json!({"BSpline": {"knots": 9, "period": 6.5, "origin": -1.0}}),
                "s(x, bs=cyclic, k=9, period=6.5, origin=-1)",
            ),
            (
                "te(z, x, double_penalty=false)",
                json!({"TensorBSpline": {"marginals": [
                    {"knots": 3, "degree": 2},
                    {"knots": 8, "period": 1.0, "penalty_order": 1}
                ]}}),
                "te(z, x, double_penalty=false, bs=[ps, cyclic], k=[6, 8], degree=[2, none], \
                 penalty_order=[none, 1], period=[none, 1])",
            ),
            (
                "te(z, x)",
                json!({"TensorBSpline": {"marginals": [{}, {"knots": 5}]}}),
                "te(z, x, bs=[ps, ps], k=[none, 9])",
            ),
            (
                "duchon(x, z)",
                json!({"Duchon": {"centers": 12, "m": 3, "power": 0.5, "periods": [6.5, null]}}),
                "duchon(x, z, centers=12, order=2, power=0.5, period=[6.5, none])",
            ),
            (
                "s(x)",
                json!({"Duchon": {"centers": [0.0, 0.5, 1.5]}}),
                "s(x, bs=duchon, centers=[[0], [0.5], [1.5]])",
            ),
            (
                "s(x, z)",
                json!({"Matern": {"centers": [[0, 1], [2, 3]], "nu": 1.5, "length_scale": 0.25}}),
                "s(x, z, bs=matern, centers=[[0, 1], [2, 3]], nu=1.5, length_scale=0.25)",
            ),
            (
                "mjs(x, z)",
                json!({"MeasureJet": {"s": 1.25, "alpha": 0, "learn_length_scale": false}}),
                "mjs(x, z, s=1.25, alpha=0, learn_length_scale=false)",
            ),
            (
                "pca(x, z)",
                json!({"Pca": {"basis": [[1], [-1]], "centered": false}}),
                "pca(x, z, basis=[[1], [-1]], centered=false)",
            ),
            (
                "sphere(x, z)",
                json!({"Sphere": {"degree": 4, "radians": true}}),
                "sphere(x, z, degree=4, radians=true)",
            ),
        ];
        for (term, settings, written) in cases {
            let term = terms(&format!("y ~ {term}"));
            let ParsedTerm::Smooth { vars, .. } = &term[0] else {
                panic!("{written} is a smooth");
            };
            let columns: Vec<&str> = vars.iter().map(String::as_str).collect();
            let smooths = [smooth(&columns, settings)];
            check_columns(&smooths, &[&term]).expect("the term has these columns");
            let applied = apply(&term, &smooths).expect(written);
            assert_eq!(options(&applied), options(&terms(&format!("y ~ {written}"))));
        }
    }

    #[test]
    fn a_smooth_that_does_not_fit_its_term_is_refused() {
        let cases = [
            ("te(x, z)", json!({"Duchon": {}}), "does not fit this term"),
            ("s(x, z)", json!({"TensorBSpline": {"marginals": [{}, {}]}}), "te(), ti() and t2()"),
            ("matern(x, z)", json!({"Duchon": {}}), "asks for bs=matern"),
            ("s(x, z, k=5)", json!({"BSpline": {"knots": 4, "period": 1}}), "sets `k`"),
            ("s(x, z, k=5)", json!({"Matern": {"centers": [[0, 1]]}}), "cannot set `centers`"),
            ("s(x, z)", json!({"BSpline": {"knots": [0, 0, 1, 1]}}), "the whole knot vector"),
            ("s(x, z)", json!({"BSpline": {"knots": [0, 1], "period": 1}}), "a number of knots"),
            ("s(x, z)", json!({"Duchon": {"m": 0}}), "starts at 1"),
            ("s(x, z)", json!({"Sphere": {"degree": 3, "centers": 9}}), "have no centers"),
        ];
        for (term, settings, reason) in cases {
            let error = apply(&terms(&format!("y ~ {term}")), &[smooth(&["x", "z"], settings)])
                .expect_err(reason);
            assert!(error.contains(reason), "{error}");
        }
    }

    #[test]
    fn a_smooth_goes_to_every_term_on_its_columns_and_to_one_at_least() {
        let formula = terms("y ~ s(x, by=g) + s(z) + s(x)");
        let spline = [smooth(&["x"], json!({"BSpline": {"degree": 2}}))];
        let degrees: Vec<Option<String>> = options(&apply(&formula, &spline).expect("two terms"))
            .iter()
            .map(|options| options.get("degree").cloned())
            .collect();
        assert_eq!(degrees, [Some("2".to_string()), None, Some("2".to_string())]);

        let other = terms("y ~ matern(z, x)");
        let matern = |columns: &[&str]| [smooth(columns, json!({"Matern": {}}))];
        check_columns(&matern(&["z", "x"]), &[&formula, &other]).expect("in the second formula");
        let error = check_columns(&matern(&["x", "z"]), &[&formula, &other]).expect_err("swapped");
        assert!(error.contains("(x, z)") && error.contains("(z, x)"), "{error}");
        let twice = [spline[0].clone(), spline[0].clone()];
        assert!(check_columns(&twice, &[&formula]).is_err());
    }

    fn table() -> EncodedDataset {
        let headers = ["y", "x", "z"].map(String::from).to_vec();
        let values = Array2::from_shape_fn((60, 3), |(i, j)| {
            ((i * (j + 1)) as f64 * 0.7).sin() * 0.5 + 0.5 + j as f64
        });
        let columns = headers.iter().map(|name| SchemaColumn {
            name: name.clone(),
            kind: ColumnKindTag::Continuous,
            levels: vec![],
        });
        EncodedDataset {
            schema: DataSchema { columns: columns.collect() },
            column_kinds: vec![ColumnKindTag::Continuous; headers.len()],
            headers,
            values,
        }
    }

    fn built(term: &str, settings: Value) -> Result<SmoothBasisSpec, String> {
        let data = table();
        let columns: &[&str] = if term.contains(',') { &["x", "z"] } else { &["x"] };
        let terms = apply(&terms(&format!("y ~ {term}")), &[smooth(columns, settings)])?;
        let mut spec = build_termspec(&terms, &data, &data.column_map(), &mut Vec::new())
            .map_err(|error| error.to_string())?;
        Ok(spec.smooth_terms.remove(0).basis)
    }

    #[test]
    fn given_centers_are_the_centers_of_the_fit() {
        let centers = json!([[1.0, 2.5], [1.25, 2.0], [1.5, 3.0], [1.75, 2.75], [2.0, 2.25]]);
        let expected = Array2::from_shape_fn((5, 2), |(i, j)| {
            centers[i][j].as_f64().expect("a number")
        });
        let cases = [
            ("s(x, z)", "Duchon", json!({})),
            ("duchon(x, z, order=0)", "Duchon", json!({})),
            ("s(x, z)", "Matern", json!({"nu": 2.5})),
            ("mjs(x, z)", "MeasureJet", json!({})),
            ("sphere(x, z)", "Sphere", json!({"penalty_order": 3})),
        ];
        for (term, name, mut settings) in cases {
            settings["centers"] = centers.clone();
            let basis = built(term, json!({name: settings})).expect(name);
            let strategy = match &basis {
                SmoothBasisSpec::Duchon { spec, .. } => &spec.center_strategy,
                SmoothBasisSpec::Matern { spec, .. } => &spec.center_strategy,
                SmoothBasisSpec::MeasureJet { spec, .. } => &spec.center_strategy,
                SmoothBasisSpec::Sphere { spec, .. } => &spec.center_strategy,
                other => panic!("{name} became {other:?}"),
            };
            let CenterStrategy::UserProvided(given) = strategy else {
                panic!("{name} has its centers from {strategy:?}");
            };
            assert_eq!(given, &expected, "{name}");
        }
        let short = built("s(x, z)", json!({"Matern": {"centers": [[1.0], [2.0]]}}));
        assert!(short.expect_err("one coordinate").contains("coordinates per center"));
    }

    #[test]
    fn a_projection_needs_one_row_for_each_column() {
        let basis = built("pca(x, z)", json!({"Pca": {"basis": [[1, 0, 2], [0, 1, 3]]}}));
        let SmoothBasisSpec::Pca { basis_matrix, pca_basis_path: None, .. } =
            basis.expect("a projection")
        else {
            panic!("a projection in memory");
        };
        assert_eq!(basis_matrix, ndarray::array![[1.0, 0.0, 2.0], [0.0, 1.0, 3.0]]);
        assert!(built("pca(x, z)", json!({"Pca": {"basis": [[1, 0]]}})).is_err());
    }

    fn fixed(settings: Value) -> Result<FixedBasis, BasisError> {
        smooth(&["x"], settings).smooth.fixed()
    }

    #[test]
    fn outside_a_fit_a_basis_needs_what_the_data_would_decide() {
        let refused = [
            (json!({"BSpline": {"knots": 5}}), "whole knot vector"),
            (json!({"BSpline": {"period": 1.0}}), "needs their number"),
            (json!({"BSpline": {"knots": 7, "period": 1.0}}), "needs its origin"),
            (json!({"TensorBSpline": {"marginals": [{"knots": 5}]}}), "whole knot vector"),
            (json!({"Duchon": {"centers": 5}}), "one row per center"),
            (json!({"Matern": {"centers": [0.0, 1.0]}}), "length_scale"),
            (json!({"Sphere": {}}), "one row per center"),
            (json!({"MeasureJet": {"centers": [[0.0, 1.0]]}}), "only in a fit"),
        ];
        for (settings, reason) in refused {
            let error = fixed(settings).err().expect(reason).to_string();
            assert!(error.contains(reason), "{error}");
        }
        let accepted = [
            (json!({"BSpline": {"knots": [0, 0, 0, 0, 0.5, 1, 1, 1, 1]}}), 5),
            (json!({"BSpline": {"knots": 7, "period": 1.0, "origin": 0.0}}), 7),
            (json!({"TensorBSpline": {"marginals": [
                {"knots": 7, "period": 1.0, "origin": 0.0}, {"knots": [0, 0, 1, 1], "degree": 1}
            ]}}), 14),
            (json!({"Duchon": {"centers": [0.0, 0.5, 1.0, 2.0]}}), 4),
            (json!({"Matern": {"centers": [[0, 1], [1, 0]], "length_scale": 1}}), 2),
            (json!({"Sphere": {"degree": 3}}), 15),
        ];
        for (settings, columns) in accepted {
            assert_eq!(fixed(settings).expect("a basis").columns(), columns);
        }
    }
}
