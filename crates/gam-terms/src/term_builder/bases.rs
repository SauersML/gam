//! The basis of every smooth of a formula, one builder per `bs=` name.
//!
//! A builder reads the options of its basis, refuses those the basis cannot honour,
//! and picks a size where the formula gives none. A size nobody chose is marked so,
//! and the fit may then refine it.

use super::periodicity::{declares_a_wrap, parse_wraps};
use super::*;
use crate::basis::{
    ConstantCurvatureBasisSpec, ConstantCurvatureIdentifiability, DuchonSpectralBasis,
    MaternBasisSpec, MaternIdentifiability, MeasureJetBasisSpec, MeasureJetIdentifiability,
    SPHERICAL_HARMONIC_MAX_DEGREE, SpatialIdentifiability, SphereMethod, SphereWahbaKernel,
    SphericalSplineBasisSpec, SphericalSplineIdentifiability, ThinPlateBasisSpec,
    auto_spatial_center_strategy, provisioned_spherical_harmonic_degree,
};
use crate::inference::formula_dsl::option_bool;
use crate::smooth::{
    TensorBSplineIdentifiability, TensorBSplinePenaltyDecomposition, TensorBSplineSpec,
};

// The options of each basis. Every one must change the basis or be refused, which
// `no_whitelisted_smooth_option_is_accepted_and_inert` checks.

pub(super) const FACTOR_SMOOTH_OPTION_KEYS: &[&str] =
    &["bs", "k", "knots", "knot_placement", "degree", "penalty_order", "double_penalty"];

pub(super) const CYCLIC_SMOOTH_OPTION_KEYS: &[&str] = &[
    "bs", "k", "degree", "penalty_order", "period", "origin", "double_penalty", "identifiability",
];

pub(super) const BSPLINE_SMOOTH_OPTION_KEYS: &[&str] = &[
    "bs", "k", "knots", "knot_placement", "degree", "penalty_order", "bc", "bc_left", "bc_right",
    "anchor", "anchor_left", "anchor_right", "periodic", "period", "origin", "domain",
    "double_penalty", "identifiability",
];

/// Those of [`BSPLINE_SMOOTH_OPTION_KEYS`] that place knots or set the ends of the axis.
const OPEN_SPLINE_OPTION_KEYS: &[&str] = &[
    "knots", "knot_placement", "bc", "bc_left", "bc_right", "anchor", "anchor_left",
    "anchor_right", "domain",
];

pub(super) const TENSOR_SMOOTH_OPTION_KEYS: &[&str] = &[
    "bs", "k", "knot_placement", "degree", "penalty_order", "double_penalty", "periodic",
    "period", "origin", "domain", "identifiability",
];

pub(super) const THINPLATE_SMOOTH_OPTION_KEYS: &[&str] =
    &["bs", "length_scale", "centers", "k", "double_penalty", "identifiability"];

pub(super) const SPHERE_SMOOTH_OPTION_KEYS: &[&str] = &[
    "bs", "centers", "k", "penalty_order", "double_penalty", "method", "radians", "max_degree",
    "lmax",
];

pub(super) const CURVATURE_SMOOTH_OPTION_KEYS: &[&str] =
    &["bs", "centers", "k", "kappa", "length_scale"];

pub(super) const MEASURE_JET_SMOOTH_OPTION_KEYS: &[&str] = &[
    "bs", "centers", "k", "s", "alpha", "scales", "length_scale", "double_penalty", "multiscale",
    "learn_length_scale",
];

pub(super) const MATERN_SMOOTH_OPTION_KEYS: &[&str] = &[
    "bs", "nu", "length_scale", "centers", "k", "include_intercept", "identifiability",
    "scale_dims",
];

pub(super) const DUCHON_SMOOTH_OPTION_KEYS: &[&str] = &[
    "bs", "length_scale", "centers", "k", "rank", "power", "order", "identifiability",
    "periodic", "period", "scale_dims",
];

const PCA_SMOOTH_OPTION_KEYS: &[&str] = &["bs", "basis", "centered"];

/// The degrees at which `lmax=` may cut off the series of a Sobolev kernel.
const SPHERE_TRUNCATION_LMAX_RANGE: std::ops::RangeInclusive<usize> = 5..=200;

/// The basis of a smooth: the one `bs=` names, else a P-spline of one variable and a
/// thin plate of several.
pub(super) fn smooth_basis_name(
    kind: SmoothKind,
    n_cols: usize,
    options: &BTreeMap<String, String>,
) -> String {
    match options.get("bs") {
        // The `bs=` of a tensor product names the bases of its margins.
        _ if !matches!(kind, SmoothKind::S) => "tensor".to_string(),
        Some(basis) => basis.to_ascii_lowercase(),
        None if n_cols == 1 => "ps".to_string(),
        // No radial kernel wraps, so the axis that does becomes a cyclic margin.
        None if declares_a_wrap(options) => "tensor".to_string(),
        None => "tps".to_string(),
    }
}

pub(crate) fn build_smooth_basis(
    kind: SmoothKind,
    vars: &[String],
    cols: &[usize],
    options: &BTreeMap<String, String>,
    ds: &Dataset,
    default_size: DefaultSize,
    notes: &mut dyn FitNoteSink,
) -> Result<SmoothBasisSpec, String> {
    crate::removed_spellings::reject_removed_smooth_spellings("s", options)?;
    let smooth = Smooth { kind, vars, cols, options, ds, default_size };
    if let Some(centers) = options.get("centers").filter(|raw| option_list(raw).is_some()) {
        return smooth.with_centers_at(parse_number_rows("centers", centers)?, notes);
    }
    let basis = smooth_basis_name(kind, cols.len(), options);
    smooth.refuse_constant_coordinates(basis == "sphere")?;
    match basis.as_str() {
        "fs" => smooth.factor_smooth("fs", FactorSmoothFlavour::Fs, notes),
        "sz" => smooth.factor_smooth("sz", FactorSmoothFlavour::Sz, notes),
        "ps" => smooth.open_spline(false, notes),
        "cr" => smooth.open_spline(true, notes),
        "cyclic" => smooth.cyclic_spline(),
        "tensor" => smooth.tensor_product(notes),
        "tps" => smooth.thin_plate(),
        "sphere" => smooth.sphere(),
        "curv" => smooth.constant_curvature(),
        "mjs" => smooth.measure_jet(),
        "matern" => smooth.matern(),
        "duchon" => smooth.duchon(),
        "pca" => smooth.pca(),
        "auto" => Err(TermBuilderError::incompatible_config(
            "bs=auto is the term that select_topology fills with each candidate; a fit needs a \
             smooth type",
        )
        .to_string()),
        other => Err(TermBuilderError::unsupported_feature(format!(
            "unsupported smooth type '{other}'; bs= takes ps, cr, cyclic, tps, matern, duchon, \
             sphere, curv, mjs, pca, fs, sz or re"
        ))
        .to_string()),
    }
}

/// A smooth as the formula writes it, on the data it is fitted to.
struct Smooth<'a> {
    kind: SmoothKind,
    vars: &'a [String],
    cols: &'a [usize],
    options: &'a BTreeMap<String, String>,
    ds: &'a Dataset,
    default_size: DefaultSize,
}

/// The size of an open spline and the derivative its penalty takes.
struct SplineSize {
    internal_knots: usize,
    degree: usize,
    penalty_order: usize,
    /// Nobody chose the size.
    inferred: bool,
}

impl Smooth<'_> {
    fn dim(&self) -> usize {
        self.cols.len()
    }

    fn names(&self) -> String {
        self.vars.join(", ")
    }

    fn column(&self, col: usize) -> ArrayView1<'_, f64> {
        self.ds.values.column(col)
    }

    fn only_column(&self) -> Result<usize, String> {
        match self.cols {
            &[col] => Ok(col),
            _ => Err(TermBuilderError::incompatible_config(format!(
                "a spline of one variable cannot take ({}); use te() for a tensor product",
                self.names()
            ))
            .to_string()),
        }
    }

    /// A default number of centers, under the cap of a secondary predictor.
    fn capped(&self, centers: usize) -> usize {
        self.default_size.center_cap.map_or(centers, |cap| centers.min(cap))
    }

    fn double_penalty(&self) -> Result<bool, String> {
        Ok(option_bool(self.options, "double_penalty")?.unwrap_or(true))
    }

    /// A smooth of coordinates that never move could only fit the mean. One that
    /// stands still leaves a smooth of the others, except on the sphere, where the
    /// points of one parallel or meridian do not say how the function leaves it.
    fn refuse_constant_coordinates(&self, each_must_vary: bool) -> Result<(), String> {
        let constant = |col: usize| {
            let mut cells = self.column(col).into_iter().map(|&v| gam_data::canonical_level_bits(v));
            cells.next().is_none_or(|first| cells.all(|cell| cell == first))
        };
        let coordinates: Vec<(&str, usize)> = self
            .vars
            .iter()
            .map(String::as_str)
            .zip(self.cols.iter().copied())
            .filter(|(_, col)| {
                !matches!(self.ds.column_kinds.get(*col), Some(ColumnKindTag::Categorical))
            })
            .collect();
        let still: Vec<&str> = coordinates
            .iter()
            .filter(|(_, col)| constant(*col))
            .map(|(var, _)| *var)
            .collect();
        if still.is_empty() || (still.len() < coordinates.len() && !each_must_vary) {
            return Ok(());
        }
        Err(TermBuilderError::degenerate_data(format!(
            "'{}' is constant (only one unique value in the training data), so {}; drop the term \
             or check the data",
            still.join("', '"),
            if each_must_vary {
                "the sphere smooth is degenerate: it needs both latitude and longitude to vary"
            } else {
                "the smooth is degenerate and could only fit the mean of the response"
            }
        ))
        .to_string())
    }

    /// An open spline of `x`: the size the formula gives, or a default of at most
    /// `widest` functions that `support` distinct values can identify.
    fn spline_size(
        &self,
        x: ArrayView1<'_, f64>,
        widest: usize,
        support: usize,
    ) -> Result<SplineSize, String> {
        let requested = option_usize(self.options, "degree")?.unwrap_or(DEFAULT_BSPLINE_DEGREE);
        let default = provisioned_internal_knots_for_column(x)
            .min(widest.saturating_sub(requested).saturating_sub(1).max(1));
        let (mut internal_knots, inferred, mut degree) =
            parse_ps_internal_knots(self.options, requested, default)?;
        let mut reduction =
            DegreeReduction::BasisDimension { requested, k: internal_knots + degree + 1 };
        if inferred && support >= 2 {
            reduction = DegreeReduction::DataSupport { requested, unique: support };
            (internal_knots, degree) =
                support_capped_bspline_dimension(internal_knots, degree, support);
        }
        let penalty_order = resolve_spline_penalty_order(
            parse_penalty_order(self.options)?,
            degree,
            Some(reduction),
        )?;
        Ok(SplineSize { internal_knots, degree, penalty_order, inferred })
    }

    /// One curve per level of a factor, each on the same B-spline of the other
    /// variable. That spline is never a cubic regression spline: its curvature is zero
    /// at both ends, which biases a curve that bends there at every sample size (#1605).
    fn factor_smooth(
        &self,
        name: &str,
        flavour: FactorSmoothFlavour,
        notes: &mut dyn FitNoteSink,
    ) -> Result<SmoothBasisSpec, String> {
        validate_known_options(name, self.options, FACTOR_SMOOTH_OPTION_KEYS)?;
        let &[first, second] = self.cols else {
            return Err(format!("bs={name} takes one numeric variable and one factor"));
        };
        let (continuous, factor) =
            factor_smooth_operands([first, second], self.ds).ok_or_else(|| {
                format!("bs={name} needs a factor, and neither of ({}) is one", self.names())
            })?;
        let (col, group_col) = (self.cols[continuous], self.cols[factor]);
        let x = self.column(col);
        // Each curve is fitted to the rows of its own level.
        let support = min_per_group_unique_count(x, self.column(group_col));
        let size = self.spline_size(x, FACTOR_SMOOTH_PROVISIONED_BASIS_DIM, support)?;
        let knotspec = resolve_nonperiodic_bspline_knotspec(
            self.options,
            &self.names(),
            x,
            col_minmax(x)?,
            None,
            size.degree,
            size.internal_knots,
            false,
            notes,
        )?;
        Ok(SmoothBasisSpec::FactorSmooth {
            spec: FactorSmoothSpec {
                feature_col: col,
                group_col,
                marginal: BSplineBasisSpec {
                    degree: size.degree,
                    penalty_order: size.penalty_order,
                    knotspec,
                    double_penalty: self.double_penalty()?,
                    identifiability: BSplineIdentifiability::None,
                    boundary: OneDimensionalBoundary::Open,
                    boundary_conditions: Default::default(),
                },
                flavour,
                group_frozen_levels: None,
                adaptive: size.inferred,
            },
        })
    }

    /// `s(x)`: a B-spline, or a cubic regression spline for `bs=cr`.
    fn open_spline(
        &self,
        cubic_regression: bool,
        notes: &mut dyn FitNoteSink,
    ) -> Result<SmoothBasisSpec, String> {
        validate_known_options("s", self.options, BSPLINE_SMOOTH_OPTION_KEYS)?;
        let col = self.only_column()?;
        let x = self.column(col);
        let range = col_minmax(x)?;
        if let Some(wrap) = parse_wraps(self.options, self.vars, &[false])?.remove(0) {
            return self.wrapped_spline(col, wrap.declared(range.0, &self.vars[0])?);
        }
        let domain = parse_smooth_domain(self.options, 1)?[0];
        if let Some(domain) = domain {
            check_data_inside_domain(domain, range, &self.vars[0])?;
        }
        let boundary_conditions = parse_endpoint_conditions(self.options)?;
        let has_anchor = boundary_conditions.has_anchor();
        let identifiability = resolve_bspline_identifiability(
            self.options,
            // A pinned end sets the level, and the model then has no intercept.
            // Centring would force the curve through mean zero as well (#1867, #2297).
            if has_anchor { BSplineIdentifiability::None } else { Default::default() },
            BSplineIdentifiabilityContext {
                has_anchor,
                periodic: false,
                natural_cubic_regression: cubic_regression,
            },
        )?;
        let (degree, penalty_order, knotspec) = if cubic_regression {
            self.refuse_options_a_cubic_regression_spline_fixes()?;
            let knots = self.value_knots(x, range, domain, notes)?;
            let knotspec = BSplineKnotSpec::NaturalCubicRegression { knots };
            (CR_MARGIN_DEGREE, CR_MARGIN_PENALTY_ORDER, knotspec)
        } else {
            let size = self.spline_size(x, usize::MAX, unique_count_column(x))?;
            let knotspec = resolve_nonperiodic_bspline_knotspec(
                self.options,
                &self.names(),
                x,
                range,
                domain,
                size.degree,
                size.internal_knots,
                size.inferred,
                notes,
            )?;
            (size.degree, size.penalty_order, knotspec)
        };
        Ok(SmoothBasisSpec::BSpline1D {
            feature_col: col,
            spec: BSplineBasisSpec {
                degree,
                penalty_order,
                knotspec,
                double_penalty: self.double_penalty()?,
                identifiability,
                boundary: OneDimensionalBoundary::Open,
                boundary_conditions,
            },
        })
    }

    /// A cubic regression spline is cubic, penalized by its squared second derivative,
    /// with its knots at the quantiles of the data.
    fn refuse_options_a_cubic_regression_spline_fixes(&self) -> Result<(), String> {
        for (key, fixed) in
            [("degree", CR_MARGIN_DEGREE), ("penalty_order", CR_MARGIN_PENALTY_ORDER)]
        {
            if let Some(value) = option_usize(self.options, key)?.filter(|value| *value != fixed) {
                return Err(TermBuilderError::incompatible_config(format!(
                    "{key}={value} does not apply to bs=cr, where it is always {fixed}; use bs=ps"
                ))
                .to_string());
            }
        }
        if self.options.contains_key("knot_placement") {
            return Err(TermBuilderError::incompatible_config(
                "knot_placement= does not apply to bs=cr, whose knots sit at the quantiles of the \
                 data; give their positions with knots=[...]",
            )
            .to_string());
        }
        Ok(())
    }

    /// The knots of a cubic regression spline, one per function: the two ends and the
    /// positions of `knots=[...]`, or quantiles of `x`.
    ///
    /// Of all curves the smoothest through given points is the natural cubic spline with
    /// a knot at each of them. So one knot per distinct value of `x` fits as well as any
    /// larger number, down to the line of two values (#1541, #1542).
    fn value_knots(
        &self,
        x: ArrayView1<'_, f64>,
        range: (f64, f64),
        domain: Option<(f64, f64)>,
        notes: &mut dyn FitNoteSink,
    ) -> Result<Array1<f64>, String> {
        let default = provisioned_internal_knots_for_column(x);
        let (internal, inferred, degree) =
            parse_ps_internal_knots(self.options, CR_MARGIN_DEGREE, default)?;
        if let Some(positions) = parse_explicit_internal_knots(self.options)? {
            // Ends repeated `degree + 1` times are single knots at degree 0.
            return crate::basis::clamped_knot_vector_from_internal_positions(
                domain.unwrap_or(range),
                &positions,
                0,
            )
            .map_err(|e| e.to_string());
        }
        let requested = internal + degree + 1;
        let k = requested.min(unique_count_column(x));
        if k < requested && !inferred {
            notes.advise(format!(
                "Smooth '{}': cubic regression spline reduced from k={requested} to k={k}, the number \
                 of distinct values of the covariate. More functions than that give the same fit.",
                self.names()
            ));
        }
        let mut knots = crate::basis::select_cr_knots(x, k).map_err(|e| e.to_string())?;
        widen_cr_knots_to_domain(&mut knots, domain);
        Ok(knots)
    }

    fn cyclic_spline(&self) -> Result<SmoothBasisSpec, String> {
        validate_known_options("cyclic", self.options, CYCLIC_SMOOTH_OPTION_KEYS)?;
        let col = self.only_column()?;
        let wrap = parse_wraps(self.options, self.vars, &[true])?.remove(0).unwrap_or_default();
        self.wrapped_spline(col, wrap.or_observed(col_minmax(self.column(col))?)?)
    }

    /// A B-spline that wraps after `period`, on a uniform grid of knots.
    fn wrapped_spline(
        &self,
        col: usize,
        (start, period): (f64, f64),
    ) -> Result<SmoothBasisSpec, String> {
        if let Some(key) =
            OPEN_SPLINE_OPTION_KEYS.iter().find(|key| self.options.contains_key(**key))
        {
            return Err(TermBuilderError::incompatible_config(format!(
                "{key}= does not apply to an axis that wraps, whose knots are a uniform cyclic \
                 grid over the period; set its size with k=<basis_dim>"
            ))
            .to_string());
        }
        let degree = option_usize(self.options, "degree")?.unwrap_or(DEFAULT_BSPLINE_DEGREE);
        validate_spline_degree("degree", degree)?;
        let penalty_order =
            resolve_spline_penalty_order(parse_penalty_order(self.options)?, degree, None)?;
        let requested = option_usize(self.options, "k")?;
        let num_basis = requested
            .unwrap_or_else(|| provisioned_cyclic_basis_dim(self.column(col), degree));
        if num_basis <= degree {
            return Err(TermBuilderError::invalid_option(format!(
                "periodic smooth: k={num_basis} too small for degree {degree}; expected k > {degree}"
            ))
            .to_string());
        }
        let end = start + period;
        Ok(SmoothBasisSpec::BSpline1D {
            feature_col: col,
            spec: BSplineBasisSpec {
                degree,
                penalty_order,
                knotspec: BSplineKnotSpec::PeriodicUniform {
                    data_range: (start, end),
                    num_basis,
                    adaptive: requested.is_none(),
                },
                double_penalty: self.double_penalty()?,
                identifiability: resolve_bspline_identifiability(
                    self.options,
                    BSplineIdentifiability::default(),
                    BSplineIdentifiabilityContext { periodic: true, ..Default::default() },
                )?,
                boundary: OneDimensionalBoundary::Cyclic { start, end },
                boundary_conditions: Default::default(),
            },
        })
    }

    /// A tensor product of splines, with one smoothing parameter per margin.
    fn tensor_product(&self, notes: &mut dyn FitNoteSink) -> Result<SmoothBasisSpec, String> {
        let (options, dim) = (self.options, self.dim());
        if options.contains_key("bc") {
            return Err(TermBuilderError::invalid_option(
                "a tensor smooth has no end conditions; a margin that wraps takes a period, \
                 e.g. period=[2*pi, none]",
            )
            .to_string());
        }
        validate_known_options("te", options, TENSOR_SMOOTH_OPTION_KEYS)?;
        if dim < 2 {
            return Err(TermBuilderError::incompatible_config(format!(
                "a tensor smooth needs at least 2 variables, got {dim}"
            ))
            .to_string());
        }
        let bases = parse_per_margin(options, "bs", dim, |name| {
            let name = name.to_ascii_lowercase();
            if matches!(name.as_str(), "tps" | "ps" | "cr" | "cyclic") {
                Ok(name)
            } else {
                Err(format!("'{name}' is not a penalized-spline margin; use tps, ps, cr or cyclic"))
            }
        })?;
        let cyclic: Vec<bool> =
            bases.iter().map(|basis| basis.as_deref() == Some("cyclic")).collect();
        let wraps = parse_wraps(options, self.vars, &cyclic)?;
        let whole_number = |entry: &str| {
            entry
                .parse::<usize>()
                .map_err(|err| format!("'{entry}' is not a non-negative integer ({err})"))
        };
        let degrees = parse_per_margin(options, "degree", dim, whole_number)?;
        let penalty_orders = parse_per_margin(options, "penalty_order", dim, whole_number)?;
        let requested_k = parse_per_margin(options, "k", dim, whole_number)?;
        let default_k =
            default_tensor_margin_sizes(self.ds.values.view(), self.cols, self.default_size.rows);
        let inferred = requested_k.iter().all(Option::is_none);
        if inferred {
            notes.inform(format!(
                "Automatically set per-margin basis sizes {default_k:?} for tensor smooth '{}'. \
                 The penalty sets the smoothness; override the sizes with k=<int> or \
                 k=[k0,k1,...].",
                self.names()
            ));
        }
        let placement = explicit_knot_placement(options)?;
        let domains = parse_smooth_domain(options, dim)?;
        // The order of the variables permutes the columns of one and the same model.
        // Rounding then sends the fit to another point of a flat criterion, so the
        // margins are built in the order of the data's columns (#1593).
        let mut order: Vec<usize> = (0..dim).collect();
        order.sort_by_key(|&axis| self.cols[axis]);
        let mut marginalspecs = Vec::with_capacity(dim);
        let mut periods = Vec::with_capacity(dim);
        for &axis in &order {
            let in_margin = |error: String| format!("tensor margin {axis}: {error}");
            let x = self.column(self.cols[axis]);
            let range = col_minmax(x)?;
            let domain = domains[axis];
            if let Some(domain) = domain {
                if wraps[axis].is_some() {
                    return Err(in_margin(DOMAIN_ON_A_WRAP.to_string()));
                }
                check_data_inside_domain(domain, range, &self.vars[axis]).map_err(in_margin)?;
            }
            let k = requested_k[axis].unwrap_or(default_k[axis]);
            if k < 2 {
                return Err(TermBuilderError::invalid_option(format!(
                    "tensor smooth: k[{axis}]={k} too small; tensor margins require k >= 2"
                ))
                .to_string());
            }
            // A binary margin of `te(age, flag, k=5)` is linear.
            let distinct = unique_count_column(x).max(2);
            if requested_k[axis].is_some_and(|requested| requested > distinct) {
                notes.advise(format!(
                    "Tensor smooth '{}': '{}' has {distinct} distinct values, so its margin has \
                     {distinct} functions and not the {k} asked for.",
                    self.names(),
                    self.vars[axis]
                ));
            }
            let k = k.min(distinct);
            let requested = degrees[axis].unwrap_or(DEFAULT_BSPLINE_DEGREE);
            validate_spline_degree(&format!("degree[{axis}]"), requested)?;
            let degree = requested.min(k - 1);
            let penalty_order = resolve_spline_penalty_order(
                penalty_orders[axis],
                degree,
                Some(DegreeReduction::BasisDimension { requested, k }),
            )
            .map_err(in_margin)?;
            // A cubic regression spline, unless the formula asks for what it cannot do. On two
            // values it is a line without roughness, but the product needs a penalty of every
            // margin: that of the slope, which draws the curves at the two values together.
            let cubic_regression = matches!(bases[axis].as_deref(), None | Some("cr" | "tps"))
                && placement.is_none()
                && degrees[axis].is_none_or(|degree| degree == CR_MARGIN_DEGREE)
                && penalty_orders[axis].is_none_or(|order| order == CR_MARGIN_PENALTY_ORDER)
                && k > 2;
            let mut boundary = OneDimensionalBoundary::Open;
            let mut period = None;
            let knotspec = if let Some(wrap) = wraps[axis] {
                let (start, length) = if cyclic[axis] {
                    wrap.or_observed(range)
                } else {
                    wrap.declared(range.0, &self.vars[axis])
                }
                .map_err(in_margin)?;
                let end = start + length;
                boundary = OneDimensionalBoundary::Cyclic { start, end };
                period = Some(length);
                // A margin is never refined on its own.
                BSplineKnotSpec::PeriodicUniform {
                    data_range: (start, end),
                    num_basis: k,
                    adaptive: false,
                }
            } else if cubic_regression {
                let mut knots = crate::basis::select_cr_knots(x, k).map_err(|e| e.to_string())?;
                widen_cr_knots_to_domain(&mut knots, domain);
                BSplineKnotSpec::NaturalCubicRegression { knots }
            } else if placement == Some(crate::basis::BSplineKnotPlacement::Quantile) {
                let internal = k - degree - 1;
                quantile_bspline_knotspec(
                    &self.vars[axis], x, internal, degree, domain, notes,
                )?
            } else {
                BSplineKnotSpec::Generate {
                    data_range: domain.unwrap_or(range),
                    num_internal_knots: k - degree - 1,
                }
            };
            marginalspecs.push(BSplineBasisSpec {
                degree,
                penalty_order,
                knotspec,
                // The one ridge acts on the null space the margins share.
                double_penalty: false,
                identifiability: BSplineIdentifiability::None,
                boundary,
                boundary_conditions: BSplineBoundaryConditions::default(),
            });
            periods.push(period);
        }
        if periods.iter().all(Option::is_none) {
            periods.clear();
        }
        let identifiability = parse_choice(
            options,
            "identifiability",
            &[
                ("none", TensorBSplineIdentifiability::None),
                ("sum_tozero", TensorBSplineIdentifiability::SumToZero),
                ("marginal_sum_tozero", TensorBSplineIdentifiability::MarginalSumToZero),
            ],
        )?;
        Ok(SmoothBasisSpec::TensorBSpline {
            feature_cols: order.iter().map(|&axis| self.cols[axis]).collect(),
            spec: TensorBSplineSpec {
                marginalspecs,
                periods,
                double_penalty: self.double_penalty()?,
                // Centring every margin leaves the main effects out.
                identifiability: identifiability.unwrap_or(match self.kind {
                    SmoothKind::Ti => TensorBSplineIdentifiability::MarginalSumToZero,
                    SmoothKind::S | SmoothKind::Te | SmoothKind::T2 => Default::default(),
                }),
                penalty_decomposition: if matches!(self.kind, SmoothKind::T2) {
                    TensorBSplinePenaltyDecomposition::Separable
                } else {
                    TensorBSplinePenaltyDecomposition::MarginalKroneckerSum
                },
                adaptive: inferred && domains.iter().all(Option::is_none) && placement.is_none(),
            },
        })
    }

    /// Refuse to wrap a smooth whose kernel is a function of the distance between
    /// points. Copies of the centers one period away do not make it wrap: each has its
    /// own coefficient, so the two ends of the period stay free of one another.
    fn refuse_wrap(&self, function: &str) -> Result<(), String> {
        if !declares_a_wrap(self.options) {
            return Ok(());
        }
        let names = self.names();
        let instead = match self.vars {
            [var] => format!("cyclic({var}, period=<length>)"),
            _ => format!(
                "te({names}, period=[...]), with one entry per variable and none where it does \
                 not wrap"
            ),
        };
        Err(TermBuilderError::unsupported_feature(format!(
            "{function}({names}) cannot be periodic; use {instead}"
        ))
        .to_string())
    }

    /// The smooth with these centers. It is the one with as many centers of its own, which
    /// they then replace.
    fn with_centers_at(
        &self,
        centers: Array2<f64>,
        notes: &mut dyn FitNoteSink,
    ) -> Result<SmoothBasisSpec, String> {
        if centers.ncols() != self.dim() {
            return Err(TermBuilderError::invalid_option(format!(
                "centers= has {} coordinates per center, but the smooth of {} has {}",
                centers.ncols(),
                self.names(),
                self.dim()
            ))
            .to_string());
        }
        let mut counted = self.options.clone();
        counted.insert("centers".to_string(), centers.nrows().to_string());
        let Smooth { kind, vars, cols, ds, default_size, .. } = *self;
        let mut basis = build_smooth_basis(kind, vars, cols, &counted, ds, default_size, notes)?;
        let strategy = match &mut basis {
            SmoothBasisSpec::ThinPlate { spec, .. } => &mut spec.center_strategy,
            SmoothBasisSpec::ConstantCurvature { spec, .. } => &mut spec.center_strategy,
            SmoothBasisSpec::MeasureJet { spec, .. } => &mut spec.center_strategy,
            SmoothBasisSpec::Matern { spec, .. } => &mut spec.center_strategy,
            SmoothBasisSpec::Sphere { spec, .. } => &mut spec.center_strategy,
            SmoothBasisSpec::Duchon { spec, .. } => match &mut spec.center_strategy {
                CenterStrategy::DuchonSpectral { knots, .. } => knots.as_mut(),
                strategy => strategy,
            },
            // The other smooths have refused `centers=` by now.
            _ => {
                return Err(TermBuilderError::invalid_option(format!(
                    "the smooth of {} has no centers",
                    self.names()
                ))
                .to_string());
            }
        };
        *strategy = CenterStrategy::UserProvided(centers);
        Ok(basis)
    }

    /// The generic number of centers of a smooth of this many variables.
    fn default_centers(&self) -> usize {
        default_num_centers(self.default_size.rows, self.dim())
    }

    /// The least centers of a radial smooth of one variable: the size `s(x)` has on the
    /// same data (#1867).
    fn univariate_floor(&self) -> usize {
        match self.cols {
            &[col] => univariate_spline_basis_dim(self.column(col)),
            _ => 0,
        }
    }

    /// `count` centers, which the fit may thin or refine when nobody chose their number.
    fn place_centers(&self, count: usize) -> CenterStrategy {
        if has_explicit_countwith_basis_alias(self.options, "centers") {
            default_spatial_center_strategy(count, self.dim())
        } else {
            auto_spatial_center_strategy(count, self.dim())
        }
    }

    fn centers(&self, default: usize, fewest: usize) -> Result<CenterStrategy, String> {
        let count = parse_countwith_basis_alias(self.options, "centers", default)?;
        if count < fewest {
            return Err(TermBuilderError::invalid_option(format!(
                "the smooth of ({}) needs at least {fewest} centers, got {count}",
                self.names()
            ))
            .to_string());
        }
        Ok(self.place_centers(count))
    }

    /// The `length_scale=` of a kernel, or `None` when it is left to the fit.
    fn length_scale(&self) -> Result<Option<f64>, String> {
        match option_f64(self.options, "length_scale")? {
            Some(value) if value <= 0.0 => Err(TermBuilderError::invalid_option(format!(
                "length_scale must be a positive finite value (or omitted for auto), got {value}"
            ))
            .to_string()),
            length_scale => Ok(length_scale),
        }
    }

    /// `scale_dims=true` learns one scale per axis, all relative to a common one that
    /// a given `length_scale=` would pin (gam#3020).
    fn axis_scales(&self, pinned: bool) -> Result<Option<Vec<f64>>, String> {
        if !option_bool(self.options, "scale_dims")?.unwrap_or(false) {
            return Ok(None);
        }
        if pinned {
            return Err(TermBuilderError::incompatible_config(
                "length_scale=<number> pins the kernel and scale_dims=true learns its scales; \
                 drop one of the two",
            )
            .to_string());
        }
        Ok(Some(vec![0.0; self.dim()]))
    }

    fn spatial_identifiability(&self) -> Result<SpatialIdentifiability, String> {
        let choices = [
            ("none", SpatialIdentifiability::None),
            ("orthogonal_to_parametric", SpatialIdentifiability::OrthogonalToParametric),
        ];
        Ok(parse_choice(self.options, "identifiability", &choices)?.unwrap_or_default())
    }

    fn thin_plate(&self) -> Result<SmoothBasisSpec, String> {
        self.refuse_wrap("tps")?;
        validate_known_options("tps", self.options, THINPLATE_SMOOTH_OPTION_KEYS)?;
        let default = self.capped(self.default_centers());
        Ok(SmoothBasisSpec::ThinPlate {
            feature_cols: self.cols.to_vec(),
            spec: ThinPlateBasisSpec {
                // The constant and one function that bends.
                center_strategy: self.centers(default, 2)?,
                periodic: None,
                // Zero is replaced by a scale of the data before the fit.
                length_scale: self.length_scale()?.unwrap_or(0.0),
                double_penalty: self.double_penalty()?,
                identifiability: self.spatial_identifiability()?,
                radial_reparam: None,
            },
            input_scale: None,
        })
    }

    /// A smooth on the sphere: a reproducing kernel at centers, or the spherical
    /// harmonics up to a degree.
    fn sphere(&self) -> Result<SmoothBasisSpec, String> {
        let options = self.options;
        validate_known_options("sphere", options, SPHERE_SMOOTH_OPTION_KEYS)?;
        if self.dim() != 2 {
            return Err(format!("sphere() takes a latitude and a longitude, got ({})", self.names()));
        }
        let choices = [("sobolev", SphereMethod::Wahba), ("harmonic", SphereMethod::Harmonic)];
        let method = parse_choice(options, "method", &choices)?.unwrap_or(
            if options.contains_key("max_degree") {
                SphereMethod::Harmonic
            } else {
                SphereMethod::Wahba
            },
        );
        let harmonic = matches!(method, SphereMethod::Harmonic);
        let (name, foreign): (_, &[&str]) =
            if harmonic { ("harmonic", &["centers", "lmax"][..]) } else { ("sobolev", &["max_degree"][..]) };
        if let Some(key) = foreign.iter().find(|key| options.contains_key(**key)) {
            return Err(TermBuilderError::incompatible_config(format!(
                "{key}= does not apply to sphere(method={name})"
            ))
            .to_string());
        }
        let penalty_order = parse_penalty_order(options)?.unwrap_or(DEFAULT_PENALTY_ORDER);
        let (center_strategy, max_degree) = if harmonic {
            (CenterStrategy::FarthestPoint { num_centers: 0 }, Some(self.harmonic_degree()?))
        } else {
            let fewest = if penalty_order >= 4 { WAHBA_ORDER4_PROVISIONED_CENTERS } else { 0 };
            (self.centers(self.default_centers().max(fewest), 1)?, None)
        };
        // The kernel of `penalty_order=1` is infinite where two points meet, unless its
        // series is cut off (#2475).
        let wahba_kernel = match option_usize(options, "lmax")? {
            None => SphereWahbaKernel::Sobolev,
            Some(lmax) if SPHERE_TRUNCATION_LMAX_RANGE.contains(&lmax) => {
                SphereWahbaKernel::SobolevTruncated { lmax: lmax as u16 }
            }
            Some(lmax) => {
                return Err(TermBuilderError::invalid_option(format!(
                    "sphere(): lmax={lmax} is outside {}..={}",
                    SPHERE_TRUNCATION_LMAX_RANGE.start(),
                    SPHERE_TRUNCATION_LMAX_RANGE.end()
                ))
                .to_string());
            }
        };
        Ok(SmoothBasisSpec::Sphere {
            feature_cols: self.cols.to_vec(),
            spec: SphericalSplineBasisSpec {
                center_strategy,
                penalty_order,
                double_penalty: self.double_penalty()?,
                radians: option_bool(options, "radians")?.unwrap_or(false),
                method,
                max_degree,
                wahba_kernel,
                identifiability: SphericalSplineIdentifiability::CenterSumToZero,
                adaptive_degree: harmonic
                    && !options.contains_key("max_degree")
                    && !options.contains_key("k"),
            },
        })
    }

    /// The degree of a harmonic sphere, whose degrees 1 to `L` are `L(L + 2)` functions.
    fn harmonic_degree(&self) -> Result<usize, String> {
        let given = option_usize(self.options, "max_degree")?;
        let degree = match (given, option_usize(self.options, "k")?) {
            (Some(_), Some(_)) => {
                return Err(TermBuilderError::incompatible_config(
                    "sphere(): give max_degree= or k=, not both",
                )
                .to_string());
            }
            (Some(degree), None) => degree,
            (None, Some(k)) => (1..=SPHERICAL_HARMONIC_MAX_DEGREE)
                .find(|degree| degree * (degree + 2) >= k)
                .unwrap_or(k),
            (None, None) => provisioned_spherical_harmonic_degree(self.default_size.rows),
        };
        if (1..=SPHERICAL_HARMONIC_MAX_DEGREE).contains(&degree) {
            return Ok(degree);
        }
        Err(TermBuilderError::invalid_option(format!(
            "sphere(method=harmonic) takes a max_degree from 1 to {SPHERICAL_HARMONIC_MAX_DEGREE}, \
             which is up to {} functions",
            SPHERICAL_HARMONIC_MAX_DEGREE * (SPHERICAL_HARMONIC_MAX_DEGREE + 2)
        ))
        .to_string())
    }

    /// A kernel of the geodesic distance in a space of constant curvature. A curvature
    /// or range the formula gives is kept (gam#2152); otherwise the fit estimates both,
    /// since a wrong range would be read as curvature (gam#2747).
    fn constant_curvature(&self) -> Result<SmoothBasisSpec, String> {
        validate_known_options("curv", self.options, CURVATURE_SMOOTH_OPTION_KEYS)?;
        let kappa = option_f64(self.options, "kappa")?;
        let length_scale = self.length_scale()?;
        Ok(SmoothBasisSpec::ConstantCurvature {
            feature_cols: self.cols.to_vec(),
            spec: ConstantCurvatureBasisSpec {
                center_strategy: self.centers(self.default_centers(), 2)?,
                kappa: kappa.unwrap_or(0.0),
                kappa_fixed: kappa.is_some(),
                length_scale: length_scale.unwrap_or(0.0),
                length_scale_fixed: length_scale.is_some(),
                identifiability: ConstantCurvatureIdentifiability::CenterSumToZero,
            },
        })
    }

    /// The measure-jet spline, for points near an unknown set of low dimension.
    fn measure_jet(&self) -> Result<SmoothBasisSpec, String> {
        let options = self.options;
        validate_known_options("mjs", options, MEASURE_JET_SMOOTH_OPTION_KEYS)?;
        let order_s = option_f64(options, "s")?;
        if let Some(s) = order_s.filter(|s| !(*s > 0.0 && *s < 2.0)) {
            return Err(TermBuilderError::invalid_option(format!(
                "mjs(): s must lie strictly between 0 and 2 (or be omitted for auto), got {s}"
            ))
            .to_string());
        }
        let length_scale = self.length_scale()?;
        Ok(SmoothBasisSpec::MeasureJet {
            feature_cols: self.cols.to_vec(),
            spec: MeasureJetBasisSpec {
                center_strategy: self.centers(self.default_centers(), 3)?,
                order_s: order_s.unwrap_or(0.0),
                alpha: option_f64(options, "alpha")?
                    .unwrap_or(MeasureJetBasisSpec::default().alpha),
                num_scales: option_usize(options, "scales")?.unwrap_or(0),
                length_scale: length_scale.unwrap_or(0.0),
                double_penalty: self.double_penalty()?,
                // No smoothing parameter can repair a wrong range (#2761), so the fit
                // learns it unless the formula gives it.
                learn_length_scale: option_bool(options, "learn_length_scale")?
                    .unwrap_or(length_scale.is_none()),
                multiscale: option_bool(options, "multiscale")?.unwrap_or(false),
                identifiability: MeasureJetIdentifiability::CenterSumToZero,
                frozen_quadrature: None,
            },
            input_scale: None,
        })
    }

    fn matern(&self) -> Result<SmoothBasisSpec, String> {
        let options = self.options;
        self.refuse_wrap("matern")?;
        validate_known_options("matern", options, MATERN_SMOOTH_OPTION_KEYS)?;
        let default = default_matern_center_count(
            self.default_size.rows,
            self.dim(),
            self.default_centers(),
            self.univariate_floor(),
        );
        let nu = match options.get("nu") {
            Some(nu) => parse_matern_nu(nu)?,
            None => DEFAULT_MATERN_NU,
        };
        if matches!(nu, MaternNu::Half) && self.dim() >= 2 {
            return Err(TermBuilderError::unsupported_feature(format!(
                "matern() with nu=1/2 is not supported for d>=2 (got {} variables): the Laplacian \
                 of its kernel is infinite where two centers meet, and the penalty needs it; use \
                 nu=3/2 or more",
                self.dim()
            ))
            .to_string());
        }
        let length_scale = self.length_scale()?;
        let choices = [
            ("none", MaternIdentifiability::None),
            ("sum_tozero", MaternIdentifiability::CenterSumToZero),
            ("linear", MaternIdentifiability::CenterLinearOrthogonal),
        ];
        Ok(SmoothBasisSpec::Matern {
            feature_cols: self.cols.to_vec(),
            spec: MaternBasisSpec {
                center_strategy: self.centers(self.capped(default), 1)?,
                periodic: None,
                length_scale: length_scale
                    .map_or_else(MaternLengthScale::auto, MaternLengthScale::fixed),
                nu,
                include_intercept: option_bool(options, "include_intercept")?.unwrap_or(false),
                identifiability: parse_choice(options, "identifiability", &choices)?
                    .unwrap_or_default(),
                aniso_log_scales: self.axis_scales(length_scale.is_some())?,
            },
            input_scale: None,
        })
    }

    /// A Duchon spline, by default with the cubic kernel `r^3` in every dimension.
    /// `length_scale=` makes it the hybrid of a Duchon and a Matern kernel, with that
    /// scale or, for `auto`, one the fit learns (gam#3020).
    fn duchon(&self) -> Result<SmoothBasisSpec, String> {
        let (options, dim) = (self.options, self.dim());
        validate_known_options("duchon", options, DUCHON_SMOOTH_OPTION_KEYS)?;
        let refuse = |reason: String| {
            TermBuilderError::incompatible_config(format!("duchon({}): {reason}", self.names()))
                .to_string()
        };
        let length_scale = match options.get("length_scale") {
            Some(raw) if raw.eq_ignore_ascii_case("auto") => Some(MaternLengthScale::auto()),
            _ => self.length_scale()?.map(MaternLengthScale::fixed),
        };
        let (default_order, cubic_power) = crate::basis::duchon_cubic_default(dim);
        let nullspace_order = match option_usize(options, "order")? {
            None => default_order,
            Some(0) => DuchonNullspaceOrder::Zero,
            Some(1) => DuchonNullspaceOrder::Linear,
            Some(degree) => DuchonNullspaceOrder::Degree(degree),
        };
        // The hybrid exists for whole powers only.
        let power = match option_f64(options, "power")? {
            None if length_scale.is_some() => cubic_power.floor(),
            None => cubic_power,
            Some(power) if power < 0.0 => {
                return Err(refuse(format!("power must be at least 0, got {power}")));
            }
            Some(power) if length_scale.is_some() && power.fract() != 0.0 => {
                return Err(refuse(format!(
                    "length_scale= requires an integer power, got power={power}"
                )));
            }
            Some(power) => power,
        };
        let polynomials = nullspace_order.polynomials(dim);
        // `rank=` keeps the leading eigenvectors of the kernel on a set of landmarks.
        let rank = option_usize(options, "rank")?;
        let default = match rank {
            Some(rank) => self.default_centers().max(rank),
            None => {
                let floor = self.univariate_floor();
                let rows = self.default_size.rows;
                self.capped(default_duchon_center_count(rows, dim, polynomials, floor))
            }
        };
        let centers = parse_countwith_basis_alias(options, "centers", default)?;
        let rows = self.ds.values.nrows();
        if centers > rows {
            return Err(refuse(format!("{centers} centers need as many rows, and there are {rows}")));
        }
        if rank.unwrap_or(centers) <= polynomials {
            return Err(refuse(format!(
                "its {polynomials} polynomials leave no room in a basis of {}; raise k",
                rank.unwrap_or(centers)
            )));
        }
        if let Some(rank) = rank.filter(|rank| *rank > centers) {
            return Err(refuse(format!("rank={rank} exceeds its {centers} centers")));
        }
        // The kernel of a wrapping axis is exact for one variable. For several there is
        // only a sum of one-axis kernels, which holds no interaction between them.
        let period = match self.cols {
            &[col] => match parse_wraps(options, self.vars, &[false])?.remove(0) {
                Some(wrap) => Some(wrap.or_observed(col_minmax(self.column(col))?)?.1),
                None => None,
            },
            _ => {
                self.refuse_wrap("duchon")?;
                None
            }
        };
        let center_strategy = match (rank, period) {
            (Some(_), Some(_)) => {
                return Err(refuse("rank= does not apply to a smooth that wraps".to_string()));
            }
            // The rank was checked against this many landmarks.
            (Some(rank), None) => CenterStrategy::DuchonSpectral {
                knots: Box::new(duchon_center_strategy(centers, dim, false)),
                basis: DuchonSpectralBasis::Fresh { rank },
            },
            (None, Some(_)) => self.place_centers(centers),
            (None, None) => {
                let given = has_explicit_countwith_basis_alias(options, "centers");
                duchon_center_strategy(centers, dim, !given)
            }
        };
        Ok(SmoothBasisSpec::Duchon {
            feature_cols: self.cols.to_vec(),
            spec: DuchonBasisSpec {
                center_strategy,
                periodic: period.map(|period| vec![Some(period)]),
                length_scale,
                power,
                nullspace_order,
                identifiability: self.spatial_identifiability()?,
                aniso_log_scales: self
                    .axis_scales(length_scale.is_some_and(|scale| scale.is_fixed()))?,
                // The kernel's own norm is the penalty. Mass and tension penalties would
                // cost a quadrature and more smoothing parameters for no accuracy (gam#1718).
                operator_penalties: DuchonOperatorPenaltySpec::all_disabled(),
                boundary: OneDimensionalBoundary::Open,
                radial_reparam: None,
            },
            input_scale: None,
        })
    }

    /// A linear function of a few projections of the variables, one for each column of `basis=`.
    fn pca(&self) -> Result<SmoothBasisSpec, String> {
        let options = self.options;
        validate_known_options("pca", options, PCA_SMOOTH_OPTION_KEYS)?;
        let refuse = |what: String| TermBuilderError::incompatible_config(what).to_string();
        let rows = options.get("basis").ok_or_else(|| {
            refuse("pca() needs its projections as basis=[[...], ...], a row per variable".into())
        })?;
        let basis_matrix = parse_number_rows("basis", rows)?;
        if basis_matrix.nrows() != self.dim() {
            return Err(refuse(format!(
                "basis= of pca() has {} rows and the term {} variables; it needs a row per variable",
                basis_matrix.nrows(),
                self.dim()
            )));
        }
        Ok(SmoothBasisSpec::Pca {
            feature_cols: self.cols.to_vec(),
            basis_matrix,
            centered: option_bool(options, "centered")?.unwrap_or(true),
            center_mean: None,
        })
    }
}
