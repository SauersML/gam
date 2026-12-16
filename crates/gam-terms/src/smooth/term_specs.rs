pub use error::SmoothError;

use input_standardization::estimate_isotropic_scale;

use shape_constraints::{
    ShapeRealization, bspline_shape_cone_chart, plan_shape_realization,
    replicate_shape_constraints_over_levels, validate_shape_request,
};
pub use shape_constraints::{
    ShapeExpr, ShapeSet, ShapeSpec, parse_shape_expr, parse_shape_spec, resolve_shape_spec,
    shape_expr_from_json, shape_tensor_margin_count,
};

pub(crate) fn describe_thin_plate_center_request(strategy: &CenterStrategy) -> String {
    match strategy {
        CenterStrategy::Auto(inner) => describe_thin_plate_center_request(inner),
        CenterStrategy::DuchonSpectral { knots, basis } => format!(
            "{} with Duchon spectral rank {}",
            describe_thin_plate_center_request(knots),
            basis.rank()
        ),
        CenterStrategy::UserProvided(centers) => format!("{} centers", centers.nrows()),
        CenterStrategy::EqualMass { num_centers }
        | CenterStrategy::EqualMassCovarRepresentative { num_centers }
        | CenterStrategy::FarthestPoint { num_centers }
        | CenterStrategy::KMeans { num_centers, .. } => format!("{num_centers} centers"),
        CenterStrategy::UniformGrid { points_per_dim } => {
            format!("uniform grid with {points_per_dim} points per dimension")
        }
    }
}

pub(crate) fn rewrite_thin_plate_knots_error(
    err: BasisError,
    termname: &str,
    feature_count: usize,
    spec: &ThinPlateBasisSpec,
) -> BasisError {
    match err {
        // Polynomial-nullspace shortfall reported directly by the kernel
        // builder ("thin-plate spline requires at least N centers to span ...").
        BasisError::InvalidInput(msg)
            if msg.contains("thin-plate spline requires at least")
                && (msg.contains("centers to span") || msg.contains("knots to span")) =>
        {
            let min_centers = crate::basis::thin_plate_polynomial_basis_dimension(feature_count);
            let requested = describe_thin_plate_center_request(&spec.center_strategy);
            BasisError::InvalidInput(format!(
                "joint TPS term '{termname}' over {feature_count} covariates with {requested} is invalid; minimum centers is {min_centers}"
            ))
        }
        // Insufficient-rows shortfall raised by `select_thin_plate_knots` when
        // the requested center count exceeds the available row count. Rewrite
        // it in term language so the diagnostic points at the smooth term and
        // the polynomial-nullspace minimum the user needs to satisfy.
        BasisError::InvalidInput(msg)
            if msg.starts_with("requested ") && msg.contains(" knots but only ") =>
        {
            let min_centers = crate::basis::thin_plate_polynomial_basis_dimension(feature_count);
            let requested = describe_thin_plate_center_request(&spec.center_strategy);
            BasisError::InvalidInput(format!(
                "joint TPS term '{termname}' over {feature_count} covariates with {requested} is invalid; minimum centers is {min_centers}"
            ))
        }
        other => other,
    }
}

/// Put the unresolvable-bulk thin-plate refusal in the term's own units: name
/// the smooth and, for each covariate, the full range the centres had to span
/// next to the interquartile range where the bulk of the rows sit, so the
/// outlying span is visible and the remedy is actionable.
pub(crate) fn name_thin_plate_outlier_span(
    err: BasisError,
    termname: &str,
    data: ArrayView2<'_, f64>,
    feature_cols: &[usize],
) -> BasisError {
    let BasisError::ThinPlateBulkUnresolvable {
        axis,
        bulk_fraction,
        resolvable_fraction,
        retained,
        available,
        ..
    } = err
    else {
        return err;
    };
    let spans = feature_cols
        .iter()
        .filter(|&&col| col < data.ncols() && data.nrows() > 0)
        .map(|&col| {
            let mut values: Vec<f64> = data.column(col).iter().copied().collect();
            values.sort_by(f64::total_cmp);
            let quantile = |p: f64| {
                let pos = p * (values.len() - 1) as f64;
                let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
                values[lo] + (pos - lo as f64) * (values[hi] - values[lo])
            };
            crate::basis::CovariateSpan {
                column: col,
                min: values[0],
                lower_quartile: quantile(0.25),
                upper_quartile: quantile(0.75),
                max: values[values.len() - 1],
            }
        })
        .collect();
    BasisError::ThinPlateBulkUnresolvable {
        term: Some(termname.to_string()),
        axis,
        bulk_fraction,
        resolvable_fraction,
        retained,
        available,
        spans,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShapeConstraint {
    None,
    MonotoneIncreasing,
    MonotoneDecreasing,
    Convex,
    Concave,
}

/// Parse a shape-constraint string into a [`ShapeConstraint`].
///
/// This is the single source of truth shared by the formula DSL
/// (`s(x, shape=...)`) and the `smooths={...}` override path
/// (`Smooth.shape_constraint`). The accepted spellings cover the canonical
/// Python `ShapeConstraintLiteral` strings exactly
/// (`"none"` / `"monotone_increasing"` / `"monotone_decreasing"` /
/// `"convex"` / `"concave"`) plus a few common aliases. Hyphens and case are
/// normalized, so `"Monotone-Increasing"` and `"mono_inc"` both resolve to
/// [`ShapeConstraint::MonotoneIncreasing`].
pub fn parse_shape_constraint(raw: &str) -> Result<ShapeConstraint, String> {
    let normalized = raw.trim().to_ascii_lowercase().replace('-', "_");
    match normalized.as_str() {
        "" | "none" => Ok(ShapeConstraint::None),
        "monotone_increasing" | "monotonic_increasing" | "increasing" | "mono_inc" | "mpi" => {
            Ok(ShapeConstraint::MonotoneIncreasing)
        }
        "monotone_decreasing" | "monotonic_decreasing" | "decreasing" | "mono_dec" | "mpd" => {
            Ok(ShapeConstraint::MonotoneDecreasing)
        }
        "convex" | "cvx" => Ok(ShapeConstraint::Convex),
        "concave" | "ccv" => Ok(ShapeConstraint::Concave),
        other => Err(format!(
            "unknown shape constraint {other:?}; expected one of \
             \"none\", \"monotone_increasing\", \"monotone_decreasing\", \
             \"convex\", \"concave\""
        )),
    }
}

impl ShapeConstraint {
    /// Canonical formula-DSL spelling, i.e. the text emitted into
    /// `s(x, shape=...)`. Round-trips through [`parse_shape_constraint`].
    pub(crate) fn dsl_str(&self) -> &'static str {
        match self {
            ShapeConstraint::None => "none",
            ShapeConstraint::MonotoneIncreasing => "monotone_increasing",
            ShapeConstraint::MonotoneDecreasing => "monotone_decreasing",
            ShapeConstraint::Convex => "convex",
            ShapeConstraint::Concave => "concave",
        }
    }
}

/// Smooth-term head keywords recognised by the formula DSL. A `shape=` option
/// may be attached to any term whose head is one of these.
pub(crate) const SMOOTH_HEAD_KEYWORDS: [&str; 11] = [
    "s",
    "smooth",
    "te",
    "tensor",
    "thinplate",
    "tps",
    "duchon",
    "matern",
    "sphere",
    "bs",
    "bspline",
];

/// Rewrite smooth-term calls in `formula` so each named smooth carries a
/// `shape=<kind>` option understood by the formula DSL.
///
/// `constraints` pairs the smooth-term text as it appears in the formula
/// (e.g. `"s(x)"` or `"s(x, bs=duchon, centers=8)"`) with a `shape=` value
/// in the grammar of [`parse_shape_expr`] (an atom, a conjunction
/// `[monotone_increasing, concave]`, or a per-margin `te()` list); comparison
/// is exact after whitespace removal. A `"none"` constraint is a no-op.
/// Referencing a term not present in the formula is an error. The meaning of a
/// list is resolved against the term when the formula is built.
///
/// This is the single source of truth for the `gamfit.fit(..., constraints=…)`
/// rewrite — the Python wrapper only marshals the mapping across the FFI and
/// holds no formula-parsing or alias-normalization logic of its own.
pub fn apply_shape_constraints_to_formula(
    formula: &str,
    constraints: &[(String, String)],
) -> Result<String, String> {
    use std::collections::{BTreeMap, BTreeSet};

    if constraints.is_empty() {
        return Ok(formula.to_string());
    }
    let strip_ws = |s: &str| -> String { s.chars().filter(|c| !c.is_whitespace()).collect() };

    // Whitespace-stripped term text -> canonical shape spelling.
    let mut wanted: BTreeMap<String, String> = BTreeMap::new();
    // Whitespace-stripped term text -> original key (for error labels).
    let mut originals: BTreeMap<String, String> = BTreeMap::new();
    for (key, kind_raw) in constraints {
        let kind = parse_shape_expr(kind_raw)?;
        let nk = strip_ws(key);
        originals.entry(nk.clone()).or_insert_with(|| key.clone());
        if !kind.is_none() {
            wanted.insert(nk, kind.to_string());
        }
    }
    if wanted.is_empty() {
        return Ok(formula.to_string());
    }

    let chars: Vec<char> = formula.chars().collect();
    let n = chars.len();
    let is_ident = |c: char| c.is_ascii_alphanumeric() || c == '_';

    let mut out = String::with_capacity(formula.len() + 32);
    let mut matched: BTreeSet<String> = BTreeSet::new();
    let mut i = 0usize;
    while i < n {
        // Locate the next smooth-term head (`<keyword> \s* (`) at or after `i`,
        // respecting word boundaries so `abs(` never matches the `s(` head.
        let mut head: Option<(usize, usize)> = None; // (head_start, paren_index)
        let mut p = i;
        while p < n {
            let boundary = p == 0 || !is_ident(chars[p - 1]);
            if boundary {
                for kw in SMOOTH_HEAD_KEYWORDS.iter() {
                    let klen = kw.chars().count();
                    if p + klen > n || chars[p..p + klen].iter().collect::<String>() != **kw {
                        continue;
                    }
                    let mut q = p + klen;
                    while q < n && chars[q].is_whitespace() {
                        q += 1;
                    }
                    if q < n && chars[q] == '(' {
                        head = Some((p, q));
                        break;
                    }
                }
            }
            if head.is_some() {
                break;
            }
            p += 1;
        }
        let (head_start, paren_open) = match head {
            Some(h) => h,
            None => {
                out.extend(chars[i..].iter());
                break;
            }
        };
        out.extend(chars[i..head_start].iter());

        // Find the matching close paren, honoring nesting and string literals.
        let body_start = paren_open + 1;
        let mut depth = 1i32;
        let mut j = body_start;
        let mut in_str: Option<char> = None;
        let mut closed = false;
        while j < n {
            let ch = chars[j];
            if let Some(quote) = in_str {
                if ch == quote {
                    in_str = None;
                }
            } else if ch == '\'' || ch == '"' {
                in_str = Some(ch);
            } else if ch == '(' {
                depth += 1;
            } else if ch == ')' {
                depth -= 1;
                if depth == 0 {
                    closed = true;
                    break;
                }
            }
            j += 1;
        }

        if !closed {
            // Unbalanced — emit the remainder verbatim; the DSL parser will
            // produce the canonical error.
            out.extend(chars[head_start..].iter());
            break;
        }

        let term_text: String = chars[head_start..=j].iter().collect();

        let key_norm = strip_ws(&term_text);

        match wanted.get(&key_norm) {
            None => out.extend(chars[head_start..=j].iter()),
            Some(kind) => {
                let head_paren: String = chars[head_start..body_start].iter().collect();
                let inside: String = chars[body_start..j].iter().collect();
                let inside = inside.trim();
                if inside.is_empty() {
                    out.push_str(&format!("{head_paren}shape={kind})"));
                } else {
                    out.push_str(&format!("{head_paren}{inside}, shape={kind})"));
                }
                matched.insert(key_norm);
            }
        }

        i = j + 1;
    }

    let mut missing: Vec<String> = wanted
        .keys()
        .filter(|k| !matched.contains(*k))
        .map(|k| originals.get(k).cloned().unwrap_or_else(|| k.clone()))
        .collect();

    if !missing.is_empty() {
        missing.sort();
        return Err(format!(
            "shape constraints referenced smooth term(s) not found in formula: {}",
            missing.join(", ")
        ));
    }

    Ok(out)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BySmoothKind {
    Numeric,
    Level { level_bits: u64 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum SmoothBasisSpec {
    /// Row-gated wrapper used for mgcv-style ``by=`` smooths.
    ///
    /// ``ByNumeric`` multiplies the inner smooth by a numeric column.
    /// ``ByLevel`` keeps the inner smooth active only for rows whose encoded
    /// categorical value has the stored bit pattern.  Unordered factor-by
    /// smooths are represented as one independent ``ByLevel`` term per level.
    ///
    /// `kind` preserves the compact structural discriminator, while `by`
    /// carries the full row-gating spec used to build the local design.
    ByVariable {
        inner: Box<SmoothBasisSpec>,
        by_col: usize,
        kind: BySmoothKind,
        by: ByVariableSpec,
    },
    /// Sum-to-zero factor smooth (`bs="sz"`): with L levels, estimate L-1
    /// deviation coefficient blocks and use the final level as the negative
    /// sum of the others, enforcing coefficient-wise zero sums across levels.
    FactorSumToZero {
        inner: Box<SmoothBasisSpec>,
        by_col: usize,
        levels: Vec<u64>,
        /// Global-orthogonality column map `Z` captured at fit time when this
        /// term overlapped an owner smooth (`s(x) + s(g, x, bs=sz)`, #978):
        /// the hierarchical-ownership pass residualized this term's realized
        /// design as `X ← X·Z`, shrinking its coefficient block. `Z` depends
        /// on the *training-row* owner designs, so prediction cannot rederive
        /// it — it must be persisted and replayed
        /// (`apply_global_smooth_identifiability` consumes it verbatim).
        /// Chart convention: `Z` lives in the post-restack, post-joint-null-Q
        /// coordinates — the raw `sz` rebuild reapplies `Q` deterministically
        /// (#700), then `Z` applies on top. `None` for non-overlapping terms.
        #[serde(default)]
        frozen_global_orthogonality: Option<Array2<f64>>,
    },
    BSpline1D {
        feature_col: usize,
        spec: BSplineBasisSpec,
    },
    /// A smooth modulated by a `by=` variable. Numeric `by` scales one inner
    /// smooth; factor `by` replicates the inner smooth by level.
    BySmooth {
        smooth: Box<SmoothBasisSpec>,
        by_kind: ByVarKind,
    },
    /// Factor-smooth interaction families (`bs="fs"`, `bs="sz"`) and
    /// random slopes (`bs="re"`).
    FactorSmooth { spec: FactorSmoothSpec },
    ThinPlate {
        feature_cols: Vec<usize>,
        spec: ThinPlateBasisSpec,
        /// Uniform coordinate scale estimated on a fresh build and persisted
        /// for exact frozen replay.
        input_scale: Option<crate::IsotropicScale>,
    },
    Sphere {
        feature_cols: Vec<usize>,
        spec: SphericalSplineBasisSpec,
    },
    /// Constant-curvature (`M_κ`) geodesic-kernel smooth over κ-stereographic
    /// chart coordinates (#944): one construction interpolating
    /// S^d → ℝ^d → H^d through the spec's fixed κ. The Wahba S² smooth is the
    /// structural template; the geometry comes from
    /// `geometry::constant_curvature::ConstantCurvature`.
    ConstantCurvature {
        feature_cols: Vec<usize>,
        spec: ConstantCurvatureBasisSpec,
    },
    Matern {
        feature_cols: Vec<usize>,
        spec: MaternBasisSpec,
        input_scale: Option<crate::IsotropicScale>,
    },
    /// Measure-jet spline smooth: multiscale local-jet-residual energy of the
    /// empirical measure (centers as μ-quadrature, masses as μ-weights — no
    /// graph, mesh, or neighbor set inside the statistical object). The
    /// feature columns are ambient coordinates of data concentrated near an
    /// unknown low-dimensional, possibly stratified set.
    MeasureJet {
        feature_cols: Vec<usize>,
        spec: MeasureJetBasisSpec,
        input_scale: Option<crate::IsotropicScale>,
    },
    Duchon {
        feature_cols: Vec<usize>,
        spec: DuchonBasisSpec,
        input_scale: Option<crate::IsotropicScale>,
    },
    Pca {
        feature_cols: Vec<usize>,
        basis_matrix: Array2<f64>,
        centered: bool,
        #[serde(default)]
        center_mean: Option<Array1<f64>>,
        #[serde(default)]
        pca_basis_path: Option<PathBuf>,
        #[serde(default = "default_pca_chunk_size")]
        chunk_size: usize,
    },
    /// Tensor-product smooth built from 1D B-spline marginals.
    ///
    /// This is the `te()`-style construction used when axes have different units/scales
    /// (for example, space x time) and isotropic radial kernels are not appropriate.
    TensorBSpline {
        feature_cols: Vec<usize>,
        spec: TensorBSplineSpec,
    },
}

impl SmoothBasisSpec {
    /// Stable structural discriminant for warm-start cache keying (#869).
    ///
    /// Two smooths that produce different bases / penalty structures must map
    /// to different strings here so they cannot collide on the persistent
    /// warm-start `cache_key` (which is otherwise blind to topology: it hashes
    /// only the raw input column count, so e.g. `sphere` vs `torus` vs
    /// `euclidean` candidates fit on the *same* data would otherwise share one
    /// key and cross-contaminate each other's β/ρ seed). The string is the
    /// topology identity, not the fitted coefficients, so same-topology refits
    /// (the screen→full-refit cascade) still hit the same key and reuse work.
    pub fn structural_kind(&self) -> &'static str {
        match self {
            Self::ByVariable { .. } => "by_variable",
            Self::FactorSumToZero { .. } => "factor_sum_to_zero",
            Self::BSpline1D { .. } => "bspline_1d",
            Self::BySmooth { .. } => "by_smooth",
            Self::FactorSmooth { .. } => "factor_smooth",
            Self::ThinPlate { .. } => "thin_plate",
            Self::Sphere { .. } => "sphere",
            Self::ConstantCurvature { .. } => "constant_curvature",
            Self::Matern { .. } => "matern",
            Self::MeasureJet { .. } => "measurejet",
            Self::Duchon { .. } => "duchon",
            Self::Pca { .. } => "pca",
            Self::TensorBSpline { .. } => "tensor_bspline",
        }
    }

    /// True for a tensor-product smooth that is only *marginally* centered
    /// (`ti(...)`, [`TensorBSplineIdentifiability::MarginalSumToZero`]): its
    /// per-margin sum-to-zero reparameterization `(B_xZ_x)⊗(B_zZ_z)` has ALREADY
    /// removed each axis's main effect analytically (mgcv-identical), so its
    /// main-effect removal is complete and it must take NO additional
    /// owner-residualization block. Residualizing it a second time against the
    /// realized main-effect designs is a grid-fragile no-op on an exact tensor
    /// grid but eats genuine pure-interaction curvature off-grid (#1470).
    pub(crate) fn is_marginally_centered_tensor(&self) -> bool {
        matches!(
            self,
            Self::TensorBSpline { spec, .. }
                if matches!(spec.identifiability, TensorBSplineIdentifiability::MarginalSumToZero)
        )
    }

    /// A sum-to-zero factor smooth (`bs="sz"`) has ALREADY removed the
    /// cross-group main effect analytically, in coefficient space, via its
    /// `Σ_g d_g(x) ≡ 0` reparameterization (`L-1` deviation blocks with the
    /// reference level the negative sum of the others) — exactly mgcv's `sz`
    /// construction, which is self-identifiable against an overlapping `s(x)`
    /// with no further constraint. Residualizing it a SECOND time against the
    /// realized B-spline span of the explicit `s(x)` smooth is redundant in
    /// exact arithmetic (the common-to-all-groups component is zero by
    /// construction) and actively HARMFUL on finite data: each deviation block
    /// is a B-spline in `x` whose realized columns share `s(x)`'s span, so the
    /// joint residualization collapses the full `L·k`-column deviation design to
    /// `L·k − rank(s(x))` columns and eats the within-group curvature `s(x)`
    /// cannot represent. REML then rails the deviation smoothing parameter and
    /// the factor smooth under-recovers (#1605). This is the exact analogue of
    /// the marginally-centered tensor (`ti`) exemption (#1470), so such a term
    /// takes NO owner-residualization block.
    pub(crate) fn is_sum_to_zero_factor_smooth(&self) -> bool {
        matches!(
            self,
            Self::FactorSumToZero { .. }
                | Self::FactorSmooth {
                    spec: FactorSmoothSpec {
                        flavour: FactorSmoothFlavour::Sz,
                        ..
                    }
                }
        )
    }

    /// Feature columns this basis consumes, used alongside `structural_kind`
    /// to disambiguate two same-kind smooths on different axes. Wrapper
    /// variants delegate to their inner basis.
    pub fn structural_feature_cols(&self) -> Vec<usize> {
        match self {
            Self::ByVariable { inner, .. } | Self::FactorSumToZero { inner, .. } => {
                inner.structural_feature_cols()
            }
            Self::BySmooth { smooth, .. } => smooth.structural_feature_cols(),
            Self::FactorSmooth { .. } => Vec::new(),
            Self::BSpline1D { feature_col, .. } => vec![*feature_col],
            Self::ThinPlate { feature_cols, .. }
            | Self::Sphere { feature_cols, .. }
            | Self::ConstantCurvature { feature_cols, .. }
            | Self::Matern { feature_cols, .. }
            | Self::MeasureJet { feature_cols, .. }
            | Self::Duchon { feature_cols, .. }
            | Self::Pca { feature_cols, .. }
            | Self::TensorBSpline { feature_cols, .. } => feature_cols.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ByVariableSpec {
    Numeric,
    Level { value_bits: u64, label: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ByVarKind {
    Numeric {
        feature_col: usize,
    },
    Factor {
        feature_col: usize,
        ordered: bool,
        frozen_levels: Option<Vec<u64>>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactorSmoothSpec {
    pub continuous_cols: Vec<usize>,
    pub group_col: usize,
    pub marginal: BSplineBasisSpec,
    pub flavour: FactorSmoothFlavour,
    pub group_frozen_levels: Option<Vec<u64>>,
    /// Fit-time global-orthogonality chart `Z` for this term (`s(x) + fs(x, g)`
    /// overlap residualization, #978), in the post-joint-null-`Q` coordinates
    /// (the raw rebuild recomputes any `Q` itself; `fs` penalties are
    /// typically full-rank so `Q` is absent). Training-row dependent, hence
    /// persisted; replayed verbatim by `apply_global_smooth_identifiability`.
    #[serde(default)]
    pub frozen_global_orthogonality: Option<Array2<f64>>,
    /// `true` when nobody chose the shared marginal's size: it is the formula
    /// default's starting resolution, which the standard formula workflow
    /// refines from the converged fit's own evidence. An explicit `k=` is
    /// `false` and honoured verbatim.
    #[serde(default)]
    pub adaptive: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum FactorSmoothFlavour {
    /// Random factor smooth (`bs='fs'`).
    ///
    /// Written as an EMPTY STRUCT variant rather than a unit variant on
    /// purpose: it used to carry `m_null_penalty_orders: Vec<usize>` (#2791
    /// retired it — `m` is the marginal penalty order, and the null-penalty
    /// path is gated by `marginal.double_penalty`), and serde deserializes the
    /// old `{"Fs":{"m_null_penalty_orders":[2]}}` payload into an empty struct
    /// variant by ignoring the now-unknown field, whereas a unit variant would
    /// demand the bare string `"Fs"` and reject every model saved before that
    /// change.
    Fs {},
    Sz,
    Re,
    /// Per-level slope deviations of a factor-by smooth `s(x, by=g) + x`
    /// (docs/convergence_theory, Thm 4.1). Each level's smooth is centered
    /// against its own `[1_g, x·1_g]`, so the per-level linear directions live
    /// here instead: the design is `(x − c)·1_g` contrasted by an orthonormal
    /// Helmert `Q` (`G×(G−1)`, `1ᵀQ = 0`), under ONE identity penalty. In level
    /// coordinates `b = Qγ` that penalty is `‖γ‖² = Σ_g (b_g − b̄)²`, the
    /// exchangeable random-slope prior with a flat mean, the mean slope being
    /// the linear `x` term. Built by the term builder, never parsed.
    LevelSlopes,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorBSplineSpec {
    pub marginalspecs: Vec<BSplineBasisSpec>,
    #[serde(default)]
    pub periods: Vec<Option<f64>>,
    #[serde(default = "default_tensor_double_penalty")]
    pub double_penalty: bool,
    #[serde(default)]
    pub identifiability: TensorBSplineIdentifiability,
    #[serde(default)]
    pub penalty_decomposition: TensorBSplinePenaltyDecomposition,
    /// Whether nobody chose the margin sizes, so the standard workflow's
    /// resolution loop may refine them
    /// ([`crate::smooth::AdaptiveResolution::TensorIntervals`]).
    #[serde(default)]
    pub adaptive: bool,
}

pub(crate) const fn default_tensor_double_penalty() -> bool {
    true
}

impl Default for TensorBSplineSpec {
    fn default() -> Self {
        Self {
            marginalspecs: Vec::new(),
            periods: Vec::new(),
            double_penalty: default_tensor_double_penalty(),
            identifiability: TensorBSplineIdentifiability::default(),
            penalty_decomposition: TensorBSplinePenaltyDecomposition::default(),
            adaptive: false,
        }
    }
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub enum TensorBSplineIdentifiability {
    None,
    #[default]
    SumToZero,
    /// mgcv `ti(...)` semantics: a *tensor interaction* smooth that excludes the
    /// marginal main effects. A sum-to-zero constraint is applied to **each
    /// marginal basis independently** before forming the tensor product, so the
    /// resulting column space contains no function of a single variable alone —
    /// only the pure interaction survives. The realized identifiability
    /// transform is the Kronecker product `Z = Z₀ ⊗ Z₁ ⊗ … ⊗ Z_{d-1}` of the
    /// per-margin sum-to-zero null-space bases, which is exactly the
    /// reparameterization that turns the full-tensor design into the tensor
    /// product of the centered margins.
    MarginalSumToZero,
    FrozenTransform {
        transform: Array2<f64>,
    },
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TensorBSplinePenaltyDecomposition {
    /// mgcv `te(...)`: one overlapping Kronecker-product penalty per margin,
    /// `S_j` embedded against identities in the other tensor factors.
    #[default]
    MarginalKroneckerSum,
    /// mgcv `t2(...)`: split every marginal coefficient space into penalized
    /// range and penalty-null subspaces, then emit one disjoint tensor-subspace
    /// penalty for every non-empty penalized/null combination.
    Separable,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SmoothTermSpec {
    pub name: String,
    pub basis: SmoothBasisSpec,
    pub shape: ShapeSpec,
    /// Joint-null absorption rotation captured at fit time. `Some(Q)` means
    /// the fitted coefficient vector lives in `γ`-coordinates with
    /// `β_raw = Q · γ`; prediction must rotate the raw-basis design via
    /// `X_new = X_new_raw · Q` to match. `None` means either the smooth had
    /// no joint null space (penalty already full-rank) or rotation was
    /// suppressed (smooth carries shape constraints whose cone geometry
    /// would not survive an arbitrary orthogonal rotation). Persisted so
    /// `save → load → predict` is bit-equivalent to in-memory prediction.
    #[serde(default)]
    pub joint_null_rotation: Option<crate::basis::JointNullRotation>,
    /// The span-preserving parametric orthogonalization this term carries
    /// (#2747), when it takes that arm. Persisted so `save → load → predict`
    /// rebuilds the design the fitted coefficients belong to.
    #[serde(default)]
    pub frozen_parametric_residualization: Option<ParametricResidualizationChart>,
}

/// The predict-time replay record of a span-preserving parametric
/// orthogonalization (#2747): this term's realized block is `X·T − C·R`.
///
/// `T` is recorded here, beside `R`, rather than folded into the basis metadata
/// (#3001). The fit applies the term-local chart, the joint-null rotation `Q`
/// and `T` as three successive products, `((B·z_local)·Q)·T`, and floating-point
/// products do not reassociate: a replay that forms `B·(z_local·Q·T)` from one
/// composed chart rebuilds a design that differs from the fit's in the last
/// bits, so the saved model does not predict its own fitted values. The frozen
/// spec therefore keeps the local chart in its basis, `Q` on
/// [`SmoothTermSpec::joint_null_rotation`], and `T` here, and the replay applies
/// them in the fit's order.
///
/// `R` is TRAINING-ROW data and is never re-derived, for the same reason
/// `frozen_global_orthogonality` is not (#978): the fit already decided this
/// term's residualization, and rederiving it from prediction rows would
/// silently evaluate a different model. `C` itself IS rebuilt at the new rows —
/// that is what `C` is — from a recipe that is deterministic given the spec: the
/// intercept and owned linear axes come from
/// `build_parametric_constraint_block_for_term`, and the owner smooths are named
/// here rather than re-derived, because which owners bound is decided by a
/// cross-residual on the FIT rows.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParametricResidualizationChart {
    /// Indices into `TermCollectionSpec::smooth_terms` of the owner smooths
    /// whose realized designs joined the constraint block, in the order
    /// `build_constraint_block` stacked them.
    pub owner_terms: Vec<usize>,
    /// Whether the parametric block (intercept + owned linear axes) led the
    /// constraint block. Recorded rather than recomputed so a spec that changes
    /// shape cannot silently re-order the columns `correction`'s rows index.
    pub has_parametric_block: bool,
    /// `T`, `p × k`: the collection's coefficient chart, stated on the columns of
    /// the term-local build after its joint-null rotation.
    pub coefficient_transform: Array2<f64>,
    /// `R`, `q × k`, stated against the RAW constraint columns.
    pub correction: Array2<f64>,
    /// Whether `correction` has stopped being the value of the fixed projection
    /// on this term's design: set when an outer search moves the term's own
    /// basis parameters (its length scale or anisotropy) on a frozen spec.
    ///
    /// `R` is a function of the realized design, so it moves with those
    /// parameters while `C` and `T` do not (the gauge's own contract,
    /// `X_g(ψ) = P_C·X_local(ψ)·T0`). A frozen `R` replayed at a moved ψ forms
    /// `X(ψ)·T0 − C·R(ψ₀)`, which is not orthogonal to `C` and is not the design
    /// the outer search's incremental realizer or its ψ-derivatives describe
    /// (#2747, #3171). A stale correction is re-derived on the rows being built,
    /// which are the training rows whenever a search moved ψ; prediction never
    /// moves ψ and keeps the fit's `R` bit for bit. Never serialized: a saved
    /// chart is always current.
    #[serde(skip)]
    pub correction_is_stale: bool,
}

/// Which construction `apply_global_smooth_identifiability` chose to make one
/// term's realized block orthogonal to its constraint block.
///
/// Frozen with the block rather than re-decided per rebuild: the containment
/// test that picks between them is a function of the realized design, hence of
/// any basis parameter an outer search is moving, and a fit that re-decided it
/// per trial would step the model DIMENSION mid-search (`Delete` costs a
/// coefficient direction, `Residualize` costs none).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmoothCollectionGaugeArm {
    /// `X·Z`, `Z` spanning `null((XᵀC)ᵀ)` — free only under containment, and
    /// then identical to the pre-`76a520c45` path.
    Delete,
    /// `X·T − C·R`, span-preserving — always licensed.
    Residualize,
    /// `T0` was REPLAYED from a frozen [`ParametricResidualizationChart`], so
    /// which of the two constructions above originally derived it is not
    /// recorded anywhere (gam#2959).
    ///
    /// The chart is serialized and the arm is not, so a gauge rebuilt from a
    /// chart cannot state the original arm, and its SHAPE does not state it
    /// either: a `Delete` transform is always narrower than its input, but a
    /// `Residualize` one is `positive_spectral_frame_from_gram`, which drops the
    /// residual Gram's null directions and so can be narrower too. The two are
    /// therefore not distinguishable from `T` alone.
    ///
    /// Nothing is lost by saying so, because the arm has exactly one functional
    /// consumer — `derive_smooth_collection_coefficient_transform`, which
    /// DERIVES `T0` at the cold build — and a replayed gauge already carries the
    /// `T0` that derivation produced. `realize_smooth_collection_gauge` never
    /// reads the arm: it forms `X·T0 − C·R` and recomputes `R` from the moved
    /// design whichever construction chose `T0`. Asking the derivation for a
    /// frame under this arm is therefore a contradiction, and it refuses.
    Replayed,
}

/// The COLLECTION's gauge for one smooth term: the realized constraint block it
/// was made orthogonal to, and which construction did it.
///
/// # Why this is freezable, and why a term-local rebuild needs it
///
/// `C = [intercept | owned linear axes | owner smooths' realized blocks]` is a
/// function of the data and of OTHER terms — never of this term's own basis
/// parameters. So `C` is invariant along an outer search over this term's `ψ`
/// (a length scale, a curvature, a measure-jet dial), while the two objects
/// derived FROM it are not: `T` and `R` are both functions of the realized
/// design, so both move with `ψ`.
///
/// That asymmetry is the whole content of gam#2747's second half. The spatial
/// outer search rebuilds one term LOCALLY per trial and splices the result into
/// the collection design; a term-local build cannot see `C`, so before this
/// existed the splice replaced the design and its chart while leaving the
/// collection's `R` behind, and the fit shipped `X(ψ̂)·Z − C·R(ψ₀)` — a block
/// orthogonal to nothing, with `‖XᵀC‖/(‖X‖‖C‖)` measured at `4.15e-1` against
/// the `1e-8` bar the same step asserts whenever it applies a transform.
///
/// Carrying the ψ-INDEPENDENT half forward and re-deriving the ψ-dependent half
/// is therefore not an optimization — it is the only formulation under which
/// the criterion an outer search minimizes and the model the fit ships are the
/// same object.
#[derive(Debug, Clone)]
pub struct SmoothCollectionGauge {
    /// Which construction the collection chose.
    pub arm: SmoothCollectionGaugeArm,
    /// `C`, `n × q`, exactly as `build_constraint_block` stacked it.
    pub constraint_block: Array2<f64>,
    /// Indices into the collection's smooth terms of the owner smooths whose
    /// realized designs joined `C`, in stack order. Recorded for the same
    /// reason [`ParametricResidualizationChart::owner_terms`] is.
    pub owner_terms: Vec<usize>,
    /// Whether the parametric block led `C`.
    pub has_parametric_block: bool,
    /// The TERM-LOCAL identifiability chart the gauged block was derived ON —
    /// `z_local`, before this gauge composed its own `T` on top of it (gam#2760).
    ///
    /// The term's `BasisMetadata` records the COMPOSITION `z_local · Q · T0`, the
    /// chart its coefficients and penalties live in. A caller that rebuilds the
    /// design — a moving-`ψ` trial or a predict-time replay — must rebuild in
    /// `z_local`, then apply `Q`, the separately stored fixed
    /// [`Self::coefficient_transform`] and the row-space correction, in that
    /// order. Starting from the composition would apply `T0` twice, and even a
    /// composition applied once rounds differently from the fit's three products
    /// (#3001); `freeze_term_collection_from_design` freezes this chart for that
    /// reason.
    ///
    /// Measured before this existed, on a one-Duchon-term collection with
    /// `C = [1]` and the `Delete` arm: the replay spec carried
    /// `FrozenTransform(12, 11)`, the doubly-charted rebuild had orthogonality
    /// residual `1.5e-12` at the fit's own `ℓ` and `9.0e-1` one octave away. The
    /// term reached the splice one column short and every κ fixture on a Duchon
    /// term refused in 0.2 s.
    ///
    /// `None` means the term-local build applied no chart of its own. The radial
    /// families under `OrthogonalToParametric` defer entirely to this gauge and
    /// report an identity placeholder instead (`freeze_raw_spatial_metadata`), so
    /// for them this is `Some(I)`; either way it carries no rotation.
    ///
    /// Like `C` and the arm, this is ψ-INDEPENDENT: it is a center-space
    /// constraint (`1ᵀα = 0`, a linear-orthogonality frame) or a frozen replay
    /// chart, never a function of the realized design.
    pub local_identifiability_transform: Option<Array2<f64>>,
    /// The stage-2 joint-null absorption rotation `Q` the collection applied to
    /// this term's TERM-LOCAL build BEFORE it derived
    /// [`Self::coefficient_transform`] (gam#2760).
    ///
    /// The aggregation loop rotates the local design and penalties by `Q`, and
    /// `T0` is then derived on `X_local · Q`, so the complete fixed map from the
    /// local build's own coordinates to the collection's is `Q · T0`. Once the
    /// gauge has composed `Q · T0` into the term's metadata the term reports
    /// `None` for its own rotation, and `Q` cannot be recovered from the
    /// composition, so it travels here: a moving-ψ replay rebuilds in the local
    /// chart above, applies `Q`, and only then the fixed `T0` — the order the
    /// collection used.
    ///
    /// Measured before this existed, on the `kappa_loop_n_scaling` Duchon spec
    /// at the fit's OWN length scale: the replay put the unrotated block through
    /// the chart derived on the rotated one, every design column and every
    /// penalty block came out wrong (`‖ΔS‖_F/‖S‖_F` 0.69–1.41, nullities
    /// `[1,10,0,0,1] → [4,10,2,1,3]`), and the criterion sat 679 above the
    /// collection's at n = 1000 — the "route agreement" gap the joint κ search
    /// was then minimizing against.
    ///
    /// ψ-INDEPENDENT like the rest of this gauge: an orthogonal chart chosen once
    /// at the reference realization and never re-derived.
    pub joint_null_rotation: Option<crate::basis::JointNullRotation>,
    /// The collection coefficient chart derived at the fit's reference
    /// realization, in TERM-LOCAL coefficient coordinates.
    ///
    /// This is a coordinate section, not a statistical parameter.  A spatial
    /// outer move therefore replays this fixed `T0` and projects the moving
    /// value design on the LEFT through the fixed row-space complement of `C`:
    /// `X_g(psi) = P_C X_local(psi) T0`.  Re-deriving RRQR/eigenvectors
    /// `T(psi)` at every trial makes the objective depend on an arbitrary
    /// moving coefficient chart; after per-penalty Frobenius normalization it
    /// even changes the meaning of fixed `rho`.  Penalties and local inequality
    /// rows are consequently transported through this same fixed transform.
    pub coefficient_transform: Array2<f64>,
    /// The width of the TERM-LOCAL block this gauge was derived on, before the
    /// arm ran (gam#2760).
    ///
    /// The collection's stored width is
    /// `coefficient_transform.ncols()`. A moving-psi rebuild whose LOCAL width
    /// differs from this value is not the basis the fixed chart was derived on
    /// and is a defect; numerical rank may change at a trial, but it must never
    /// change the number or identity of coefficient coordinates.
    pub local_columns: usize,
}

#[derive(Debug, Clone)]
pub struct SmoothTerm {
    pub name: String,
    pub coeff_range: Range<usize>,
    pub shape: ShapeSpec,
    /// Active local penalty identities. Numerical and semantic channels are
    /// inseparable, including after a preceding candidate is dropped.
    pub active_penalties: Vec<ActivePenalty>,
    pub dropped_penalties: Vec<DroppedPenaltyInfo>,
    pub metadata: BasisMetadata,
    /// Optional term-local lower bounds for constrained coefficients.
    /// `-inf` means unconstrained.
    pub lower_bounds_local: Option<Array1<f64>>,
    /// Optional term-local inequality constraints in local coefficient coordinates.
    /// `A_local * beta_local >= b_local`.
    pub linear_constraints_local: Option<LinearInequalityConstraints>,
    /// Joint-null absorption rotation. `Some(Q)` records the orthonormal
    /// `(p_local × p_local)` matrix that was applied to this term's design
    /// and per-block penalties at construction time:
    /// `term_design ← X_raw · Q`, `active_penalties[k].matrix ← Qᵀ · S_raw · Q`.
    /// The smooth's coefficient vector therefore lives in the rotated
    /// (`γ`) coordinate system, with `β_raw = Q · γ` recovering the raw
    /// pre-rotation parameterization. `None` means either no joint null
    /// space (penalty already full-rank) or rotation was suppressed —
    /// suppression fires when the smooth carries shape constraints
    /// (lower bounds or local linear inequalities) that would lose their
    /// cone geometry under a general orthogonal rotation.
    ///
    /// Prediction-side replay: callers building a new-data design `X_new_raw`
    /// from the *raw* basis must right-multiply by `Q` to obtain
    /// `X_new = X_new_raw · Q` matching this term's coefficient system.
    ///
    /// Persistence replay: `freeze_term_collection_from_design` copies this
    /// rotation into `SmoothTermSpec`, which is serialized with fitted-model
    /// payloads and reused by the predict-time basis builder. Saved models
    /// therefore replay the same `X_new_raw · Q` transform as in-memory
    /// prediction.
    pub joint_null_rotation: Option<crate::basis::JointNullRotation>,
    /// Global-orthogonality transform that `apply_global_smooth_identifiability`
    /// applied to this term's design but could NOT embed into `metadata`
    /// (factor-smooth kinds: `sz` metadata is per-marginal, `fs` metadata has
    /// no transform slot — #978). `freeze_term_collection_from_design` copies
    /// it onto the term's basis spec (`frozen_global_orthogonality`) so the
    /// predict-side rebuild replays it instead of emitting the unresidualized
    /// (wider) design that the fitted coefficients no longer match.
    /// Chart convention is per kind: post-`Q` `Z` for `sz` (the raw rebuild
    /// reapplies `Q` itself, #700), full `Q·Z` chart for `fs`.
    pub unabsorbed_global_orthogonality: Option<Array2<f64>>,
    /// The span-preserving parametric orthogonalization applied to this term
    /// (#2747): its realized block is `X·T − C·R`.
    /// `freeze_term_collection_from_design` copies this onto
    /// `SmoothTermSpec::frozen_parametric_residualization` so a predict-time
    /// rebuild subtracts the same correction instead of emitting a design the
    /// fitted coefficients do not match.
    pub parametric_residualization: Option<ParametricResidualizationChart>,
    /// The ψ-INDEPENDENT half of the global step, exported so a TERM-LOCAL
    /// rebuild can put its result back into this collection's gauge instead of
    /// silently leaving it out (#2747). `None` when the collection applied no
    /// global transform to this term, and therefore also on every replay — a
    /// replay is already in the gauge by construction.
    ///
    /// This is deliberately NOT frozen onto `SmoothTermSpec`: it is a fit-time
    /// object for fit-time rebuilds. Predict-time replay is served by
    /// [`ParametricResidualizationChart`] / `frozen_global_orthogonality`,
    /// which carry the ψ-DEPENDENT half the fit settled on.
    pub collection_gauge: Option<SmoothCollectionGauge>,
}

impl SmoothTerm {

    /// Dimension of the **joint** null space of this term's active penalties:
    /// the coefficient directions penalized by *no* penalty. The smooth-component
    /// Wald test ([`crate::inference::smooth_test::wood_smooth_test`]) treats this
    /// many leading coefficients as genuine unpenalized fixed effects and tests
    /// them at full rank; the remainder is the penalized sub-block tested with a
    /// rank-`≈EDF` truncated pseudo-inverse.
    ///
    /// Because every penalty block `S_k` is positive semi-definite,
    /// `vᵀ(Σ_k S_k)v = Σ_k vᵀ S_k v = 0` iff `S_k v = 0` for *every* `k`; the
    /// joint null space is therefore exactly `null(Σ_k S_k)`, of dimension
    /// `p_local − rank(Σ_k S_k)`. This is the **intersection** of the per-penalty
    /// null spaces, not their sum.
    ///
    /// Summing the per-penalty `nullspace_dims` instead (the historical defect
    /// behind #1360) *unions* the null spaces and badly over-counts: a
    /// double-penalty smooth carries a bending penalty (null space = its
    /// polynomial part) plus a complementary null-space ridge (which penalizes
    /// exactly that polynomial part), so the two null spaces are disjoint and the
    /// joint null space is empty — yet the per-penalty dims sum to nearly
    /// `p_local`. Feeding that inflated count to the Wald test makes it test
    /// almost the whole shrunk block at full rank, manufacturing overwhelming
    /// "significance" for a term the fit drove to ~0 EDF.
    pub fn wald_unpenalized_dim(&self) -> usize {
        joint_unpenalized_dim(self.coeff_range.len(), &self.active_penalties)
    }

    /// The same joint null dimension read from each penalty's DECLARED null
    /// frame where its builder carried one, and from its spectrum only where
    /// none exists (gam#1561).
    ///
    /// [`Self::wald_unpenalized_dim`] reads `null(Σ_k S_k)` off the stored
    /// matrices. That is the right question to ask of a matrix and the wrong
    /// one to ask of a seminorm whose builder deliberately conditioned it. The
    /// Duchon builder places a ridge on its affine columns at
    /// `DUCHON_AFFINE_NATIVE_RIDGE_REL = √ε` so that, in its own words, the
    /// affine trend "stays in the effective null space while the slopes remain
    /// structurally (non-zero) penalized". `√ε` is six orders above the
    /// spectrum cutoff those directions are then read at, so the measurement
    /// returns `0` for a term whose builder declared an affine null space, and
    /// every consumer of the measurement — the Wald reference d.f., the EDF
    /// floor — loses the floor it was supposed to get.
    ///
    /// # What is computed
    ///
    /// For each active penalty take an orthonormal basis `N_k` of its null
    /// space: the declared [`ActivePenaltyInfo::structural_null_frame`] where
    /// the builder carried one, the measured null eigenvectors otherwise. Each
    /// `I − N_k N_kᵀ` is then the orthogonal projector onto that penalty's
    /// range, and
    ///
    /// ```text
    /// dim(∩_k null(S_k)) = p_local − rank(Σ_k (I − N_k N_kᵀ)).
    /// ```
    ///
    /// because a vector is killed by every projector exactly when it lies in
    /// every null space, and a sum of PSD matrices annihilates `v` only when
    /// each term does. This is the identity `wald_unpenalized_dim` already uses,
    /// with each `S_k` replaced by the projector onto the complement of its null
    /// space.
    ///
    /// Replacing the penalties by projectors is what removes the scale
    /// pathology rather than papering over it: `Σ_k S_k` has the builder's own
    /// `√ε` sitting in its spectrum, so any cutoff must decide whether `√ε·‖S‖`
    /// is a penalized direction, while a sum of orthogonal projectors has
    /// eigenvalues in `[0, K]` that are exactly `0` on the intersection and at
    /// least `1` off it. The rank is still read at
    /// `crate::basis::spectral_tolerance`, the crate's one penalty-spectrum
    /// cutoff, so no new tolerance enters; it is simply asked of a spectrum
    /// where the answer does not depend on it.
    ///
    /// With no declaration anywhere this returns exactly
    /// `wald_unpenalized_dim`, up to the rank of one well-separated spectrum
    /// agreeing with the rank of another.
    pub fn declared_unpenalized_dim(&self) -> usize {
        declared_joint_unpenalized_dim(self.coeff_range.len(), &self.active_penalties)
    }
}

/// Numeric core of [`SmoothTerm::wald_unpenalized_dim`]: the dimension of the
/// joint null space `∩_k null(S_k) = null(Σ_k S_k)` of a term's local penalty
/// blocks.
///
/// Every active penalty is stored as its full `p_local × p_local` block: the
/// filter keeps the symmetrized dense matrix of the certified
/// `ConstructiveQuadratic` (a tensor penalty is the materialized Kronecker
/// product, its factors ride along only as a spectral hint), and the design
/// builder places each one with `BlockwisePenalty::new`, which asserts that
/// shape. A block of any other shape is a construction defect, not a case with
/// a sensible default, so it is asserted here too rather than guessed.
pub(crate) fn joint_unpenalized_dim(p_local: usize, active_penalties: &[ActivePenalty]) -> usize {
    use gam_linalg::faer_ndarray::FaerEigh;
    if p_local == 0 {
        return 0;
    }
    if active_penalties.is_empty() {
        // No penalty ⇒ a wholly unpenalized (fixed-effect) block.
        return p_local;
    }
    // The covariance block the Wald test slices lives in this same coefficient
    // basis (post joint-null rotation), so the rank is computed in the right
    // metric.
    let mut s_total = Array2::<f64>::zeros((p_local, p_local));
    for penalty in active_penalties {
        let s = &penalty.matrix;
        assert_eq!(
            s.dim(),
            (p_local, p_local),
            "active penalty {:?} is {}×{} on a {p_local}-coefficient term",
            penalty.info.source,
            s.nrows(),
            s.ncols(),
        );
        s_total += s;
    }
    let symmetric = {
        let transpose = s_total.t().to_owned();
        (&s_total + &transpose) * 0.5
    };
    let (evals, _) = symmetric
        .eigh(faer::Side::Lower)
        .expect("symmetric eigendecomposition of a sum of certified PSD penalties");
    let max_abs = evals.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if max_abs == 0.0 {
        // All penalties identically zero ⇒ unpenalized block.
        return p_local;
    }
    // The joint null space is read at the crate's one penalty-spectrum rank
    // cutoff, so this dimension agrees with the ranks the term's penalties
    // carry everywhere else.
    let tol = crate::basis::spectral_tolerance(&evals);
    let rank = evals.iter().filter(|&&v| v > tol).count();
    p_local.saturating_sub(rank)
}

/// Numeric core of [`SmoothTerm::declared_unpenalized_dim`]: the same
/// intersection, read through each penalty's null-space PROJECTOR rather than
/// through the penalty itself.
///
/// Each penalty contributes `I − N_k N_kᵀ` where `N_k` is an orthonormal basis
/// of its null space, taken in this order:
///
/// 1. the declared `structural_null_frame`, which
///    `ConstructiveQuadratic::with_structural_null_frame` has already checked is
///    orthonormal against a band it derives from the frame itself, so `N N ᵀ` is
///    the orthogonal projector with no further work;
/// 2. the null eigenvectors the filter recorded, when the frame is absent or
///    sits in a different chart than this term's;
/// 3. the penalty's own spectrum, eigendecomposed here, when neither is
///    recorded. A penalty reaching branch 3 contributes exactly what it
///    contributes to [`joint_unpenalized_dim`], so a term with no declarations
///    at all gets the measured answer.
///
/// The frame is used only when it spans this term's chart
/// (`nrows() == p_local`). A frame in another chart describes another block's
/// coordinates, and rotating it here would be inventing a transform nobody
/// carried; that penalty falls through to its measurement instead.
pub(crate) fn declared_joint_unpenalized_dim(
    p_local: usize,
    active_penalties: &[ActivePenalty],
) -> usize {
    use gam_linalg::faer_ndarray::FaerEigh;
    if p_local == 0 {
        return 0;
    }
    if active_penalties.is_empty() {
        // No penalty ⇒ a wholly unpenalized (fixed-effect) block.
        return p_local;
    }
    let mut range_total = Array2::<f64>::zeros((p_local, p_local));
    for penalty in active_penalties {
        let in_chart = |basis: &&Array2<f64>| basis.nrows() == p_local && basis.ncols() <= p_local;
        let recorded = penalty
            .info
            .structural_null_frame
            .as_ref()
            .filter(in_chart)
            .or_else(|| penalty.null_eigenvectors.as_ref().filter(in_chart));
        let null_basis = match recorded {
            Some(basis) => basis.clone(),
            None => {
                let s = &penalty.matrix;
                assert_eq!(
                    s.dim(),
                    (p_local, p_local),
                    "active penalty {:?} is {}×{} on a {p_local}-coefficient term",
                    penalty.info.source,
                    s.nrows(),
                    s.ncols(),
                );
                let symmetric = {
                    let transpose = s.t().to_owned();
                    (s + &transpose) * 0.5
                };
                let (evals, evecs) = symmetric
                    .eigh(faer::Side::Lower)
                    .expect("symmetric eigendecomposition of a certified PSD penalty");
                let tol = crate::basis::spectral_tolerance(&evals);
                let columns: Vec<usize> = (0..p_local).filter(|&i| evals[i] <= tol).collect();
                let mut basis = Array2::<f64>::zeros((p_local, columns.len()));
                for (slot, &column) in columns.iter().enumerate() {
                    basis.column_mut(slot).assign(&evecs.column(column));
                }
                basis
            }
        };
        // `I − N Nᵀ`: the orthogonal projector onto this penalty's range. Its
        // eigenvalues are exactly 0 on the penalty's null space and exactly 1
        // off it, so the sum below separates the intersection from everything
        // else by a full unit rather than by the penalty's own scale.
        let mut projector = Array2::<f64>::eye(p_local);
        projector -= &null_basis.dot(&null_basis.t());
        range_total += &projector;
    }
    let (evals, _) = range_total
        .eigh(faer::Side::Lower)
        .expect("symmetric eigendecomposition of a sum of orthogonal projectors");
    let tol = crate::basis::spectral_tolerance(&evals);
    let rank = evals.iter().filter(|&&v| v > tol).count();
    p_local.saturating_sub(rank)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PenaltyBlockInfo {
    pub global_index: usize,
    pub termname: Option<String>,
    pub penalty: ActivePenaltyInfo,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DroppedPenaltyBlockInfo {
    pub termname: Option<String>,
    pub penalty: DroppedPenaltyInfo,
}

#[derive(Debug, Clone)]
pub struct SmoothDesign {
    pub term_designs: Vec<DesignMatrix>,
    /// Per-term block-local penalties.  Each `col_range` is relative to the
    /// smooth block (i.e. indexing into the concatenation of `term_designs`).
    pub penalties: Vec<BlockwisePenalty>,
    pub nullspace_dims: Vec<usize>,
    pub penaltyinfo: Vec<PenaltyBlockInfo>,
    pub dropped_penaltyinfo: Vec<DroppedPenaltyBlockInfo>,
    pub terms: Vec<SmoothTerm>,
    /// Optional smooth-block lower bounds in smooth coefficient coordinates.
    /// Length equals `total_smooth_cols()` when present.
    pub coefficient_lower_bounds: Option<Array1<f64>>,
    /// Optional smooth-block inequality constraints:
    /// `A_smooth * beta_smooth >= b`.
    pub linear_constraints: Option<LinearInequalityConstraints>,
}

impl SmoothDesign {
    pub fn total_smooth_cols(&self) -> usize {
        self.term_designs.iter().map(DesignMatrix::ncols).sum()
    }
    pub fn nrows(&self) -> usize {
        self.term_designs.first().map_or(0, DesignMatrix::nrows)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RawSmoothDesign {
    pub term_designs: Vec<DesignMatrix>,
    /// Sum of every fixed affine term contribution on the realized rows.
    pub affine_offset: Array1<f64>,
    /// Per-term block-local penalties.  Each `col_range` is relative to the
    /// smooth block (i.e. indexing into the concatenation of `term_designs`).
    pub penalties: Vec<BlockwisePenalty>,
    pub nullspace_dims: Vec<usize>,
    pub penaltyinfo: Vec<PenaltyBlockInfo>,
    pub dropped_penaltyinfo: Vec<DroppedPenaltyBlockInfo>,
    pub terms: Vec<SmoothTerm>,
    pub coefficient_lower_bounds: Option<Array1<f64>>,
    pub linear_constraints: Option<LinearInequalityConstraints>,
}

/// Penalty-source tag of the latent-scale ridge a `bounded()` coefficient
/// carries under [`BoundedCoefficientPriorSpec::Shrinkage`].
pub const BOUNDED_SHRINKAGE_PENALTY_SOURCE: &str = "BoundedShrinkage";

/// The prior a `bounded()` coefficient carries on its interval chart.
///
/// There is no flat-chart variant: a flat prior on the logit chart is improper,
/// because the likelihood tends to a positive constant as the chart runs to
/// either rail (gam#3923). Nor is there a log-Jacobian variant, flat on the box
/// pulled back to the chart: its mode on the chart is not the box posterior's
/// mean (gam#3479). `bounded(x, min, max, prior=uniform)` is flat on the box of
/// the coefficient in its own coordinate instead, which the formula parser
/// lowers to the box-constrained linear term
/// `linear(x, min, max, double_penalty=false)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BoundedCoefficientPriorSpec {
    /// The formula default: a Gaussian prior on the latent logit coordinate,
    /// centred at the null, whose precision REML estimates like any other
    /// smoothing parameter. The null is `beta = 0` when zero lies strictly
    /// inside `(min, max)`; otherwise zero is not an admissible value and the
    /// prior centres at the box midpoint, the latent origin.
    Shrinkage,
    /// A `Beta(a, b)` prior on the normalized coefficient `z = (beta - min) /
    /// (max - min)`. A prior flat on the box is not carried here: it is the
    /// unpenalised boxed `linear()` coefficient (#3479).
    Beta {
        a: f64,
        b: f64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub enum LinearCoefficientGeometry {
    #[default]
    Unconstrained,
    Bounded {
        min: f64,
        max: f64,
        prior: BoundedCoefficientPriorSpec,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearTermSpec {
    pub name: String,
    /// Primary feature column index. For Wilkinson-Rogers `:` interaction
    /// terms (`a:b[:c...]`) this is the first column in `feature_cols`; the
    /// realized design column is the elementwise product across every entry
    /// of `feature_cols`. Plain (non-interaction) linear terms set
    /// `feature_cols == vec![feature_col]`.
    pub feature_col: usize,
    /// Full list of columns whose elementwise product yields this term's
    /// design column. `len() >= 1`; `len() == 1` is a plain linear effect.
    #[serde(default)]
    pub feature_cols: Vec<usize>,
    /// Categorical-level gates for a factor-aware `:` interaction.
    ///
    /// Each `(col, level_bits)` multiplies the realized design column by the
    /// indicator `1[canonical_level_bits(data[row, col]) == level_bits]` (the
    /// canonical key collapses `-0.0`/`+0.0` and NaN payloads so numerically
    /// equal codes name one level; see `gam_data::canonical_level_bits`). This
    /// is how a
    /// `factor:x` (or `factor:factor`) interaction is expanded: `build_termspec`
    /// emits one `LinearTermSpec` per surviving cell of the categorical
    /// operand(s) (treatment-coded, first level dropped per factor), each
    /// carrying the numeric operands in `feature_cols` and the cell's level
    /// gate(s) here. Empty for a plain numeric `:` interaction or main effect,
    /// in which case the realized column is exactly the numeric product.
    #[serde(default)]
    pub categorical_levels: Vec<(usize, u64)>,
    /// Zero-centered shrinkage ridge on the effect's function mass with a
    /// REML-selected `λ`. Formula terms carry it by default so the null is
    /// recoverable (SPEC rules 12, 14); `linear(x, double_penalty=false)` opts
    /// out. A saved model that predates the field was fitted without it, so the
    /// serde default stays `false`.
    #[serde(default = "default_linear_term_double_penalty")]
    pub double_penalty: bool,
    #[serde(default)]
    pub coefficient_geometry: LinearCoefficientGeometry,
    #[serde(default)]
    pub coefficient_min: Option<f64>,
    #[serde(default)]
    pub coefficient_max: Option<f64>,
    /// The term's empirical function mass (`n⁻¹bᵀb` on the TRAINING design
    /// column), captured once at fit time by
    /// [`crate::smooth::freeze_term_collection_from_design`] and baked into the
    /// frozen/saved spec. `None` while a spec is still being resolved during
    /// fitting (before freezing) or for a `double_penalty=false` term, which
    /// carries no ridge and never needs a mass.
    ///
    /// A rebuild of this term's design column at PREDICT time (a held-out
    /// grid, a small group/class-anchor set, a single test row, …) must reuse
    /// this persisted value rather than recomputing it from the evaluation
    /// rows: a covariate that varies fine across the training set can easily
    /// be constant across a tiny evaluation subset by chance, and recomputing
    /// there would misfire the fit-time "identically zero" identifiability
    /// guard on a perfectly good term (#1561 REF_ERROR/METRIC_OFF triage).
    #[serde(default)]
    pub frozen_function_mass: Option<f64>,
}

impl LinearTermSpec {
    /// Return the effective list of feature columns. Backfills from
    /// `feature_col` for legacy specs that predate the multi-column field.
    pub fn effective_feature_cols(&self) -> Vec<usize> {
        if self.feature_cols.is_empty() {
            vec![self.feature_col]
        } else {
            self.feature_cols.clone()
        }
    }

    /// Whether this term owns a one-column penalty block in the realized
    /// design: the function-mass ridge of a `double_penalty` term, or the
    /// latent-scale ridge a `bounded()` coefficient carries under the default
    /// [`BoundedCoefficientPriorSpec::Shrinkage`] prior. The design builder
    /// emits exactly one block per such term, in term order, ahead of the
    /// random-effect ridges.
    pub fn owns_penalty_block(&self) -> bool {
        self.double_penalty
            || matches!(
                self.coefficient_geometry,
                LinearCoefficientGeometry::Bounded {
                    prior: BoundedCoefficientPriorSpec::Shrinkage,
                    ..
                }
            )
    }

    /// Realize this linear term's `(n,)` design column from `data`.
    ///
    /// The column is the elementwise product of every numeric feature column
    /// (`effective_feature_cols`) gated by the categorical-level indicators in
    /// `categorical_levels`: each `(col, level_bits)` multiplies the running
    /// column by `1[canonical_level_bits(data[row, col]) == level_bits]` (signed
    /// zero / NaN canonicalized so numerically equal codes match). A plain numeric
    /// term (no `categorical_levels`) reduces to the bare product, matching the
    /// historical behaviour. A pure categorical interaction (empty
    /// `feature_cols`, non-empty `categorical_levels`) reduces to the cell
    /// indicator. Bounds are validated here; the returned column has length
    /// `data.nrows()`.
    pub fn realized_design_column(&self, data: ArrayView2<'_, f64>) -> Result<Array1<f64>, String> {
        let n = data.nrows();
        let p = data.ncols();
        let bounds = |col: usize| -> Result<(), String> {
            if col >= p {
                Err(format!(
                    "linear term '{}' feature column {} out of bounds for {} columns",
                    self.name, col, p
                ))
            } else {
                Ok(())
            }
        };

        // Numeric operands. When `categorical_levels` is set we treat
        // `feature_cols` as the (possibly empty) numeric operand list and start
        // from a column of ones; otherwise we preserve the legacy backfill from
        // `feature_col` so a plain term with no `feature_cols` still resolves.
        let mut column = if self.categorical_levels.is_empty() {
            let cols = self.effective_feature_cols();
            for &c in &cols {
                bounds(c)?;
            }
            let mut acc = data.column(cols[0]).to_owned();
            for &c in cols.iter().skip(1) {
                acc *= &data.column(c);
            }
            acc
        } else {
            let mut acc = Array1::<f64>::ones(n);
            for &c in &self.feature_cols {
                bounds(c)?;
                acc *= &data.column(c);
            }
            acc
        };

        for &(col, level_bits) in &self.categorical_levels {
            bounds(col)?;
            // Canonicalize the stored key once (loop-invariant) so the gate is
            // robust to level sets interned before signed-zero canonicalization
            // landed, not just to canonical data rows (#2146).
            let level_bits = gam_data::canonical_level_bits(f64::from_bits(level_bits));
            let gate = data.column(col);
            for (out, &v) in column.iter_mut().zip(gate.iter()) {
                if gam_data::canonical_level_bits(v) != level_bits {
                    *out = 0.0;
                }
            }
        }

        Ok(column)
    }
}

pub(crate) const fn default_linear_term_double_penalty() -> bool {
    false
}

pub(crate) const fn default_pca_chunk_size() -> usize {
    4096
}

/// Random-effects term specification.
///
/// The selected feature column is interpreted as a categorical grouping variable.
/// The term contributes a full one-hot dummy block, one column per level, with
/// a REML-estimated identity ridge on the group coefficients (i.i.d. Gaussian
/// random effects).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RandomEffectTermSpec {
    pub name: String,
    pub feature_col: usize,
    /// Optional fixed kept-level set (sorted by f64 bit pattern) captured at fit time.
    /// When present, prediction uses exactly these columns to avoid design drift.
    #[serde(default)]
    pub frozen_levels: Option<Vec<u64>>,
    /// Whether an *unseen* level of this grouping column is tolerated at predict
    /// time (encoded as an out-of-vocabulary code and shrunk toward the
    /// population mean) instead of raising a schema mismatch.
    ///
    /// Only a genuine random effect — `group(g)`/`s(g, bs="re")` — is
    /// lenient: the held-out-group policy is a deliberate contract. A FIXED
    /// categorical factor — a bare `+ g` OR an explicit `factor(g)` — although
    /// materialized as a penalized one-hot block, must raise on an
    /// out-of-vocabulary level at predict rather than being silently mapped to
    /// the factor's centering point (#2102/#2137). For a string factor the typed
    /// schema encode rejects the unseen level upstream; for a numeric-coded
    /// `factor(year)` the reject is enforced by `build_random_effect_block`,
    /// which owns the frozen vocabulary.
    pub lenient_unseen: bool,
}

pub(crate) fn validate_measure_jet_positive_vec_len(
    label: &str,
    term_name: &str,
    field: &str,
    values: &[f64],
    expected: usize,
) -> Result<(), String> {
    if values.len() != expected {
        return Err(SmoothError::invalid_config(format!(
            "{label} term '{term_name}' frozen MeasureJet {field} has length {}, expected {expected}",
            values.len()
        ))
        .into());
    }
    if values
        .iter()
        .any(|value| !(value.is_finite() && *value > 0.0))
    {
        return Err(SmoothError::invalid_config(format!(
            "{label} term '{term_name}' frozen MeasureJet {field} values must be positive and finite"
        ))
        .into());
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TermCollectionSpec {
    pub linear_terms: Vec<LinearTermSpec>,
    pub random_effect_terms: Vec<RandomEffectTermSpec>,
    pub smooth_terms: Vec<SmoothTermSpec>,
    /// Which part of the design carries the model's constant level. Saved
    /// before this field existed means the global intercept.
    #[serde(default)]
    pub level: ModelLevel,
}

/// Where a model's constant level lives.
///
/// The constant is carried at most once, and always in an unpenalized
/// direction, so a shift of the response shifts the fit and nothing else: it
/// is the unpenalized all-ones column, and every other term is centred against
/// it. A formula that removes the intercept (`0 + …`, `… - 1`) still keeps it
/// when some term spans the constant: a fixed factor block (`+ g`,
/// `factor(g)`, or the main effect of a factor `by=`), a
/// pure-indicator interaction over the full level cross (`g:h`), or a
/// B-spline / tensor smooth whose gauge would keep the constant (the default
/// sum-to-zero centring, or `identifiability=none`). Such a model has the
/// column space the formula asked for, with only the constant free; every
/// other direction keeps its default penalty (a full-level ridge beside the
/// intercept is the ridge on the level contrasts).
///
/// Only when no term spans the constant is it removed (`NoIntercept`): every
/// effect then passes through the origin, as a parametric no-intercept fit
/// does. A genuine random effect (`group(g)`) never spans it: its
/// levels are mean-zero deviations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ModelLevel {
    #[default]
    Intercept,
    NoIntercept,
}

pub(crate) fn validate_smooth_basis_frozen(
    basis: &SmoothBasisSpec,
    label: &str,
    term_name: &str,
) -> Result<(), String> {
    if let Err(error) = basis.validate_scale_configuration() {
        return Err(SmoothError::invalid_config(format!(
            "{label} term '{term_name}' has an invalid scale contract: {error}"
        ))
        .into());
    }
    match basis {
        SmoothBasisSpec::ByVariable { inner, .. }
        | SmoothBasisSpec::FactorSumToZero { inner, .. } => {
            validate_smooth_basis_frozen(inner, label, term_name)
        }
        SmoothBasisSpec::BSpline1D { spec, .. } => {
            if !matches!(
                spec.knotspec,
                BSplineKnotSpec::Provided(_)
                    | BSplineKnotSpec::PeriodicUniform { .. }
                    | BSplineKnotSpec::NaturalCubicRegression { .. }
            ) {
                return Err(format!(
                    "{label} term '{term_name}' is not frozen: BSpline knotspec must be Provided, PeriodicUniform, or NaturalCubicRegression"
                ));
            }
            Ok(())
        }
        SmoothBasisSpec::ThinPlate { spec, .. } => {
            if !matches!(spec.center_strategy, CenterStrategy::UserProvided(_)) {
                return Err(format!(
                    "{label} term '{term_name}' is not frozen: ThinPlate centers must be UserProvided"
                ));
            }
            if matches!(
                spec.identifiability,
                SpatialIdentifiability::OrthogonalToParametric
            ) {
                return Err(format!(
                    "{label} term '{term_name}' is not frozen: ThinPlate identifiability must be FrozenTransform or None"
                ));
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

impl TermCollectionSpec {
    /// Whether any linear term carries the bounded coefficient geometry (an
    /// exact interval transform), which routes the fit through the latent
    /// bounded-coefficient path and disables the closed forms that assume an
    /// unconstrained coefficient.
    pub fn has_bounded_linear_terms(&self) -> bool {
        self.linear_terms.iter().any(|term| {
            matches!(
                term.coefficient_geometry,
                LinearCoefficientGeometry::Bounded { .. }
            )
        })
    }

    /// The terms whose coefficients are restricted to less than the whole space:
    /// a linear term with a box or a [`LinearCoefficientGeometry::Bounded`]
    /// interval, and a smooth with a shape.
    fn constrained_terms(&self) -> impl Iterator<Item = &str> {
        let linear = self.linear_terms.iter().filter(|term| {
            term.coefficient_min.is_some()
                || term.coefficient_max.is_some()
                || matches!(
                    term.coefficient_geometry,
                    LinearCoefficientGeometry::Bounded { .. }
                )
        });
        let smooth = self.smooth_terms.iter().filter(|term| !term.shape.is_none());
        linear
            .map(|term| term.name.as_str())
            .chain(smooth.map(|term| term.name.as_str()))
    }

    /// Refuses constrained terms in a model whose solver does not read their
    /// constraints and would fit the coefficients as if they were free.
    pub fn refuse_constrained_terms<'a>(
        model: &str,
        specs: impl IntoIterator<Item = &'a Self>,
    ) -> Result<(), String> {
        let terms: std::collections::BTreeSet<&str> =
            specs.into_iter().flat_map(Self::constrained_terms).collect();
        if terms.is_empty() {
            return Ok(());
        }
        Err(format!(
            "{model} does not support constrained terms, and these are constrained: {}. Remove \
             shape=, min=/max=, bounded(), nonnegative() or nonpositive() from them",
            terms.into_iter().collect::<Vec<_>>().join(", ")
        ))
    }

    /// Global penalty-block index (and so smoothing-parameter index) of the
    /// ridge owned by `random_effect_terms[term_idx]`.
    ///
    /// The realized layout is one block per penalty-owning linear term
    /// ([`LinearTermSpec::owns_penalty_block`]), then one `RandomEffectRidge`
    /// per random-effect term in term order, then the smooth penalties.
    pub fn random_effect_penalty_index(&self, term_idx: usize) -> usize {
        self.linear_terms
            .iter()
            .filter(|term| term.owns_penalty_block())
            .count()
            + term_idx
    }

    /// Return every feature column that is interpreted as a categorical factor
    /// anywhere in this frozen term collection, together with its known levels.
    ///
    /// This is the single structural walk for consumers that must synthesize
    /// valid rows from a saved spec (summary replay, representative designs,
    /// and similar tooling).  Factor state is not confined to smooth terms:
    /// categorical main effects live in `random_effect_terms`, factor-aware
    /// linear interactions carry level gates in `categorical_levels`, and
    /// smooth factors may sit under arbitrarily nested basis wrappers.  A
    /// caller that scans only one of those carriers can fabricate a value that
    /// belongs to no frozen level and make an otherwise valid design replay
    /// fail (gam#2787).
    ///
    /// Stored keys are canonicalized with [`gam_data::canonical_level_bits`]
    /// before unioning, so signed zero and NaN payload aliases name one level,
    /// exactly as the corresponding design gates do.  Columns without any
    /// frozen/gated level are omitted; in particular, numeric `by=` columns and
    /// continuous factor-smooth coordinates are not factors.
    pub fn frozen_factor_levels_by_col(&self) -> BTreeMap<usize, Vec<u64>> {
        let mut levels = BTreeMap::<usize, BTreeSet<u64>>::new();
        let mut record = |col: usize, bits: &[u64]| {
            if bits.is_empty() {
                return;
            }
            let entry = levels.entry(col).or_default();
            entry.extend(
                bits.iter()
                    .map(|&bits| gam_data::canonical_level_bits(f64::from_bits(bits))),
            );
        };

        for linear in &self.linear_terms {
            for &(col, bits) in &linear.categorical_levels {
                record(col, &[bits]);
            }
        }
        for random_effect in &self.random_effect_terms {
            if let Some(frozen) = &random_effect.frozen_levels {
                record(random_effect.feature_col, frozen);
            }
        }
        for smooth in &self.smooth_terms {
            collect_smooth_basis_frozen_factor_levels(&smooth.basis, &mut record);
        }

        levels
            .into_iter()
            .map(|(col, levels)| (col, levels.into_iter().collect()))
            .collect()
    }

    /// Write this collection's topology identity into a warm-start cache
    /// fingerprint (#869).
    ///
    /// The persistent warm-start `cache_key` hashes only family + raw input
    /// dimensions, so two fits on the same data that differ *only* in their
    /// smooth topology (the `s(..., type=AUTO)` candidate enumeration: sphere
    /// vs torus vs euclidean vs duchon) collide on one key and seed each other
    /// with geometrically incompatible β/ρ. Folding the per-term structural
    /// kind + feature columns + linear/random-effect counts into the shape hash
    /// gives each candidate its own key, so the screen→full-refit reuse of one
    /// candidate is preserved while cross-candidate contamination is removed.
    /// Only the structural identity is hashed (not fitted coefficients or
    /// frozen knot values), so a refit of the *same* topology still hits.
    pub fn write_structural_shape_hash(&self, h: &mut gam_runtime::warm_start::Fingerprinter) {
        h.write_str("term-collection");
        h.write_usize(self.linear_terms.len());
        for linear in &self.linear_terms {
            h.write_str(&linear.name);
        }
        h.write_usize(self.random_effect_terms.len());
        h.write_usize(self.smooth_terms.len());
        for smooth in &self.smooth_terms {
            h.write_str(&smooth.name);
            h.write_str(smooth.basis.structural_kind());
            for col in smooth.basis.structural_feature_cols() {
                h.write_usize(col);
            }
        }
    }

    /// Validate that a term collection spec represents a fully frozen model
    /// (i.e. all knots/centers are pre-computed, identifiability transforms are
    /// baked in, and random-effect levels are fixed).
    pub fn validate_frozen(&self, label: &str) -> Result<(), String> {
        for linear in &self.linear_terms {
            if let (Some(min), Some(max)) = (linear.coefficient_min, linear.coefficient_max)
                && (!min.is_finite() || !max.is_finite() || min > max)
            {
                return Err(SmoothError::invalid_config(format!(
                    "{label} linear term '{}' has invalid coefficient constraint [{min}, {max}]",
                    linear.name
                ))
                .into());
            }
            if let Some(min) = linear.coefficient_min
                && !min.is_finite()
            {
                return Err(SmoothError::invalid_config(format!(
                    "{label} linear term '{}' has non-finite coefficient minimum {min}",
                    linear.name
                ))
                .into());
            }
            if let Some(max) = linear.coefficient_max
                && !max.is_finite()
            {
                return Err(SmoothError::invalid_config(format!(
                    "{label} linear term '{}' has non-finite coefficient maximum {max}",
                    linear.name
                ))
                .into());
            }
            if let LinearCoefficientGeometry::Bounded { min, max, prior } =
                &linear.coefficient_geometry
            {
                if !min.is_finite() || !max.is_finite() || min >= max {
                    return Err(SmoothError::invalid_config(format!(
                        "{label} bounded term '{}' has invalid bounds [{min}, {max}]",
                        linear.name
                    ))
                    .into());
                }
                match prior {
                    BoundedCoefficientPriorSpec::Shrinkage => {}
                    BoundedCoefficientPriorSpec::Beta { a, b } => {
                        if !a.is_finite() || !b.is_finite() || *a < 1.0 || *b < 1.0 {
                            return Err(SmoothError::invalid_config(format!(
                                "{label} bounded term '{}' has invalid Beta prior ({a}, {b})",
                                linear.name
                            ))
                            .into());
                        }
                    }
                }
            }
        }
        for st in &self.smooth_terms {
            if let Err(error) = st.basis.validate_scale_configuration() {
                return Err(SmoothError::invalid_config(format!(
                    "{label} term '{}' has an invalid scale contract: {error}",
                    st.name
                ))
                .into());
            }
            match &st.basis {
                SmoothBasisSpec::ByVariable { inner, .. } => {
                    validate_smooth_basis_frozen(inner, label, &st.name)?;
                    let nested = SmoothTermSpec {
            frozen_parametric_residualization: None,
                        name: st.name.clone(),
                        basis: (**inner).clone(),
                        shape: st.shape.clone(),
                        joint_null_rotation: None,
                    };
                    TermCollectionSpec {
                        linear_terms: Vec::new(),
                        random_effect_terms: Vec::new(),
                        smooth_terms: vec![nested],
                        level: Default::default(),
                    }
                    .validate_frozen(label)?;
                }
                SmoothBasisSpec::FactorSumToZero { inner, levels, .. } => {
                    if levels.len() < 2 {
                        return Err(format!(
                            "{label} term '{}' has invalid frozen sz levels",
                            st.name
                        ));
                    }
                    validate_smooth_basis_frozen(inner, label, &st.name)?;
                }
                SmoothBasisSpec::BSpline1D { spec, .. } => {
                    if !matches!(
                        spec.knotspec,
                        BSplineKnotSpec::Provided(_)
                            | BSplineKnotSpec::PeriodicUniform { .. }
                            | BSplineKnotSpec::NaturalCubicRegression { .. }
                    ) {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' is not frozen: BSpline knotspec must be Provided, PeriodicUniform, or NaturalCubicRegression",
                            st.name
                        ))
                        .into());
                    }
                }
                SmoothBasisSpec::ThinPlate {
                    spec, input_scale, ..
                } => {
                    if input_scale.is_none() {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' is not frozen: ThinPlate input_scale is missing",
                            st.name
                        ))
                        .into());
                    }
                    if !matches!(spec.center_strategy, CenterStrategy::UserProvided(_)) {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' is not frozen: ThinPlate centers must be UserProvided",
                            st.name
                        ))
                        .into());
                    }
                    if matches!(
                        spec.identifiability,
                        SpatialIdentifiability::OrthogonalToParametric
                    ) {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' is not frozen: ThinPlate identifiability must be FrozenTransform or None",
                            st.name
                        ))
                        .into());
                    }
                }
                SmoothBasisSpec::Sphere { spec, .. } => {
                    if !matches!(spec.center_strategy, CenterStrategy::UserProvided(_)) {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' is not frozen: Sphere centers must be UserProvided",
                            st.name
                        ))
                        .into());
                    }
                    if matches!(spec.method, crate::basis::SphereMethod::Harmonic)
                        && spec.max_degree.is_none_or(|d| d == 0)
                    {
                        return Err(format!(
                            "{label} term '{}' is not frozen: sphere max_degree must be positive",
                            st.name
                        ));
                    }
                }
                SmoothBasisSpec::ConstantCurvature { spec, .. } => {
                    if !matches!(spec.center_strategy, CenterStrategy::UserProvided(_)) {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' is not frozen: ConstantCurvature centers must be UserProvided",
                            st.name
                        ))
                        .into());
                    }
                    if !(spec.length_scale.is_finite() && spec.length_scale > 0.0) {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' is not frozen: ConstantCurvature length_scale must be the realized positive value",
                            st.name
                        ))
                        .into());
                    }
                }
                SmoothBasisSpec::MeasureJet {
                    spec, input_scale, ..
                } => {
                    if input_scale.is_none() {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' is not frozen: MeasureJet input_scale is missing",
                            st.name
                        ))
                        .into());
                    }
                    let centers = match &spec.center_strategy {
                        CenterStrategy::UserProvided(centers) => centers,
                        _ => {
                            return Err(SmoothError::invalid_config(format!(
                                "{label} term '{}' is not frozen: MeasureJet centers must be UserProvided",
                                st.name
                            ))
                            .into());
                        }
                    };
                    if centers.nrows() == 0 {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' is not frozen: MeasureJet centers are empty",
                            st.name
                        ))
                        .into());
                    }
                    if !(spec.length_scale.is_finite() && spec.length_scale > 0.0) {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' is not frozen: MeasureJet length_scale must be the realized positive value",
                            st.name
                        ))
                        .into());
                    }
                    // Exact replay needs the fit-data penalty quadrature and
                    // normalization payload (`BasisMetadata::MeasureJet`).
                    let frozen = spec.frozen_quadrature.as_ref().ok_or_else(|| {
                        SmoothError::invalid_config(format!(
                            "{label} term '{}' is not frozen: MeasureJet frozen_quadrature payload is missing",
                            st.name
                        ))
                    })?;
                    if frozen.masses.len() != centers.nrows() {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' frozen MeasureJet has {} masses for {} centers",
                            st.name,
                            frozen.masses.len(),
                            centers.nrows()
                        ))
                        .into());
                    }
                    let total_mass = frozen.masses.sum();
                    if frozen
                        .masses
                        .iter()
                        .any(|mass| !(mass.is_finite() && *mass >= 0.0))
                        || !(total_mass.is_finite() && total_mass > 0.0)
                    {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' frozen MeasureJet masses must be finite, nonnegative, and have positive total mass",
                            st.name
                        ))
                        .into());
                    }
                    let n_levels = frozen.eps_band.len();
                    if n_levels == 0
                        || frozen
                            .eps_band
                            .iter()
                            .any(|eps| !(eps.is_finite() && *eps > 0.0))
                    {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' frozen MeasureJet eps_band must be nonempty, finite, and positive",
                            st.name
                        ))
                        .into());
                    }
                    for (idx, pair) in frozen.eps_band.windows(2).enumerate() {
                        if pair[1] <= pair[0] {
                            return Err(SmoothError::invalid_config(format!(
                                "{label} term '{}' frozen MeasureJet eps_band is not strictly ascending at {idx}: {} then {}",
                                st.name,
                                pair[0],
                                pair[1]
                            ))
                            .into());
                        }
                    }
                    validate_measure_jet_positive_vec_len(
                        label,
                        &st.name,
                        "support_means",
                        &frozen.support_means,
                        n_levels,
                    )?;
                    // Mode predicate MUST match the builder's
                    // (`measure_jet_multiscale_mode`): per-level/multiscale is the
                    // explicit `spec.multiscale` opt-in (#1116). In single-scale
                    // mode the builder emits a single FUSED penalty (empty
                    // per-level scales + `fused_penalty_normalization_scale:
                    // Some`); only the multiscale opt-in carries `n_levels`
                    // per-level scales.
                    let per_level = crate::basis::measure_jet_multiscale_mode(spec);
                    if per_level {
                        validate_measure_jet_positive_vec_len(
                            label,
                            &st.name,
                            "penalty_normalization_scales",
                            &frozen.penalty_normalization_scales,
                            n_levels,
                        )?;
                        validate_measure_jet_positive_vec_len(
                            label,
                            &st.name,
                            "raw_penalty_normalization_scales",
                            &frozen.raw_penalty_normalization_scales,
                            n_levels,
                        )?;
                        if frozen.fused_penalty_normalization_scale.is_some() {
                            return Err(SmoothError::invalid_config(format!(
                                "{label} term '{}' per-level MeasureJet must not carry a fused penalty normalization scale",
                                st.name
                            ))
                            .into());
                        }
                    } else {
                        if !frozen.penalty_normalization_scales.is_empty()
                            || !frozen.raw_penalty_normalization_scales.is_empty()
                        {
                            return Err(SmoothError::invalid_config(format!(
                                "{label} term '{}' fused MeasureJet must not carry per-level penalty normalization scales",
                                st.name
                            ))
                            .into());
                        }
                        match frozen.fused_penalty_normalization_scale {
                            Some(scale) if scale.is_finite() && scale > 0.0 => {}
                            Some(scale) => {
                                return Err(SmoothError::invalid_config(format!(
                                    "{label} term '{}' fused MeasureJet penalty normalization scale must be positive and finite, got {scale}",
                                    st.name
                                ))
                                .into());
                            }
                            None => {
                                return Err(SmoothError::invalid_config(format!(
                                    "{label} term '{}' fused MeasureJet is missing its penalty normalization scale",
                                    st.name
                                ))
                                .into());
                            }
                        }
                    }
                }
                SmoothBasisSpec::Matern {
                    spec, input_scale, ..
                } => {
                    if input_scale.is_none() {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' is not frozen: Matern input_scale is missing",
                            st.name
                        ))
                        .into());
                    }
                    if !matches!(spec.center_strategy, CenterStrategy::UserProvided(_)) {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' is not frozen: Matern centers must be UserProvided",
                            st.name
                        ))
                        .into());
                    }
                    if spec
                        .length_scale
                        .resolved()
                        .is_none_or(|value| !value.is_finite() || value <= 0.0)
                    {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' is not frozen: Matern length_scale must be resolved, finite, and positive",
                            st.name
                        ))
                        .into());
                    }
                }
                SmoothBasisSpec::Duchon {
                    spec, input_scale, ..
                } => {
                    if input_scale.is_none() {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' is not frozen: Duchon input_scale is missing",
                            st.name
                        ))
                        .into());
                    }
                    if !crate::basis::duchon_center_strategy_is_frozen(&spec.center_strategy) {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' is not frozen: Duchon knots and spectral basis must be resolved",
                            st.name
                        ))
                        .into());
                    }
                    if matches!(
                        spec.identifiability,
                        SpatialIdentifiability::OrthogonalToParametric
                    ) {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' is not frozen: Duchon identifiability must be FrozenTransform or None",
                            st.name
                        ))
                        .into());
                    }
                }
                SmoothBasisSpec::Pca {
                    centered,
                    center_mean,
                    pca_basis_path,
                    ..
                } => {
                    if *centered && center_mean.is_none() && pca_basis_path.is_none() {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' is not frozen: centered Pca missing center_mean",
                            st.name
                        ))
                        .into());
                    }
                }
                SmoothBasisSpec::BySmooth { smooth, by_kind } => {
                    if let SmoothBasisSpec::BySmooth { .. } = smooth.as_ref() {
                        return Err(format!("{label} term '{}' has nested by-smooths", st.name));
                    }
                    match by_kind {
                        ByVarKind::Numeric { .. } => {}
                        ByVarKind::Factor { frozen_levels, .. } if frozen_levels.is_none() => {
                            return Err(format!(
                                "{label} term '{}' is not frozen: by-factor levels missing",
                                st.name
                            ));
                        }
                        ByVarKind::Factor { .. } => {}
                    }
                    let nested = TermCollectionSpec {
                        linear_terms: vec![],
                        random_effect_terms: vec![],
                        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
                            name: st.name.clone(),
                            basis: (**smooth).clone(),
                            shape: st.shape.clone(),
                            joint_null_rotation: None,
                        }],
                        level: Default::default(),
                    };
                    nested.validate_frozen(label)?;
                }
                SmoothBasisSpec::FactorSmooth { spec } => {
                    if spec.group_frozen_levels.is_none() {
                        return Err(format!(
                            "{label} term '{}' is not frozen: factor-smooth levels missing",
                            st.name
                        ));
                    }
                    if !matches!(
                        spec.marginal.knotspec,
                        BSplineKnotSpec::Provided(_)
                            | BSplineKnotSpec::PeriodicUniform { .. }
                            // mgcv's `bs="sz"` default marginal is a cubic
                            // regression spline (#1074), and the freeze step
                            // restores it as a `NaturalCubicRegression` knotspec
                            // carrying its `k` value-knots (spatial_optimization.rs
                            // `marginal_is_cr` branch) — the SAME treatment the
                            // tensor margin already gets in the arm below. Without
                            // this variant a frozen `sz` factor smooth fails its own
                            // predict-time freeze check ("factor-smooth marginal
                            // knots missing") even though its knots are fully
                            // materialized; the validation simply was not updated
                            // when the cr marginal landed.
                            | BSplineKnotSpec::NaturalCubicRegression { .. }
                    ) {
                        return Err(format!(
                            "{label} term '{}' is not frozen: factor-smooth marginal knots missing",
                            st.name
                        ));
                    }
                }
                SmoothBasisSpec::TensorBSpline { spec, .. } => {
                    for (dim, marginal) in spec.marginalspecs.iter().enumerate() {
                        if !matches!(
                            marginal.knotspec,
                            BSplineKnotSpec::Provided(_)
                                | BSplineKnotSpec::PeriodicUniform { .. }
                                | BSplineKnotSpec::NaturalCubicRegression { .. }
                        ) {
                            return Err(SmoothError::invalid_config(format!(
                                "{label} term '{}' dim {} is not frozen: tensor marginal knotspec must be Provided, PeriodicUniform, or NaturalCubicRegression",
                                st.name, dim
                            ))
                            .into());
                        }
                    }
                    if matches!(
                        spec.identifiability,
                        TensorBSplineIdentifiability::SumToZero
                            | TensorBSplineIdentifiability::MarginalSumToZero
                    ) {
                        return Err(SmoothError::invalid_config(format!(
                            "{label} term '{}' is not frozen: tensor identifiability must be FrozenTransform or None",
                            st.name
                        ))
                        .into());
                    }
                }
            }
        }

        for rt in &self.random_effect_terms {
            if rt.frozen_levels.is_none() {
                return Err(SmoothError::invalid_config(format!(
                    "{label} random-effect term '{}' is not frozen: missing frozen_levels",
                    rt.name
                ))
                .into());
            }
        }

        Ok(())
    }

    /// Re-resolve every stored feature-column index through `remap`, returning a
    /// spec that addresses a different column layout.
    ///
    /// A frozen `TermCollectionSpec` stores feature columns as *absolute indices
    /// into the training table*. To replay it on a fresh dataset whose columns
    /// sit at different positions — the common case at prediction time, where
    /// the response column is unknown and may be absent entirely — every index
    /// must be re-resolved against the new layout. `remap` receives each
    /// training-table index and returns its position in the runtime table;
    /// callers typically implement it as "look the name up in the training
    /// headers, then resolve that name against the prediction dataset".
    ///
    /// This is the single authority on *which* fields carry a column index
    /// across every basis variant (linear, random-effect, the `by=` column of
    /// `ByVariable`/`FactorSumToZero`/`BySmooth`, the continuous and group
    /// columns of a `FactorSmooth`, and the multi-axis `feature_cols` of every
    /// spatial/tensor basis), so a predict-time realignment cannot silently miss
    /// one and dereference a stale training index.
    pub fn remap_feature_columns<E, F>(&self, mut remap: F) -> Result<TermCollectionSpec, E>
    where
        F: FnMut(usize) -> Result<usize, E>,
    {
        let mut out = self.clone();
        for lt in &mut out.linear_terms {
            lt.feature_col = remap(lt.feature_col)?;
            // Also remap the full interaction-factor list. The design builder
            // (`build_term_collection_design_inner_with_policy`) materializes the column from
            // `effective_feature_cols()` — which returns `feature_cols` whenever
            // it is non-empty (i.e. essentially always, including a plain linear
            // term where `feature_cols == [feature_col]`). Remapping only the
            // singular `feature_col` left these at their saved *training* indices
            // at predict time, so a parametric `Surv(...) ~ x` (and any `:`
            // interaction) bailed with "feature column N out of bounds" once the
            // response/time columns shift the runtime layout (issue #898).
            for fc in lt.feature_cols.iter_mut() {
                *fc = remap(*fc)?;
            }
            // A factor-aware `:` interaction also gates on categorical columns;
            // those indices live in the same training-time layout and must be
            // realigned to the runtime table alongside the numeric operands, or
            // the predict-time level indicator would dereference a stale column.
            for (col, _bits) in lt.categorical_levels.iter_mut() {
                *col = remap(*col)?;
            }
        }
        for rt in &mut out.random_effect_terms {
            rt.feature_col = remap(rt.feature_col)?;
        }
        for st in &mut out.smooth_terms {
            remap_smooth_basis_feature_columns(&mut st.basis, &mut remap)?;
        }
        Ok(out)
    }
}

/// Exhaustive smooth-basis half of
/// [`TermCollectionSpec::frozen_factor_levels_by_col`].  This stays separate
/// from the collection walk so wrapper recursion cannot accidentally omit a
/// nested factor carrier when a new summary/replay consumer is added.
fn collect_smooth_basis_frozen_factor_levels(
    basis: &SmoothBasisSpec,
    record: &mut dyn FnMut(usize, &[u64]),
) {
    match basis {
        SmoothBasisSpec::ByVariable {
            inner, by_col, by, ..
        } => {
            if let ByVariableSpec::Level { value_bits, .. } = by {
                record(*by_col, &[*value_bits]);
            }
            collect_smooth_basis_frozen_factor_levels(inner, record);
        }
        SmoothBasisSpec::FactorSumToZero {
            inner,
            by_col,
            levels,
            ..
        } => {
            record(*by_col, levels);
            collect_smooth_basis_frozen_factor_levels(inner, record);
        }
        SmoothBasisSpec::BySmooth { smooth, by_kind } => {
            if let ByVarKind::Factor {
                feature_col,
                frozen_levels: Some(frozen),
                ..
            } = by_kind
            {
                record(*feature_col, frozen);
            }
            collect_smooth_basis_frozen_factor_levels(smooth, record);
        }
        SmoothBasisSpec::FactorSmooth { spec } => {
            if let Some(frozen) = &spec.group_frozen_levels {
                record(spec.group_col, frozen);
            }
        }
        // Leaf geometric bases carry no categorical level vocabulary.  Keep
        // the match exhaustive so every new basis variant must declare whether
        // it introduces factor state before this code can compile.
        SmoothBasisSpec::BSpline1D { .. }
        | SmoothBasisSpec::ThinPlate { .. }
        | SmoothBasisSpec::Sphere { .. }
        | SmoothBasisSpec::ConstantCurvature { .. }
        | SmoothBasisSpec::Matern { .. }
        | SmoothBasisSpec::MeasureJet { .. }
        | SmoothBasisSpec::Duchon { .. }
        | SmoothBasisSpec::Pca { .. }
        | SmoothBasisSpec::TensorBSpline { .. } => {}
    }
}

/// Walk a `SmoothBasisSpec` tree, re-resolving every column index through
/// `remap`. Shared by all predict-time column realignment (see
/// [`TermCollectionSpec::remap_feature_columns`]); kept exhaustive so a newly
/// added index-bearing variant fails to compile until it is handled here.
pub(crate) fn remap_smooth_basis_feature_columns<E, F>(
    basis: &mut SmoothBasisSpec,
    remap: &mut F,
) -> Result<(), E>
where
    F: FnMut(usize) -> Result<usize, E>,
{
    match basis {
        SmoothBasisSpec::ByVariable { inner, by_col, .. }
        | SmoothBasisSpec::FactorSumToZero { inner, by_col, .. } => {
            *by_col = remap(*by_col)?;
            remap_smooth_basis_feature_columns(inner, remap)?;
        }
        SmoothBasisSpec::BSpline1D { feature_col, .. } => {
            *feature_col = remap(*feature_col)?;
        }
        SmoothBasisSpec::BySmooth { smooth, by_kind } => {
            let by_feature_col = match by_kind {
                ByVarKind::Numeric { feature_col } | ByVarKind::Factor { feature_col, .. } => {
                    feature_col
                }
            };
            *by_feature_col = remap(*by_feature_col)?;
            remap_smooth_basis_feature_columns(smooth, remap)?;
        }
        SmoothBasisSpec::FactorSmooth { spec } => {
            for fc in spec.continuous_cols.iter_mut() {
                *fc = remap(*fc)?;
            }
            spec.group_col = remap(spec.group_col)?;
        }
        SmoothBasisSpec::ThinPlate { feature_cols, .. }
        | SmoothBasisSpec::Sphere { feature_cols, .. }
        | SmoothBasisSpec::ConstantCurvature { feature_cols, .. }
        | SmoothBasisSpec::Matern { feature_cols, .. }
        | SmoothBasisSpec::MeasureJet { feature_cols, .. }
        | SmoothBasisSpec::Duchon { feature_cols, .. }
        | SmoothBasisSpec::Pca { feature_cols, .. }
        | SmoothBasisSpec::TensorBSpline { feature_cols, .. } => {
            for fc in feature_cols.iter_mut() {
                *fc = remap(*fc)?;
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub enum PenaltyStructureHint {
    Ridge(f64),
    Kronecker(Vec<Array2<f64>>),
    /// The energy factor `A` of an ACCUMULATED penalty, with `AᵀA = local`.
    ///
    /// Unlike the other two this is not a closed-form root the consumer can
    /// use instead of decomposing: it is the object the penalty's RANK is a
    /// property of. A direction whose factor singular value is `σ` appears in
    /// `S = AᵀA` as `σ²`, so the Gram resolves it only above `√(p·ε)` relative
    /// where the factor resolves it above `max(m,n)·ε` -- half the digits. A
    /// rank read off the Gram therefore moves with κ on a Matérn collocation
    /// penalty and cannot be frozen (gam#3236, gam#2959, gam#1561).
    ///
    /// `penalty_spec_has_structure_hint` deliberately does NOT count this one:
    /// that predicate asks "does this block have a closed-form root", and the
    /// answer here is no. The frozen-rank path checks for the factor itself.
    EnergyFactor(Array2<f64>),
}

/// A penalty matrix stored at its natural block size together with the
/// column range it occupies in the global coefficient vector.
///
/// Instead of embedding every penalty into a full `p_total × p_total` dense
/// matrix filled with zeros, we keep the compact local matrix and reconstruct
/// the global view only when a downstream consumer explicitly requires it.
#[derive(Clone)]
pub struct BlockwisePenalty {
    /// Column range in the global coefficient vector that this penalty covers.
    pub col_range: Range<usize>,
    /// The local penalty matrix — dimensions `block_p × block_p` where
    /// `block_p = col_range.len()`.
    pub local: Array2<f64>,
    /// Optional structural hint so downstream spectral/logdet code can stay
    /// block-local or factorized without reverse-engineering the matrix.
    pub structure_hint: Option<PenaltyStructureHint>,
    /// Optional operator-form handle bit-equivalent to `local`. Populated when
    /// the originating closed-form factory emitted an op-form penalty so exact
    /// operator algebra can use matvec instead of materializing the dense
    /// `block_p × block_p` Gram. `None` for ordinary dense penalties.
    pub op: Option<std::sync::Arc<dyn crate::analytic_penalties::PenaltyOp>>,
}

impl std::fmt::Debug for BlockwisePenalty {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlockwisePenalty")
            .field("col_range", &self.col_range)
            .field(
                "local",
                &format_args!("{}×{}", self.local.nrows(), self.local.ncols()),
            )
            .field("structure_hint", &self.structure_hint)
            .field("op", &self.op.as_ref().map(|o| o.dim()))
            .finish()
    }
}

impl BlockwisePenalty {
    /// Create a new blockwise penalty.
    pub fn new(col_range: Range<usize>, local: Array2<f64>) -> Self {
        assert_eq!(col_range.len(), local.nrows());
        assert_eq!(col_range.len(), local.ncols());
        Self {
            col_range,
            local,
            structure_hint: None,
            op: None,
        }
    }

    /// Attach the energy factor `A` of this accumulated penalty, `AᵀA = local`.
    ///
    /// `None` leaves the hint alone, so a block whose factory has no factor
    /// keeps whatever closed-form hint it already carries.
    pub(crate) fn with_energy_factor(mut self, factor: Option<Array2<f64>>) -> Self {
        if let Some(factor) = factor {
            self.structure_hint = Some(PenaltyStructureHint::EnergyFactor(factor));
        }
        self
    }

    /// Attach an op-form penalty handle bit-equivalent to `local`.
    pub(crate) fn with_op(
        mut self,
        op: Option<std::sync::Arc<dyn crate::analytic_penalties::PenaltyOp>>,
    ) -> Self {
        self.op = op;
        self
    }

    pub fn ridge(col_range: Range<usize>, scale: f64) -> Self {
        let block_size = col_range.len();
        let mut local = Array2::<f64>::zeros((block_size, block_size));
        for i in 0..block_size {
            local[[i, i]] = scale;
        }
        Self {
            col_range,
            local,
            structure_hint: Some(PenaltyStructureHint::Ridge(scale)),
            op: None,
        }
    }

    pub fn kronecker(
        col_range: Range<usize>,
        local: Array2<f64>,
        factors: Vec<Array2<f64>>,
    ) -> Self {
        assert_eq!(col_range.len(), local.nrows());
        assert_eq!(col_range.len(), local.ncols());
        Self {
            col_range,
            local,
            structure_hint: Some(PenaltyStructureHint::Kronecker(factors)),
            op: None,
        }
    }

    /// Expand this blockwise penalty into a full `p_total × p_total` dense
    /// matrix (mostly zeros). Use sparingly — the whole point of blockwise
    /// storage is to avoid this allocation.
    pub fn to_global(&self, p_total: usize) -> Array2<f64> {
        let mut g = Array2::<f64>::zeros((p_total, p_total));
        let r = &self.col_range;
        assert!(
            r.end <= p_total && self.local.nrows() == r.len() && self.local.ncols() == r.len(),
            "BlockwisePenalty::to_global shape invariant violated: \
             col_range={}..{}, local={}x{}, p_total={}",
            r.start,
            r.end,
            self.local.nrows(),
            self.local.ncols(),
            p_total,
        );
        g.slice_mut(s![r.start..r.end, r.start..r.end])
            .assign(&self.local);
        g
    }

    /// Convert into a blockwise [`gam_problem::PenaltyMatrix`] without
    /// expanding to full dimensions.
    pub fn to_penalty_matrix(&self, total_dim: usize) -> gam_problem::PenaltyMatrix {
        gam_problem::PenaltyMatrix::Blockwise {
            local: self.local.clone(),
            col_range: self.col_range.clone(),
            total_dim,
        }
    }

    /// The block size of this penalty.
    #[inline]
    pub fn block_size(&self) -> usize {
        self.col_range.len()
    }
}

/// Compute `Σ_k λ_k S_k` directly from blockwise penalties, accumulating
/// into a pre-allocated `p_total × p_total` output without ever materializing
/// individual global matrices.
pub fn weighted_blockwise_penalty_sum(
    penalties: &[BlockwisePenalty],
    lambdas: &[f64],
    p_total: usize,
) -> Array2<f64> {
    assert_eq!(penalties.len(), lambdas.len());
    // Smoothing parameters λ_k must be non-negative and finite. A negative
    // λ would flip the sign of the corresponding block S_k, turning the
    // total penalty matrix indefinite and silently corrupting every
    // downstream Cholesky / PIRLS / REML / pseudo-logdet computation that
    // assumes S_λ ⪰ 0. Catch this at the boundary rather than after it
    // has propagated.
    for (idx, &lam) in lambdas.iter().enumerate() {
        assert!(
            lam.is_finite() && lam >= 0.0,
            "weighted_blockwise_penalty_sum: lambdas[{idx}] = {lam} is invalid (must be finite and non-negative; negative smoothing parameters violate S_λ ⪰ 0)",
        );
    }
    // Block column ranges must also fit inside the declared total parameter
    // dimension; an out-of-bounds slice would otherwise panic from ndarray
    // with a far less informative message.
    for (idx, bp) in penalties.iter().enumerate() {
        let r = &bp.col_range;
        assert!(
            r.end <= p_total,
            "weighted_blockwise_penalty_sum: penalties[{idx}] col_range {:?} exceeds p_total = {p_total}",
            r,
        );
    }
    let mut out = Array2::<f64>::zeros((p_total, p_total));
    for (bp, &lam) in penalties.iter().zip(lambdas.iter()) {
        let r = &bp.col_range;
        let mut slice = out.slice_mut(s![r.start..r.end, r.start..r.end]);
        slice.scaled_add(lam, &bp.local);
    }
    out
}

fn compose_affine_offset(
    design_rows: usize,
    affine_offset: &Array1<f64>,
    base: ArrayView1<'_, f64>,
    context: &str,
) -> Result<Array1<f64>, BasisError> {
    let n = design_rows;
    if affine_offset.len() != n || base.len() != n {
        crate::bail_dim_basis!(
            "{context}: design rows={n}, affine offset rows={}, base offset rows={}",
            affine_offset.len(),
            base.len()
        );
    }
    if affine_offset.iter().any(|value| !value.is_finite())
        || base.iter().any(|value| !value.is_finite())
    {
        crate::bail_invalid_basis!("{context}: offsets must be finite");
    }
    Ok(base.to_owned() + affine_offset)
}

/// Which parts of a smooth build the caller consumes.
///
/// A fitted model's frozen spec already carries every coefficient chart the
/// design needs (identifiability transforms, persisted joint-null rotations,
/// residualization corrections), so evaluating it on new rows needs only the
/// design and its affine offset. Realizing the penalties there repeats the
/// fit-time penalty normalization, PSD projection and collection-chart
/// filtering on every prediction call, all of it discarded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SmoothPenaltyDemand {
    /// Build the design and the full penalty set (fitting, rebuilds, summaries).
    Realize,
    /// Build the design and affine offset only. A term whose design still
    /// depends on its penalties (an unfrozen spec, whose joint-null rotation is
    /// computed from them) realizes them regardless.
    DesignOnly,
}

/// The row-evaluation half of a [`TermCollectionDesign`]: the design matrix and
/// fixed affine channel of a frozen spec on new rows, with no penalties. The
/// predictor is `affine_offset + design * beta`.
#[derive(Clone, Debug)]
pub struct TermCollectionPredictionDesign {
    pub design: DesignMatrix,
    pub affine_offset: Array1<f64>,
    /// The global coefficient column each term owns in `design`.
    pub layout: TermCollectionLayout,
}

/// Which global coefficient columns each term of a term collection owns: the
/// layout the design builder realizes,
/// `[intercept | linear | RE_0 | RE_1 | … | smooth_0 | smooth_1 | …]`.
///
/// The intercept block is `0..1` only when the collection keeps a global
/// intercept (see [`term_collection_has_global_intercept`]); a `0 + …` / `- 1`
/// formula or an anchored B-spline realizes `0..0`, and every later block
/// starts one column earlier. This value is the single source of truth for
/// term -> coefficient provenance: a consumer that needs a term's columns reads
/// them here rather than re-deriving offsets from the spec (#3522).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TermCollectionLayout {
    pub intercept_range: Range<usize>,
    /// Each linear term's name and global coefficient range, in spec order.
    pub linear_ranges: Vec<(String, Range<usize>)>,
    /// Each random-effect term's name and global coefficient range, in spec order.
    pub random_effect_ranges: Vec<(String, Range<usize>)>,
    /// Each smooth term's name and global coefficient range, in spec order.
    pub smooth_ranges: Vec<(String, Range<usize>)>,
}

impl TermCollectionLayout {
    /// Total number of coefficient columns the layout spans.
    pub fn ncols(&self) -> usize {
        self.linear_ranges
            .iter()
            .chain(&self.random_effect_ranges)
            .chain(&self.smooth_ranges)
            .map(|(_, range)| range.end)
            .fold(self.intercept_range.end, usize::max)
    }

    /// The global coefficient range of the linear, random-effect or smooth term
    /// named `term`.
    pub fn term_range(&self, term: &str) -> Option<Range<usize>> {
        self.linear_ranges
            .iter()
            .chain(&self.random_effect_ranges)
            .chain(&self.smooth_ranges)
            .find(|(name, _)| name == term)
            .map(|(_, range)| range.clone())
    }

    /// Every non-intercept term's name, in design order.
    pub fn term_names(&self) -> Vec<&str> {
        self.linear_ranges
            .iter()
            .chain(&self.random_effect_ranges)
            .chain(&self.smooth_ranges)
            .map(|(name, _)| name.as_str())
            .collect()
    }
}

impl TermCollectionPredictionDesign {
    /// See [`TermCollectionDesign::compose_offset`].
    pub fn compose_offset(
        &self,
        base: ArrayView1<'_, f64>,
        context: &str,
    ) -> Result<Array1<f64>, BasisError> {
        compose_affine_offset(self.design.nrows(), &self.affine_offset, base, context)
    }
}

#[derive(Clone, Debug)]
pub struct TermCollectionDesign {
    /// The full design matrix.
    ///
    /// Prefer a true sparse matrix when every block is sparse-compatible.
    /// If the collection already contains intrinsically sparse blocks, preserve
    /// that storage and let PIRLS decide later whether the penalized system is
    /// sparse-native eligible. Purely dense materialized blocks still fall back
    /// to the lazy block operator when sparse storage would just re-encode a
    /// dense matrix.
    pub design: DesignMatrix,
    /// Known row-wise affine contribution to the linear predictor.
    ///
    /// The realized predictor is `affine_offset + design * beta`. This channel
    /// is deliberately separate from `design`: folding it into an estimated
    /// intercept would make inhomogeneous term constraints coefficient-
    /// dependent and would corrupt all linear-operator/Hessian identities.
    pub affine_offset: Array1<f64>,
    pub penalties: Vec<BlockwisePenalty>,
    pub nullspace_dims: Vec<usize>,
    pub penaltyinfo: Vec<PenaltyBlockInfo>,
    pub dropped_penaltyinfo: Vec<DroppedPenaltyBlockInfo>,
    /// Optional global coefficient lower bounds for constrained fitting.
    /// Length equals `design.ncols()` when present. Unconstrained entries are `-inf`.
    pub coefficient_lower_bounds: Option<Array1<f64>>,
    /// Optional global inequality constraints:
    /// `A * beta >= b`.
    pub linear_constraints: Option<LinearInequalityConstraints>,
    pub intercept_range: Range<usize>,
    pub linear_ranges: Vec<(String, Range<usize>)>,
    /// Per-linear-term empirical function mass used for this build's ridge
    /// penalty (parallel to `spec.linear_terms`; `Some` only for
    /// `double_penalty=true` terms). This is the TRAINING-time value the
    /// first (fit-time) build actually computed from `data` — never a value
    /// recomputed from a prediction/rebuild call's (possibly tiny or
    /// zero-variance) rows. `freeze_term_collection_from_design` copies this
    /// into each term's `frozen_function_mass` so a later rebuild reuses it
    /// instead of recomputing.
    pub linear_function_masses: Vec<Option<f64>>,
    pub random_effect_ranges: Vec<(String, Range<usize>)>,
    pub random_effect_levels: Vec<(String, Vec<u64>)>,
    pub smooth: SmoothDesign,
}

impl TermCollectionDesign {
    /// The global coefficient column each term owns in `design`. The smooth
    /// block closes the layout, so it starts one smooth-block width before the
    /// design's last column; each smooth term's local `coeff_range` is placed
    /// there.
    pub fn column_layout(&self) -> TermCollectionLayout {
        let smooth_start = self.design.ncols() - self.smooth.total_smooth_cols();
        TermCollectionLayout {
            intercept_range: self.intercept_range.clone(),
            linear_ranges: self.linear_ranges.clone(),
            random_effect_ranges: self.random_effect_ranges.clone(),
            smooth_ranges: self
                .smooth
                .terms
                .iter()
                .map(|term| {
                    let range = &term.coeff_range;
                    (
                        term.name.clone(),
                        (smooth_start + range.start)..(smooth_start + range.end),
                    )
                })
                .collect(),
        }
    }

    /// Add this collection's fixed affine channel to a caller-owned likelihood
    /// offset, validating the universal row/finite-value contract at the seam
    /// where the two offset sources become one.
    pub fn compose_offset(
        &self,
        base: ArrayView1<'_, f64>,
        context: &str,
    ) -> Result<Array1<f64>, BasisError> {
        compose_affine_offset(self.design.nrows(), &self.affine_offset, base, context)
    }

    /// Evaluate `affine_offset + design * beta` with a checked coefficient
    /// width. Prediction/reporting code should use this instead of applying the
    /// linear operator alone whenever it has no separate user offset channel.
    pub fn apply(&self, beta: ArrayView1<'_, f64>) -> Result<Array1<f64>, BasisError> {
        if beta.len() != self.design.ncols() {
            crate::bail_dim_basis!(
                "term-collection predictor coefficient length {} does not match design width {}",
                beta.len(),
                self.design.ncols()
            );
        }
        if beta.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_basis!("term-collection predictor coefficients must be finite");
        }
        if self.affine_offset.len() != self.design.nrows() {
            crate::bail_dim_basis!(
                "term-collection affine offset has {} rows but design has {}",
                self.affine_offset.len(),
                self.design.nrows()
            );
        }
        if self.affine_offset.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_basis!("term-collection affine offset must be finite");
        }
        Ok(self.design.apply(&beta.to_owned()) + &self.affine_offset)
    }

    /// The linear terms whose coefficient carries the REML-selected
    /// `LinearTermRidge` (`double_penalty=true`), as `(name, block-local range)`
    /// entries of `linear_ranges`.
    ///
    /// Read off the recorded `penaltyinfo` — the block this build actually
    /// emitted, whose `original_index` is the term's position in
    /// `linear_ranges` — rather than re-derived from the spec. A ridged slope
    /// is a variance component with its null on the boundary, so its
    /// significance is the variance-component score test
    /// (`inference::random_effect_test`), never a Wald ratio of the shrunk
    /// estimate.
    pub fn ridged_linear_ranges(&self) -> Vec<(String, Range<usize>)> {
        self.penaltyinfo
            .iter()
            .filter(|info| {
                matches!(
                    &info.penalty.source,
                    crate::basis::PenaltySource::Other(source) if source == "LinearTermRidge"
                )
            })
            .filter_map(|info| self.linear_ranges.get(info.penalty.original_index))
            .cloned()
            .collect()
    }

    /// Number of global penalty blocks that precede the smooth-term penalty
    /// blocks in the flat smoothing-parameter / EDF-trace layout.
    ///
    /// The prefix is not the same as `random_effect_ranges.len()`: unpenalized
    /// (or empty) random-effect ranges contribute coefficient columns but no
    /// penalty block. The authoritative layout is the recorded `penaltyinfo`
    /// sequence assembled alongside `penalties`.
    pub fn leading_penalty_blocks_before_smooth(&self) -> usize {
        self.penaltyinfo
            .iter()
            .take_while(|info| {
                matches!(
                    &info.penalty.source,
                    crate::basis::PenaltySource::Other(source)
                        if source == "LinearTermRidge"
                            || source == BOUNDED_SHRINKAGE_PENALTY_SOURCE
                            || source.starts_with("RandomEffectRidge(")
                )
            })
            .count()
    }

    /// Global flat-penalty range owned by one realized smooth term.
    ///
    /// This is the only supported translation from a smooth-local penalty
    /// index to the model-global smoothing-parameter layout. The prefix comes
    /// from the metadata recorded alongside the matrices that were actually
    /// emitted; it must not be reconstructed from term specs or coefficient
    /// ranges, because unpenalized effects have columns but no penalty block.
    pub fn smooth_term_penalty_range(
        &self,
        term_idx: usize,
    ) -> Result<Option<Range<usize>>, String> {
        let Some(term) = self.smooth.terms.get(term_idx) else {
            return Ok(None);
        };
        if term.active_penalties.is_empty() {
            return Ok(None);
        }

        let leading = self.leading_penalty_blocks_before_smooth();
        let smooth_count = self
            .smooth
            .terms
            .iter()
            .map(|smooth| smooth.active_penalties.len())
            .sum::<usize>();
        let expected = leading
            .checked_add(smooth_count)
            .ok_or_else(|| "term-collection penalty count overflow".to_string())?;
        if expected != self.penalties.len() || self.penaltyinfo.len() != self.penalties.len() {
            return Err(format!(
                "term-collection penalty layout is inconsistent: {leading} leading blocks + \
                 {smooth_count} smooth blocks = {expected}, but there are {} penalties and {} \
                 metadata records",
                self.penalties.len(),
                self.penaltyinfo.len()
            ));
        }

        let local_offset = self
            .smooth
            .terms
            .iter()
            .take(term_idx)
            .map(|smooth| smooth.active_penalties.len())
            .sum::<usize>();
        let start = leading
            .checked_add(local_offset)
            .ok_or_else(|| "smooth penalty offset overflow".to_string())?;
        let end = start
            .checked_add(term.active_penalties.len())
            .ok_or_else(|| "smooth penalty range overflow".to_string())?;
        Ok(Some(start..end))
    }

    /// Convert blockwise penalties to `PenaltyMatrix::Blockwise` without
    /// expanding to `p_total × p_total`. This is the preferred path for
    /// family modules that accept `Vec<PenaltyMatrix>`.
    pub fn penalties_as_penalty_matrix(&self) -> Vec<gam_problem::PenaltyMatrix> {
        let p = self.design.ncols();
        self.penalties
            .iter()
            .map(|bp| bp.to_penalty_matrix(p))
            .collect()
    }

    /// Resolve coefficient groups against this design's global coefficient
    /// layout and append their penalties after the existing term penalties.
    pub fn realize_coefficient_groups(
        &self,
        groups: &[CoefficientGroupSpec],
        base_prior: &gam_problem::RhoPrior,
    ) -> Result<RealizedCoefficientGroups, BasisError> {
        realize_coefficient_groups(self, groups, base_prior)
    }
}

// `FittedTermCollection`, `SpatialLengthScaleOptimizationTiming`, and
// `FittedTermCollectionWithSpec` were relocated with the GAM fit-orchestration
// drivers to `gam-models` (`crate::fit_orchestration::drivers`) — they hold a
// `gam_solve::UnifiedFitResult` and are consumed only by those drivers (#1521).

#[derive(Clone)]
pub struct StandardLatentCoordConfig {
    pub values: std::sync::Arc<crate::latent::LatentCoordValues>,
    pub term_index: gam_problem::types::SmoothTermIdx,
    pub feature_cols: Vec<usize>,
    pub manifold: crate::latent::LatentManifold,
    pub manifold_auto: bool,
    pub retraction_registry: gam_problem::LatentRetractionRegistry,
    pub analytic_penalties: Option<std::sync::Arc<crate::AnalyticPenaltyRegistry>>,
}

#[derive(Debug, Clone)]
pub struct LinearColumnConditioning {
    col_idx: usize,
    mean: f64,
    scale: f64,
}

#[derive(Debug, Clone, Default)]
pub struct LinearFitConditioning {
    pub intercept_idx: usize,
    pub columns: Vec<LinearColumnConditioning>,
}

#[derive(Clone)]
pub struct SpatialPsiDerivative {
    // These are derivatives with respect to psi = log(kappa), not log(length_scale).
    pub penalty_index: usize,
    pub penalty_indices: Vec<usize>,
    pub global_range: Range<usize>,
    pub total_p: usize,
    pub x_psi_local: Array2<f64>,
    pub s_psi_components_local: Vec<Array2<f64>>,
    pub x_psi_psi_local: Array2<f64>,
    pub s_psi_psi_components_local: Vec<Array2<f64>>,
    pub aniso_group_id: Option<usize>,
    /// Pre-computed cross-derivative design matrices for other axes
    /// in the same aniso group: Vec of (axis_offset_in_group, matrix).
    pub aniso_cross_designs: Option<Vec<(usize, Array2<f64>)>>,
    /// On-demand cross-penalty second derivatives ∂²S_m/∂ψ_a∂ψ_b for axes in
    /// the same anisotropy group. The input is the other axis offset in the
    /// group, and the output is one local penalty matrix per active penalty.
    pub aniso_cross_penalty_provider: Option<
        std::sync::Arc<
            dyn Fn(usize) -> Result<Vec<Array2<f64>>, EstimationError> + Send + Sync + 'static,
        >,
    >,
    /// Optional implicit design-derivative operator (shared across all axes
    /// in the same aniso group). When present, `x_psi_local` and
    /// `x_psi_psi_local` may be zero-sized, and design-derivative matvecs
    /// should go through this operator using `implicit_axis` as the axis index.
    pub implicit_operator: Option<std::sync::Arc<crate::basis::ImplicitDesignPsiDerivative>>,
    /// Which axis in the implicit operator this entry corresponds to.
    pub implicit_axis: usize,
}

#[derive(Debug, Clone)]
pub struct SpatialLogKappaCoords {
    /// Flattened ψ values. For isotropic terms, one entry per term.
    /// For anisotropic terms, d entries per term (one ψ_a per axis).
    pub values: Array1<f64>,
    /// Dimensionality of each term: 1 for isotropic, d for anisotropic.
    pub dims_per_term: Vec<usize>,
}

/// Which end of the ψ bound the shared `aniso_bounds_from_data` helper is
/// computing. The lower end consumes the `.0` element of
/// `spatial_term_psi_bounds`; the upper end consumes `.1`.
#[derive(Clone, Copy)]
pub(crate) enum AnisoBoundEnd {
    Lower,
    Upper,
}

impl SpatialLogKappaCoords {
    /// Construct from an explicit dims layout plus values.
    pub fn new_with_dims(values: Array1<f64>, dims_per_term: Vec<usize>) -> Self {
        assert_eq!(
            values.len(),
            dims_per_term.iter().sum::<usize>(),
            "SpatialLogKappaCoords: values length {} != sum of dims_per_term {}",
            values.len(),
            dims_per_term.iter().sum::<usize>(),
        );
        Self {
            values,
            dims_per_term,
        }
    }

    /// Isotropic initialization.
    pub fn from_length_scales(spec: &TermCollectionSpec, term_indices: &[usize]) -> Self {
        let mut out = Array1::<f64>::zeros(term_indices.len());
        for (slot, &term_idx) in term_indices.iter().enumerate() {
            // Constant-curvature: the single ψ slot is the raw signed κ, seeded
            // from the spec (default κ = 0). The −ln(length_scale) convention is
            // log-κ semantics and must not touch the raw-κ coordinate; the κ
            // window projection happens later via `clamp_to_bounds`. Mirrors the
            // aniso constructor's κ branch.
            if let Some(cc) = constant_curvature_term_spec(spec, term_idx) {
                out[slot] = cc.kappa;
                continue;
            }
            // ψ = −ln(length_scale) through the SAME expression the aniso
            // constructor uses (#2726).
            out[slot] = spatial_term_incumbent_psi(spec, term_idx);
        }
        Self {
            values: out,
            dims_per_term: vec![1; term_indices.len()],
        }
    }

    /// Anisotropic-aware initialization.
    ///
    /// The input frame is uniformly standardized by `IsotropicScale`; it never
    /// manufactures an axis preference. Genuine axis contrasts come only from
    /// the term's explicit, centered `aniso_log_scales` state.
    ///
    /// For each term, checks whether it has `aniso_log_scales` set on its basis spec.
    /// - If isotropic (no aniso_log_scales, or 1-D): 1 entry = −ln(length_scale).
    /// - If anisotropic with a scalar length scale: d entries, one ψ_a per axis.
    ///   Initialized as ψ_a = −ln(length_scale) + η_a  where η_a are the existing
    ///   aniso_log_scales (which sum to zero). Multi-dimensional terms without
    ///   explicit anisotropy stay scalar here so the seed dimensionality matches
    ///   `spatial_dims_per_term`.
    pub fn from_length_scales_aniso(spec: &TermCollectionSpec, term_indices: &[usize]) -> Self {
        let mut vals = Vec::new();
        let mut dims = Vec::new();
        for &term_idx in term_indices {
            // Measure-jet: dial coordinates seeded directly from the term's
            // realized (α, τ[, s]); the −ln(length_scale) convention below is
            // κ-semantics and never applies to dials.
            if let Some(mj) = measure_jet_term_spec(spec, term_idx) {
                let seed = measure_jet_psi_seed(mj);
                dims.push(seed.len());
                vals.extend(seed);
                continue;
            }
            // Constant-curvature: one signed κ slot seeded from the spec's κ
            // (clamped feasible). The −ln(length_scale) convention below is
            // log-κ semantics and must not touch the raw-κ coordinate. Bounds
            // are unavailable here (no data view), so this is the raw spec κ;
            // `reseed_from_data` / `clamp_to_bounds` later project it feasible.
            if let Some(cc) = constant_curvature_term_spec(spec, term_idx) {
                vals.push(cc.kappa);
                dims.push(1);
                continue;
            }
            // Global scale ψ̄ = −ln(length_scale), through the SAME expression
            // the isotropic constructor uses (#2726).
            let psi_bar = spatial_term_incumbent_psi(spec, term_idx);

            if spatial_term_uses_per_axis_psi(spec, term_idx) {
                // Per-axis anisotropy is enrolled in the joint outer vector:
                // ψ_a = ψ̄ + η_a, one slot per axis. The hyper_dirs builder
                // produces matching per-axis derivatives in
                // `try_build_spatial_term_log_kappa_aniso_derivativeinfos`.
                let d = get_spatial_feature_dim(spec, term_idx).unwrap_or(1);
                let eta_raw = get_spatial_aniso_log_scales(spec, term_idx)
                    .expect("predicate guarantees aniso_log_scales is Some");
                let eta = center_aniso_log_scales(&eta_raw);
                for &eta_a in &eta {
                    vals.push(psi_bar + eta_a);
                }
                dims.push(d);
            } else {
                // Isotropic enrollment — either a 1-D term, a multi-D term
                // without explicit anisotropy, or a basis (e.g. Duchon) whose
                // η is a fixed geometry parameter rather than a REML hyper
                // axis. Exactly one ψ̄ slot, matching the single
                // `SpatialPsiDerivative` produced by
                // `try_build_spatial_term_log_kappa_derivativeinfo`.
                vals.push(psi_bar);
                dims.push(1);
            }
        }
        Self {
            values: Array1::from_vec(vals),
            dims_per_term: dims,
        }
    }

    /// Isotropic lower bounds for the κ SEARCH BOX.
    ///
    /// Each entry gets the ψ_lo edge of `spatial_term_psi_search_box` — the
    /// data-geometry window widened to contain the term's own incumbent length
    /// scale, so the point the search starts at and is graded against is inside
    /// the set being searched (#2454).
    pub fn lower_bounds_from_data(
        data: ArrayView2<'_, f64>,
        spec: &TermCollectionSpec,
        term_indices: &[usize],
    ) -> Result<Self, BasisError> {
        let mut values = Array1::<f64>::zeros(term_indices.len());
        for (slot, &term_idx) in term_indices.iter().enumerate() {
            values[slot] = spatial_term_psi_search_box(data, spec, term_idx)?.0;
        }
        Ok(Self {
            values,
            dims_per_term: vec![1; term_indices.len()],
        })
    }

    /// Isotropic upper bounds for the κ SEARCH BOX — the ψ_hi edge of
    /// `spatial_term_psi_search_box`; see [`Self::lower_bounds_from_data`].
    pub fn upper_bounds_from_data(
        data: ArrayView2<'_, f64>,
        spec: &TermCollectionSpec,
        term_indices: &[usize],
    ) -> Result<Self, BasisError> {
        let mut values = Array1::<f64>::zeros(term_indices.len());
        for (slot, &term_idx) in term_indices.iter().enumerate() {
            values[slot] = spatial_term_psi_search_box(data, spec, term_idx)?.1;
        }
        Ok(Self {
            values,
            dims_per_term: vec![1; term_indices.len()],
        })
    }

    /// Anisotropic-aware lower bounds derived from per-term data geometry.
    /// For hybrid anisotropic terms the scalar ψ_lo bound applies to the
    /// mean `ψ̄`, not directly to every raw axis coordinate `ψ_a = ψ̄ + η_a`.
    /// Shift each axis by the current centered `η_a` so projecting/clamping
    /// the seed moves only the global scale direction and does not silently
    /// shrink anisotropy that is already consistent with the current
    /// `length_scale`.
    ///
    pub fn lower_bounds_aniso_from_data(
        data: ArrayView2<'_, f64>,
        spec: &TermCollectionSpec,
        term_indices: &[usize],
        dims_per_term: &[usize],
    ) -> Result<Self, BasisError> {
        Self::aniso_bounds_from_data(data, spec, term_indices, dims_per_term, AnisoBoundEnd::Lower)
    }

    /// Anisotropic-aware upper bounds derived from per-term data geometry.
    /// See `lower_bounds_aniso_from_data` for the hybrid-aniso offsetting and
    /// pure-Duchon dispatch rationale.
    pub fn upper_bounds_aniso_from_data(
        data: ArrayView2<'_, f64>,
        spec: &TermCollectionSpec,
        term_indices: &[usize],
        dims_per_term: &[usize],
    ) -> Result<Self, BasisError> {
        Self::aniso_bounds_from_data(data, spec, term_indices, dims_per_term, AnisoBoundEnd::Upper)
    }

    /// Shared implementation for the lower/upper anisotropic bounds. The bound
    /// end selects one element of the typed `(lo, hi)` data-geometry result;
    /// the per-term cursor walk and anisotropy-offset handling are identical.
    fn aniso_bounds_from_data(
        data: ArrayView2<'_, f64>,
        spec: &TermCollectionSpec,
        term_indices: &[usize],
        dims_per_term: &[usize],
        end: AnisoBoundEnd,
    ) -> Result<Self, BasisError> {
        assert_eq!(term_indices.len(), dims_per_term.len());
        let total: usize = dims_per_term.iter().sum();
        let mut values = Array1::<f64>::zeros(total);
        let mut cursor = 0;
        for (slot, &term_idx) in term_indices.iter().enumerate() {
            let d = dims_per_term[slot];
            // Measure-jet: per-coordinate dial boxes, never the κ-window
            // geometry (`-ln(length_scale)` is not this term's chart, and that
            // window would reject legitimate dial values outright). The
            // design-moving `ln ℓ` dial still gets a DATA-derived window — its
            // own node-spacing floor and node-diameter ceiling — because it is a
            // length in the chart the basis is realized in (gam#2750).
            if measure_jet_term_spec(spec, term_idx).is_some() {
                let term = spec
                    .smooth_terms
                    .get(term_idx)
                    .expect("measure_jet_term_spec resolved this index");
                let bounds = measure_jet_psi_bound_values(
                    data,
                    &term.basis,
                    matches!(end, AnisoBoundEnd::Upper),
                )?;
                for (offset, bound) in bounds.into_iter().enumerate() {
                    if offset < d {
                        values[cursor + offset] = bound;
                    }
                }
                cursor += d;
                continue;
            }
            // Constant-curvature: the single signed-κ box from the data chart
            // window (symmetric about κ = 0), never a κ = log-scale window.
            if constant_curvature_term_spec(spec, term_idx).is_some() {
                let (lo, hi) = constant_curvature_kappa_bounds(data, spec, term_idx);
                if d >= 1 {
                    values[cursor] = match end {
                        AnisoBoundEnd::Lower => lo,
                        AnisoBoundEnd::Upper => hi,
                    };
                }
                cursor += d;
                continue;
            }
            let psi_bound = {
                // The SEARCH box, not the bare geometry window: the same
                // incumbent-containment argument applies per axis, because the
                // axis offsets `η_a` are added to a common scalar ψ̄ bound
                // (#2454).
                let (lo, hi) = spatial_term_psi_search_box(data, spec, term_idx)?;
                match end {
                    AnisoBoundEnd::Lower => lo,
                    AnisoBoundEnd::Upper => hi,
                }
            };
            let axis_offsets = if d <= 1 {
                vec![0.0; d]
            } else {
                get_spatial_aniso_log_scales(spec, term_idx)
                    .filter(|eta| eta.len() == d)
                    .map(|eta| center_aniso_log_scales(&eta))
                    .unwrap_or_else(|| vec![0.0; d])
            };
            for offset in 0..d {
                values[cursor + offset] = psi_bound + axis_offsets[offset];
            }
            cursor += d;
        }
        Ok(Self {
            values,
            dims_per_term: dims_per_term.to_vec(),
        })
    }

    /// Rewrite any ψ entries whose originating term has no resolved
    /// `length_scale` yet so they sit at the midpoint of the per-term
    /// data-derived ψ window. Used so the outer optimizer starts inside the
    /// physically meaningful region instead of at the constructors' placeholder
    /// ψ̄ = 0. A term whose learned (`Auto`) scale already carries a resolved
    /// seed starts from it. Explicit scales never reach here: they are pinned
    /// and enroll no ψ slot (gam#3020).
    /// Anisotropy offsets η_a (those stored by `from_length_scales_aniso`) are
    /// preserved: we re-center around the new ψ̄, keeping Ση_a = 0.
    pub fn reseed_from_data(
        mut self,
        data: ArrayView2<'_, f64>,
        spec: &TermCollectionSpec,
        term_indices: &[usize],
    ) -> Result<Self, BasisError> {
        assert_eq!(term_indices.len(), self.dims_per_term.len());
        let mut cursor = 0;
        for (slot, &term_idx) in term_indices.iter().enumerate() {
            let d = self.dims_per_term[slot];
            // Measure-jet dials are seeded from the realized spec and must
            // not be recentered into a κ data window.
            if measure_jet_term_spec(spec, term_idx).is_some() {
                cursor += d;
                continue;
            }
            // Constant-curvature κ is seeded from the spec (the user's curvature
            // hint, default κ = 0); `clamp_to_bounds` projects it feasible. It
            // is not a log-scale, so the log-κ recenter below never applies.
            if constant_curvature_term_spec(spec, term_idx).is_some() {
                cursor += d;
                continue;
            }
            let Some(psi_bar_new) = spatial_term_psi_seed(data, spec, term_idx)? else {
                cursor += d;
                continue;
            };
            if d == 0 {
                continue;
            }
            let current: Vec<f64> = self.values.slice(s![cursor..cursor + d]).to_vec();
            let psi_bar_old = current.iter().sum::<f64>() / d as f64;
            for (offset, &old_value) in current.iter().enumerate() {
                self.values[cursor + offset] = psi_bar_new + (old_value - psi_bar_old);
            }
            cursor += d;
        }
        Ok(self)
    }

    /// Project ψ values into `[lower, upper]` element-wise. Used after
    /// `from_length_scales*` + `reseed_from_data` when a user-supplied
    /// `spec.length_scale` falls outside the data-derived ψ window set by
    /// `{lower,upper}_bounds*_from_data`. BFGS requires theta0 ∈ [lower,
    /// upper]; projecting is the unique closest feasible seed. The user's
    /// length_scale was always a hint for the outer optimizer (the optimizer
    /// is authoritative for κ), not a hard constraint — so clipping preserves
    /// their intent as far as the geometry allows. Emits `log::debug!` when
    /// any coordinate moves, so the outside-window case is diagnostically
    /// visible (not silent).
    pub fn clamp_to_bounds(
        mut self,
        lower: &SpatialLogKappaCoords,
        upper: &SpatialLogKappaCoords,
    ) -> Self {
        assert_eq!(self.values.len(), lower.values.len());
        assert_eq!(self.values.len(), upper.values.len());
        let mut n_projected = 0usize;
        let mut worst_delta = 0.0_f64;
        for idx in 0..self.values.len() {
            let lo = lower.values[idx];
            let hi = upper.values[idx];
            if !(lo.is_finite() && hi.is_finite()) {
                continue;
            }
            let v = self.values[idx];
            if v < lo {
                worst_delta = worst_delta.max(lo - v);
                self.values[idx] = lo;
                n_projected += 1;
            } else if v > hi {
                worst_delta = worst_delta.max(v - hi);
                self.values[idx] = hi;
                n_projected += 1;
            }
        }
        if n_projected > 0 {
            log::debug!(
                "[spatial-kappa] projected {n_projected}/{} ψ seed coords into data-derived bounds \
                 (worst excess={worst_delta:.3} log units); user length_scale falls outside \
                 the resolvable [sqrt(eps)/r_max, 1/(sqrt(eps)*r_min)] kernel-range window",
                self.values.len()
            );
        }
        self
    }

    /// Reconstruct from theta tail with known dimensionality layout.
    pub fn from_theta_tail_with_dims(
        theta: &Array1<f64>,
        start: usize,
        dims_per_term: Vec<usize>,
    ) -> Self {
        let total: usize = dims_per_term.iter().sum();
        Self {
            values: theta.slice(s![start..start + total]).to_owned(),
            dims_per_term,
        }
    }

    /// Total number of ψ values in the flat array (= sum of dims_per_term).
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Dimensionality layout: how many ψ values each term contributes.
    pub fn dims_per_term(&self) -> &[usize] {
        &self.dims_per_term
    }

    /// Get the offset into the flat array for logical term i.
    fn term_offset(&self, term_idx: usize) -> usize {
        self.dims_per_term[..term_idx].iter().sum()
    }

    /// Get the slice of ψ values for logical term i.
    pub fn term_slice(&self, term_idx: usize) -> &[f64] {
        let offset = self.term_offset(term_idx);
        let d = self.dims_per_term[term_idx];
        &self
            .values
            .as_slice()
            .expect("psi values are an owned contiguous Array1")[offset..offset + d]
    }

    pub fn as_array(&self) -> &Array1<f64> {
        &self.values
    }

    /// #1464: overwrite the single ψ value of a scalar (1-D) logical term by its
    /// position `slot` in this coords vector (the same ordering as the
    /// `term_indices` slice the constructors were built from). Used to install
    /// the continuously selected curvature-likelihood optimum into a
    /// constant-curvature term's raw-κ slot before the nuisance joint solve.
    /// No-op (returns `false`) when the slot is not scalar.
    pub fn set_scalar_slot(&mut self, slot: usize, value: f64) -> bool {
        if slot >= self.dims_per_term.len() || self.dims_per_term[slot] != 1 {
            return false;
        }
        let offset = self.term_offset(slot);
        self.values[offset] = value;
        true
    }

    /// Split at a logical-term boundary. `mid` is the number of terms in the
    /// first half (not a flat-array index).
    pub fn split_at(&self, mid: usize) -> (Self, Self) {
        let flat_mid: usize = self.dims_per_term[..mid].iter().sum();
        (
            Self {
                values: self.values.slice(s![0..flat_mid]).to_owned(),
                dims_per_term: self.dims_per_term[..mid].to_vec(),
            },
            Self {
                values: self.values.slice(s![flat_mid..]).to_owned(),
                dims_per_term: self.dims_per_term[mid..].to_vec(),
            },
        )
    }

    /// Apply optimized ψ values back to the spec.
    ///
    /// For isotropic terms (dims=1): sets scalar length_scale = exp(−ψ).
    /// For anisotropic terms (dims=d): hybrid/isotropic families set
    /// length_scale = exp(−ψ̄) with centered η_a = ψ_a − ψ̄, while pure Duchon
    /// writes only centered η_a and leaves length_scale = None.
    pub fn apply_tospec(
        &self,
        spec: &TermCollectionSpec,
        term_indices: &[usize],
    ) -> Result<TermCollectionSpec, EstimationError> {
        if term_indices.len() != self.dims_per_term.len() {
            crate::bail_invalid_estim!(
                "SpatialLogKappaCoords::apply_tospec: term count mismatch: \
                 term_indices={} dims_per_term={}",
                term_indices.len(),
                self.dims_per_term.len()
            );
        }
        let mut updated = spec.clone();
        for (slot, &term_idx) in term_indices.iter().enumerate() {
            let psi = self.term_slice(slot);
            let d = self.dims_per_term[slot];
            // Measure-jet: write the dial coordinates straight back; the
            // κ-translation below would misread them as log-scales.
            if measure_jet_term_spec(&updated, term_idx).is_some() {
                set_measure_jet_psi_dials(&mut updated, term_idx, psi)?;
                continue;
            }
            // Constant-curvature: write the optimized signed κ straight back;
            // the −exp(ψ) length-scale translation below is log-κ semantics and
            // would misread the raw curvature.
            if constant_curvature_term_spec(&updated, term_idx).is_some() {
                set_constant_curvature_kappa(&mut updated, term_idx, psi)?;
                continue;
            }
            let (next_length_scale, next_aniso) = spatial_term_psi_to_length_scale_and_aniso(psi);
            if (d == 1 || next_length_scale.is_some())
                && let Some(length_scale) = next_length_scale
            {
                set_spatial_length_scale(&mut updated, term_idx, length_scale)?;
            }
            if let Some(eta) = next_aniso {
                set_spatial_aniso_log_scales(&mut updated, term_idx, eta)?;
            }
        }
        Ok(updated)
    }
}

/// Centre per-axis log length-scales to zero mean, so an isotropic vector is
/// EXACTLY all-zero (the sentinel the Matérn/Duchon design builders read).
///
/// A centred value inside the centering's own roundoff band is that exact
/// zero: the mean is an `n`-term sum and a division, and each residual one
/// subtraction, so the band is `γ_{n+2}·max|η|` (Higham Lemma 3.1) — not a
/// fixed absolute threshold, which would misread a large-magnitude isotropic
/// vector as anisotropic and a tiny genuine contrast as isotropic (#2469).
pub fn center_aniso_log_scales(eta: &[f64]) -> Vec<f64> {
    if eta.len() <= 1 {
        return eta.to_vec();
    }
    let mean = eta.iter().sum::<f64>() / eta.len() as f64;
    let max_abs = eta.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let band = gam_linalg::roundoff::accumulation_growth(eta.len() + 2) * max_abs;
    eta.iter()
        .map(|&v| {
            let centered = v - mean;
            if centered.abs() <= band {
                0.0
            } else {
                centered
            }
        })
        .collect()
}

/// Whether a spatial term contributes per-axis ψ entries to the outer joint
/// hyperparameter vector.
pub fn spatial_term_uses_per_axis_psi(resolvedspec: &TermCollectionSpec, term_idx: usize) -> bool {
    if let Some(mj) = measure_jet_term_spec(resolvedspec, term_idx) {
        return measure_jet_enrolls_psi(mj);
    }
    let Some(d) = get_spatial_feature_dim(resolvedspec, term_idx) else {
        return false;
    };
    if d <= 1 {
        return false;
    }
    let Some(eta) = get_spatial_aniso_log_scales(resolvedspec, term_idx) else {
        return false;
    };
    if eta.len() != d {
        return false;
    }
    // gam#2735 — a hybrid Duchon's per-axis η IS a REML coordinate wherever its
    // per-axis ψ derivative surface is complete.
    //
    // It used to be excluded outright, on the reading that "η is a FIXED,
    // geometry-derived basis parameter … standardize the geometry, then learn
    // the smoothness". That reading is right about the SEED and wrong about the
    // estimand: `initial_aniso_contrasts` reads the per-axis spread of the KNOT
    // CLOUD, which is a property of where the inputs are and carries no
    // information about which axis the RESPONSE varies along. On a design whose
    // inputs are isotropic and whose signal is not — `large_scale_reml_stress`
    // draws `X ~ N(0, I)` and puts its entire non-linear content on one axis —
    // the seeded contrasts are sampling noise, and freezing them there costs
    // 1795 nats of criterion and 3.6x of held-out reconstruction error against
    // the η the criterion itself prefers. The contrasts are identifiable (they
    // change the kernel's shape, not merely its scale), so REML can and should
    // estimate them, exactly as it already does for the anisotropic Matérn.
    //
    // The capability predicate — not this site — decides which specs qualify;
    // anything it declines stays on its single isotropic ψ axis, bit-identically
    // to before.
    let Some(term) = resolvedspec.smooth_terms.get(term_idx) else {
        return false;
    };
    match &term.basis {
        // gam#2760 — enrollment is a property of the MODEL, so it must not read
        // `joint_null_rotation`. That field records whether the spec at hand
        // asks its local build to apply the stage-2 rotation `Q`, which is a
        // property of the REALIZATION PATH: the collection clears it once it
        // composes `Q·T0` into the gauge, and a ψ-replay spec carries it so the
        // local build reproduces the collection's block. The θ layout is sized
        // from the resolved spec and the hyper-directions are built from the
        // realizer's, so a predicate that reads the field answers `d` on one and
        // `1` on the other and the joint route refuses on the shape mismatch
        // (`psi_dim=6, hyper_dirs=1` on every `--scale-dimensions` Duchon fit).
        // `Q` is instead applied where it belongs, by the per-axis producer
        // (`AnisoBasisPsiDerivatives::rotated_by_joint_null`), exactly as the
        // isotropic arm has always applied it.
        SmoothBasisSpec::Duchon { spec, .. } => {
            crate::basis::duchon_spec_supports_axis_psi(spec, d)
        }
        _ => true,
    }
}

pub fn set_spatial_length_scale(
    spec: &mut TermCollectionSpec,
    term_idx: usize,
    length_scale: f64,
) -> Result<(), EstimationError> {
    let moved = get_spatial_length_scale(spec, term_idx) != Some(length_scale);
    let Some(term) = spec.smooth_terms.get_mut(term_idx) else {
        crate::bail_invalid_estim!("spatial length-scale term index {term_idx} out of range");
    };
    // The term's design moves with its length scale, and its frozen row-space
    // correction with it (see `ParametricResidualizationChart::correction_is_stale`).
    if moved && let Some(chart) = term.frozen_parametric_residualization.as_mut() {
        chart.correction_is_stale = true;
    }
    match &mut term.basis {
        SmoothBasisSpec::ThinPlate { spec, .. } => {
            spec.length_scale = length_scale;
            Ok(())
        }
        SmoothBasisSpec::Matern { spec, .. } => {
            spec.length_scale.set_resolved(length_scale);
            Ok(())
        }
        // A pure Duchon (`length_scale = None`) is scale-free: writing a κ into
        // it would silently turn it into the hybrid Duchon–Matérn kernel, a
        // different model. A hybrid keeps its owner (Auto stays Auto, Fixed
        // stays Fixed); only Auto terms are ever enrolled for κ search.
        SmoothBasisSpec::Duchon { spec, .. } => match spec.length_scale.as_mut() {
            Some(scale) => {
                scale.set_resolved(length_scale);
                Ok(())
            }
            None => Err(EstimationError::InvalidInput(format!(
                "term '{}' is a scale-free (pure) Duchon smooth and has no length scale to set",
                term.name
            ))),
        },
        _ => Err(EstimationError::InvalidInput(format!(
            "term '{}' does not expose a spatial length scale",
            term.name
        ))),
    }
}

pub fn get_spatial_length_scale(spec: &TermCollectionSpec, term_idx: usize) -> Option<f64> {
    spec.smooth_terms
        .get(term_idx)
        .and_then(|term| match &term.basis {
            SmoothBasisSpec::ThinPlate { spec, .. } => Some(spec.length_scale),
            SmoothBasisSpec::Matern { spec, .. } => spec.length_scale.resolved(),
            SmoothBasisSpec::Duchon { spec, .. } => spec.length_scale.and_then(|s| s.resolved()),
            _ => None,
        })
}

pub fn spatial_term_supports_hyper_optimization(
    spec: &TermCollectionSpec,
    term_idx: usize,
) -> bool {
    // Ordinary penalized thin-plate regression splines do not have an
    // identifiable kernel scale once REML is already learning the smoothing
    // penalty. Treat the resolved length scale as fixed geometry; enrolling a
    // scalar TPS kappa axis creates the flat ρ/κ valleys reported in #718,
    // #721, #731, and #732.
    if let Some(term) = spec.smooth_terms.get(term_idx)
        && let SmoothBasisSpec::ThinPlate { .. } = &term.basis
    {
        return false;
    }

    // Duchon anisotropy η is a literal model coordinate and, where the per-axis
    // derivative surface is derived, ESTIMATED by REML (gam#2735). The forward
    // build centres the requested contrasts (`centered_aniso_contrasts`) and
    // never replaces them, an all-zero vector included: knot-cloud seeding is an
    // opt-in of the Matérn forward (`resolve_matern_forward_aniso`), and a Duchon
    // η = 0 is simply the isotropic design, continuous with small non-zero
    // contrasts. A frozen η is a guess about which axis the RESPONSE varies
    // along, so `spatial_term_uses_per_axis_psi` enrolls the contrasts as outer ψ
    // coordinates wherever `duchon_spec_supports_axis_psi` certifies the
    // per-axis derivative surface; a pure Duchon (no κ) is one of the
    // configurations it declines, so that path is unchanged. Only an explicit
    // kernel length scale κ (the Matérn / hybrid path) is optimized here.
    //
    // ISOTROPIC Matérn: the *default* `matern(x1, x2)` is isotropic
    // (`scale_dims=false` → `aniso_log_scales = None`). It contributes exactly
    // ONE κ optimization axis — its scalar log-κ. The shared GAMLSS /
    // location-scale exact-joint ψ engine and the spatial-κ joint outer solver
    // both require an isotropic Matérn block to expose this single isotropic κ
    // axis (#822/#851); without it the per-block ψ-derivative lists are empty
    // and the joint-ψ hooks degenerate to `None`. The isotropic κ is the lone
    // kernel hyper axis here, mirroring the per-axis ψ ARD that the anisotropic
    // path exposes (just collapsed to one dimension).
    //
    // ANISOTROPIC Matérn (`scale_dims=true` → `aniso_log_scales = Some`) keeps
    // its per-axis kernel-η ARD: the d-dimensional ψ search is the *point* of
    // the anisotropic request ("Matérn keeps its kernel-η ARD").
    //
    // Either way an Auto Matérn term enrolls a κ/ψ axis (1 isotropic, or d
    // anisotropic), so `spatial_dims_per_term` reports the correct count.
    //
    // gam#3020 — an explicit `length_scale` is a REQUEST, not a seed: a
    // `MaternLengthScale::Fixed(ℓ)` is pinned in every family, so it enrolls
    // no outer coordinate at all. This predicate is the single enrollment gate
    // every family reads (`spatial_length_scale_term_indices`), so declining
    // here is what makes the standard, survival, BMS, GAMLSS, dispersion and
    // transformation-normal fits agree that ℓ comes back exactly as supplied.
    // A pinned κ with learned per-axis contrasts is a different request that
    // the formula layer rejects (`length_scale=<number>` with `scale_dims`),
    // so a Fixed term's η is literal geometry too.
    if let Some(term) = spec.smooth_terms.get(term_idx)
        && let SmoothBasisSpec::Matern { spec: matern, .. } = &term.basis
    {
        return !matern.length_scale.is_fixed();
    }

    // Measure-jet geometry dials are outer ψ coordinates; enrollment is
    // owned by `measure_jet_enrolls_psi`.
    if let Some(mj) = measure_jet_term_spec(spec, term_idx) {
        return measure_jet_enrolls_psi(mj);
    }

    // Constant-curvature smooths always enroll (#944 stage 3): κ̂ is the headline
    // estimand, so unlike a fixed-ℓ kernel the geometry is fitted by default and
    // not gated on a user-supplied scale. The term carries TWO outer
    // coordinates — the raw signed κ (interior κ = 0) and the log range
    // η = ln ℓ, which must be estimated because it is confounded with κ
    // (gam#2747) — but both are owned by the term-local curvature profile
    // (`constant_curvature_kappa_profile_optimum`), which certifies them BEFORE
    // the joint spatial solve and is why `fit_term_collectionwith_spatial_
    // length_scale_optimization` filters constant-curvature terms out of its
    // `spatial_terms` list. Enrolling here keeps the term in the eligibility
    // scan that reaches that profile.
    if constant_curvature_term_spec(spec, term_idx).is_some() {
        return true;
    }

    // Duchon: a pure Duchon (`None`) is scale-free and has no κ; a hybrid with
    // an explicit `Fixed(ℓ)` is pinned (gam#3020); only a hybrid whose κ is
    // `Auto` (seeded from the data, then learned) enrolls.
    spec.smooth_terms
        .get(term_idx)
        .is_some_and(|term| match &term.basis {
            SmoothBasisSpec::Duchon { spec, .. } => {
                matches!(spec.length_scale, Some(MaternLengthScale::Auto { .. }))
            }
            _ => false,
        })
}

/// The constant-curvature smooth's spec, when `term_idx` is one. Single
/// accessor for every κ-ψ dispatch below, mirroring `measure_jet_term_spec`.
pub fn constant_curvature_term_spec(
    spec: &TermCollectionSpec,
    term_idx: usize,
) -> Option<&crate::basis::ConstantCurvatureBasisSpec> {
    spec.smooth_terms
        .get(term_idx)
        .and_then(|term| match &term.basis {
            SmoothBasisSpec::ConstantCurvature { spec, .. } => Some(spec),
            _ => None,
        })
}

/// The fraction of the way from κ = 0 to the nearest singular κ that the outer
/// search is allowed to consume. Each branch has its own singularity and its own
/// gauge, and this one fraction is the retreat applied to both (#2687):
///
/// * **κ < 0 — the chart edge, a PER-POINT gauge.** `λ(p) = 1 + κ‖p‖²` is the
///   conformal factor's denominator and vanishes at `κ = −1/‖p‖²`: the point
///   reaches the boundary of the Poincaré ball. The retreat is `λ ≥ 1 − F`, so
///   the gauge may lose at most this fraction of its flat (κ = 0) value of 1.
/// * **κ > 0 — the antipodal fold, a PER-PAIR gauge.** The per-point gauge is
///   vacuous there (`‖p‖² ≥ 0`), and it is not what the kernel evaluates anyway.
///   Every distance goes through `w = (−x) ⊕_κ c`, whose Möbius denominator
///   `D = 1 + 2κ⟨x,c⟩ + κ²‖x‖²‖c‖²` is `(1 − κ‖x‖‖c‖)²` for an anti-aligned pair
///   and **vanishes at `κ = +1/(‖x‖‖c‖)`** — the two points are exactly
///   antipodal and `w` passes through infinity. Past the fold the chart is not
///   merely inaccurate but folded: the pair's scale-free geodesic separation is
///   exactly invariant under `κ ↦ 1/(κ‖x‖²‖c‖²)`, so every κ beyond it
///   duplicates one before it. `√D` is the pair's gauge — literally
///   `|1 ∓ κ‖x‖‖c‖|`, the same shape as `λ` — and the retreat is the same
///   `√D ≥ 1 − F`, i.e. `κ‖x‖‖c‖ ≤ F`.
///
/// Both gauges hit their wall at `|κ| = 1/R²` when `‖x‖ = ‖c‖ = R`, which is why
/// the window is symmetric on a cloud whose centers reach the data radius; it is
/// not one branch's constraint mirrored onto the other. Gated by
/// `spherical_branch_folds_at_kappa_r2_one_so_the_kappa_window_is_symmetric_2687`
/// in `gam-geometry`, which pins the fold, the refusal, and the involution.
///
/// ## Where the retreat is derived (#2687, #2902)
///
/// The measurement is in
/// `gam_geometry::manifolds::constant_curvature_antipodal_resolution_tests`.
/// Differencing the shipped Möbius route against the cancellation-free closed
/// form `d = (4/√κ)·arctan(√κ R)` gives
///
/// ```text
///   rel_err(∂d/∂κ)   ≈ ε / D
///   rel_err(∂²d/∂κ²) ≈ ε / D^{3/2}
/// ```
///
/// The outer route consumes the exact κ-Hessian (`Derivative::Analytic`,
/// `d²V/dκ²`), and a Newton step needs half its mantissa: `ε/D^{3/2} ≤ √ε`,
/// i.e. `D ≥ ε^{1/3}`. The worst evaluated pair has `D = (1 − F)²`, so the
/// retreat that keeps every evaluated pair's Hessian at half the mantissa is
/// `F = 1 − ε^{1/6}`, i.e. `κR² ≈ 0.99754`. Nothing about the window is left to
/// choose.
///
/// It used to be `F = 0.5`, a hand-supplied retreat (SPEC rule 20) argued from
/// one #2687 fixture whose profiled criterion is monotone, where a wider box
/// moves the rail. A rail at the model's own wall is an honest outcome, not a
/// reason to cage the estimator. The price of the old fraction was measured on
/// the #1464 mirror datasets: disk radius 0.68 and planted κ = ±2, so
/// `κR² = 0.925` sits inside the chart. The `0.5` window was ±1.081 and could not
/// represent the truth, so both fits railed at +1.081. The derived window is
/// ±2.157.
///
/// κ = 0 (flat) is the centre of the window, an interior point of the
/// `S^d ← ℝ^d → H^d` family — exactly the reachability the raw-κ (not log-κ)
/// coordinate exists to preserve.
pub fn constant_curvature_kappa_chart_fraction() -> f64 {
    1.0 - f64::EPSILON.powf(1.0 / 6.0)
}

/// `(κ_min, κ_max)` outer-optimization window for a constant-curvature term,
/// derived over the configuration the basis actually EVALUATES.
///
/// Let `R = max‖p‖` over every point the basis touches — the term's feature
/// columns AND the centers. Then
///
/// ```text
///   (κ_min, κ_max) = ( −F/R² , +F/R² )
/// ```
///
/// which is the pre-#2716 formula with `R` taken over the right set. `R_c` comes
/// from `constant_curvature_center_chart_radius2`,
/// which bounds `max‖c‖²` per strategy WITHOUT materializing the centers.
///
/// ## Why `R` and not the two walls separately
///
/// The two walls really are different objects — the κ<0 wall is the per-POINT
/// chart gauge `1 + κ‖p‖²`, the κ>0 wall is the per-PAIR antipodal fold at
/// `κ‖p‖‖q‖ = 1` — and taking each over its own set would give
/// `κ_max = F/(R_x·R_c)`, wider than `F/R²` whenever the centers sit inside the
/// data hull. That is mathematically the tighter statement and it is the wrong
/// bound to ship, for a reason that is not visible from the geometry:
///
/// **the box has to be freeze-invariant.** `freeze_term_collection_from_design`
/// rewrites a fitted term's `CenterStrategy` as `UserProvided(realized centers)`,
/// so the SAME configuration is described data-driven before the fit and
/// user-provided after it. A `κ_max` that reads the realized center radius moves
/// between those two descriptions — measured: on the #944 coverage fixture the
/// fit railed at `1.412031543260163` (its data-driven `F/R_x²`) and inference
/// then computed `1.4127975943783915` from the frozen centers, so κ̂ was no
/// longer at its own bound, was classified interior, and the whole fit was
/// refused as a non-stationary point estimate. A bound that changes when the
/// same geometry is re-described is not a bound on the geometry.
///
/// `max(R_x, R_c)` is the smallest radius that survives the re-description, and
/// it is conservative against the true evaluated-pair maximum: the RKHS penalty
/// Gram evaluates `K_κ(centers, centers)` as well as `K_κ(data, centers)`, so the
/// evaluated products run up to `R_c·max(R_x, R_c) ≤ R²`.
///
/// ## What moves, and what does not
///
/// Every data-driven strategy selects data rows verbatim or convex combinations
/// of them, so `R_c ≤ R_x`, `R = R_x`, and the box is **bit-identical** to its
/// pre-#2716 value. Two strategies move, both in the direction that was wrong:
///
/// * `UserProvided` — verbatim, any radius. The old upper end passed the fold
///   once `R_c ≥ 2·R_x`, admitting two κ that produce an identical scale-free
///   geometry for the extreme pair (the doubly-covered box #2716 measured), and
///   the old lower end let the search reach a κ at which a center is outside the
///   chart, where `validate_chart_points` refuses — turning a box excursion into
///   a hard basis-build error mid-optimization rather than a rail.
/// * `UniformGrid` — the Cartesian product of per-axis linspaces over the data's
///   BOUNDING BOX, so a corner center sits at up to `√d·R_x`, crossing the same
///   threshold at `d ≥ 4` with no user input at all.
///
/// See [`constant_curvature_kappa_chart_fraction`] for the two gauges and for
/// where the retreat from them is derived.
pub fn constant_curvature_kappa_bounds(
    data: ArrayView2<'_, f64>,
    spec: &TermCollectionSpec,
    term_idx: usize,
) -> (f64, f64) {
    let (feature_cols, cc) = match spec.smooth_terms.get(term_idx).map(|t| &t.basis) {
        Some(SmoothBasisSpec::ConstantCurvature {
            feature_cols, spec, ..
        }) => (feature_cols, spec),
        _ => return (-1.0, 1.0),
    };
    let data_r2 = crate::basis::constant_curvature_data_chart_radius2(data, feature_cols);
    let center_r2 = crate::basis::constant_curvature_center_chart_radius2(
        data,
        feature_cols,
        &cc.center_strategy,
    );
    let max_r2 = data_r2.max(center_r2);
    // No floor on `R²`: κ has units of 1/length², so the window is `±F/R²` at
    // every radius. In an all-origin configuration (`R = 0`) every κ gives the
    // same design, so κ is not identified and the window is unbounded; the κ
    // profile refuses non-finite bounds instead of searching a flat criterion.
    let half = constant_curvature_kappa_chart_fraction() / max_r2;
    (-half, half)
}

/// Write the optimized κ back into a constant-curvature term spec. Returns
/// `true` when κ moved. Centers, ℓ, and the constraint transform `z` are
/// κ-FIXED by the basis κ-contract, so only `kappa` changes.
pub fn set_constant_curvature_kappa(
    spec: &mut TermCollectionSpec,
    term_idx: usize,
    psi: &[f64],
) -> Result<bool, EstimationError> {
    let Some(term) = spec.smooth_terms.get_mut(term_idx) else {
        crate::bail_invalid_estim!(
            "constant-curvature κ write-back: term index {term_idx} out of range"
        );
    };
    set_single_term_constant_curvature_kappa(term, psi)
}

/// Single-term κ write-back: the shared validate+apply core, also used directly
/// on the cached per-trial build spec in the incremental realizer (whose caller
/// has already change-checked at the collection level and rebuilds regardless
/// of the moved flag). Mirrors [`set_single_term_measure_jet_psi_dials`].
pub fn set_single_term_constant_curvature_kappa(
    term: &mut SmoothTermSpec,
    psi: &[f64],
) -> Result<bool, EstimationError> {
    if psi.len() != 1 {
        crate::bail_invalid_estim!(
            "constant-curvature κ write-back expects exactly one value, got {}",
            psi.len()
        );
    }
    let next_kappa = psi[0];
    if !next_kappa.is_finite() {
        crate::bail_invalid_estim!(
            "constant-curvature κ write-back produced a non-finite κ = {next_kappa}"
        );
    }
    let SmoothBasisSpec::ConstantCurvature { spec: cc, .. } = &mut term.basis else {
        crate::bail_invalid_estim!(
            "constant-curvature κ write-back targeted a non-constant-curvature term"
        );
    };
    if cc.kappa != next_kappa {
        cc.kappa = next_kappa;
        Ok(true)
    } else {
        Ok(false)
    }
}

pub(crate) fn spatial_identifiability_policy(
    termspec: &SmoothTermSpec,
) -> Option<&SpatialIdentifiability> {
    match &termspec.basis {
        SmoothBasisSpec::ThinPlate { spec, .. } => Some(&spec.identifiability),
        SmoothBasisSpec::Duchon { spec, .. } => Some(&spec.identifiability),
        _ => None,
    }
}

/// ψ̄ = −ln(length_scale) at the spec's own length scale: the point the scalar-ρ
/// incumbent was realized at, so the joint route's θ₀ and that incumbent are one
/// point (#2726). A term with no length scale gets ψ̄ = 0, a placeholder that
/// [`SpatialLogKappaCoords::reseed_from_data`] replaces with the geometry
/// midpoint. The re-centre there subtracts the old ψ̄ exactly, so the placeholder
/// never reaches the optimizer.
fn spatial_term_incumbent_psi(spec: &TermCollectionSpec, term_idx: usize) -> f64 {
    get_spatial_length_scale(spec, term_idx).map_or(0.0, |length_scale| -length_scale.ln())
}

fn spatial_term_stored_input_scale(term: &SmoothTermSpec) -> Option<crate::IsotropicScale> {
    match &term.basis {
        SmoothBasisSpec::ThinPlate { input_scale, .. }
        | SmoothBasisSpec::Matern { input_scale, .. }
        | SmoothBasisSpec::Duchon { input_scale, .. } => *input_scale,
        _ => None,
    }
}

fn spatial_term_realized_input_scale(
    data: ArrayView2<'_, f64>,
    term: &SmoothTermSpec,
) -> Result<crate::IsotropicScale, BasisError> {
    let (feature_cols, stored) = match &term.basis {
        SmoothBasisSpec::ThinPlate {
            feature_cols,
            input_scale,
            ..
        }
        | SmoothBasisSpec::Matern {
            feature_cols,
            input_scale,
            ..
        }
        | SmoothBasisSpec::Duchon {
            feature_cols,
            input_scale,
            ..
        } => (feature_cols, input_scale),
        _ => {
            return Err(BasisError::InvalidInput(format!(
                "term '{}' does not have an isotropic Euclidean input frame",
                term.name
            )));
        }
    };
    if let Some(scale) = stored {
        return Ok(*scale);
    }
    let x = select_columns(data, feature_cols)?;
    estimate_isotropic_scale(x.view())
}

/// The kernel ranges a term's point cloud can resolve, as ψ = ln κ bounds
/// `(ψ_lo, ψ_hi)` (#2902, SPEC rule 20).
///
/// ## Where the edges come from
///
/// An enrolled radial kernel (Matérn, hybrid Duchon) enters the design only
/// through the products `κ·r` over the cloud's pairwise distances
/// `r ∈ [r_min, r_max]`. At each end of the κ axis it tends to a limit kernel:
///
/// * **κ → 0.** At a pair, the kernel's departure from its κ = 0 limit is
///   `O((κr)^q)` with `q ≥ 1`. For Matérn ν = 1/2, `q = 1`. For smoother Matérn,
///   and for a hybrid Duchon approaching its polyharmonic limit, `q = 2`. Once
///   `κ·r_max ≤ √ε`, every pair's departure is below half-mantissa, and the
///   design equals its limit design in the arithmetic it is assembled in.
/// * **κ → ∞.** The departure from the κ → ∞ limit is `O((κr)^{−q})` or smaller
///   (the Matérn blocks decay exponentially). Once `κ·r_min ≥ 1/√ε`, every pair
///   is past it.
///
/// So the window is `κ ∈ [√ε/r_max, 1/(√ε·r_min)]`. `√ε` is the bar the #2812 ρ
/// domain uses for a penalty eigenvalue, for the same reason: a direction below
/// it does not survive being squared into a Gram and inverted back out. Outside
/// the window the criterion is flat to working precision, so a search that ends
/// on an edge has hit a resolution limit of the data. The data window has not
/// cut it short. Both edges move with the cloud (`r → c·r` shifts both by
/// `−ln c`), and neither is a chosen number.
///
/// `(r_min, r_max)` are the pairwise-distance extrema of the term's resolved
/// centers (post-fit) or of the standardized feature columns (pre-fit).
/// Degenerate geometry is a typed error.
pub fn spatial_term_psi_bounds(
    data: ArrayView2<'_, f64>,
    spec: &TermCollectionSpec,
    term_idx: usize,
) -> Result<(f64, f64), BasisError> {
    // Constant-curvature: the ψ coordinate is the raw signed κ, so its window is
    // the chart-feasible κ bracket, NOT a log-ℓ window. Mirrors the aniso bounds
    // path's `constant_curvature_kappa_bounds` branch so the isotropic
    // (non-aniso) seed clamp projects κ into the right interval.
    if constant_curvature_term_spec(spec, term_idx).is_some() {
        return Ok(constant_curvature_kappa_bounds(data, spec, term_idx));
    }
    let term = spec.smooth_terms.get(term_idx).ok_or_else(|| {
        BasisError::InvalidInput(format!(
            "spatial term index {term_idx} is out of bounds for {} smooth terms",
            spec.smooth_terms.len()
        ))
    })?;
    // Prefer resolved centers (post-fit) since they live in the same standardized
    // space the kernel actually sees. Centers are capped at `default_num_centers`
    // (<=2000), so exact pairwise bounds are cheap (<4M ops). If centers are
    // not yet UserProvided, fall back to the standardized feature data columns
    // with the capped-sample path (O(K²·d), K=1024) — the sample is
    // conservative for κ bounds (see `pairwise_distance_bounds_sampled`
    // docs): it never excludes a feasible κ the exact method would include.
    //
    // Under anisotropy the kernel metric is y-space (y_a = exp(η_a) x_a),
    // so r_min/r_max must be y-space distances. This matters only when the
    // spec already carries calibrated η_a at setup time (e.g., warm-start
    // or refit paths); for fresh optimization η_a starts at 0 and y = x.
    let aniso = get_spatial_aniso_log_scales(spec, term_idx);
    let stored_input_scale = spatial_term_stored_input_scale(term);
    let input_scale = spatial_term_realized_input_scale(data, term)?;
    let r_bounds = match spatial_term_center_strategy(term) {
        Some(CenterStrategy::UserProvided(centers)) if centers.nrows() >= 2 => {
            let mut centers_in_frame = centers.clone();
            if stored_input_scale.is_none() {
                input_scale.standardize(&mut centers_in_frame);
            }
            let bounds = match aniso.as_deref() {
                Some(eta) if eta.len() == centers_in_frame.ncols() => {
                    let y = points_in_aniso_y_space(centers_in_frame.view(), eta);
                    pairwise_distance_bounds(y.view())
                }
                _ => pairwise_distance_bounds(centers_in_frame.view()),
            };
            bounds
        }
        _ => {
            let x = standardized_spatial_term_data(data, term)?;
            match aniso.as_deref() {
                Some(eta) if eta.len() == x.ncols() => {
                    let y = points_in_aniso_y_space(x.view(), eta);
                    pairwise_distance_bounds_sampled(y.view())
                }
                _ => pairwise_distance_bounds_sampled(x.view()),
            }
        }
    };
    let (r_min, r_max) = r_bounds.ok_or_else(|| {
        BasisError::InvalidInput(format!(
            "term '{}' has no positive finite pairwise-distance range",
            term.name
        ))
    })?;
    // `r_min`/`r_max` are measured in the standardized kernel frame, where
    // ℓ_eff = ℓ_original / σ_geom. The optimizer/spec ψ coordinate is
    // ψ_original = log(1/ℓ_original), hence
    //
    //   κ_original = κ_eff / σ_geom
    //              = κ_eff * compensate_length_scale(1, scales).
    //
    // Convert exactly once here. Previously these standardized κ bounds were
    // written directly into the spec; the basis builder then divided ℓ by
    // σ_geom again, making the realized endpoint too long by 1/σ_geom.
    let psi_chart_offset = input_scale.reciprocal().ln();
    // The edges in log space, so a sub-normal `r_min` cannot overflow `1/r_min`.
    // `r_min ≤ r_max`, so the window is at least `ln(1/ε)` wide and never empty.
    let ln_half_mantissa = 0.5 * f64::EPSILON.ln();
    let psi_lo = ln_half_mantissa - r_max.ln() + psi_chart_offset;
    let psi_hi = -ln_half_mantissa - r_min.ln() + psi_chart_offset;
    Ok((psi_lo, psi_hi))
}

/// The ψ box the κ optimizer SEARCHES, as opposed to the data-geometry window
/// [`spatial_term_psi_bounds`] describes.
///
/// # Why these are two objects and not one (#2454)
///
/// [`spatial_term_psi_bounds`] answers a question about the DATA: over what
/// kernel ranges does this point cloud keep a well-conditioned radial basis? It
/// is a pure function of the geometry, equivariant under rotation and dilation
/// of the inputs, and it knows nothing about which length scale anyone has
/// actually used.
///
/// A search box has to answer a second question the geometry cannot: is the
/// point the search STARTS at, and whose fit its answer will be GRADED against,
/// inside the set being searched? The term's own resolved `length_scale` is an
/// incumbent, not a hypothesis — a design was built and a fit converged at it,
/// which is direct evidence that the geometry is admissible there, and evidence
/// outranks a heuristic that was trying to predict admissibility.
///
/// Excluding the incumbent is not the conservative choice; it silently poses a
/// different problem. Every consumer seeds at the incumbent,
/// [`SpatialLogKappaCoords::clamp_to_bounds`] projects that seed onto the
/// window's edge, and the joint optimizer's answer is then compared against a
/// baseline fit at the point the projection discarded. Measured on the fixture
/// #2454 was opened against — `length_scale = 12` against a geometry window
/// `[e^-5.719, e^+0.0118]` — ψ is projected from −2.4849 onto the bound
/// −0.011839795303285494, the optimizer starts THERE, its gradient points into
/// the excluded region at every iteration, and it terminates on that bound with
/// a criterion 14.7 nats WORSE than the baseline (−53.75 against −68.41). The
/// route then reports the monotonicity failure as a solver failure when it is a
/// feasible-set failure: `min` over a set that excludes the incumbent is under
/// no obligation to beat the incumbent.
///
/// So the box is the geometry window WIDENED — never narrowed — to contain the
/// incumbent.
pub(crate) fn spatial_term_psi_search_box(
    data: ArrayView2<'_, f64>,
    spec: &TermCollectionSpec,
    term_idx: usize,
) -> Result<(f64, f64), BasisError> {
    let (mut psi_lo, mut psi_hi) = spatial_term_psi_bounds(data, spec, term_idx)?;
    // Constant-curvature terms carry a signed-κ chart, not a log-ℓ chart, so
    // `-ln(length_scale)` is not their coordinate and the geometry bracket is
    // already the feasible set. Leave that box exactly as it was.
    if constant_curvature_term_spec(spec, term_idx).is_some() {
        return Ok((psi_lo, psi_hi));
    }
    if let Some(length_scale) = get_spatial_length_scale(spec, term_idx)
        && length_scale.is_finite()
        && length_scale > 0.0
    {
        let psi_incumbent = -length_scale.ln();
        if psi_incumbent.is_finite() {
            psi_lo = psi_lo.min(psi_incumbent);
            psi_hi = psi_hi.max(psi_incumbent);
        }
    }
    Ok((psi_lo, psi_hi))
}


/// Data-derived ψ seed for an enrolled spatial term whose learned scale has no
/// resolved value yet: the midpoint of the ψ window, i.e.
/// `ℓ = √(r_min·r_max)` in the standardized frame, the geometric mean of the
/// cloud's extreme pair distances.
pub(crate) fn spatial_term_psi_seed(
    data: ArrayView2<'_, f64>,
    spec: &TermCollectionSpec,
    term_idx: usize,
) -> Result<Option<f64>, BasisError> {
    if get_spatial_length_scale(spec, term_idx).is_some() {
        return Ok(None); // an already-resolved seed wins
    }
    let (psi_lo, psi_hi) = spatial_term_psi_bounds(data, spec, term_idx)?;
    Ok(Some(0.5 * (psi_lo + psi_hi)))
}

pub fn spatial_term_psi_to_length_scale_and_aniso(psi: &[f64]) -> (Option<f64>, Option<Vec<f64>>) {
    if psi.len() <= 1 {
        (Some((-psi.first().copied().unwrap_or(0.0)).exp()), None)
    } else {
        let psi_bar = psi.iter().sum::<f64>() / psi.len() as f64;
        (
            Some((-psi_bar).exp()),
            Some(psi.iter().map(|&value| value - psi_bar).collect()),
        )
    }
}

/// Get the `aniso_log_scales` from a spatial term, if present.
pub fn get_spatial_aniso_log_scales(
    spec: &TermCollectionSpec,
    term_idx: usize,
) -> Option<Vec<f64>> {
    spec.smooth_terms
        .get(term_idx)
        .and_then(|term| match &term.basis {
            SmoothBasisSpec::Matern { spec, .. } => spec.aniso_log_scales.clone(),
            SmoothBasisSpec::Duchon { spec, .. } => spec.aniso_log_scales.clone(),
            _ => None,
        })
}

/// Get the number of feature columns (spatial dimensionality) for a spatial term.
pub fn get_spatial_feature_dim(spec: &TermCollectionSpec, term_idx: usize) -> Option<usize> {
    spec.smooth_terms
        .get(term_idx)
        .and_then(|term| match &term.basis {
            SmoothBasisSpec::ThinPlate { feature_cols, .. } => Some(feature_cols.len()),
            SmoothBasisSpec::Matern { feature_cols, .. } => Some(feature_cols.len()),
            SmoothBasisSpec::Duchon { feature_cols, .. } => Some(feature_cols.len()),
            _ => None,
        })
}

/// Log the learned per-axis spatial anisotropy for all spatial terms that
/// have `aniso_log_scales` set after optimization.
///
/// For scalar-scale families this reports eta, effective per-axis length
/// scales, and per-axis kappa values. For pure Duchon it reports the centered
/// eta contrasts only.
pub fn log_spatial_aniso_scales(spec: &TermCollectionSpec) {
    for (term_idx, term) in spec.smooth_terms.iter().enumerate() {
        let (aniso, length_scale) = match &term.basis {
            SmoothBasisSpec::Matern { spec, .. } => {
                (spec.aniso_log_scales.as_ref(), spec.length_scale.resolved())
            }
            SmoothBasisSpec::Duchon { spec, .. } => {
                (spec.aniso_log_scales.as_ref(), spec.length_scale.and_then(|s| s.resolved()))
            }
            _ => (None, None),
        };
        let Some(eta) = aniso else { continue };
        if eta.is_empty() {
            continue;
        }
        let mut lines = match length_scale {
            Some(ls) => format!(
                "[spatial-kappa] term {} (\"{}\"): anisotropic length scales optimized (global length_scale={:.4})",
                term_idx, term.name, ls
            ),
            None => format!(
                "[spatial-kappa] term {} (\"{}\"): pure Duchon shape anisotropy optimized",
                term_idx, term.name
            ),
        };
        for (a, &eta_a) in eta.iter().enumerate() {
            if let Some(ls) = length_scale {
                let length_a = ls * (-eta_a).exp();
                let kappa_a = (1.0 / ls) * eta_a.exp();
                lines.push_str(&format!(
                    "\n  axis {}: eta={:+.4}, length={:.4}, kappa={:.4}",
                    a, eta_a, length_a, kappa_a
                ));
            } else {
                lines.push_str(&format!("\n  axis {}: eta={:+.4}", a, eta_a));
            }
        }
        log::debug!("{}", lines);
    }
}

/// Set `aniso_log_scales` on a spatial term's basis spec.
pub fn set_spatial_aniso_log_scales(
    spec: &mut TermCollectionSpec,
    term_idx: usize,
    eta: Vec<f64>,
) -> Result<(), EstimationError> {
    let eta = center_aniso_log_scales(&eta);
    // The metric weights are `exp(2ψ_a)` of the centered contrasts. A non-finite
    // contrast, or one whose weight is not a positive finite double, has no metric
    // to build; it is refused here rather than pinned to a box downstream.
    if let Some(bad) = eta.iter().copied().find(|&psi| {
        let weight = (2.0 * psi).exp();
        !(weight.is_finite() && weight > 0.0)
    }) {
        crate::bail_invalid_estim!(
            "spatial aniso_log_scales contrast {bad} has no representable metric weight exp(2ψ)"
        );
    }
    let Some(term) = spec.smooth_terms.get_mut(term_idx) else {
        crate::bail_invalid_estim!("spatial aniso_log_scales term index {term_idx} out of range");
    };
    let current = match &term.basis {
        SmoothBasisSpec::Matern { spec, .. } => spec.aniso_log_scales.as_ref(),
        SmoothBasisSpec::Duchon { spec, .. } => spec.aniso_log_scales.as_ref(),
        _ => None,
    };
    // The term's design moves with its anisotropy, and its frozen row-space
    // correction with it (see `ParametricResidualizationChart::correction_is_stale`).
    if current != Some(&eta)
        && let Some(chart) = term.frozen_parametric_residualization.as_mut()
    {
        chart.correction_is_stale = true;
    }
    match &mut term.basis {
        SmoothBasisSpec::Matern { spec, .. } => {
            spec.aniso_log_scales = Some(eta);
            Ok(())
        }
        SmoothBasisSpec::Duchon { spec, .. } => {
            spec.aniso_log_scales = Some(eta);
            Ok(())
        }
        _ => Err(EstimationError::InvalidInput(format!(
            "term '{}' does not support aniso_log_scales",
            term.name
        ))),
    }
}

/// Sync knot-cloud-derived anisotropy contrasts from basis metadata back into
/// the mutable spec so the optimizer starts from the correct eta values.
///
/// Call this after building the smooth design but before initializing the
/// optimizer's psi coordinates. For each spatial term whose metadata contains
/// computed `aniso_log_scales`, this writes them into the spec.
pub fn sync_aniso_contrasts_from_metadata(spec: &mut TermCollectionSpec, design: &SmoothDesign) {
    for (term_idx, term) in design.terms.iter().enumerate() {
        let meta_aniso = match &term.metadata {
            BasisMetadata::Matern {
                aniso_log_scales, ..
            } => aniso_log_scales.clone(),
            BasisMetadata::Duchon {
                aniso_log_scales, ..
            } => aniso_log_scales.clone(),
            _ => None,
        };
        if let Some(eta) = meta_aniso
            && eta.len() > 1
        {
            if let Err(err) = set_spatial_aniso_log_scales(spec, term_idx, eta) {
                log::trace!(
                    "term {term_idx}: anisotropic log-scale sync skipped, keeping the existing scales: {err}"
                );
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct SpatialLengthScaleOptimizationOptions {
    /// Enable outer-loop optimization over spatial κ (= 1 / length_scale)
    /// for supported radial-kernel smooths.
    /// This applies to ThinPlate, Matérn, and Duchon terms.
    pub enabled: bool,
    /// Maximum number of outer iterations in the exact joint [rho, psi] solve.
    pub max_outer_iter: usize,
    /// Relative improvement threshold for terminating the outer solve.
    pub rel_tol: f64,
}

impl Default for SpatialLengthScaleOptimizationOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            max_outer_iter: 80,
            rel_tol: 1e-4,
        }
    }
}

impl SpatialLengthScaleOptimizationOptions {
    /// Validate the struct's invariants. Callers that construct these options
    /// from external input (CLI, config, Python API) should call this before
    /// passing the options into the fitter. Returns `Err` with a descriptive
    /// message when an invariant is violated; the fitter then panics or
    /// returns `EstimationError` at its own boundary.
    ///
    /// Invariants:
    ///   * `rel_tol > 0`, finite
    ///
    /// These invariants are what the outer optimizer assumes. Without
    /// validation, invalid options produce silent NaN-propagation inside it.
    /// There is no length-scale window to validate: the κ search box is
    /// derived from each term's own point cloud (`spatial_term_psi_bounds`).
    pub fn validate(&self) -> Result<(), String> {
        if !self.rel_tol.is_finite() || self.rel_tol <= 0.0 {
            return Err(SmoothError::invalid_config(format!(
                "SpatialLengthScaleOptimizationOptions::rel_tol must be > 0 and finite, got {}",
                self.rel_tol
            ))
            .into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct RandomEffectBlock {
    pub name: String,
    /// O(n) group-label vector: group_ids\[i\] = column index in [0, num_groups).
    /// `None` if the observation's level is not in the kept set.
    pub group_ids: Vec<Option<usize>>,
    pub num_groups: usize,
    pub kept_levels: Vec<u64>,
}

pub(crate) const BLOCK_SPARSE_MAX_DENSITY: f64 = 0.20;

pub(crate) fn blocks_have_intrinsic_sparse_structure(blocks: &[DesignBlock]) -> bool {
    blocks
        .iter()
        .any(|block| matches!(block, DesignBlock::Sparse(_) | DesignBlock::RandomEffect(_)))
}

pub(crate) fn sparse_compatible_block_nnz(block: &DesignBlock) -> Option<usize> {
    match block {
        DesignBlock::Intercept(n) => Some(*n),
        DesignBlock::RandomEffect(op) => {
            Some(op.group_ids.iter().filter(|gid| gid.is_some()).count())
        }
        DesignBlock::Sparse(sparse) => Some(sparse.val().len()),
        DesignBlock::Dense(dense) => dense.as_dense_ref().map(|matrix| {
            matrix
                .iter()
                .filter(|&&value| value != 0.0)
                .count()
        }),
    }
}

pub(crate) fn try_build_sparse_design_from_blocks(
    blocks: &[DesignBlock],
) -> Result<Option<DesignMatrix>, BasisError> {
    if blocks.is_empty() {
        return Ok(None);
    }
    let nrows = blocks[0].nrows();
    let ncols: usize = blocks.iter().map(DesignBlock::ncols).sum();
    if nrows == 0 || ncols == 0 || ncols <= 32 {
        return Ok(None);
    }

    let preserve_sparse_storage = blocks_have_intrinsic_sparse_structure(blocks);
    let sparse_nnz_limit = if preserve_sparse_storage {
        usize::MAX
    } else {
        let total_cells = nrows.saturating_mul(ncols);
        ((total_cells as f64) * BLOCK_SPARSE_MAX_DENSITY).floor() as usize
    };
    let mut nnz = 0usize;
    for block in blocks {
        let block_nnz = if let Some(block_nnz) = sparse_compatible_block_nnz(block) {
            block_nnz
        } else {
            return Ok(None);
        };
        nnz = nnz.saturating_add(block_nnz);
        if nnz > sparse_nnz_limit {
            return Ok(None);
        }
    }

    let mut triplets = Vec::<Triplet<usize, usize, f64>>::with_capacity(nnz);
    let mut col_offset = 0usize;
    for block in blocks {
        match block {
            DesignBlock::Intercept(n) => {
                for row in 0..*n {
                    triplets.push(Triplet::new(row, col_offset, 1.0));
                }
            }
            DesignBlock::RandomEffect(op) => {
                for (row, group_id) in op.group_ids.iter().enumerate() {
                    if let Some(group) = group_id {
                        triplets.push(Triplet::new(row, col_offset + group, 1.0));
                    }
                }
            }
            DesignBlock::Sparse(sparse) => {
                let (symbolic, values) = sparse.parts();
                let col_ptr = symbolic.col_ptr();
                let row_idx = symbolic.row_idx();
                for col in 0..sparse.ncols() {
                    for idx in col_ptr[col]..col_ptr[col + 1] {
                        let value = values[idx];
                        if value != 0.0 {
                            triplets.push(Triplet::new(row_idx[idx], col_offset + col, value));
                        }
                    }
                }
            }
            DesignBlock::Dense(dense) => {
                let matrix = dense.as_dense_ref().ok_or_else(|| {
                    BasisError::InvalidInput(
                        "sparse-compatible block assembly requires materialized dense blocks"
                            .to_string(),
                    )
                })?;
                for row in 0..matrix.nrows() {
                    for col in 0..matrix.ncols() {
                        let value = matrix[[row, col]];
                        if value != 0.0 {
                            triplets.push(Triplet::new(row, col_offset + col, value));
                        }
                    }
                }
            }
        }
        col_offset += block.ncols();
    }

    let sparse = SparseColMat::try_new_from_triplets(nrows, ncols, &triplets).map_err(|_| {
        BasisError::SparseCreation("failed to assemble sparse term-collection design".to_string())
    })?;
    Ok(Some(DesignMatrix::Sparse(
        gam_linalg::matrix::SparseDesignMatrix::new(sparse),
    )))
}

/// The design `[B₀ | B₁ | …]` of a term collection's blocks on `nrows` rows.
///
/// A collection with no blocks is the `nrows × 0` design: an intercept-only
/// formula whose intercept a gauge removed (the binomial log-σ block, #3879)
/// has no coefficients, and its linear predictor is its offset. The row count
/// is passed in because no block is left to carry it.
pub fn assemble_term_collection_design_matrix(
    nrows: usize,
    blocks: Vec<DesignBlock>,
) -> Result<DesignMatrix, BasisError> {
    if let Some(block) = blocks.iter().find(|block| block.nrows() != nrows) {
        return Err(BasisError::InvalidInput(format!(
            "term-collection design block has {} rows on {nrows} data rows",
            block.nrows()
        )));
    }
    if blocks.is_empty() {
        return Ok(DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::<f64>::zeros((nrows, 0)),
        )));
    }
    if let Some(sparse) = try_build_sparse_design_from_blocks(&blocks)? {
        return Ok(sparse);
    }
    let block_op = BlockDesignOperator::new(blocks).map_err(|e| {
        BasisError::InvalidInput(format!("failed to build block design operator: {e}"))
    })?;
    Ok(DesignMatrix::Dense(
        gam_linalg::matrix::DenseDesignMatrix::from(Arc::new(block_op)),
    ))
}

pub fn select_columns(
    data: ArrayView2<'_, f64>,
    cols: &[usize],
) -> Result<Array2<f64>, BasisError> {
    let n = data.nrows();
    let p = data.ncols();
    for &c in cols {
        if c >= p {
            crate::bail_dim_basis!("feature column {c} is out of bounds for data with {p} columns");
        }
    }
    let mut out = Array2::<f64>::zeros((n, cols.len()));
    for (j, &c) in cols.iter().enumerate() {
        out.column_mut(j).assign(&data.column(c));
    }
    Ok(out)
}

pub(crate) fn nonfinite_value_label(value: f64) -> &'static str {
    if value.is_nan() {
        "NaN"
    } else if value.is_sign_positive() {
        "+Inf"
    } else {
        "-Inf"
    }
}

pub(crate) fn validate_term_feature_column_finite(
    data: ArrayView2<'_, f64>,
    term_kind: &str,
    term_name: &str,
    feature_col: usize,
) -> Result<(), BasisError> {
    let p = data.ncols();
    if feature_col >= p {
        crate::bail_dim_basis!(
            "{term_kind} term '{term_name}' feature column {feature_col} out of bounds for {p} columns"
        );
    }
    for (row, &value) in data.column(feature_col).iter().enumerate() {
        if !value.is_finite() {
            crate::bail_invalid_basis!(
                "{term_kind} term '{term_name}' feature column {feature_col} row {row} contains non-finite value {}",
                nonfinite_value_label(value)
            );
        }
    }
    Ok(())
}

pub(crate) fn validate_smooth_terms_finite_inputs(
    data: ArrayView2<'_, f64>,
    terms: &[SmoothTermSpec],
) -> Result<(), BasisError> {
    for term in terms {
        for feature_col in smooth_term_feature_cols(term) {
            validate_term_feature_column_finite(data, "smooth", &term.name, feature_col)?;
        }
    }
    Ok(())
}

pub fn validate_term_collection_finite_inputs(
    data: ArrayView2<'_, f64>,
    spec: &TermCollectionSpec,
) -> Result<(), BasisError> {
    for term in &spec.linear_terms {
        validate_term_feature_column_finite(data, "linear", &term.name, term.feature_col)?;
    }
    for term in &spec.random_effect_terms {
        validate_term_feature_column_finite(data, "random-effect", &term.name, term.feature_col)?;
    }
    validate_smooth_terms_finite_inputs(data, &spec.smooth_terms)
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct JointSpatialCenterGroupKey {
    feature_cols: Vec<usize>,
    strategy_kind: CenterStrategyKind,
    strategy_aux: usize,
    requested_num_centers: usize,
    input_scale_bits: Option<u64>,
}

pub fn spatial_term_min_center_count(term: &SmoothTermSpec) -> usize {
    match &term.basis {
        SmoothBasisSpec::ThinPlate { feature_cols, .. } => feature_cols.len() + 1,
        SmoothBasisSpec::Duchon {
            feature_cols, spec, ..
        } => match spec.nullspace_order {
            crate::basis::DuchonNullspaceOrder::Zero => 1,
            crate::basis::DuchonNullspaceOrder::Linear => feature_cols.len() + 1,
            crate::basis::DuchonNullspaceOrder::Degree(degree) => {
                crate::basis::duchon_nullspace_dimension(feature_cols.len(), degree)
            }
        },
        SmoothBasisSpec::Matern { .. } => 1,
        _ => 1,
    }
}

pub(crate) fn spatial_term_group_key(term: &SmoothTermSpec) -> Option<JointSpatialCenterGroupKey> {
    let (feature_cols, strategy, input_scale) = match &term.basis {
        SmoothBasisSpec::ThinPlate {
            feature_cols,
            spec,
            input_scale,
        } => (feature_cols, &spec.center_strategy, *input_scale),
        SmoothBasisSpec::Matern {
            feature_cols,
            spec,
            input_scale,
        } => (feature_cols, &spec.center_strategy, *input_scale),
        SmoothBasisSpec::Duchon {
            feature_cols,
            spec,
            input_scale,
        } => (feature_cols, &spec.center_strategy, *input_scale),
        _ => return None,
    };
    let strategy_kind = center_strategy_kind(strategy);
    let strategy_aux = match strategy {
        CenterStrategy::Auto(inner) => match inner.as_ref() {
            CenterStrategy::KMeans { max_iter, .. } => *max_iter,
            CenterStrategy::UniformGrid { points_per_dim } => *points_per_dim,
            _ => 0,
        },
        CenterStrategy::KMeans { max_iter, .. } => *max_iter,
        CenterStrategy::UniformGrid { points_per_dim } => *points_per_dim,
        _ => 0,
    };
    Some(JointSpatialCenterGroupKey {
        feature_cols: feature_cols.clone(),
        strategy_kind,
        strategy_aux,
        requested_num_centers: strategy.planned_num_centers(feature_cols.len()),
        input_scale_bits: input_scale.map(crate::IsotropicScale::to_bits),
    })
}

pub(crate) fn spatial_term_center_strategy(term: &SmoothTermSpec) -> Option<&CenterStrategy> {
    match &term.basis {
        SmoothBasisSpec::ThinPlate { spec, .. } => Some(&spec.center_strategy),
        SmoothBasisSpec::Matern { spec, .. } => Some(&spec.center_strategy),
        SmoothBasisSpec::Duchon { spec, .. } => Some(&spec.center_strategy),
        _ => None,
    }
}

pub(crate) fn set_spatial_term_centers(
    term: &mut SmoothTermSpec,
    centers: Array2<f64>,
) -> Result<(), BasisError> {
    match &mut term.basis {
        SmoothBasisSpec::ThinPlate { spec, .. } => {
            spec.center_strategy = CenterStrategy::UserProvided(centers);
            Ok(())
        }
        SmoothBasisSpec::Matern { spec, .. } => {
            spec.center_strategy = CenterStrategy::UserProvided(centers);
            Ok(())
        }
        SmoothBasisSpec::Duchon { spec, .. } => {
            spec.center_strategy = CenterStrategy::UserProvided(centers);
            Ok(())
        }
        _ => Err(BasisError::InvalidInput(format!(
            "term '{}' does not support spatial center planning",
            term.name
        ))),
    }
}

pub(crate) fn standardized_spatial_term_data(
    data: ArrayView2<'_, f64>,
    term: &SmoothTermSpec,
) -> Result<Array2<f64>, BasisError> {
    let (feature_cols, input_scale) = match &term.basis {
        SmoothBasisSpec::ThinPlate {
            feature_cols,
            input_scale,
            ..
        }
        | SmoothBasisSpec::Matern {
            feature_cols,
            input_scale,
            ..
        }
        | SmoothBasisSpec::Duchon {
            feature_cols,
            input_scale,
            ..
        } => (feature_cols, *input_scale),
        _ => {
            crate::bail_invalid_basis!("term '{}' is not a spatial smooth", term.name);
        }
    };
    let mut x = select_columns(data, feature_cols)?;
    input_scale
        .map_or_else(|| estimate_isotropic_scale(x.view()), Ok)?
        .standardize(&mut x);
    Ok(x)
}

pub fn plan_joint_spatial_centers_for_term_blocks(
    data: ArrayView2<'_, f64>,
    term_blocks: &[Vec<SmoothTermSpec>],
) -> Result<Vec<Vec<SmoothTermSpec>>, BasisError> {
    let mut planned_blocks = term_blocks.to_vec();
    let n = data.nrows();
    let mut groups: BTreeMap<JointSpatialCenterGroupKey, Vec<(usize, usize)>> = BTreeMap::new();

    for (block_idx, terms) in planned_blocks.iter().enumerate() {
        for (term_idx, term) in terms.iter().enumerate() {
            let Some(strategy) = spatial_term_center_strategy(term) else {
                continue;
            };
            if !center_strategy_is_auto(strategy) {
                continue;
            }
            let Some(group_key) = spatial_term_group_key(term) else {
                continue;
            };
            if !matches!(
                group_key.strategy_kind,
                CenterStrategyKind::EqualMass
                    | CenterStrategyKind::EqualMassCovarRepresentative
                    | CenterStrategyKind::FarthestPoint
                    | CenterStrategyKind::KMeans
                    | CenterStrategyKind::UniformGrid
            ) {
                continue;
            }
            groups
                .entry(group_key)
                .or_default()
                .push((block_idx, term_idx));
        }
    }

    for (group_key, members) in groups {
        if members.len() < 2 {
            continue;
        }
        let min_required = members
            .iter()
            .map(|&(block_idx, term_idx)| {
                spatial_term_min_center_count(&planned_blocks[block_idx][term_idx])
            })
            .max()
            .unwrap_or(1);
        let joint_centers = group_key
            .requested_num_centers
            .max(min_required)
            .min(n.max(1));
        let (first_block_idx, first_term_idx) = members[0];
        let prototype = &planned_blocks[first_block_idx][first_term_idx];
        let standardized = standardized_spatial_term_data(data, prototype)?;
        let strategy = spatial_term_center_strategy(prototype).ok_or_else(|| {
            BasisError::InvalidInput(format!(
                "term '{}' lost its spatial center strategy during joint planning",
                prototype.name
            ))
        })?;
        let joint_strategy = center_strategy_with_num_centers(
            strategy,
            joint_centers,
            group_key.feature_cols.len(),
        )?;
        let mut shared_centers = select_centers_by_strategy(standardized.view(), &joint_strategy)?;
        // The centers were selected in the standardized frame. A term with no stored
        // input scale reads `UserProvided` centers in original units and standardizes
        // them with the data when it is built (`normalize_euclidean_frame`, #2623), so
        // writing them in the standardized frame divided them by the scale twice: the
        // Gaussian location-scale mean and log-σ `s(x, bs='tps')` shared centers at
        // x/σ̂², and the mean realized 5 of its 12 centers' columns (#2356). A term
        // with a stored scale is a frozen replay and keeps the standardized frame.
        if spatial_term_stored_input_scale(prototype).is_none() {
            let frame_scale = spatial_term_realized_input_scale(data, prototype)?;
            shared_centers.mapv_inplace(|value| value * frame_scale.get());
        }
        log::debug!(
            "sharing {} spatial centers across {} smooth terms over columns {:?} (requested {} centers)",
            shared_centers.nrows(),
            members.len(),
            group_key.feature_cols,
            group_key.requested_num_centers,
        );
        for (block_idx, term_idx) in members {
            set_spatial_term_centers(
                &mut planned_blocks[block_idx][term_idx],
                shared_centers.clone(),
            )?;
        }
    }

    // Resolve typed Matérn Auto scales and the legacy thin-plate numeric
    // auto marker to a data-driven initialization here so REML starts in a
    // regime where it can escape. Matérn retains Auto provenance after this
    // numeric seed is installed, so it cannot later masquerade as user-fixed.
    for block in planned_blocks.iter_mut() {
        for term in block.iter_mut() {
            auto_init_length_scale_in_place(data, term);
        }
    }

    Ok(planned_blocks)
}

/// Widest per-axis range of the selected feature columns. Returns `None` when
/// every selected column is constant / non-finite (no usable spatial scale).
fn feature_columns_max_range(data: ArrayView2<'_, f64>, feature_cols: &[usize]) -> Option<f64> {
    let mut max_range = 0.0_f64;
    for &c in feature_cols {
        if c >= data.ncols() {
            continue;
        }
        let col = data.column(c);
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &v in col.iter() {
            if v.is_finite() {
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
        }
        if hi > lo {
            let r = hi - lo;
            if r > max_range {
                max_range = r;
            }
        }
    }
    if max_range.is_finite() && max_range > 0.0 {
        Some(max_range)
    } else {
        None
    }
}

/// Rotation-invariant analogue of [`feature_columns_max_range`], calibrated to
/// the span of the cloud's longest direction.
///
/// For a uniform interval of width `L`, the leading covariance eigenvalue is
/// `L²/12`, so `sqrt(12·λ_max)` recovers `L`. The same identity holds for the
/// longest side of an axis-aligned uniform box, while `λ_max` is invariant
/// under every orthogonal change of coordinates. This preserves the scale of
/// the former widest-axis seed without making it frame-dependent (gam#2252).
/// Sorting the complete points lexicographically makes each frame stable under
/// a pure row permutation (gam#1378).
fn feature_columns_rotation_invariant_range(
    data: ArrayView2<'_, f64>,
    feature_cols: &[usize],
) -> Option<f64> {
    let cols: Vec<usize> = feature_cols
        .iter()
        .copied()
        .filter(|&c| c < data.ncols())
        .collect();
    if cols.is_empty() {
        return None;
    }
    let mut points: Vec<Vec<f64>> = data
        .rows()
        .into_iter()
        .filter_map(|row| {
            let point: Vec<f64> = cols.iter().map(|&column| row[column]).collect();
            point.iter().all(|value| value.is_finite()).then_some(point)
        })
        .collect();
    if points.is_empty() {
        return None;
    }
    points.sort_by(|left, right| {
        left.iter()
            .zip(right)
            .find_map(|(a, b)| {
                let ordering = a.total_cmp(b);
                ordering.is_ne().then_some(ordering)
            })
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let dimensions = cols.len();
    let count = points.len() as f64;
    let mut centroid = vec![0.0_f64; dimensions];
    for point in &points {
        for (coordinate, value) in centroid.iter_mut().zip(point) {
            *coordinate += *value;
        }
    }
    for coordinate in &mut centroid {
        *coordinate /= count;
    }

    let mut covariance = Array2::<f64>::zeros((dimensions, dimensions));
    for point in &points {
        for row in 0..dimensions {
            let centered_row = point[row] - centroid[row];
            for column in 0..=row {
                covariance[[row, column]] += centered_row * (point[column] - centroid[column]);
            }
        }
    }
    for row in 0..dimensions {
        for column in 0..=row {
            let value = covariance[[row, column]] / count;
            covariance[[row, column]] = value;
            covariance[[column, row]] = value;
        }
    }

    use gam_linalg::faer_ndarray::FaerEigh;
    let (eigenvalues, _) = covariance
        .eigh(faer::Side::Lower)
        .expect("finite covariance must have a symmetric eigendecomposition");
    let leading_variance = eigenvalues[eigenvalues.len() - 1];
    let extent = (12.0 * leading_variance).sqrt();
    if extent.is_finite() && extent > 0.0 {
        Some(extent)
    } else {
        None
    }
}

/// Compute a data-driven initial length scale from the per-axis range of the
/// feature columns. The heuristic `max_range / sqrt(n)` puts the kernel on
/// the wiggly side of REML's basin so the optimizer can grow it back if the
/// signal is smooth, but is small enough that high-frequency truths remain
/// reachable for smoother kernels (ν ≥ 5/2). Clamped to a tiny positive
/// floor so degenerate constant-input columns can't produce 0.
pub fn auto_initial_length_scale(data: ArrayView2<'_, f64>, feature_cols: &[usize]) -> f64 {
    let n = data.nrows();
    if n == 0 || feature_cols.is_empty() {
        return 1.0;
    }
    let Some(max_range) = feature_columns_max_range(data, feature_cols) else {
        return 1.0;
    };
    let init = max_range / (n as f64).sqrt();
    init.min(max_range)
}

/// Density-adaptive auto length scale for a kernel basis with `num_centers`
/// requested centers (#1731).
///
/// The plain [`auto_initial_length_scale`] seed `max_range / sqrt(n)` is the
/// fill distance of the *n data points*; it is independent of the requested
/// center count `k`. For a radial kernel at a FIXED length scale, packing more
/// centers into the same cloud makes neighbouring basis functions overlap and
/// go numerically collinear, so the realized basis saturates in rank (the
/// `matern_rank_reduce_centers` cap) and a richer `k` becomes a no-op — or even
/// shrinks the basis. The kernel stays well-conditioned only while the length
/// scale tracks the *center* spacing, not the data spacing.
///
/// We seed the length scale at the fill distance of `max(n, k)` points,
/// `max_range / sqrt(max(n, k))`. When `n ≥ k` (the usual case) this is exactly
/// the existing `max_range / sqrt(n)` seed, so every current result and small-`k`
/// basis size is preserved bit-for-bit (in every covariate dimension). When
/// `k > n` (a dense center request on a small cloud, the regime where an
/// `n`-sized seed sits above the center spacing and over-smooths the centers
/// into collinearity) the seed shrinks with `k` to the center spacing, keeping
/// the requested centers numerically independent. This is the Matérn analogue of
/// the Duchon-promotion "length_scale from center spacing" rule
/// (`hybrid_duchon_promotion_length_scale`).
pub fn auto_initial_length_scale_for_centers(
    data: ArrayView2<'_, f64>,
    feature_cols: &[usize],
    num_centers: usize,
) -> f64 {
    let n = data.nrows();
    if n == 0 || feature_cols.is_empty() {
        return 1.0;
    }
    // #2252: rotation-invariant extent for the Matérn seed so the enrolled κ/range
    // solve — which is basin-/seed-sensitive (see the matern geometry-stall path)
    // — starts from a frame-independent point and lands in the SAME basin in every
    // rotated frame, making the isotropic Matérn fit rotation-invariant. The
    // per-axis span (`feature_columns_max_range`) is a projection of the cloud and
    // is rotation-variant; the covariance spectral extent `sqrt(12·λ_max)` is
    // invariant under any orthogonal map and retains the former span calibration.
    // Duchon/thin-plate seeds are computed by separate helpers and are unchanged,
    // so those (seed-robust) bases stay bit-identical — this fix is scoped to the
    // seed-sensitive Matérn path.
    let Some(max_range) = feature_columns_rotation_invariant_range(data, feature_cols) else {
        return 1.0;
    };
    // Resolution density: at least the data points, but no coarser than the
    // center spacing once more centers than data are requested. Using the same
    // `sqrt` fill-distance law as `auto_initial_length_scale` keeps the seed
    // bit-identical whenever `n ≥ num_centers` (every dimension), and only
    // shrinks it — never grows it — when `num_centers > n`.
    let resolution_points = n.max(num_centers).max(1) as f64;
    let spacing = max_range / resolution_points.sqrt();
    spacing.min(max_range)
}

/// Rotation-invariant center-resolution range for the companion Matérn basin.
///
/// A reduced-rank Matérn basis has two distinct geometric resolutions: the
/// observation fill distance used by the short/rich cold seed, and the coarser
/// fill distance of its `k` retained centers. The latter is the canonical
/// response-free representative of the overlapping, long-range basin:
/// `sqrt(12 * lambda_max(cov(x))) / sqrt(k)`. It uses the same covariance
/// extent as [`auto_initial_length_scale_for_centers`], so rigid rotations and
/// row permutations leave it unchanged.
pub fn matern_low_rank_center_resolution_length_scale(
    data: ArrayView2<'_, f64>,
    feature_cols: &[usize],
    num_centers: usize,
) -> Option<f64> {
    if data.nrows() == 0 || feature_cols.is_empty() || num_centers == 0 {
        return None;
    }
    let extent = feature_columns_rotation_invariant_range(data, feature_cols)?;
    let length_scale = extent / (num_centers as f64).sqrt();
    // A point cloud with no extent has no spatial scale to derive one from.
    (extent > 0.0).then(|| length_scale.min(extent))
}

/// Low-rank radial-basis length-scale seed tied to the requested center spacing.
///
/// Thin-plate regression splines with `k << n` represent the surface through a
/// compact set of centers; seeding the kernel at the observation fill distance
/// (`max_range / sqrt(n)`) makes the center Gram nearly diagonal and turns the
/// bending penalty into an ill-scaled ridge on the radial coefficients. REML then
/// sees a weakly identified smoothing surface and can settle on under-recovered
/// spatial fits. Seed at the center fill distance instead, so neighbouring
/// centers interact at O(1) scale before REML tunes the smoothing parameter.
pub(crate) fn auto_initial_length_scale_for_low_rank_centers(
    data: ArrayView2<'_, f64>,
    feature_cols: &[usize],
    num_centers: usize,
) -> f64 {
    if data.nrows() == 0 || feature_cols.is_empty() {
        return 1.0;
    }
    let Some(max_range) = feature_columns_max_range(data, feature_cols) else {
        return 1.0;
    };
    let resolution_points = num_centers.max(1) as f64;
    let spacing = max_range / resolution_points.sqrt();
    spacing.min(max_range)
}

/// Requested center count encoded by a [`CenterStrategy`], if it carries an
/// explicit count (used to make the Matérn auto length scale density-adaptive).
fn center_strategy_requested_count(strategy: &CenterStrategy) -> Option<usize> {
    match strategy {
        CenterStrategy::Auto(inner) => center_strategy_requested_count(inner),
        CenterStrategy::DuchonSpectral { knots, .. } => center_strategy_requested_count(knots),
        CenterStrategy::UserProvided(centers) => Some(centers.nrows()),
        CenterStrategy::EqualMass { num_centers }
        | CenterStrategy::EqualMassCovarRepresentative { num_centers }
        | CenterStrategy::FarthestPoint { num_centers }
        | CenterStrategy::KMeans { num_centers, .. } => Some(*num_centers),
        CenterStrategy::UniformGrid { .. } => None,
    }
}

/// Walk a term and resolve an omitted Matérn length scale, or a thin-plate
/// smooth still carrying its numeric auto marker, with
/// [`auto_initial_length_scale`]. Matérn's typed Auto provenance survives.
pub(crate) fn auto_init_length_scale_in_place(data: ArrayView2<'_, f64>, term: &mut SmoothTermSpec) {
    auto_init_length_scale_in_basis(data, &mut term.basis);
}

/// Resolve the typed Matérn Auto length scale (and thin-plate's numeric auto
/// marker) with a data-derived value for any reachable kernel — including the
/// inner kernel of a `by=`/factor-smooth wrapper.
///
/// `by=<factor>` and the sum-to-zero factor smooth wrap a spatial kernel inside
/// `SmoothBasisSpec::ByVariable` / `SmoothBasisSpec::FactorSumToZero` /
/// `SmoothBasisSpec::BySmooth`, so the wrapper variant is what the planner sees.
/// Without recursing into the wrapped basis the inner Matérn remains unresolved
/// (and ThinPlate keeps its numeric marker), so no valid kernel scale exists at
/// fit or predict time. Recurse so the inner kernel is initialized identically
/// to a top-level one.
pub(crate) fn auto_init_length_scale_in_basis(data: ArrayView2<'_, f64>, basis: &mut SmoothBasisSpec) {
    match basis {
        SmoothBasisSpec::Matern {
            feature_cols, spec, ..
        } => {
            if spec.length_scale.resolved().is_none() {
                // Density-adaptive seed (#1731): when the requested center count
                // is known, scale the auto length scale with the *center*
                // spacing so a richer `k` stays numerically full-rank instead of
                // saturating against `matern_rank_reduce_centers`. For `n ≥ k`
                // (the usual case) this is identical to the plain `max_range /
                // sqrt(n)` seed in 2-D, so small-`k` results are unchanged. The
                // unconstrained / non-explicit `UniformGrid` strategy falls back
                // to the plain seed.
                let resolved = match center_strategy_requested_count(&spec.center_strategy) {
                    Some(k) => auto_initial_length_scale_for_centers(data, feature_cols, k),
                    None => auto_initial_length_scale(data, feature_cols),
                };
                spec.length_scale.resolve_auto_once(resolved);
            }
        }
        // gam#3020 — a hybrid Duchon–Matérn term written `length_scale=auto`
        // owns a learned κ with no user value; seed it exactly like the Matérn
        // Auto scale (the same rotation-invariant, density-adaptive fill
        // distance), so the κ search starts from a frame-independent point.
        // A pure Duchon (`None`) is scale-free and a `Fixed` scale is the
        // user's, so neither is touched.
        SmoothBasisSpec::Duchon {
            feature_cols, spec, ..
        } => {
            if let Some(scale) = spec.length_scale.as_mut()
                && scale.resolved().is_none()
            {
                let resolved = match center_strategy_requested_count(&spec.center_strategy) {
                    Some(k) => auto_initial_length_scale_for_centers(data, feature_cols, k),
                    None => auto_initial_length_scale(data, feature_cols),
                };
                scale.resolve_auto_once(resolved);
            }
        }
        SmoothBasisSpec::ThinPlate {
            feature_cols, spec, ..
        } => {
            if spec.length_scale == 0.0 {
                spec.length_scale = match center_strategy_requested_count(&spec.center_strategy) {
                    Some(k) => {
                        auto_initial_length_scale_for_low_rank_centers(data, feature_cols, k)
                    }
                    None => auto_initial_length_scale(data, feature_cols),
                };
            }
        }
        SmoothBasisSpec::ByVariable { inner, .. }
        | SmoothBasisSpec::FactorSumToZero { inner, .. } => {
            auto_init_length_scale_in_basis(data, inner);
        }
        SmoothBasisSpec::BySmooth { smooth, .. } => {
            auto_init_length_scale_in_basis(data, smooth);
        }
        // Enumerated rather than wildcarded so a new basis family has to state
        // whether it carries an auto-seeded length scale. None of these do:
        // B-spline marginals (`FactorSmooth`, `TensorBSpline`) and `Pca` are
        // knot/column constructions with no kernel bandwidth, and the
        // `Sphere` / `ConstantCurvature` / `MeasureJet` specs carry no
        // typed-Auto `length_scale` to resolve.
        SmoothBasisSpec::BSpline1D { .. }
        | SmoothBasisSpec::FactorSmooth { .. }
        | SmoothBasisSpec::Sphere { .. }
        | SmoothBasisSpec::ConstantCurvature { .. }
        | SmoothBasisSpec::MeasureJet { .. }
        | SmoothBasisSpec::Pca { .. }
        | SmoothBasisSpec::TensorBSpline { .. } => {}
    }
}

impl LinearFitConditioning {
    pub fn from_columns(design: &TermCollectionDesign, selected_cols: &[usize]) -> Self {
        let n = design.design.nrows();
        let p = design.design.ncols();
        let mut columns = Vec::with_capacity(selected_cols.len());
        if n == 0 || selected_cols.is_empty() {
            return Self {
                intercept_idx: design.intercept_range.start,
                columns,
            };
        }
        let chunk_rows = gam_linalg::utils::row_chunk_for_byte_budget(n, p);
        // Two-pass mean/variance so operator-backed designs don't need to
        // materialize the full dense matrix. Pass 1 accumulates per-column
        // sums; pass 2 accumulates the sum of squared deviations from the
        // pass-1 mean. This matches the original `Σ (x − mean)² / n` formula
        // without the catastrophic cancellation of `E[X²] − E[X]²`.
        let mut sums = vec![0.0_f64; selected_cols.len()];
        let mut magnitudes = vec![0.0_f64; selected_cols.len()];
        for start in (0..n).step_by(chunk_rows) {
            let end = (start + chunk_rows).min(n);
            let chunk = design
                .design
                .try_row_chunk(start..end)
                .expect("LinearFitConditioning::from_columns row chunk failed");
            for (k, &col_idx) in selected_cols.iter().enumerate() {
                let column = chunk.column(col_idx);
                for &v in column.iter() {
                    sums[k] += v;
                    magnitudes[k] = magnitudes[k].max(v.abs());
                }
            }
        }
        let inv_n = 1.0_f64 / n as f64;
        let means: Vec<f64> = sums.iter().map(|&s| s * inv_n).collect();
        let mut sq_devs = vec![0.0_f64; selected_cols.len()];
        for start in (0..n).step_by(chunk_rows) {
            let end = (start + chunk_rows).min(n);
            let chunk = design
                .design
                .try_row_chunk(start..end)
                .expect("LinearFitConditioning::from_columns row chunk failed");
            for (k, &col_idx) in selected_cols.iter().enumerate() {
                let mean_k = means[k];
                let column = chunk.column(col_idx);
                for &v in column.iter() {
                    let d = v - mean_k;
                    sq_devs[k] += d * d;
                }
            }
        }
        for (k, &col_idx) in selected_cols.iter().enumerate() {
            let mean = means[k];
            let var = sq_devs[k] * inv_n;
            // A spread inside the column mean's rounding band `γ_n·max|x|` is
            // arithmetic, not variation.
            let spread_band = gam_linalg::roundoff::accumulation_growth(n) * magnitudes[k];
            let (mean, scale) = if var.is_finite() && var.sqrt() > spread_band {
                (mean, var.sqrt())
            } else {
                // Leave nearly-constant columns untouched; centering them would collapse
                // the design column to ~0 and change the model rather than just condition it.
                (0.0, 1.0)
            };
            columns.push(LinearColumnConditioning {
                col_idx,
                mean,
                scale,
            });
        }
        Self {
            intercept_idx: design.intercept_range.start,
            columns,
        }
    }

    pub fn apply_to_design(&self, design: &Array2<f64>) -> Array2<f64> {
        let mut out = design.clone();
        for col in &self.columns {
            {
                let mut dst = out.column_mut(col.col_idx);
                dst -= col.mean;
            }
            if col.scale != 1.0 {
                out.column_mut(col.col_idx).mapv_inplace(|v| v / col.scale);
            }
        }
        out
    }

    fn transform_matrix_columnswith_a(&self, mat: &Array2<f64>) -> Array2<f64> {
        let mut out = mat.clone();
        let intercept = self.intercept_idx;
        for col in &self.columns {
            let intercept_col = out.column(intercept).to_owned();
            let mut target = out.column_mut(col.col_idx);
            target -= &(intercept_col * col.mean);
            if col.scale != 1.0 {
                target.mapv_inplace(|v| v / col.scale);
            }
        }
        out
    }

    fn transform_matrixrowswith_a_transpose(&self, mat: &Array2<f64>) -> Array2<f64> {
        let mut out = mat.clone();
        let intercept = self.intercept_idx;
        for col in &self.columns {
            let interceptrow = out.row(intercept).to_owned();
            let mut target = out.row_mut(col.col_idx);
            target -= &(interceptrow * col.mean);
            if col.scale != 1.0 {
                target.mapv_inplace(|v| v / col.scale);
            }
        }
        out
    }

    /// Left-multiply `mat_internal` by `M⁻ᵀ` where `M⁻¹[intercept, j] = mean_j`
    /// and `M⁻¹[j, j] = scale_j` for each conditioned column. Used together
    /// with [`Self::right_multiply_by_m_inv`] to back-transform an internal
    /// penalized Hessian to the original coefficient basis.
    fn left_multiply_by_m_inv_transpose(&self, mat_internal: &Array2<f64>) -> Array2<f64> {
        let mut out = mat_internal.clone();
        let intercept = self.intercept_idx;
        let interceptrow_snapshot = mat_internal.row(intercept).to_owned();
        for col in &self.columns {
            if col.scale != 1.0 {
                out.row_mut(col.col_idx).mapv_inplace(|v| v * col.scale);
            }
            if col.mean != 0.0 {
                let mut target = out.row_mut(col.col_idx);
                target += &(&interceptrow_snapshot * col.mean);
            }
        }
        out
    }

    /// Right-multiply `mat_internal` by `M⁻¹`. Mirror of
    /// [`Self::left_multiply_by_m_inv_transpose`] on columns.
    fn right_multiply_by_m_inv(&self, mat_internal: &Array2<f64>) -> Array2<f64> {
        let mut out = mat_internal.clone();
        let intercept = self.intercept_idx;
        let intercept_col_snapshot = mat_internal.column(intercept).to_owned();
        for col in &self.columns {
            if col.scale != 1.0 {
                out.column_mut(col.col_idx).mapv_inplace(|v| v * col.scale);
            }
            if col.mean != 0.0 {
                let mut target = out.column_mut(col.col_idx);
                target += &(&intercept_col_snapshot * col.mean);
            }
        }
        out
    }

    /// Transform blockwise penalties through the conditioning.
    ///
    /// For block-local penalties whose `col_range` does not overlap with any
    /// conditioning column, the transform is identity (the conditioning only
    /// affects unpenalized linear columns). In that common case the penalty
    /// passes through unchanged, avoiding O(p²) materialization entirely.
    pub fn transform_blockwise_penalties_to_internal(
        &self,
        penalties: &[BlockwisePenalty],
        p: usize,
    ) -> Vec<crate::penalty_spec::PenaltySpec> {
        let conditioning_cols: std::collections::HashSet<usize> =
            self.columns.iter().map(|c| c.col_idx).collect();
        penalties
            .iter()
            .map(|bp| {
                let overlaps =
                    (bp.col_range.start..bp.col_range.end).any(|j| conditioning_cols.contains(&j));
                if overlaps {
                    // Rare: penalty block overlaps conditioning columns.
                    // Fall back to dense transform.
                    let global = bp.to_global(p);
                    let right = self.transform_matrix_columnswith_a(&global);
                    let transformed = self.transform_matrixrowswith_a_transpose(&right);
                    crate::penalty_spec::PenaltySpec::Dense(transformed)
                } else {
                    // Common: smooth penalty block doesn't touch linear columns.
                    // The conditioning is identity on this block.
                    crate::penalty_spec::PenaltySpec::from_blockwise(bp.clone())
                }
            })
            .collect()
    }

    pub fn backtransform_beta(&self, beta_internal: &Array1<f64>) -> Array1<f64> {
        let mut beta = beta_internal.clone();
        let intercept = self.intercept_idx;
        for col in &self.columns {
            beta[intercept] -= beta_internal[col.col_idx] * col.mean / col.scale;
            beta[col.col_idx] = beta_internal[col.col_idx] / col.scale;
        }
        beta
    }

    /// `H_orig = M⁻ᵀ · H_int · M⁻¹`, derived from
    /// `L_int(β_int) = L_orig(M · β_int)` via the chain rule.
    pub fn transform_penalized_hessian_to_original(&self, h_internal: &Array2<f64>) -> Array2<f64> {
        let right = self.right_multiply_by_m_inv(h_internal);
        self.left_multiply_by_m_inv_transpose(&right)
    }

    pub fn internal_bounds_for(&self, col_idx: usize, min: f64, max: f64) -> (f64, f64) {
        if let Some(col) = self.columns.iter().find(|c| c.col_idx == col_idx) {
            (min * col.scale, max * col.scale)
        } else {
            (min, max)
        }
    }
}

pub(crate) fn freeze_raw_spatial_metadata(metadata: BasisMetadata, raw_cols: usize) -> BasisMetadata {
    match metadata {
        BasisMetadata::ThinPlate {
            centers,
            length_scale,
            periodic,
            identifiability_transform: None,
            input_scale,
            radial_reparam,
        } => BasisMetadata::ThinPlate {
            centers,
            length_scale,
            periodic,
            identifiability_transform: Some(Array2::eye(raw_cols)),
            input_scale,
            radial_reparam,
        },
        BasisMetadata::Duchon {
            centers,
            length_scale,
            periodic,
            power,
            nullspace_order,
            identifiability_transform: None,
            input_scale,
            aniso_log_scales,
            operator_collocation_points,
            radial_reparam,
            spectral_basis,
        } => BasisMetadata::Duchon {
            centers,
            length_scale,
            periodic,
            power,
            nullspace_order,
            identifiability_transform: Some(Array2::eye(raw_cols)),
            input_scale,
            aniso_log_scales,
            operator_collocation_points,
            radial_reparam,
            spectral_basis,
        },
        other => other,
    }
}

pub fn matern_operator_penalty_triplet_from_metadata(
    metadata: &BasisMetadata,
) -> Result<crate::basis::FilteredPenalties, BasisError> {
    let BasisMetadata::Matern {
        centers,
        length_scale,
        periodic,
        nu,
        include_intercept,
        identifiability_transform,
        aniso_log_scales,
        input_scale,
        ..
    } = metadata
    else {
        crate::bail_invalid_basis!("Matérn operator penalties require Matérn metadata");
    };
    // The metadata records `length_scale` in *original* (un-standardized) data
    // coordinates, while `centers` live in the *standardized* coordinate frame
    // (uniform division by `input_scale`). The realized design built the
    // kernel against those standardized centers using the compensated
    // effective length scale `length_scale / input_scale`. The collocation operators
    // here are evaluated on the same standardized centers, so they must use the
    // SAME effective length scale — otherwise the penalty regularizes a
    // different RKHS range than the design lives in, leaving rough coefficient
    // directions effectively unpenalized. That mismatch is benign in 1-D
    // (no standardization) but produces a catastrophic out-of-sample blow-up in
    // every dimension where the input scale differs from one (#706).
    // Since #2636 the two frames are distinct types, so this conversion is the
    // only way to obtain the standardized scalar the callee requires.
    let penalty_length_scale = input_scale
        .to_standardized_units(*length_scale)
        .standardized_value();
    matern_operator_penalty_triplet_at_length_scale(
        centers.view(),
        periodic.as_deref(),
        identifiability_transform.as_ref(),
        *nu,
        *include_intercept,
        aniso_log_scales.as_deref(),
        penalty_length_scale,
    )
}

/// The power-of-two chart that makes an operator's Gram representable (#3430).
///
/// `DᵀD` is EXACTLY zero, not merely small, once every entry of `D` is below
/// about `1e-154`: each product the Gram sums is then below the subnormal floor.
/// The Matérn tension and stiffness operators carry `φ'(r)/r ∝ exp(−√(2ν)·r/ℓ)`,
/// so at the short length scales an outer κ search visits (ψ ≈ 5, ℓ ≈ 7e-3, with
/// a nearest-centre separation of order 1) their entries are `1e-167` and their
/// products `1e-334`. The Gram then normalizes to nothing, the block is recorded
/// as a zero matrix and dropped, the trial is refused for a changed block count,
/// and the outer trust region halves on a step it never evaluated — which is the
/// stall #3430 reports, not a property of the model.
///
/// The penalty the optimizer sees is `S̃ = DᵀD / ‖DᵀD‖_F`, which is invariant
/// under `D ↦ sD` for any `s > 0`, so the operator may be charted before its Gram
/// is formed. `s` is a POWER OF TWO, which multiplies every entry exactly, so the
/// charted Gram is exactly `s²·DᵀD` entry by entry wherever neither under- nor
/// overflows — the normalized penalty is the same object, computed where f64 can
/// hold it.
///
/// `s` is exactly `1` whenever `max|D| ≥ √(f64::MIN_POSITIVE) = 2⁻⁵¹¹`, the
/// smallest magnitude whose square is still a normal f64: every fit whose Gram is
/// representable today takes the unscaled operator and its Gram is bit-identical.
/// Below that floor `s` lifts `max|D|` into `[1, 2)`, the whole exponent range
/// away from both ends, capped at `2¹⁰²³` so `s` itself stays finite (the cap
/// binds only for an operator whose largest entry is subnormal, and still leaves
/// `max|sD| ≥ 2⁻⁵¹` and its square normal).
fn operator_chart_scale(operator: &Array2<f64>) -> f64 {
    let max_abs = operator
        .iter()
        .fold(0.0_f64, |held, value| held.max(value.abs()));
    // An exactly zero operator has an exactly zero Gram at every scale, and a
    // non-finite one is a defect for the caller's finiteness check to report.
    if !(max_abs > 0.0) || !max_abs.is_finite() || max_abs >= f64::MIN_POSITIVE.sqrt() {
        return 1.0;
    }
    let bits = max_abs.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let exponent = if biased == 0 {
        // Subnormal: the value is `mantissa · 2⁻¹⁰⁷⁴`, so its binary exponent is
        // that of the mantissa's leading bit. `max_abs > 0` here, so the mantissa
        // is nonzero and `leading_zeros` is at most 63.
        let mantissa = bits & ((1u64 << 52) - 1);
        63 - mantissa.leading_zeros() as i32 - 1074
    } else {
        biased - 1023
    };
    // `max|D| < 2⁻⁵¹¹` gives `exponent ≤ -512`, so the shift is positive.
    let shift = (-exponent).min(1023);
    f64::from_bits(((1023 + shift) as u64) << 52)
}

/// One operator in the chart of [`operator_chart_scale`] (#3430).
///
/// The charted operator, not its Gram, is what the penalty is built from: it is
/// the exact energy factor of `S = DᵀD`, and the Gram it forms below is used
/// only to read the normalization scale `c = ‖DᵀD‖_F`. `scale == 1.0` returns
/// the operator's own values, so every representable case carries the entries
/// that were multiplied out before #3430.
fn charted_operator(operator: &Array2<f64>) -> Array2<f64> {
    let scale = operator_chart_scale(operator);
    if scale == 1.0 {
        operator.to_owned()
    } else {
        operator.mapv(|value| value * scale)
    }
}

/// Build the canonical Matérn operator-penalty triplet (mass / tension /
/// stiffness) at an explicit **effective** length scale — i.e. the
/// isotropic-scale-compensated, standardized-frame scale the design's kernel was built
/// against (NOT the original-coordinate `length_scale` stored in metadata).
///
/// This is the SINGLE source of truth for the Matérn penalty topology. Two
/// callers route through it and must therefore stay byte-for-byte consistent:
///   * the cold/slow design rebuild (`matern_operator_penalty_triplet_from_metadata`,
///     compensating the frozen metadata `length_scale`), and
///   * the n-free κ-optimizer re-key (`FrozenTermCollectionIncrementalRealizer::
///     canonical_penalties_at_psi`, compensating the trial `ψ → exp(-ψ)` scale).
///
/// Sharing the body makes the penalty BLOCK COUNT and the per-block numerics
/// one deterministic function of `(geometry, ν, η, ℓ_eff)`. The active-operator
/// gate is `m = ν + d/2`, which is independent of ℓ.
///
/// That gate being ℓ-free made the block count ψ-stable in exact arithmetic
/// only, and the difference was not academic (#3430): an operator whose entries
/// decay like `exp(−√(2ν)·r/ℓ)` has an EXACTLY zero f64 Gram at the short length
/// scales a κ search visits, so its block normalized to nothing, was dropped as a
/// zero matrix, and the count moved after all. The Gram is now formed in the
/// power-of-two chart of `operator_chart_scale`, which is inert wherever the
/// unscaled Gram is representable, so the count is ψ-stable in f64 as well.
pub fn matern_operator_penalty_triplet_at_length_scale(
    centers: ArrayView2<'_, f64>,
    periodic: Option<&[Option<f64>]>,
    identifiability_transform: Option<&Array2<f64>>,
    nu: crate::basis::MaternNu,
    include_intercept: bool,
    aniso_log_scales: Option<&[f64]>,
    effective_length_scale: f64,
) -> Result<crate::basis::FilteredPenalties, BasisError> {
    let penalty_centers = crate::basis::expand_periodic_centers(&centers.to_owned(), periodic)?;
    let ops = build_matern_collocation_operator_matrices(
        penalty_centers.view(),
        None,
        effective_length_scale,
        nu,
        include_intercept,
        identifiability_transform.map(|z| z.view()),
        aniso_log_scales,
    )?;
    // Gate operator dials on the Matérn-ν RKHS Sobolev order m = ν + d/2.
    // Derivative energies through j=m belong to H^m inclusively, so the 1-D
    // ν=3/2 kernel (m=2) carries stiffness as well as mass+tension. The sole
    // exception is ν=1/2: its center cusp makes collocated D1/D2 undefined and
    // it therefore retains mass only (#707). The matching topology gate lives
    // at `DuchonOperatorPenaltySpec::matern_for_smoothness`. The third-order
    // energy is appended below whenever the collocation builder emitted its
    // Gram (`MaternNu::admits_third_order_operator`, under either metric).
    // `m` and every `min_order` are small half-integers, which f64 represents
    // exactly, so the order gate is an exact comparison.
    let d = penalty_centers.ncols();
    let m = nu.half_integer_value() + 0.5 * d as f64;
    let mut candidates = Vec::with_capacity(4);
    for (operator, source, min_order) in [
        (&ops.d0, PenaltySource::OperatorMass, 0.0),
        (&ops.d1, PenaltySource::OperatorTension, 1.0),
        (&ops.d2, PenaltySource::OperatorStiffness, 2.0),
    ] {
        let nondifferentiable_ou = matches!(nu, crate::basis::MaternNu::Half);
        if min_order > 0.0 && (nondifferentiable_ou || m < min_order) {
            continue;
        }
        // Charted before the Gram is formed, so the short length scales an outer
        // κ search visits produce the same normalized penalty instead of a zero
        // matrix (#3430). The gate above runs first: a block the order gate skips
        // is no longer multiplied out at all.
        let charted = charted_operator(operator);
        let raw = charted.t().dot(&charted);
        let sym = (&raw + &raw.t()) * 0.5;
        // The Gram is read for its normalization scale only. The penalty itself
        // is built from `charted / √c`, its exact energy factor, by the shared
        // `collocation_operator_penalty_candidate` (#3236) — the same
        // construction `operator_penalty_candidates_from_collocation` uses, so
        // the two builders of this object agree.
        //
        // `try_from_dense_psd` on the Gram keeps only the eigen-directions above
        // `dim·1e-10·max|ev|` and rebuilds the matrix from them, which makes the
        // BLOCK'S RANK A FUNCTION OF κ: every direction below that cut becomes an
        // exact zero, so the rank the freeze pins at the build ψ is the count
        // above a cut the trial ψ's own spectrum crosses. #3236 measured the
        // crossing (a mass block at rank 118 at ψ = 1.4398 and 117 at ψ − 1e-3),
        // `canonicalize_penalty_specs_at_frozen_ranks` refuses that trial, and
        // the outer search cost-stalls against a correct descent gradient. #3236
        // moved the MASS, TENSION and STIFFNESS candidates onto their energy
        // factors. THE PARAGRAPH ABOVE IS HISTORY, NOT CURRENT BEHAVIOUR: the
        // `dim·1e-10·max|ev|` cut it describes was removed by `0f72c1e70e`
        // (#2901), and `try_from_dense_psd` now cuts at the spectrum's rounding
        // band `dim·ε·‖H‖₂`. A rank read at that band can still move with κ,
        // since the band is relative to `‖H‖₂`, but five orders of magnitude
        // less readily, and #3236's 118↔117 measurement was taken under the old
        // constant. For a `matern()` term this
        // builder is the one in effect: `build_single_local_smooth_term_for` replaces a
        // `SmoothBasisSpec::Matern` term's active penalties with this triplet,
        // so the other builder's output never reaches the fit. The refusals name
        // the cut's fingerprint — a kept eigenvalue of ±1e-17 beside a rounding
        // band of 8.5e-15 is the cliff of a truncated reconstruction, not a
        // decaying Gram tail.
        let (_, normalization_scale) = normalize_penalty_in_constrained_space(&sym)?;
        candidates.push(collocation_operator_penalty_candidate(
            &charted,
            normalization_scale,
            source,
            "Matérn operator penalty",
        )?);
    }
    if let Some(gram) = ops.third_order_gram.as_ref() {
        // The third-order block is the one Matérn penalty with no operator
        // matrix to build an energy factor from: the collocation builder emits
        // its energy as a closed-form Gram and `CollocationOperatorMatrices`
        // carries `d0`, `d1`, `d2` and `third_order_gram`, with no `d3`. So it
        // goes through the dense bridge, whose cutoff is the SPECTRUM'S
        // ROUNDING BAND `dim·ε·‖H‖₂` (`spectral_tolerance`), not a fixed
        // relative cut. #1561 briefly replaced this with
        // `unit_frobenius_from_gram_within_rounding_band` on the belief that
        // the bridge still cut at `dim·1e-10·max|ev|`; that constant was
        // removed by `0f72c1e70e` (#2901) and the replacement admitted every
        // positive eigenvalue, including modes BELOW the band the
        // decomposition can resolve them from zero by. Reverted.
        let sym = (gram + &gram.t()) * 0.5;
        let (matrix, normalization_scale) = normalize_penalty_in_constrained_space(&sym)?;
        candidates.push(PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                matrix,
                "Matérn third-order operator penalty",
            )?,
            source: PenaltySource::OperatorThirdOrder,
            normalization_scale,
            kronecker_factors: None,
            op: None,
        });
    }
    filter_penalty_candidates(candidates)
}

pub(crate) fn normalize_penalty_in_constrained_space(
    matrix: &Array2<f64>,
) -> Result<(Array2<f64>, f64), BasisError> {
    // Constrained-space normalization:
    //   c = ||S_con||_F,  S_tilde = S_con / c.
    // This is the only normalization coherent with a REML objective that is
    // evaluated entirely in constrained coordinates.
    let matrix = (matrix + &matrix.t().to_owned()) * 0.5;
    // Clamp noise-floor negative eigenvalues so β'Sβ is non-negative as a
    // contract, not just in exact arithmetic. Material negative curvature is
    // refused there, not clamped into a different penalty (#3673).
    let matrix = crate::basis::project_penalty_to_psd_cone(
        &matrix,
        "constrained-space penalty normalization",
    )?;
    let c = matrix.iter().map(|v| v * v).sum::<f64>().sqrt();
    if c.is_finite() && c > 0.0 {
        Ok((matrix.mapv(|v| v / c), c))
    } else {
        Ok((matrix, 1.0))
    }
}

pub(crate) fn tensor_product_design_from_sparse_marginals(
    marginal_sparse: &[&SparseColMat<usize, f64>],
) -> Result<SparseColMat<usize, f64>, BasisError> {
    if marginal_sparse.is_empty() {
        crate::bail_invalid_basis!("TensorBSpline requires at least one marginal basis");
    }
    let n = marginal_sparse[0].nrows();
    for (i, m) in marginal_sparse.iter().enumerate().skip(1) {
        if m.nrows() != n {
            crate::bail_dim_basis!(
                "tensor sparse marginal row mismatch at dim {i}: expected {n}, got {}",
                m.nrows()
            );
        }
    }
    let dims: Vec<usize> = marginal_sparse.iter().map(|m| m.ncols()).collect();
    let total_cols = dims.iter().try_fold(1usize, |acc, &q| {
        acc.checked_mul(q)
            .ok_or_else(|| BasisError::DimensionMismatch("tensor basis too large".to_string()))
    })?;
    let mut strides = vec![1usize; dims.len()];
    for d in (0..dims.len().saturating_sub(1)).rev() {
        strides[d] = strides[d + 1]
            .checked_mul(dims[d + 1])
            .ok_or_else(|| BasisError::DimensionMismatch("tensor basis too large".to_string()))?;
    }

    use faer::sparse::SparseRowMat;
    let csrs: Vec<SparseRowMat<usize, f64>> = marginal_sparse
        .iter()
        .enumerate()
        .map(|(d, m)| {
            m.as_ref().to_row_major().map_err(|e| {
                BasisError::SparseCreation(format!(
                    "tensor sparse marginal {d} CSR conversion failed: {e:?}"
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let row_ptrs: Vec<&[usize]> = csrs.iter().map(|c| c.symbolic().row_ptr()).collect();
    let col_idxs: Vec<&[usize]> = csrs.iter().map(|c| c.symbolic().col_idx()).collect();
    let vals: Vec<&[f64]> = csrs.iter().map(|c| c.val()).collect();

    use rayon::prelude::*;
    const CHUNK: usize = 1024;
    let num_chunks = n.div_ceil(CHUNK);
    let per_chunk: Vec<Vec<Triplet<usize, usize, f64>>> = (0..num_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let row_start = chunk_idx * CHUNK;
            let row_end = (row_start + CHUNK).min(n);
            let mut chunk_triplets = Vec::<Triplet<usize, usize, f64>>::new();
            let mut cur_cols = Vec::<usize>::with_capacity(64);
            let mut cur_vals = Vec::<f64>::with_capacity(64);
            let mut next_cols = Vec::<usize>::with_capacity(64);
            let mut next_vals = Vec::<f64>::with_capacity(64);
            for i in row_start..row_end {
                cur_cols.clear();
                cur_vals.clear();
                cur_cols.push(0);
                cur_vals.push(1.0);
                let mut row_is_zero = false;
                for d in 0..dims.len() {
                    let row_start_d = row_ptrs[d][i];
                    let row_end_d = row_ptrs[d][i + 1];
                    if row_start_d == row_end_d {
                        row_is_zero = true;
                        break;
                    }
                    let stride = strides[d];
                    next_cols.clear();
                    next_vals.clear();
                    next_cols.reserve(cur_cols.len() * (row_end_d - row_start_d));
                    next_vals.reserve(cur_vals.len() * (row_end_d - row_start_d));
                    for (&prev_col, &prev_val) in cur_cols.iter().zip(cur_vals.iter()) {
                        for ptr in row_start_d..row_end_d {
                            let cj = col_idxs[d][ptr];
                            let vj = vals[d][ptr];
                            next_cols.push(prev_col + cj * stride);
                            next_vals.push(prev_val * vj);
                        }
                    }
                    std::mem::swap(&mut cur_cols, &mut next_cols);
                    std::mem::swap(&mut cur_vals, &mut next_vals);
                }
                if row_is_zero {
                    continue;
                }
                for (&col, &val) in cur_cols.iter().zip(cur_vals.iter()) {
                    chunk_triplets.push(Triplet::new(i, col, val));
                }
            }
            chunk_triplets
        })
        .collect();
    let total_nnz: usize = per_chunk.iter().map(Vec::len).sum();
    let mut triplets = Vec::<Triplet<usize, usize, f64>>::with_capacity(total_nnz);
    for chunk in per_chunk {
        triplets.extend(chunk);
    }
    SparseColMat::try_new_from_triplets(n, total_cols, &triplets).map_err(|e| {
        BasisError::SparseCreation(format!(
            "failed to assemble sparse tensor product design: {e:?}"
        ))
    })
}

pub(crate) fn dense_local_margin_to_sparse(
    dense: &Array2<f64>,
) -> Result<SparseColMat<usize, f64>, BasisError> {
    let expected_row_nnz = dense.ncols().min(4);
    let mut triplets =
        Vec::<Triplet<usize, usize, f64>>::with_capacity(dense.nrows() * expected_row_nnz);
    for ((row, col), &value) in dense.indexed_iter() {
        if value != 0.0 {
            triplets.push(Triplet::new(row, col, value));
        }
    }
    SparseColMat::try_new_from_triplets(dense.nrows(), dense.ncols(), &triplets).map_err(|e| {
        BasisError::SparseCreation(format!(
            "failed to convert tensor marginal design to sparse form: {e:?}"
        ))
    })
}

/// One margin's factors in the te and t2 tensor penalties. Every factor is a
/// functional of the margin's functions, never of its coefficients (SPEC rule 5).
struct TensorMarginSeparableFactors {
    /// The margin's normalized roughness penalty `S̃_j`: a block that takes this
    /// margin from its range integrates the margin's derivative energy.
    range: Array2<f64>,
    /// `‖S_j‖_F`, the scale `S̃_j` was divided by.
    range_scale: f64,
    /// Numerical rank of `S̃_j`.
    penalty_rank: usize,
    /// The mass of the function's component in `null(S_j)` under the margin's
    /// function Gram `G_j`, divided by the domain measure `1ᵀ G_j 1`.
    null: Array2<f64>,
    /// The mass of the function's `G_j`-orthogonal complement to the null
    /// functions, on the same measure, so `null + null_complement = G_j / 1ᵀ G_j 1`.
    null_complement: Array2<f64>,
    /// `1ᵀ G_j 1`.
    null_scale: f64,
}

/// Build every margin's [`TensorMarginSeparableFactors`].
///
/// With `U₀` spanning `null(S_j)`, the `G_j`-orthogonal projection of a margin
/// function onto the null functions has coefficients
/// `U₀ (U₀ᵀ G U₀)⁻¹ U₀ᵀ G β` and mass `βᵀ G U₀ (U₀ᵀ G U₀)⁻¹ U₀ᵀ G β`. A
/// Euclidean projector `U₀U₀ᵀ` measures that component by its coefficients,
/// which agrees with the function only where the basis is Gram-orthonormal, and
/// B-spline and natural-cubic margins are not. Dividing by the domain measure
/// keeps the margin's length unit out of the other margins' λ, as the te
/// decomposition does.
///
/// The complement's mass `G − G U₀ (U₀ᵀ G U₀)⁻¹ U₀ᵀ G` is built as
/// `U₁ (U₁ᵀ G⁻¹ U₁)⁻¹ U₁ᵀ`, with `U₁` spanning `range(S_j)`: `V = G⁻¹ U₁` spans
/// the `G`-orthogonal complement of `span U₀` (`U₀ᵀ G V = U₀ᵀ U₁ = 0`), and the
/// `G`-projection onto it has mass `G V (Vᵀ G V)⁻¹ Vᵀ G`, which is that product.
/// Formed from its factor it is positive semidefinite by construction instead
/// of as a difference of two Grams.
fn tensor_margin_separable_factors(
    normalized_marginal_penalties: &[(Array2<f64>, f64)],
    marginal_function_grams: &[Array2<f64>],
) -> Result<Vec<TensorMarginSeparableFactors>, BasisError> {
    use gam_linalg::faer_ndarray::FaerEigh;
    normalized_marginal_penalties
        .iter()
        .zip(marginal_function_grams)
        .enumerate()
        .map(|(dim, ((penalty, penalty_scale), gram))| {
            let analysis = crate::basis::analyze_penalty_block(penalty)?;
            if gram.dim() != penalty.dim() {
                crate::bail_dim_basis!(
                    "tensor penalty margin {dim}: function Gram is {:?}, penalty is {:?}",
                    gram.dim(),
                    penalty.dim()
                );
            }
            let measure = gram.sum();
            if !(measure.is_finite() && measure > 0.0) {
                crate::bail_invalid_basis!(
                    "internal TensorBSpline error at dim {dim}: function Gram measure {measure} is not positive and finite"
                );
            }
            let null_idx: Vec<usize> = analysis
                .eigenvalues
                .iter()
                .enumerate()
                .filter(|&(_, &ev)| ev <= analysis.rank_tol)
                .map(|(idx, _)| idx)
                .collect();
            let mut null = Array2::<f64>::zeros(penalty.dim());
            if !null_idx.is_empty() {
                let null_basis = analysis.eigenvectors.select(Axis(1), &null_idx);
                let gram_null = gram.dot(&null_basis); // G U₀
                let null_gram = null_basis.t().dot(&gram_null); // U₀ᵀ G U₀
                let (null_evals, null_evecs) = null_gram
                    .eigh(faer::Side::Lower)
                    .map_err(BasisError::LinalgError)?;
                // G is positive definite, so U₀ᵀ G U₀ is too; a non-positive mode
                // means the Gram does not describe this margin's functions.
                if let Some(&smallest) = null_evals.iter().min_by(|a, b| a.total_cmp(b)) {
                    if !(smallest > 0.0) {
                        crate::bail_invalid_basis!(
                            "tensor penalty margin {dim}: the function Gram is not \
                             positive on the penalty null space (smallest mode {smallest})"
                        );
                    }
                }
                // G U₀ (U₀ᵀ G U₀)⁻¹ U₀ᵀ G = (G U₀ W Ν^{-1/2})(G U₀ W Ν^{-1/2})ᵀ.
                let mut whitened = gram_null.dot(&null_evecs);
                for (k, &value) in null_evals.iter().enumerate() {
                    let scale = value.sqrt().recip();
                    whitened.column_mut(k).mapv_inplace(|entry| entry * scale);
                }
                null = whitened.dot(&whitened.t()).mapv(|value| value / measure);
            }
            let range_idx: Vec<usize> = analysis
                .eigenvalues
                .iter()
                .enumerate()
                .filter(|&(_, &ev)| ev > analysis.rank_tol)
                .map(|(idx, _)| idx)
                .collect();
            let mut null_complement = Array2::<f64>::zeros(penalty.dim());
            if !range_idx.is_empty() {
                let range_basis = analysis.eigenvectors.select(Axis(1), &range_idx); // U₁
                let (gram_evals, gram_evecs) =
                    gram.eigh(faer::Side::Lower).map_err(BasisError::LinalgError)?;
                if let Some(&smallest) = gram_evals.iter().min_by(|a, b| a.total_cmp(b)) {
                    if !(smallest > 0.0) {
                        crate::bail_invalid_basis!(
                            "tensor penalty margin {dim}: the function Gram is not positive \
                             definite (smallest mode {smallest})"
                        );
                    }
                }
                // Λ^{-1/2} Qᵀ U₁, whose Gram is U₁ᵀ G⁻¹ U₁.
                let mut inverse_root_range = gram_evecs.t().dot(&range_basis);
                for (k, &value) in gram_evals.iter().enumerate() {
                    let scale = value.sqrt().recip();
                    inverse_root_range.row_mut(k).mapv_inplace(|entry| entry * scale);
                }
                let range_inverse_gram = inverse_root_range.t().dot(&inverse_root_range);
                let (range_evals, range_evecs) = range_inverse_gram
                    .eigh(faer::Side::Lower)
                    .map_err(BasisError::LinalgError)?;
                if let Some(&smallest) = range_evals.iter().min_by(|a, b| a.total_cmp(b)) {
                    if !(smallest > 0.0) {
                        crate::bail_invalid_basis!(
                            "tensor penalty margin {dim}: U₁ᵀ G⁻¹ U₁ is not positive on the \
                             penalty range (smallest mode {smallest})"
                        );
                    }
                }
                // U₁ (U₁ᵀ G⁻¹ U₁)⁻¹ U₁ᵀ = (U₁ W Ν^{-1/2})(U₁ W Ν^{-1/2})ᵀ.
                let mut factor = range_basis.dot(&range_evecs);
                for (k, &value) in range_evals.iter().enumerate() {
                    let scale = value.sqrt().recip();
                    factor.column_mut(k).mapv_inplace(|entry| entry * scale);
                }
                null_complement = factor.dot(&factor.t()).mapv(|value| value / measure);
            }
            Ok(TensorMarginSeparableFactors {
                range: penalty.clone(),
                range_scale: *penalty_scale,
                penalty_rank: analysis.rank,
                null,
                null_complement,
                null_scale: measure,
            })
        })
        .collect()
}

fn numerical_rank(matrix: &Array2<f64>) -> Result<usize, BasisError> {
    use gam_linalg::faer_ndarray::FaerSvd;
    if matrix.nrows() == 0 || matrix.ncols() == 0 {
        return Ok(0);
    }
    let (_, singular, _) = matrix.svd(false, false).map_err(BasisError::LinalgError)?;
    let sigma_max = singular.iter().copied().fold(0.0_f64, f64::max);
    let tol = gam_linalg::roundoff::factor_singular_band(matrix.nrows(), matrix.ncols(), sigma_max);
    Ok(singular.iter().filter(|&&sigma| sigma > tol).count())
}

/// Functional-ANOVA blocks of a tensor's joint polynomial null space, with one
/// null-function ridge per block that the coefficient chart retains.
///
/// The joint null of `Σ_j S_j ⊗ I` is `⊗_j null(S_j)`. Within each margin's
/// null, the constant `K_j` and its complement `L_j` under the margin's function
/// Gram (the non-constant trends) are orthogonal function subspaces, so the
/// joint null is the direct sum of the blocks `⊗_j (K_j or L_j)`: the grand
/// constant, one trend block per margin, and every trend interaction. Integrated
/// squared function values do not mix across these blocks.
///
/// A single ridge over the whole joint null gives every block one smoothing
/// parameter, and REML sizes that parameter by the blocks' average energy, so a
/// well-supported trend in one margin is shrunk together with absent trends in
/// the others (#1561: the Poisson `te` fixture kept about a fifth of its x
/// trend). One parameter per block shrinks the null of `te(x, z)` the way
/// `s(x) + s(z) + ti(x, z)` shrinks theirs. On every null function the block
/// ridges sum to that single ridge, so equal parameters reproduce it, and sending
/// every parameter to infinity still recovers the zero function.
///
/// An identifiability chart removes lower-order blocks: the tensor sum-to-zero
/// removes the constant, and marginal centering (`ti`) removes every block with
/// a constant factor. Blocks are kept in order of interaction order, highest
/// first, while their coordinates stay independent on the chart's null space.
/// That reproduces both cases and needs no record of which chart produced a
/// frozen transform.
/// Orthonormal basis of `{γ : Zγ ∈ span(F)}` for an injective chart `Z` and an
/// orthonormal frame `F`.
///
/// `Z = UΣVᵀ` moves the question onto the orthonormal `U`, where the singular
/// values of `(I − FFᵀ)U` are sines of principal angles between two subspaces.
/// A direction the chart keeps inside `span(F)` has angle zero up to roundoff,
/// so a machine-precision rank cutoff decides it however the chart scales its
/// coordinates. `γ = VΣ⁻¹u` maps each such `u` back to the chart.
fn chart_preimage_of_span(
    chart: &Array2<f64>,
    frame: &Array2<f64>,
) -> Result<Array2<f64>, BasisError> {
    use gam_linalg::faer_ndarray::{FaerSvd, rrqr_nullspace_basis};
    if chart.nrows() != frame.nrows() {
        crate::bail_dim_basis!(
            "tensor chart has {} rows but the null frame has {}",
            chart.nrows(),
            frame.nrows()
        );
    }
    let width = chart.ncols();
    if frame.ncols() == 0 || width == 0 {
        return Ok(Array2::zeros((width, 0)));
    }
    let (left, singular, right_t) = chart.svd(true, true).map_err(BasisError::LinalgError)?;
    let (Some(left), Some(right_t)) = (left, right_t) else {
        crate::bail_invalid_basis!("tensor chart SVD returned no singular vectors");
    };
    if singular.len() < width || singular.iter().take(width).any(|&s| !(s > 0.0)) {
        crate::bail_invalid_basis!(
            "tensor identifiability chart is not injective ({} columns)",
            width
        );
    }
    let left = left.slice(s![.., ..width]).to_owned();
    let projected = &left - &frame.dot(&frame.t().dot(&left));
    // `rrqr_nullspace_basis(a)` spans `null(aᵀ)`.
    let (angle_null, _) =
        rrqr_nullspace_basis(&projected.t().to_owned()).map_err(BasisError::LinalgError)?;
    if angle_null.ncols() == 0 {
        return Ok(Array2::zeros((width, 0)));
    }
    let scaled = Array2::from_shape_fn(angle_null.dim(), |(row, col)| {
        angle_null[[row, col]] / singular[row]
    });
    let preimage = right_t.slice(s![..width, ..]).t().dot(&scaled);
    let (basis, _, _) = preimage.svd(true, false).map_err(BasisError::LinalgError)?;
    let Some(basis) = basis else {
        crate::bail_invalid_basis!("tensor chart null SVD returned no singular vectors");
    };
    Ok(basis.slice(s![.., ..preimage.ncols()]).to_owned())
}

fn tensor_null_function_block_ridges(
    normalized_marginal_penalties: &[(Array2<f64>, f64)],
    marginal_function_grams: &[Array2<f64>],
    chart: Option<&Array2<f64>>,
) -> Result<Vec<ConstructiveQuadratic>, BasisError> {
    use gam_linalg::faer_ndarray::FaerEigh;
    let margins = normalized_marginal_penalties.len();
    if marginal_function_grams.len() != margins {
        crate::bail_dim_basis!(
            "tensor null blocks need one function Gram per margin; got {} for {margins} margins",
            marginal_function_grams.len()
        );
    }
    // Per margin: the constant frame and the trend frame, each orthonormal.
    let mut margin_frames = Vec::<[Array2<f64>; 2]>::with_capacity(margins);
    let mut joint_null = Array2::<f64>::eye(1);
    for ((penalty, _), gram) in normalized_marginal_penalties
        .iter()
        .zip(marginal_function_grams)
    {
        let analysis = crate::basis::analyze_penalty_block(penalty)?;
        let null_idx: Vec<usize> = analysis
            .eigenvalues
            .iter()
            .enumerate()
            .filter(|(_, ev)| **ev <= analysis.rank_tol)
            .map(|(idx, _)| idx)
            .collect();
        let null = analysis.eigenvectors.select(Axis(1), &null_idx);
        joint_null = kronecker_product(&joint_null, &null);
        let width = penalty.nrows();
        let ones = Array1::<f64>::from_elem(width, 1.0);
        let constant_energy = ones.dot(&penalty.dot(&ones)) / width as f64;
        if null.ncols() == 0 || constant_energy > analysis.rank_tol {
            margin_frames.push([Array2::zeros((width, 0)), null]);
            continue;
        }
        let constant_coords = null.t().dot(&ones);
        let constant_coords = &constant_coords / constant_coords.dot(&constant_coords).sqrt();
        let null_gram = null.t().dot(&gram.dot(&null));
        let normal = null_gram.dot(&constant_coords);
        let normal = &normal / normal.dot(&normal).sqrt();
        // Orthonormal complement of the Gram-image of the constant inside the
        // null coordinates: the eigenvectors of `I - n nᵀ` with eigenvalue one.
        let mut complement = Array2::<f64>::eye(null.ncols());
        complement -= &(normal
            .view()
            .insert_axis(Axis(1))
            .dot(&normal.view().insert_axis(Axis(0))));
        let (evals, evecs) = FaerEigh::eigh(&complement, faer::Side::Lower)
            .map_err(BasisError::LinalgError)?;
        let mut order: Vec<usize> = (0..evals.len()).collect();
        order.sort_by(|&a, &b| evals[b].total_cmp(&evals[a]));
        let trend_coords = evecs.select(Axis(1), &order[..null.ncols() - 1]);
        margin_frames.push([
            null.dot(&constant_coords).insert_axis(Axis(1)),
            null.dot(&trend_coords),
        ]);
    }
    // Both decompositions penalize every tensor direction with a penalized
    // factor, so the joint null is `⊗_j null(S_j)` by construction, and in the
    // chart it is the preimage of that span. Reading it off the chart
    // primary's spectrum instead fails once the chart is not orthonormal: the
    // collection gauge whitens against the design Gram, which spreads the
    // primary's eigenvalues until a spectral cutoff counts penalized
    // directions as null.
    let chart_null = match chart {
        Some(z) => chart_preimage_of_span(z, &joint_null)?,
        None => joint_null,
    };
    if chart_null.ncols() == 0 {
        return Ok(Vec::new());
    }

    // Blocks `⊗_j frames[j][bit j]`, with their Gram images `⊗_j G_j frames[j][bit j]`.
    let mut blocks = Vec::<(usize, Array2<f64>, Array2<f64>)>::new();
    for mask in 0..(1usize << margins) {
        let mut frame = Array2::<f64>::eye(1);
        let mut gram_frame = Array2::<f64>::eye(1);
        for (dim, (frames, gram)) in margin_frames.iter().zip(marginal_function_grams).enumerate() {
            let factor = &frames[(mask >> dim) & 1];
            frame = kronecker_product(&frame, factor);
            gram_frame = kronecker_product(&gram_frame, &gram.dot(factor));
        }
        if frame.ncols() > 0 {
            blocks.push((mask, frame, gram_frame));
        }
    }
    if blocks.is_empty() {
        crate::bail_invalid_basis!(
            "tensor chart has a {}-dimensional null space but no margin carries a null block",
            chart_null.ncols()
        );
    }
    let total_cols: usize = blocks.iter().map(|(_, frame, _)| frame.ncols()).sum();
    let mut frame_all = Array2::<f64>::zeros((blocks[0].1.nrows(), total_cols));
    let mut offset = 0;
    for (_, frame, _) in &blocks {
        frame_all
            .slice_mut(s![.., offset..offset + frame.ncols()])
            .assign(frame);
        offset += frame.ncols();
    }
    // Dual frame: `W F = I`, and `W` vanishes on the penalized range.
    let frame_gram = frame_all.t().dot(&frame_all);
    let (gram_evals, gram_evecs) =
        FaerEigh::eigh(&frame_gram, faer::Side::Lower).map_err(BasisError::LinalgError)?;
    if gram_evals.iter().any(|&ev| ev <= 0.0 || ev.is_nan()) {
        crate::bail_invalid_basis!(
            "tensor null blocks are not linearly independent (smallest frame Gram eigenvalue {:.3e})",
            gram_evals.iter().copied().fold(f64::INFINITY, f64::min)
        );
    }
    let dual = gram_evecs
        .dot(&Array2::from_diag(&gram_evals.mapv(f64::recip)))
        .dot(&gram_evecs.t())
        .dot(&frame_all.t());

    // Energy factor of each block ridge, `M_b^{1/2} W_b`, in the chart.
    let mut offset = 0;
    let mut factors = Vec::<(usize, Array2<f64>)>::with_capacity(blocks.len());
    for (mask, frame, gram_frame) in &blocks {
        let width = frame.ncols();
        let block_dual = dual.slice(s![offset..offset + width, ..]).to_owned();
        offset += width;
        let metric = frame.t().dot(gram_frame);
        let metric = (&metric + &metric.t()) * 0.5;
        let (metric_evals, metric_evecs) =
            FaerEigh::eigh(&metric, faer::Side::Lower).map_err(BasisError::LinalgError)?;
        let root = Array2::from_diag(&metric_evals.mapv(|ev| ev.max(0.0).sqrt()))
            .dot(&metric_evecs.t());
        let factor = root.dot(&block_dual);
        let factor = match chart {
            Some(z) => fast_ab(&factor, z),
            None => factor,
        };
        factors.push((*mask, factor));
    }

    let mut by_order: Vec<usize> = (0..factors.len()).collect();
    by_order.sort_by_key(|&index| {
        let mask = factors[index].0;
        (std::cmp::Reverse(mask.count_ones()), mask)
    });
    let null_dim = chart_null.ncols();
    let mut kept = Vec::<usize>::new();
    let mut coordinates = Array2::<f64>::zeros((0, null_dim));
    let mut rank = 0;
    for index in by_order {
        if rank == null_dim {
            break;
        }
        let block_coordinates = fast_ab(&factors[index].1, &chart_null);
        let candidate =
            ndarray::concatenate(Axis(0), &[coordinates.view(), block_coordinates.view()])
                .map_err(|e| BasisError::InvalidInput(format!("tensor null blocks: {e}")))?;
        let candidate_rank = numerical_rank(&candidate)?;
        if candidate_rank == rank + block_coordinates.nrows() {
            kept.push(index);
            coordinates = candidate;
            rank = candidate_rank;
        }
    }
    if rank != null_dim {
        crate::bail_invalid_basis!(
            "tensor null blocks span {rank} of the chart's {null_dim} null directions"
        );
    }
    kept.sort_by_key(|&index| factors[index].0);
    kept.into_iter()
        .map(|index| {
            crate::basis::constructive_ridge_from_null_metric_factor(
                &chart_null,
                &factors[index].1,
                "tensor null-function block ridge",
            )
        })
        .collect()
}

/// Build a tensor B-spline term, assembling its penalties only when
/// `realize_penalties` is set. The design and metadata never read them, and
/// the tensor penalties (Kronecker sums, their chart restriction and
/// renormalization, the null-function ridges, candidate filtering) are the
/// dominant cost of evaluating a frozen tensor on new rows.
pub(crate) fn build_tensor_bspline_basis(
    data: ArrayView2<'_, f64>,
    feature_cols: &[usize],
    spec: &TensorBSplineSpec,
    realize_penalties: bool,
) -> Result<BasisBuildResult, BasisError> {
    if feature_cols.is_empty() {
        crate::bail_invalid_basis!("TensorBSpline requires at least one feature column");
    }
    if feature_cols.len() != spec.marginalspecs.len() {
        crate::bail_dim_basis!(
            "TensorBSpline feature/spec mismatch: feature_cols={}, marginalspecs={}",
            feature_cols.len(),
            spec.marginalspecs.len()
        );
    }
    if let Some((margin, _)) = spec
        .marginalspecs
        .iter()
        .enumerate()
        .find(|(_, marginal)| marginal.boundary_conditions.has_nonzero_anchor())
    {
        crate::bail_invalid_basis!(
            "TensorBSpline margin {margin} has a non-zero endpoint anchor. An inhomogeneous \
             marginal constraint cannot be represented by the tensor's homogeneous coefficient \
             chart plus one scalar row offset; use a separate anchored 1-D smooth or an explicit \
             model offset"
        );
    }
    if !spec.periods.is_empty() && spec.periods.len() != feature_cols.len() {
        crate::bail_dim_basis!(
            "TensorBSpline periods length {} does not match feature count {}",
            spec.periods.len(),
            feature_cols.len()
        );
    }
    let p = data.ncols();
    for &c in feature_cols {
        if c >= p {
            crate::bail_dim_basis!(
                "tensor feature column {c} is out of bounds for data with {p} columns"
            );
        }
    }

    let mut marginal_knots = Vec::<Array1<f64>>::with_capacity(feature_cols.len());
    // Per-margin cr flag (#1074): `true` when the margin is a natural cubic
    // regression spline, so the tensor freeze rebuilds the cr knotspec.
    let mut marginal_is_cr_flags = Vec::<bool>::with_capacity(feature_cols.len());
    let mut marginal_degrees = Vec::<usize>::with_capacity(feature_cols.len());
    let mut marginalnum_basis = Vec::<usize>::with_capacity(feature_cols.len());
    let mut marginal_penalties = Vec::<Array2<f64>>::with_capacity(feature_cols.len());
    let mut marginal_function_grams = Vec::<Array2<f64>>::with_capacity(feature_cols.len());
    let mut marginal_designs = Vec::<Array2<f64>>::with_capacity(feature_cols.len());
    // Per-margin effective period: either user-set via `spec.periods` or
    // implied by a `PeriodicUniform` marginal knotspec (which the 1D B-spline
    // builder realizes as a cyclic B-spline basis).
    // Captured here so freeze→reload round-trips both routes back to a
    // `PeriodicUniform` marginal knotspec; otherwise a `PeriodicUniform`
    // margin specified without `spec.periods` would freeze as a plain
    // `Provided(knots)` open spline and lose its wrap-around at predict time.
    let mut marginal_effective_periods = Vec::<Option<f64>>::with_capacity(feature_cols.len());
    // Per-marginal sparse representation, populated when the 1D builder returned
    // a `DesignMatrix::Sparse`. Used to assemble the Khatri-Rao tensor product
    // sparsely (only ∏(degree+1) nonzeros per row) instead of densifying to
    // shape (n, ∏ q_j) up front. Periodic B-spline margins are local-support
    // bases too; when the 1D builder returns them densely, we convert that
    // marginal back to sparse form so cylinder/torus tensor products keep the
    // same scale behavior as open tensor products.
    let mut marginal_sparse =
        Vec::<Option<SparseColMat<usize, f64>>>::with_capacity(feature_cols.len());

    // Reuse the robust 1D builder to ensure the same knot validation and
    // marginal derivative-penalty construction as standalone smooth terms.
    for (dim, (&col, marginalspec)) in feature_cols
        .iter()
        .zip(spec.marginalspecs.iter())
        .enumerate()
    {
        // Tensor basis uses raw marginal knot-product columns. Applying 1D
        // identifiability constraints here would change marginal penalty sizes
        // without changing the tensor design construction, causing dimension
        // mismatch. Keep marginal builders unconstrained at this stage.
        let mut marginal_unconstrained = marginalspec.clone();
        marginal_unconstrained.identifiability = BSplineIdentifiability::None;
        // A declared tensor period realizes this margin as a cyclic B-spline on
        // `[start, start + period)`, the way the formula builder's `period=`
        // does, so the fit-time design is the wrap-around basis the freeze
        // restores at predict time. A margin that is already periodic keeps its
        // own geometry; a declared period needs a generated range to anchor on.
        let declared_period = spec.periods.get(dim).and_then(|period| *period);
        if let Some(period) = declared_period
            && !matches!(marginalspec.knotspec, BSplineKnotSpec::PeriodicUniform { .. })
            && marginal_unconstrained.boundary.period().is_none()
        {
            let BSplineKnotSpec::Generate { data_range, .. } = marginalspec.knotspec else {
                crate::bail_invalid_basis!(
                    "TensorBSpline margin {dim} declares period {period} but its knot \
                     specification has no generated range to anchor the period on; use a \
                     PeriodicUniform marginal knotspec"
                );
            };
            if !(period.is_finite() && period > 0.0) {
                crate::bail_invalid_basis!(
                    "TensorBSpline margin {dim} period must be positive and finite, got {period}"
                );
            }
            marginal_unconstrained.boundary = crate::basis::OneDimensionalBoundary::Cyclic {
                start: data_range.0,
                end: data_range.0 + period,
            };
        }
        let built = build_bspline_basis_1d(data.column(col), &marginal_unconstrained)?;
        // A cr (`NaturalCubicRegression`) margin emits `CubicRegression1D`
        // metadata whose `knots` are the k value-knots; a B-spline margin emits
        // `BSpline1D` with the clamped knot vector. Capture either so the
        // tensor freeze can rebuild the exact same marginal knotspec (#1074).
        let (knots, marginal_is_cr, effective_degree, function_gram, marginal_periodic) = match built
            .metadata
        {
            BasisMetadata::BSpline1D {
                knots,
                periodic,
                degree,
                ..
            } => {
                let effective_degree = degree.unwrap_or(marginal_unconstrained.degree);
                // Every tensor penalty integrates over this margin's functions,
                // so its function Gram `∫ b(t) b(t)ᵀ dt` is needed whether or not
                // the null-function ridges are requested (#1561, SPEC rule 5).
                let gram = match periodic {
                    Some((start, period, num_basis)) => {
                        crate::basis::periodic_bspline_function_gram(
                            start,
                            start + period,
                            effective_degree,
                            num_basis,
                        )?
                    }
                    None => crate::basis::bspline_function_gram(&knots, effective_degree)?,
                };
                (knots, false, effective_degree, gram, periodic)
            }
            BasisMetadata::CubicRegression1D { knots, .. } => {
                let gram = crate::basis::cubic_regression_function_gram(&knots)?;
                (knots, true, marginalspec.degree, gram, None)
            }
            _ => {
                crate::bail_invalid_basis!(
                    "internal TensorBSpline error at dim {dim}: expected BSpline1D or CubicRegression1D metadata"
                );
            }
        };
        let metadata_knots = match (&marginalspec.knotspec, marginal_periodic) {
            (
                BSplineKnotSpec::PeriodicUniform {
                    data_range,
                    num_basis, ..
                },
                _,
            ) => Array1::linspace(data_range.0, data_range.1, *num_basis),
            // A margin made periodic by its declared period records the same
            // periodic control-site geometry, so the freeze rebuilds it as the
            // `PeriodicUniform` margin it was fitted as.
            (_, Some((start, period, num_basis))) if declared_period.is_some() => {
                Array1::linspace(start, start + period, num_basis)
            }
            _ => knots,
        };
        if function_gram.dim() != (built.design.ncols(), built.design.ncols()) {
            crate::bail_dim_basis!(
                "internal TensorBSpline error at dim {dim}: function Gram is {:?}, basis has {} columns",
                function_gram.dim(),
                built.design.ncols()
            );
        }
        marginal_function_grams.push(function_gram);
        marginal_knots.push(metadata_knots);
        marginal_is_cr_flags.push(marginal_is_cr);
        marginal_degrees.push(effective_degree);
        marginalnum_basis.push(built.design.ncols());
        // Capture the sparse representation of this marginal (when the
        // 1D builder produced one) before densifying for the dense
        // marginal cache used by `tensor_product_design_from_marginals`
        // and `TensorProductDesignOperator`.
        let dense_marginal = built.design.to_dense();
        let sparse_view: Option<SparseColMat<usize, f64>> = match built.design.as_sparse() {
            Some(sd) => {
                let inner: &SparseColMat<usize, f64> = sd;
                Some(inner.clone())
            }
            None => match (&marginalspec.knotspec, marginal_periodic) {
                (BSplineKnotSpec::PeriodicUniform { .. }, _) | (_, Some(_)) => {
                    Some(dense_local_margin_to_sparse(&dense_marginal)?)
                }
                _ => None,
            },
        };
        marginal_sparse.push(sparse_view);
        marginal_designs.push(dense_marginal);
        // A periodic margin carries the plain derivative roughness `∮(f^{(m)})²`,
        // not the harmonic roughness the 1-D builder ships for a cyclic smooth.
        // The harmonic seminorm's null space includes the fundamental harmonic
        // as a DECLARED structural frame; the Kronecker assembly below measures
        // each margin's null space from its matrix and carries no frame into its
        // functional-ANOVA null ridges, so a harmonic margin would leave every
        // fundamental ⊗ null interaction charged only the spline's alias energy,
        // with no ridge to shrink it.
        let marginal_penalty = match marginal_periodic {
            Some((_, period, num_basis)) => {
                crate::basis::normalize_penalty(
                    &crate::basis::cyclic_bspline_derivative_penalty_matrix(
                        effective_degree,
                        num_basis,
                        period,
                        marginal_unconstrained.penalty_order,
                    )?,
                )
                .0
            }
            None => built
                .active_penalties
                .first()
                .ok_or_else(|| {
                    BasisError::InvalidInput(format!(
                        "internal TensorBSpline error at dim {dim}: missing marginal penalty"
                    ))
                })?
                .matrix
                .clone(),
        };
        // An open margin's penalty presence is checked by the `None` arm above.
        // A periodic margin reads nothing of the 1-D build's penalties: on three
        // translates the harmonic roughness it ships is structurally zero and is
        // dropped, while the derivative roughness assembled here still charges
        // the fundamental.
        marginal_penalties.push(marginal_penalty);
        // A `PeriodicUniform` marginal knotspec implies the margin is
        // wrap-around: the 1D builder already realized it as a periodic
        // basis, so the tensor product inherits that periodicity. Record
        // the period derived from the knotspec's data range so freeze
        // restores `PeriodicUniform` on the marginal — otherwise the
        // round-trip downgrades it to `Provided(knots)` (an open spline)
        // and predict-time wraps disappear.
        let implied_period = match marginalspec.knotspec {
            BSplineKnotSpec::PeriodicUniform { data_range, .. } => {
                Some(data_range.1 - data_range.0)
            }
            _ => spec.periods.get(dim).and_then(|p| *p),
        };
        marginal_effective_periods.push(implied_period);
    }

    let total_cols: usize = marginalnum_basis.iter().product();
    let mut dense_design = (!matches!(spec.identifiability, TensorBSplineIdentifiability::None))
        .then(|| tensor_product_design_from_marginals(&marginal_designs))
        .transpose()?;
    let mut candidates = Vec::<PenaltyCandidate>::with_capacity(
        match spec.penalty_decomposition {
            TensorBSplinePenaltyDecomposition::MarginalKroneckerSum => {
                marginal_penalties.len() << marginal_penalties.len().saturating_sub(1)
            }
            TensorBSplinePenaltyDecomposition::Separable => marginal_penalties.len() * 2,
        } + if spec.double_penalty {
            1usize << marginal_penalties.len()
        } else {
            0
        },
    );

    // Tensor-product smoothing parameters are one-per-margin.  Therefore the
    // physical penalty attached to a margin must be normalized in that margin's
    // own working coordinates before it is embedded in the full tensor product.
    // Normalizing only the already-Kroneckered matrix would fold arbitrary
    // dimension-dependent identity factors into the margin's lambda and would
    // make anisotropic REML/LAML smoothing depend on the other margins' basis
    // sizes rather than on the marginal roughness operator itself.
    let normalized_marginal_penalties: Vec<(Array2<f64>, f64)> = marginal_penalties
        .iter()
        .map(normalize_penalty_in_constrained_space)
        .collect::<Result<_, _>>()?;
    if marginal_function_grams.len() != marginalnum_basis.len() {
        crate::bail_dim_basis!(
            "TensorBSpline requires one function Gram per margin; got {} for {} margins",
            marginal_function_grams.len(),
            marginalnum_basis.len()
        );
    }

    // A design-only build reads no penalty; the chart below is placed from
    // the marginal designs alone.
    if realize_penalties {
        match spec.penalty_decomposition {
            TensorBSplinePenaltyDecomposition::MarginalKroneckerSum => {
                // Margin `dim`'s roughness is integrated over the other margins'
                // functions. For `f = Σ β (B_0 ⊗ … ⊗ B_{d-1})`,
                // `∫ (∂ᵐ_dim f)² = βᵀ (G_0 ⊗ … ⊗ S_dim ⊗ … ⊗ G_{d-1}) β`, where `G_j`
                // is margin `j`'s function Gram. `S_dim ⊗ I` would measure the other
                // margins by their coefficients, and agrees with the integral only
                // where those bases are Gram-orthonormal (#1561, SPEC rule 5).
                //
                // Each other margin's Gram is divided by its own domain measure
                // `1ᵀ G_j 1 = ∫ (Σ_i b_i)²`, the margin's length for a partition-of-unity
                // basis, so the other margins enter as an average over their domains.
                // A raw Gram would carry margin `j`'s length unit into margin `dim`'s λ
                // (#2315 scale law), and a Frobenius normalizer would carry its basis
                // size instead. The physical integral's scale moves into
                // `normalization_scale`.
                //
                // That integral is resolved exactly into functional-ANOVA parts
                // (#3951). With `P_j` the `G_j`-orthogonal projection of margin `j`'s
                // functions onto `null(S_j)`, the Gram splits as
                // `G_j / 1ᵀG_j1 = M_j + R_j` (the `null` and `null_complement` factors
                // of `tensor_margin_separable_factors`). `P_j` acts on `x_j` alone, so it
                // commutes with `∂_dim`, and Pythagoras in each other margin gives
                //   `∫ (∂ᵐ_dim f)² = Σ_{A ⊆ others} ∫ (∂ᵐ_dim Π_{j∈A}(I−P_j) Π_{j∉A} P_j f)²`,
                // one term per subset `A` of the other margins, each the Kronecker
                // product of `S̃_dim` with `R_j` for `j ∈ A` and `M_j` for `j ∉ A`.
                // For `d = 2` those are the curvature along `x_0` of the main effect
                // and null-trend-by-`x_0` part (`S̃_0 ⊗ M_1`) and of the wiggly
                // interaction (`S̃_0 ⊗ R_1`). A single λ per margin ties the two, so
                // REML must smooth the main effect as hard as the interaction, and an
                // additive or near-additive truth pays for interaction flexibility it
                // does not use. One λ per part lets REML resolve them; tying them
                // back recovers the one-λ-per-margin te exactly, so the parts nest it.
                // Every part is positive semidefinite and the parts of a margin sum
                // to its te block, so the joint null space of the sum is still the
                // tensor of the marginal polynomial null spaces: the one the tensor
                // double penalty (built after the identifiability chart) shrinks.
                // A part whose factor is zero (a margin with no null functions has
                // `M_j = 0`) is dropped with the other zero candidates.
                let margins = tensor_margin_separable_factors(
                    &normalized_marginal_penalties,
                    &marginal_function_grams,
                )?;
                let other_count = margins.len().saturating_sub(1);
                let n_subsets = 1usize.checked_shl(other_count as u32).ok_or_else(|| {
                    BasisError::InvalidInput(format!(
                        "te tensor penalty supports at most {} margins, got {}",
                        usize::BITS,
                        margins.len()
                    ))
                })?;
                for dim in 0..margins.len() {
                    for subset in 0..n_subsets {
                        let mut matrix = Array2::<f64>::eye(1);
                        let mut factors = Vec::<Array2<f64>>::with_capacity(margins.len());
                        let mut range_margins = Vec::<usize>::new();
                        let mut normalization_scale = margins[dim].range_scale;
                        for (j, margin) in margins.iter().enumerate() {
                            let factor = if j == dim {
                                margin.range.clone()
                            } else {
                                normalization_scale *= margin.null_scale;
                                // Bit `j` for margins before `dim`, `j - 1` after it.
                                let bit = if j < dim { j } else { j - 1 };
                                if (subset >> bit) & 1 == 1 {
                                    range_margins.push(j);
                                    margin.null_complement.clone()
                                } else {
                                    margin.null.clone()
                                }
                            };
                            matrix = kronecker_product(&matrix, &factor);
                            factors.push(factor);
                        }
                        candidates.push(PenaltyCandidate {
                            matrix: ConstructiveQuadratic::try_from_dense_psd(
                                matrix,
                                "tensor marginal penalty",
                            )?,
                            source: PenaltySource::TensorMarginal { dim, range_margins },
                            normalization_scale,
                            kronecker_factors: Some(factors),
                            op: None,
                        });
                    }
                }
            }
            TensorBSplinePenaltyDecomposition::Separable => {
                // t2: one penalty per functional-ANOVA block. Each margin enters a block
                // through its roughness `S̃_j` (the block penalizes that margin's
                // wiggliness) or through the mass of its null-space component (the block
                // holds that margin to its unpenalized functions). Both are functionals
                // of the margin's functions, so every block penalizes the function, never
                // the coefficients (#2901, SPEC rule 5). The block is the Kronecker
                // product of its factors as they stand, so those factors describe it
                // exactly, and the physical scale moves into `normalization_scale` as in
                // the te decomposition above.
                let margins = tensor_margin_separable_factors(
                    &normalized_marginal_penalties,
                    &marginal_function_grams,
                )?;
                if let Some(dim) = margins.iter().position(|margin| margin.penalty_rank == 0) {
                    crate::bail_invalid_basis!(
                        "t2 separable tensor penalty margin {dim} has rank-zero penalty; \
                         cannot split penalized and null subspaces"
                    );
                }
                let n_masks = 1usize.checked_shl(margins.len() as u32).ok_or_else(|| {
                    BasisError::InvalidInput(format!(
                        "t2 separable tensor penalty supports at most {} margins, got {}",
                        usize::BITS - 1,
                        margins.len()
                    ))
                })?;
                for mask in 1..n_masks {
                    let mut matrix = Array2::<f64>::eye(1);
                    let mut factors = Vec::<Array2<f64>>::with_capacity(margins.len());
                    let mut penalized_margins = Vec::<usize>::new();
                    let mut normalization_scale = 1.0_f64;
                    for (dim, margin) in margins.iter().enumerate() {
                        let use_range = ((mask >> dim) & 1) == 1;
                        let factor = if use_range {
                            penalized_margins.push(dim);
                            normalization_scale *= margin.range_scale;
                            margin.range.clone()
                        } else {
                            normalization_scale *= margin.null_scale;
                            margin.null.clone()
                        };
                        matrix = kronecker_product(&matrix, &factor);
                        factors.push(factor);
                    }
                    candidates.push(PenaltyCandidate {
                        matrix: ConstructiveQuadratic::try_from_dense_psd(
                            matrix,
                            "tensor separable penalty",
                        )?,
                        source: PenaltySource::TensorSeparable { penalized_margins },
                        normalization_scale,
                        kronecker_factors: Some(factors),
                        op: None,
                    });
                }
            }
        }
    }

    let z_opt = match &spec.identifiability {
        TensorBSplineIdentifiability::None => None,
        TensorBSplineIdentifiability::SumToZero => {
            if total_cols < 2 {
                crate::bail_invalid_basis!(
                    "TensorBSpline requires at least 2 basis coefficients to enforce sum-to-zero identifiability"
                );
            }
            let dense_design_ref = dense_design.as_ref().ok_or_else(|| {
                BasisError::InvalidInput(
                    "tensor sum-to-zero identifiability requires a realized basis".to_string(),
                )
            })?;
            let (_, z) = apply_sum_to_zero_constraint(dense_design_ref.view(), None)?;
            let gauge = gam_problem::Gauge::sum_to_zero(z);
            Some(gauge.block_transform(0))
        }
        TensorBSplineIdentifiability::MarginalSumToZero => {
            // `ti(...)`: drop the marginal main effects by centering every
            // margin independently, then form the tensor product of the
            // centered margins. Concretely, each margin `j` is reparameterized
            // by its own sum-to-zero null basis `Z_j` (so the constant — i.e.
            // the marginal intercept — is removed from that axis), and the
            // combined reparameterization is the Kronecker product
            // `Z = Z₀ ⊗ Z₁ ⊗ … ⊗ Z_{d-1}`. Applying `Z` to the full-tensor
            // design `B = B₀ ⊗ … ⊗ B_{d-1}` yields `B Z = (B₀ Z₀) ⊗ … ⊗
            // (B_{d-1} Z_{d-1})`, the tensor product of the centered margins,
            // which by construction contains no pure main effect.
            if marginal_designs.len() < 2 {
                crate::bail_invalid_basis!(
                    "tensor interaction (ti) identifiability requires at least 2 margins"
                );
            }
            let mut z = Array2::<f64>::eye(1);
            for (dim, marginal) in marginal_designs.iter().enumerate() {
                if marginal.ncols() < 2 {
                    crate::bail_invalid_basis!(
                        "tensor interaction (ti) margin {dim} has fewer than 2 basis functions; \
                         cannot remove its marginal main effect"
                    );
                }
                let (_, z_dim) = apply_sum_to_zero_constraint(marginal.view(), None)?;
                let gauge_dim = gam_problem::Gauge::sum_to_zero(z_dim);
                let z_dim = gauge_dim.block_transform(0);
                z = kronecker_product(&z, &z_dim);
            }
            Some(z)
        }
        TensorBSplineIdentifiability::FrozenTransform { transform } => {
            if transform.nrows() != total_cols {
                crate::bail_dim_basis!(
                    "frozen tensor identifiability transform mismatch: design has {} columns but transform has {} rows",
                    total_cols,
                    transform.nrows()
                );
            }
            Some(transform.clone())
        }
    };

    if let Some(z) = z_opt.as_ref() {
        let gauge = gam_problem::Gauge::from_block_transforms(&[z.clone()]);
        let dense = dense_design.as_mut().ok_or_else(|| {
            BasisError::InvalidInput(
                "tensor identifiability transform requires a realized basis".to_string(),
            )
        })?;
        let restricted_design = gauge.restrict_design(dense);
        *dense = restricted_design;
        candidates = candidates
            .into_iter()
            .map(|candidate| -> Result<PenaltyCandidate, BasisError> {
                let restricted = candidate
                    .matrix
                    .restricted(&gauge, "tensor identifiability restriction")?;
                // Re-normalize in the *actual* coefficient chart used by the
                // fit.  The tensor sum-to-zero transform is not norm-preserving
                // for each overlapping marginal penalty, so carrying the raw
                // marginal Frobenius scale into the restricted space changes the
                // relative amount of smoothing seen by the LAML/REML optimizer.
                // Keep the physical scale in metadata and give the optimizer
                // unit-scale constrained penalties for every tensor margin.
                let (_, c_new) = normalize_penalty_in_constrained_space(restricted.dense())?;
                let matrix = restricted.scaled(
                    1.0 / c_new,
                    "normalized tensor penalty after identifiability",
                )?;
                Ok(PenaltyCandidate {
                    matrix,
                    source: candidate.source,
                    normalization_scale: candidate.normalization_scale * c_new,
                    // Z^T S Z is no longer a Kronecker product of the original
                    // marginal factors, so the Kronecker fast path in construction.rs
                    // must not be taken. Clearing kronecker_factors forces the generic
                    // block-local eigendecomposition path, which operates on the
                    // transformed matrix and is correct.
                    kronecker_factors: None,
                    op: candidate.op.clone(),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
    }

    if realize_penalties && spec.double_penalty {
        // The null-function ridges are built in the coefficient chart the fit
        // uses, after identifiability, because the chart decides which null
        // blocks remain free (see `tensor_null_function_block_ridges`).
        for ridge in tensor_null_function_block_ridges(
            &normalized_marginal_penalties,
            &marginal_function_grams,
            z_opt.as_ref(),
        )? {
            let (_, scale) = normalize_penalty_in_constrained_space(ridge.dense())?;
            candidates.push(PenaltyCandidate {
                matrix: ridge.scaled(1.0 / scale, "normalized tensor null-function block ridge")?,
                source: PenaltySource::TensorGlobalRidge,
                normalization_scale: scale,
                kronecker_factors: None,
                op: None,
            });
        }
    }

    let filtered = filter_penalty_candidates(candidates)?;
    let identifiability_is_none =
        matches!(spec.identifiability, TensorBSplineIdentifiability::None);
    // All marginals expose a sparse representation iff each `marginal_sparse`
    // slot is `Some(...)`. Currently this is true when every marginal is a
    // free-boundary, non-periodic 1D B-spline returned as
    // `DesignMatrix::Sparse` from `build_bspline_basis_1d`. Periodic B-splines
    // and other dense-only marginals leave a `None` and trigger the fall-back
    // path. Identifiability transforms (`SumToZero`, `FrozenTransform`) make
    // the tensor design dense in general, so we also gate on that.
    let all_marginals_sparse = marginal_sparse.iter().all(Option::is_some);
    let design = if let Some(dense_design) = dense_design {
        DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(dense_design))
    } else if identifiability_is_none && all_marginals_sparse {
        // Sparse Khatri-Rao path: assemble the (n, ∏ q_j) tensor product
        // directly as a SparseColMat, preserving the ∏(degree_j+1) nonzero
        // structure per row instead of densifying to ∏ q_j columns. This is
        // mathematically identical to `tensor_product_design_from_marginals`
        // applied to the corresponding dense marginals.
        let sparse_marginals: Vec<&SparseColMat<usize, f64>> = marginal_sparse
            .iter()
            .map(|m| m.as_ref().expect("all_marginals_sparse just verified"))
            .collect();
        let sparse_design = tensor_product_design_from_sparse_marginals(&sparse_marginals)?;
        DesignMatrix::Sparse(gam_linalg::matrix::SparseDesignMatrix::new(sparse_design))
    } else {
        let marginals: Vec<Arc<Array2<f64>>> = marginal_designs
            .iter()
            .map(|m| Arc::new(m.clone()))
            .collect();
        let op = TensorProductDesignOperator::new(marginals).map_err(|e| {
            BasisError::InvalidInput(format!("TensorProductDesignOperator build failed: {e}"))
        })?;
        DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(Arc::new(op)))
    };

    Ok(BasisBuildResult {
        design,
        affine_offset: None,
        active_penalties: filtered.active,
        dropped_penalties: filtered.dropped,
        joint_null_rotation: None,
        metadata: BasisMetadata::TensorBSpline {
            feature_cols: feature_cols.to_vec(),
            knots: marginal_knots,
            degrees: marginal_degrees,
            // Prefer the per-margin effective period derived in the loop —
            // it captures both the explicit `spec.periods` route and the
            // implied period from a `PeriodicUniform` marginal knotspec.
            // Falling back to `spec.periods` when populated keeps any
            // user-supplied explicit period authoritative even if the
            // marginal knotspec carried no periodicity hint.
            periods: marginal_effective_periods,
            is_cr: marginal_is_cr_flags,
            identifiability_transform: z_opt,
        },
    })
}


pub(crate) fn tensor_product_design_from_marginals(
    marginal_designs: &[Array2<f64>],
) -> Result<Array2<f64>, BasisError> {
    if marginal_designs.is_empty() {
        crate::bail_invalid_basis!("TensorBSpline requires at least one marginal basis");
    }
    let n = marginal_designs[0].nrows();
    for (i, b) in marginal_designs.iter().enumerate().skip(1) {
        if b.nrows() != n {
            crate::bail_dim_basis!(
                "tensor marginal row mismatch at dim {i}: expected {n}, got {}",
                b.nrows()
            );
        }
    }
    let total_cols = marginal_designs.iter().try_fold(1usize, |acc, b| {
        acc.checked_mul(b.ncols())
            .ok_or_else(|| BasisError::DimensionMismatch("tensor basis too large".to_string()))
    })?;
    // Tensor-product Khatri-Rao: design[i, j] = Π_d marginal_d[i, j_d]
    // where j is the multi-index (j_1, ..., j_D) flattened. Independent
    // across rows; parallelize row chunks and fill the pre-allocated
    // contiguous Array2 in place (no Vec-flatten-collect intermediate,
    // which doubled the peak memory at large-scale N).
    use ndarray::parallel::prelude::*;
    use rayon::iter::{IntoParallelIterator, ParallelIterator};
    let mut design = Array2::<f64>::zeros((n, total_cols));
    design
        .axis_chunks_iter_mut(ndarray::Axis(0), 1024)
        .into_par_iter()
        .enumerate()
        .for_each(|(chunk_idx, mut block)| {
            let row_offset = chunk_idx * 1024;
            // Scratch buffers reused across rows in this chunk.
            let mut cur = Vec::<f64>::with_capacity(total_cols);
            let mut next = Vec::<f64>::with_capacity(total_cols);
            for (local_i, mut out_row) in block.outer_iter_mut().enumerate() {
                let i = row_offset + local_i;
                cur.clear();
                cur.push(1.0);
                for b in marginal_designs {
                    let q = b.ncols();
                    next.clear();
                    next.resize(cur.len() * q, 0.0);
                    // Hoist the row view out of the inner `col` loop so the
                    // q reads per `a_idx` reuse a single contiguous slice
                    // instead of recomputing `b[[i, col]]` strides per cell.
                    let b_row = b.row(i);
                    let b_slice = b_row
                        .as_slice()
                        .expect("Array2 row from outer_iter is contiguous");
                    for (a_idx, &aval) in cur.iter().enumerate() {
                        let off = a_idx * q;
                        let dst = &mut next[off..off + q];
                        for col in 0..q {
                            dst[col] = aval * b_slice[col];
                        }
                    }
                    std::mem::swap(&mut cur, &mut next);
                }
                // `out_row` is a row of the contiguous C-major `design`
                // Array2, so it is backed by a contiguous slice. Use a
                // bulk slice copy instead of an element-by-element write
                // loop.
                let out_slice = out_row
                    .as_slice_mut()
                    .expect("design row is contiguous in C-major Array2");
                out_slice.copy_from_slice(&cur);
            }
        });
    Ok(design)
}

/// Render a numeric factor level for an error message: an integer-valued code
/// (`1999.0`) prints as `1999`, so an unseen-level message names the level the
/// user actually wrote rather than a spurious `.0`.
fn fmt_level_value(v: f64) -> String {
    if v.is_finite() && v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

pub fn build_random_effect_block(
    data: ArrayView2<'_, f64>,
    spec: &RandomEffectTermSpec,
) -> Result<RandomEffectBlock, BasisError> {
    let n = data.nrows();
    let p = data.ncols();
    if spec.feature_col >= p {
        crate::bail_dim_basis!(
            "random-effect term '{}' feature column {} out of bounds for {} columns",
            spec.name,
            spec.feature_col,
            p
        );
    }

    let col = data.column(spec.feature_col);
    if col.iter().any(|v| !v.is_finite()) {
        crate::bail_invalid_basis!(
            "random-effect term '{}' contains non-finite group values",
            spec.name
        );
    }

    let kept_levels: Vec<u64> = if let Some(levels) = spec.frozen_levels.as_ref() {
        if levels.is_empty() {
            crate::bail_invalid_basis!(
                "random-effect term '{}' has empty frozen_levels",
                spec.name
            );
        }
        // Canonicalize a possibly-legacy frozen set: a `-0.0` group interned
        // before signed-zero canonicalization landed would otherwise never match
        // a canonicalized data row. Idempotent on already-canonical sets (#2145).
        levels
            .iter()
            .map(|&b| gam_data::canonical_level_bits(f64::from_bits(b)))
            .collect()
    } else {
        let mut seen = BTreeSet::<u64>::new();
        let mut levels = Vec::<u64>::new();
        for &v in col {
            let bits = gam_data::canonical_level_bits(v);
            if seen.insert(bits) {
                levels.push(bits);
            }
        }
        if levels.is_empty() {
            crate::bail_invalid_basis!("random-effect term '{}' has no observed levels", spec.name);
        }
        levels
    };

    let q = kept_levels.len();
    let mut level_to_col = BTreeMap::<u64, usize>::new();
    for (idx, &bits) in kept_levels.iter().enumerate() {
        if level_to_col.insert(bits, idx).is_some() {
            crate::bail_invalid_basis!(
                "random-effect term '{}' has duplicate frozen level bits {bits}",
                spec.name
            );
        }
    }
    // A FIXED categorical factor (`factor(g)` or a bare `+ g`; `lenient_unseen
    // == false`) must reject an out-of-vocabulary level rather than silently
    // encode it as an all-zero dummy row that collapses onto the factor's
    // centering point (#2137/#2102). For a *string* factor the typed schema
    // encode rejects the unseen level before we get here; a *numeric-coded*
    // `factor(year)` column, however, reaches Rust as a plain numeric column
    // with no categorical schema, so the operator that owns the frozen level
    // vocabulary is the enforcement point that closes the same gap. The block
    // keeps every level, so a level absent from the frozen set is unseen.
    // `frozen_levels` presence marks the predict/frozen context; at fit the
    // vocabulary is derived from this very data, so no row is unseen.
    let strict_unseen = !spec.lenient_unseen && spec.frozen_levels.is_some();
    let mut group_ids = Vec::with_capacity(n);
    for (row, &v) in col.iter().enumerate() {
        let bits = gam_data::canonical_level_bits(v);
        let group_id = level_to_col.get(&bits).copied();
        if strict_unseen && group_id.is_none() {
            crate::bail_invalid_basis!(
                "unseen level '{}' in fixed factor column '{}' at row {}; the factor's levels \
                 were fixed at fit time and an out-of-vocabulary level cannot be predicted \
                 (use group({}) for a random effect that tolerates held-out levels)",
                fmt_level_value(v),
                spec.name,
                row,
                spec.name
            );
        }
        group_ids.push(group_id);
    }

    Ok(RandomEffectBlock {
        name: spec.name.clone(),
        group_ids,
        num_groups: q,
        kept_levels,
    })
}


impl SmoothDesign {
}

pub struct LocalSmoothTermBuild {
    pub dim: usize,
    pub design: DesignMatrix,
    /// Fixed row-wise term contribution for an affine basis chart.
    pub affine_offset: Option<Array1<f64>>,
    pub active_penalties: Vec<ActivePenalty>,
    /// Joint-null absorption rotation for this smooth. `Some(rotation)`
    /// records `Q = [U_range | U_null]` spanning `null(Σ_k penalties[k])`,
    /// the joint null across all active penalty blocks on this smooth.
    /// `None` means the joint penalty is full-rank (joint nullity = 0) or
    /// there are no penalties. Stage-2 commit A: plumbing only — populated
    /// by commit B, applied by commit D.
    pub joint_null_rotation: Option<crate::basis::JointNullRotation>,
    pub dropped_penalties: Vec<DroppedPenaltyInfo>,
    pub metadata: BasisMetadata,
    pub linear_constraints: Option<LinearInequalityConstraints>,
    /// Coordinate lower bounds realizing a single 1-D shape atom's exact cone
    /// in this build's centred cone chart, in local coefficients (`None` for
    /// unconstrained smooths and for shapes realized as `linear_constraints`).
    pub shape_lower_bounds: Option<Array1<f64>>,
}

#[derive(Clone)]
pub(crate) struct PcaScoresMemmapDesignOperator {
    mmap: Arc<memmap2::Mmap>,
    data_offset: usize,
    nrows: usize,
    ncols: usize,
    chunk_size: usize,
}

impl PcaScoresMemmapDesignOperator {
    fn open(path: PathBuf, chunk_size: usize) -> Result<Self, BasisError> {
        let file = File::open(&path).map_err(|err| {
            BasisError::InvalidInput(format!(
                "failed to open lazy Pca .npy scores '{}': {err}",
                path.display()
            ))
        })?;
        // The .npy scores file is read-only training-cache data; this
        // module never mutates it. The error path below converts mmap
        // failure to a typed `BasisError::InvalidInput`.
        // SAFETY: `memmap2::Mmap::map` requires no concurrent writers; the
        // contract is held by this module's read-only access pattern.
        let mmap = unsafe {
            memmap2::Mmap::map(&file).map_err(|err| {
                BasisError::InvalidInput(format!(
                    "failed to memmap lazy Pca .npy scores '{}': {err}",
                    path.display()
                ))
            })?
        };
        let (data_offset, nrows, ncols) = parse_f64_2d_npy_header(&mmap, &path)?;
        let expected = data_offset
            .checked_add(nrows.saturating_mul(ncols).saturating_mul(8))
            .ok_or_else(|| {
                BasisError::InvalidInput(format!(
                    "lazy Pca .npy scores '{}' shape is too large",
                    path.display()
                ))
            })?;
        if mmap.len() < expected {
            crate::bail_invalid_basis!(
                "lazy Pca .npy scores '{}' is truncated: header expects {} bytes, file has {}",
                path.display(),
                expected,
                mmap.len()
            );
        }
        Ok(Self {
            mmap: Arc::new(mmap),
            data_offset,
            nrows,
            ncols,
            chunk_size: chunk_size.max(1),
        })
    }

    fn value(&self, row: usize, col: usize) -> f64 {
        let offset = self.data_offset + (row * self.ncols + col) * 8;
        let mut bytes = [0_u8; 8];
        bytes.copy_from_slice(&self.mmap[offset..offset + 8]);
        f64::from_le_bytes(bytes)
    }

    fn chunk_rows(&self) -> usize {
        self.chunk_size.min(self.nrows.max(1))
    }
}

impl LinearOperator for PcaScoresMemmapDesignOperator {
    fn nrows(&self) -> usize {
        self.nrows
    }

    fn ncols(&self) -> usize {
        self.ncols
    }

    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        assert_eq!(
            vector.len(),
            self.ncols,
            "lazy Pca apply vector length mismatch"
        );
        let mut out = Array1::<f64>::zeros(self.nrows);
        for start in (0..self.nrows).step_by(self.chunk_rows()) {
            let end = (start + self.chunk_rows()).min(self.nrows);
            for row in start..end {
                let mut acc = 0.0;
                for col in 0..self.ncols {
                    acc += self.value(row, col) * vector[col];
                }
                out[row] = acc;
            }
        }
        out
    }

    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        assert_eq!(
            vector.len(),
            self.nrows,
            "lazy Pca apply_transpose vector length mismatch"
        );
        let mut out = Array1::<f64>::zeros(self.ncols);
        for start in (0..self.nrows).step_by(self.chunk_rows()) {
            let end = (start + self.chunk_rows()).min(self.nrows);
            for row in start..end {
                let scale = vector[row];
                if scale == 0.0 {
                    continue;
                }
                for col in 0..self.ncols {
                    out[col] += scale * self.value(row, col);
                }
            }
        }
        out
    }

    fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String> {
        if weights.len() != self.nrows {
            return Err(format!(
                "lazy Pca diag_xtw_x weight length mismatch: weights={}, nrows={}",
                weights.len(),
                self.nrows
            ));
        }
        FiniteSignedWeightsView::try_from_array(weights)
            .map_err(|reason| format!("lazy Pca diag_xtw_x: {reason}"))?;
        let mut gram = Array2::<f64>::zeros((self.ncols, self.ncols));
        for start in (0..self.nrows).step_by(self.chunk_rows()) {
            let end = (start + self.chunk_rows()).min(self.nrows);
            for row in start..end {
                let w = weights[row];
                if w == 0.0 {
                    continue;
                }
                for a in 0..self.ncols {
                    let xa = self.value(row, a);
                    if xa == 0.0 {
                        continue;
                    }
                    for b in a..self.ncols {
                        gram[[a, b]] += w * xa * self.value(row, b);
                    }
                }
            }
        }
        for a in 0..self.ncols {
            for b in 0..a {
                gram[[a, b]] = gram[[b, a]];
            }
        }
        Ok(gram)
    }

    fn apply_weighted_normal(
        &self,
        weights: FiniteSignedWeightsView<'_>,
        vector: &Array1<f64>,
        penalty: Option<&Array2<f64>>,
        ridge: f64,
    ) -> Array1<f64> {
        assert_eq!(
            weights.len(),
            self.nrows,
            "lazy Pca weighted-normal weight mismatch"
        );
        assert_eq!(
            vector.len(),
            self.ncols,
            "lazy Pca weighted-normal vector mismatch"
        );
        let weights = weights.view();
        let mut out = Array1::<f64>::zeros(self.ncols);
        for start in (0..self.nrows).step_by(self.chunk_rows()) {
            let end = (start + self.chunk_rows()).min(self.nrows);
            for row in start..end {
                let w = weights[row];
                if w == 0.0 {
                    continue;
                }
                let mut row_dot = 0.0;
                for col in 0..self.ncols {
                    row_dot += self.value(row, col) * vector[col];
                }
                if row_dot == 0.0 {
                    continue;
                }
                let scaled = w * row_dot;
                for col in 0..self.ncols {
                    out[col] += scaled * self.value(row, col);
                }
            }
        }
        if let Some(pen) = penalty {
            out += &pen.dot(vector);
        }
        if ridge > 0.0 {
            out += &vector.mapv(|x| ridge * x);
        }
        out
    }
}

impl DenseDesignOperator for PcaScoresMemmapDesignOperator {
    fn compute_xtwy(&self, weights: &Array1<f64>, y: &Array1<f64>) -> Result<Array1<f64>, String> {
        if weights.len() != self.nrows || y.len() != self.nrows {
            return Err(format!(
                "lazy Pca compute_xtwy dimension mismatch: weights={}, y={}, nrows={}",
                weights.len(),
                y.len(),
                self.nrows
            ));
        }
        FiniteSignedWeightsView::try_from_array(weights)
            .map_err(|reason| format!("lazy Pca compute_xtwy: {reason}"))?;
        let mut out = Array1::<f64>::zeros(self.ncols);
        for start in (0..self.nrows).step_by(self.chunk_rows()) {
            let end = (start + self.chunk_rows()).min(self.nrows);
            for row in start..end {
                let scale = weights[row] * y[row];
                if scale == 0.0 {
                    continue;
                }
                for col in 0..self.ncols {
                    out[col] += scale * self.value(row, col);
                }
            }
        }
        Ok(out)
    }

    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        if rows.end > self.nrows || rows.start > rows.end {
            return Err(MatrixMaterializationError::MissingRowChunk {
                context: "lazy Pca row range out of bounds",
            });
        }
        if out.nrows() != rows.end - rows.start || out.ncols() != self.ncols {
            return Err(MatrixMaterializationError::MissingRowChunk {
                context: "lazy Pca row_chunk_into shape mismatch",
            });
        }
        for (local, row) in (rows.start..rows.end).enumerate() {
            for col in 0..self.ncols {
                out[[local, col]] = self.value(row, col);
            }
        }
        Ok(())
    }

    fn to_dense(&self) -> Array2<f64> {
        let mut out = Array2::<f64>::zeros((self.nrows, self.ncols));
        self.row_chunk_into(0..self.nrows, out.view_mut())
            .expect("lazy Pca full materialization failed");
        out
    }
}

pub(crate) fn parse_f64_2d_npy_header(
    bytes: &[u8],
    path: &PathBuf,
) -> Result<(usize, usize, usize), BasisError> {
    let mut reader = std::io::Cursor::new(bytes);
    let header = npyz::NpyHeader::from_reader(&mut reader).map_err(|err| {
        BasisError::InvalidInput(format!(
            "lazy Pca scores '{}' has an invalid .npy header: {err}",
            path.display()
        ))
    })?;
    let is_little_endian_f64 = matches!(
        header.dtype(),
        npyz::DType::Plain(ref dtype)
            if dtype.type_char() == npyz::TypeChar::Float
                && dtype.size_field() == 8
                && dtype.endianness() == npyz::Endianness::Little
    );
    if !is_little_endian_f64 {
        crate::bail_invalid_basis!(
            "lazy Pca scores '{}' must be scalar little-endian float64 .npy, got {}",
            path.display(),
            header.dtype().descr()
        );
    }
    if header.order() != npyz::Order::C {
        crate::bail_invalid_basis!(
            "lazy Pca scores '{}' must be C-contiguous, not Fortran-ordered",
            path.display()
        );
    }
    if header.shape().len() != 2 {
        crate::bail_invalid_basis!(
            "lazy Pca scores '{}' must have shape (N, K), got {:?}",
            path.display(),
            header.shape()
        );
    }
    let nrows = usize::try_from(header.shape()[0]).map_err(|_| {
        BasisError::InvalidInput(format!(
            "lazy Pca scores '{}' row count {} exceeds this platform's address space",
            path.display(),
            header.shape()[0]
        ))
    })?;
    let ncols = usize::try_from(header.shape()[1]).map_err(|_| {
        BasisError::InvalidInput(format!(
            "lazy Pca scores '{}' column count {} exceeds this platform's address space",
            path.display(),
            header.shape()[1]
        ))
    })?;
    let data_offset = usize::try_from(reader.position()).map_err(|_| {
        BasisError::InvalidInput(format!(
            "lazy Pca scores '{}' header offset exceeds this platform's address space",
            path.display()
        ))
    })?;
    Ok((data_offset, nrows, ncols))
}

pub(crate) fn pca_center_mean(x: ArrayView2<'_, f64>) -> Result<Array1<f64>, BasisError> {
    if x.nrows() == 0 {
        crate::bail_invalid_basis!("Pca basis requires at least one row to compute center mean");
    }
    let mut mean = Array1::<f64>::zeros(x.ncols());
    for row in x.rows() {
        mean += &row;
    }
    mean.mapv_inplace(|v| v / x.nrows() as f64);
    Ok(mean)
}

/// Build the empirical final-function mass penalty from the raw score Gram.
///
/// For the realized PCA score design `Z`, the quadratic form is
///
/// `beta^T S beta = mean_i((Z beta)_i^2)`.
///
/// The REML smoothing coordinate multiplying this penalty learns the shrinkage
/// strength, so the penalty carries no scale of its own.  In particular, this
/// is not an identity ridge on whichever coefficient chart happened to encode
/// the score columns.
fn pca_function_mass_penalty(
    mut raw_score_gram: Array2<f64>,
    n_rows: usize,
) -> Result<Array2<f64>, BasisError> {
    use gam_linalg::faer_ndarray::FaerEigh;

    let k = raw_score_gram.ncols();
    if raw_score_gram.nrows() != k {
        crate::bail_dim_basis!(
            "Pca score Gram must be square, got {}x{}",
            raw_score_gram.nrows(),
            k
        );
    }
    if n_rows == 0 {
        crate::bail_invalid_basis!("Pca basis requires at least one score row");
    }
    if k == 0 {
        crate::bail_invalid_basis!("Pca basis requires at least one score column");
    }
    if k > n_rows {
        crate::bail_invalid_basis!(
            "Pca score design is rank deficient: {} score columns cannot have full column rank with only {} rows; remove redundant components",
            k,
            n_rows
        );
    }
    if raw_score_gram.iter().any(|value| !value.is_finite()) {
        crate::bail_invalid_basis!("Pca score design produced a non-finite function Gram");
    }

    // Rank of the realized score design, read off the Gram's spectrum against
    // the Gram's own resolution. `G = ZᵀZ` is accumulated over `n_rows` rows,
    // each entry product rounding at most twice (the streamed operator forms
    // `x·w·x`), so its formation error is bounded in spectral norm by
    // `γ_{n+1}·tr G` ([`gam_linalg::roundoff::weighted_gram_assembly_band`]);
    // the eigensolver adds its own `k·ε·λ_max`. An eigenvalue inside that band
    // is not resolved from zero: an exactly dependent score column lands there.
    //
    // The pivot magnitudes of a column-pivoted QR run on the Gram's eigen square
    // root cannot make this call. Squaring floors a true zero singular value at
    // the Gram's rounding, `≈ ε·σ_max²`, and the square root resurrects it as a
    // pivot of order `√ε·σ_max`, far above that QR's backward-error band `γ_K·‖R̂‖_F`, so a
    // duplicated component would pass as full rank whenever its computed
    // eigenvalue rounded positive.
    let (eigenvalues, _) = FaerEigh::eigh(&raw_score_gram, faer::Side::Lower)
        .map_err(BasisError::LinalgError)?;
    let eigenvalues = eigenvalues.to_vec();
    let trace: f64 = raw_score_gram.diag().iter().sum();
    let formation_band = gam_linalg::roundoff::weighted_gram_assembly_band(n_rows, 2, trace);
    let rank = gam_linalg::roundoff::resolved_eigenvalue_count(&eigenvalues, formation_band);
    if rank != k {
        // Name the columns the pivoted order places last: the pivot sequence
        // depends only on the column geometry, never on a rank cutoff.
        let pivoted =
            gam_linalg::faer_ndarray::rrqr_from_gram_with_permutation(&raw_score_gram, n_rows)
                .map_err(BasisError::LinalgError)?;
        let redundant_columns = &pivoted.column_permutation[rank..];
        crate::bail_invalid_basis!(
            "Pca score design is rank deficient: rank {} < {} (score Gram eigenvalues at or below the resolution band {:.6e}); redundant score columns {:?}; remove zero or dependent components instead of stabilizing them with a coefficient ridge",
            rank,
            k,
            gam_linalg::roundoff::resolved_eigenvalue_band(&eigenvalues, formation_band),
            redundant_columns
        );
    }

    raw_score_gram.mapv_inplace(|value| value / n_rows as f64);
    Ok(raw_score_gram)
}

pub fn build_pca_smooth_basis(
    data: ArrayView2<'_, f64>,
    feature_cols: &[usize],
    basis_matrix: &Array2<f64>,
    centered: bool,
    center_mean: Option<&Array1<f64>>,
    pca_basis_path: Option<&PathBuf>,
    chunk_size: usize,
) -> Result<BasisBuildResult, BasisError> {
    if data.nrows() == 0 {
        crate::bail_invalid_basis!("Pca basis requires at least one data row");
    }

    if let Some(path) = pca_basis_path {
        let op = PcaScoresMemmapDesignOperator::open(path.clone(), chunk_size)?;
        if op.nrows != data.nrows() {
            crate::bail_dim_basis!(
                "lazy Pca scores row mismatch: .npy has {}, data has {}",
                op.nrows,
                data.nrows()
            );
        }
        // The out-of-core scores are already the realized final-function
        // design. Stream Z^T Z without materializing its n-by-k rows.
        let raw_score_gram = op
            .diag_xtw_x(&Array1::<f64>::ones(op.nrows))
            .map_err(|err| {
                BasisError::InvalidInput(format!(
                    "lazy Pca function-mass Gram construction failed: {err}"
                ))
            })?;
        let penalty = pca_function_mass_penalty(raw_score_gram, op.nrows)?;
        let filtered = filter_penalty_candidates(vec![PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                penalty,
                "lazy PCA function-mass penalty",
            )?,
            source: PenaltySource::OperatorMass,
            normalization_scale: 1.0,
            kronecker_factors: None,
            op: None,
        }])?;
        return Ok(BasisBuildResult {
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(Arc::new(op))),
            affine_offset: None,
            active_penalties: filtered.active,
            dropped_penalties: filtered.dropped,
            joint_null_rotation: None,
            metadata: BasisMetadata::Pca {
                feature_cols: feature_cols.to_vec(),
                basis_matrix: basis_matrix.clone(),
                centered,
                center_mean: center_mean.cloned(),
                pca_basis_path: Some(path.clone()),
                chunk_size: chunk_size.max(1),
            },
        });
    }
    if basis_matrix.nrows() != feature_cols.len() {
        crate::bail_dim_basis!(
            "Pca basis row mismatch: basis rows={}, feature columns={}",
            basis_matrix.nrows(),
            feature_cols.len()
        );
    }
    let mut x = select_columns(data, feature_cols)?;
    let mean = if centered {
        match center_mean {
            Some(mean) => mean.clone(),
            None => pca_center_mean(x.view())?,
        }
    } else {
        Array1::<f64>::zeros(feature_cols.len())
    };
    if centered {
        for mut row in x.rows_mut() {
            row -= &mean;
        }
    }
    let design = fast_ab(&x, basis_matrix);
    let raw_score_gram = gam_linalg::faer_ndarray::fast_ata(&design);
    let penalty = pca_function_mass_penalty(raw_score_gram, design.nrows())?;
    let filtered = filter_penalty_candidates(vec![PenaltyCandidate {
        matrix: ConstructiveQuadratic::try_from_dense_psd(penalty, "PCA function-mass penalty")?,
        source: PenaltySource::OperatorMass,
        normalization_scale: 1.0,
        kronecker_factors: None,
        op: None,
    }])?;
    Ok(BasisBuildResult {
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(design)),
        affine_offset: None,
        active_penalties: filtered.active,
        dropped_penalties: filtered.dropped,
        joint_null_rotation: None,
        metadata: BasisMetadata::Pca {
            feature_cols: feature_cols.to_vec(),
            basis_matrix: basis_matrix.clone(),
            centered,
            center_mean: centered.then_some(mean),
            pca_basis_path: None,
            chunk_size: chunk_size.max(1),
        },
    })
}


/// A factor-level `by=` wrapper owns the model-space centering of its inner
/// smooth: it gates the raw/structurally-constrained basis to the level rows
/// and then centers that gated block exactly once against the level indicator
/// (`build_parametric_constraint_block_for_term` in `design_construction`).
/// Leaving the inner B-spline's default pooled weighted-sum-to-zero active here
/// would impose two generically-independent constraints — the pooled column
/// moment `m = Σ_h m_h` and the per-level moment `m_g` — so a raw `k`-column
/// basis collapses to `k-2` columns per level instead of `k-1`, deleting one
/// genuine nonconstant spline direction *before REML runs* (#1427). The group
/// main effect carries only the constant, so it cannot restore that direction.
///
/// Only the *default model-space* centering is deferred. Explicit structural or
/// frozen transforms (`RemoveLinearTrend`, `OrthogonalToDesignColumns`,
/// `FrozenTransform`, `None`) are user/structural choices and are preserved
/// verbatim.
pub(crate) fn defer_inner_model_centering_to_factor_level_wrapper(basis: &mut SmoothBasisSpec) {
    if let SmoothBasisSpec::BSpline1D { spec, .. } = basis
        && matches!(
            spec.identifiability,
            BSplineIdentifiability::WeightedSumToZero { .. }
        )
    {
        spec.identifiability = BSplineIdentifiability::None;
    }
}

/// Whether a B-spline smooth (1-D or tensor) carries its default model-space
/// centring, the gauge that removes the constant so the smooth cannot compete
/// with a global intercept. Other bases report `false`: they keep their own
/// gauge and never count as spanning the constant (see [`ModelLevel`]).
pub(crate) fn bspline_smooth_is_default_centred(basis: &SmoothBasisSpec) -> bool {
    match basis {
        SmoothBasisSpec::BSpline1D { spec, .. } => matches!(
            spec.identifiability,
            BSplineIdentifiability::WeightedSumToZero { .. }
        ),
        SmoothBasisSpec::TensorBSpline { spec, .. } => {
            matches!(spec.identifiability, TensorBSplineIdentifiability::SumToZero)
        }
        _ => false,
    }
}

/// Whether a B-spline smooth (1-D or tensor) keeps the constant in its span
/// because its gauge is explicitly unconstrained.
pub(crate) fn bspline_smooth_spans_constant(basis: &SmoothBasisSpec) -> bool {
    match basis {
        SmoothBasisSpec::BSpline1D { spec, .. } => {
            matches!(spec.identifiability, BSplineIdentifiability::None)
        }
        SmoothBasisSpec::TensorBSpline { spec, .. } => {
            matches!(spec.identifiability, TensorBSplineIdentifiability::None)
        }
        _ => false,
    }
}

/// A continuous `by=` smooth is a varying coefficient `f(x)·z`. Its constant
/// direction is `z` itself, not the intercept, so the model-space sum-to-zero
/// centring the inner smooth would otherwise apply removes a genuine
/// direction — the coefficient's average — and forces it into a separate,
/// unpenalised `z` main effect. Keeping the constant in the penalised block
/// makes `f` one surface under two REML ridges: the wiggliness ridge decides
/// how much the coefficient bends with `x`, and the null-space ridge (on its
/// constant and linear parts) decides whether it exists at all, so a
/// by-variable that carries nothing collapses to `f ≡ 0`. Only the default
/// model-space centring is released; explicit structural or frozen choices
/// are kept, exactly as for the factor-level wrapper.
///
/// The rule is about the varying coefficient, not the basis, so it covers
/// every B-spline inner whose default gauge deletes the constant in the inner
/// build itself. For `te(...)` that is the full-tensor sum-to-zero `Z`
/// (`Σ_i f(x_i) = 0`), which would leave `z·c` unrepresentable (#4191). A
/// `ti(...)` inner keeps its per-margin centring, which is its structure
/// (no main effects), not an intercept gauge.
pub(crate) fn keep_constant_in_numeric_by_smooth(basis: &mut SmoothBasisSpec) {
    match basis {
        SmoothBasisSpec::TensorBSpline { spec, .. }
            if matches!(spec.identifiability, TensorBSplineIdentifiability::SumToZero) =>
        {
            spec.identifiability = TensorBSplineIdentifiability::None;
        }
        _ => defer_inner_model_centering_to_factor_level_wrapper(basis),
    }
}

pub(crate) fn apply_by_variable_to_local_build(
    mut built: LocalSmoothTermBuild,
    data: ArrayView2<'_, f64>,
    by_col: usize,
    by: &ByVariableSpec,
    term_name: &str,
) -> Result<LocalSmoothTermBuild, BasisError> {
    if by_col >= data.ncols() {
        crate::bail_dim_basis!(
            "by-variable smooth term '{term_name}' references column {by_col}, but data has {} columns",
            data.ncols()
        );
    }
    let weights = match by {
        ByVariableSpec::Numeric => data.column(by_col).to_owned(),
        ByVariableSpec::Level { value_bits, .. } => {
            let value_bits = gam_data::canonical_level_bits(f64::from_bits(*value_bits));
            data.column(by_col).mapv(|value| {
                if gam_data::canonical_level_bits(value) == value_bits {
                    1.0
                } else {
                    0.0
                }
            })
        }
    };
    if weights.iter().any(|value| !value.is_finite()) {
        crate::bail_invalid_basis!(
            "by-variable smooth term '{term_name}' has non-finite by-column values"
        );
    }

    let mut dense = built
        .design
        .try_to_dense_by_chunks("by-variable smooth row gating")
        .map_err(BasisError::InvalidInput)?;
    for (mut row, &weight) in dense.rows_mut().into_iter().zip(weights.iter()) {
        row.mapv_inplace(|value| value * weight);
    }
    if let Some(offset) = built.affine_offset.as_mut() {
        if offset.len() != weights.len() {
            crate::bail_dim_basis!(
                "by-variable smooth term '{term_name}' affine offset has {} rows but the by-variable has {}",
                offset.len(),
                weights.len()
            );
        }
        *offset *= &weights;
    }
    built.design = DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(dense));
    Ok(built)
}

/// Build the local smooth term for a `BySmooth` spec, which unifies numeric-by
/// and factor-by modulation into a single `SmoothTermSpec`.
///
/// For a **numeric** by-variable the inner smooth is built once and every row
/// is multiplied by the by-column value (identical to `ByVariable::Numeric`).
///
/// For a **factor** by-variable the inner smooth is built once and gated per
/// level into side-by-side column blocks, producing a `n × (L * p)` design
/// matrix.  The penalties are block-diagonalised (one copy of the inner penalty
/// per level) exactly as `build_factor_smooth` does for `bs="fs"/"sz"`.
pub(crate) fn build_by_smooth_local(
    data: ArrayView2<'_, f64>,
    term: &SmoothTermSpec,
    smooth: &SmoothBasisSpec,
    by_kind: &ByVarKind,
    workspace: &mut crate::basis::BasisWorkspace,
) -> Result<LocalSmoothTermBuild, BasisError> {
    // A numeric by-variable only rescales the inner rows, so its inner build
    // decides this term's joint-null rotation and carries the term's frozen
    // rotation decision (#3001). A factor by-variable derives its rotation on
    // the level-gated block below, whose chart the inner build does not share.
    let (inner_rotation, inner_residualization) = match by_kind {
        ByVarKind::Numeric { .. } => (
            term.joint_null_rotation.clone(),
            term.frozen_parametric_residualization.clone(),
        ),
        ByVarKind::Factor { .. } => (None, None),
    };
    let inner_term = SmoothTermSpec {
        frozen_parametric_residualization: inner_residualization,
        name: term.name.clone(),
        basis: (*smooth).clone(),
        shape: term.shape.clone(),
        joint_null_rotation: inner_rotation,
    };
    let inner = build_single_local_smooth_term(data, &inner_term, workspace)?;

    match by_kind {
        ByVarKind::Numeric { feature_col } => {
            let inner_meta = inner.metadata.clone();
            let mut built = apply_by_variable_to_local_build(
                inner,
                data,
                *feature_col,
                &ByVariableSpec::Numeric,
                &term.name,
            )?;
            built.metadata = BasisMetadata::BySmooth {
                inner: Box::new(inner_meta),
                by_col: *feature_col,
                levels: None,
                ordered: false,
            };
            Ok(built)
        }
        ByVarKind::Factor {
            feature_col,
            frozen_levels,
            ordered,
        } => {
            // Collect factor levels: prefer the frozen set (replay path), else
            // scan the data column (first-fit path).
            let level_bits: Vec<u64> = if let Some(fl) = frozen_levels {
                fl.iter()
                    .map(|&b| gam_data::canonical_level_bits(f64::from_bits(b)))
                    .collect()
            } else {
                let col = data.column(*feature_col);
                let mut seen = BTreeSet::<u64>::new();
                for &v in col.iter() {
                    if v.is_finite() {
                        seen.insert(gam_data::canonical_level_bits(v));
                    }
                }
                seen.into_iter().collect()
            };
            let n_levels = level_bits.len();
            if n_levels == 0 {
                crate::bail_invalid_basis!(
                    "by-factor smooth term '{}': factor column {} has no observed levels",
                    term.name,
                    feature_col
                );
            }
            let p = inner.dim;
            let q = n_levels * p;
            let n = data.nrows();
            let (level_lower_bounds, level_linear_constraints) =
                replicate_shape_constraints_over_levels(
                    inner.shape_lower_bounds.as_ref(),
                    inner.linear_constraints.as_ref(),
                    p,
                    n_levels,
                );

            let inner_dense = inner
                .design
                .try_to_dense_by_chunks("by-factor smooth design gating")
                .map_err(BasisError::InvalidInput)?;

            // Gate each level into its own p-wide column block.
            let mut combined = Array2::<f64>::zeros((n, q));
            for (lvl_idx, &bits) in level_bits.iter().enumerate() {
                let col_start = lvl_idx * p;
                for row in 0..n {
                    if gam_data::canonical_level_bits(data[[row, *feature_col]]) == bits {
                        combined
                            .slice_mut(s![row, col_start..col_start + p])
                            .assign(&inner_dense.row(row));
                    }
                }
            }

            // Build per-level INDEPENDENT penalties (#1427): one copy of each
            // inner penalty per level, but each confined to that single level's
            // diagonal block, so every (level, inner-penalty) pair is its OWN
            // smoothing-parameter coordinate. `s(x, by=g)` selects the per-group
            // curve wiggliness independently — the design is block-diagonal and
            // block-separable, so a correct REML must reproduce gamfit's own
            // independent per-group fits. Tiling a single inner penalty across
            // every level (as the `bs="fs"` shared-λ random-effect construction
            // does) collapses all groups onto ONE λ, which cannot match uneven
            // per-level smoothness and degrades as data grows (under-recovery up
            // to ~16× at n=2000). Emit `n_levels * n_penalties` blocks instead.
            let inner_meta = inner.metadata.clone();
            let n_penalties = inner.active_penalties.len();
            let n_blocks = n_penalties.saturating_mul(n_levels);
            let mut candidates = Vec::<PenaltyCandidate>::with_capacity(n_blocks);
            for base_penalty in &inner.active_penalties {
                for lvl in 0..n_levels {
                    let off = lvl * p;
                    let mut s_big = Array2::<f64>::zeros((q, q));
                    s_big
                        .slice_mut(s![off..off + p, off..off + p])
                        .assign(&base_penalty.matrix);
                    let (s_big, scale) = normalize_penalty_in_constrained_space(&s_big)?;
                    candidates.push(PenaltyCandidate {
                        matrix: ConstructiveQuadratic::try_from_dense_psd(
                            s_big,
                            "factor-smooth replicated penalty",
                        )?,
                        source: base_penalty.info.source.clone(),
                        normalization_scale: base_penalty.info.normalization_scale * scale,
                        kronecker_factors: None,
                        op: None,
                    });
                }
            }

            // Re-analyze the completed q×q blocks in their actual coefficient
            // space. Copying the p×p marginal nullity understated every block's
            // null space by `(n_levels-1)·p`, while leaving its null basis and
            // joint-null rotation absent. The canonical filter authors matrix,
            // rank, nullity, null basis, and metadata together.
            let filtered = crate::basis::filter_penalty_candidates(candidates)?;
            // A frozen parametric residualization is the fit's whole
            // collection-chart decision, `Q` included (#3001).
            let joint_null_rotation = match term.joint_null_rotation.clone() {
                Some(persisted) => Some(persisted),
                None if term.frozen_parametric_residualization.is_some() => None,
                None => crate::basis::compute_joint_null_rotation(&filtered.active)?,
            };
            let mut dropped_penalties = inner.dropped_penalties;
            dropped_penalties.extend(filtered.dropped);

            Ok(LocalSmoothTermBuild {
                dim: q,
                design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(combined)),
                // Exactly one factor block is active on every row. Each block
                // represents the same anchored marginal, so its fixed lift is
                // the inner lift once, not once per level.
                affine_offset: inner.affine_offset,
                active_penalties: filtered.active,
                joint_null_rotation,
                dropped_penalties,
                metadata: BasisMetadata::BySmooth {
                    inner: Box::new(inner_meta),
                    by_col: *feature_col,
                    levels: Some(level_bits),
                    ordered: *ordered,
                },
                // Every level's curve carries the inner term's full shape
                // realization on its own coefficient block.
                linear_constraints: level_linear_constraints,
                shape_lower_bounds: level_lower_bounds,
            })
        }
    }
}

pub(crate) fn ensure_by_variable_specs_match(
    kind: &BySmoothKind,
    by: &ByVariableSpec,
    term_name: &str,
) -> Result<(), BasisError> {
    match (kind, by) {
        (BySmoothKind::Numeric, ByVariableSpec::Numeric) => Ok(()),
        (BySmoothKind::Level { level_bits }, ByVariableSpec::Level { value_bits, .. })
            if level_bits == value_bits =>
        {
            Ok(())
        }
        _ => Err(BasisError::InvalidInput(format!(
            "by-variable smooth term '{term_name}' has inconsistent by-variable specifications"
        ))),
    }
}

/// Function Gram `G = ∫ b bᵀ` and slope energy `D₁ = ∫ b' b'ᵀ` of a factor-smooth
/// marginal, in the coefficient chart of its design (`b = Tᵀ b_raw` when the
/// marginal carries an identifiability transform `T`).
///
/// Both integrate over the marginal's own modeling interval (one period for a
/// periodic marginal). The slope energy is returned as a thunk because only a
/// null space of more than one dimension needs it.
fn factor_smooth_marginal_function_metrics<'a>(
    metadata: &'a BasisMetadata,
    fallback_degree: Option<usize>,
    width: usize,
    term_name: &'a str,
) -> Result<
    (
        Array2<f64>,
        impl FnOnce() -> Result<Array2<f64>, BasisError> + 'a,
    ),
    BasisError,
> {
    enum Marginal<'m> {
        Open(&'m Array1<f64>, usize),
        Periodic(f64, f64, usize, usize),
        Cubic(&'m Array1<f64>),
    }
    let (marginal, transform) = match metadata {
        BasisMetadata::BSpline1D {
            knots,
            identifiability_transform,
            periodic,
            degree,
            ..
        } => {
            let Some(degree) = degree.or(fallback_degree) else {
                crate::bail_invalid_basis!(
                    "factor smooth term '{}': the B-spline marginal records no degree",
                    term_name
                );
            };
            let marginal = match periodic {
                Some((start, period, num_basis)) => {
                    Marginal::Periodic(*start, *period, degree, *num_basis)
                }
                None => Marginal::Open(knots, degree),
            };
            (marginal, identifiability_transform.as_ref())
        }
        BasisMetadata::CubicRegression1D {
            knots,
            identifiability_transform,
        } => (Marginal::Cubic(knots), identifiability_transform.as_ref()),
        _ => {
            crate::bail_invalid_basis!(
                "factor smooth term '{}' needs the function metric of its marginal to split the \
                 null space into function components, but the marginal is neither a B-spline \
                 nor a cubic regression spline",
                term_name
            );
        }
    };
    let to_chart = move |raw: Array2<f64>| -> Result<Array2<f64>, BasisError> {
        let chart = match transform {
            Some(t) => t.t().dot(&raw).dot(t),
            None => raw,
        };
        if chart.dim() != (width, width) {
            crate::bail_dim_basis!(
                "factor smooth term '{}': marginal function metric is {:?} but the marginal has {} columns",
                term_name,
                chart.dim(),
                width
            );
        }
        Ok(chart)
    };
    let gram = match &marginal {
        Marginal::Open(knots, degree) => crate::basis::bspline_function_gram(knots, *degree)?,
        Marginal::Periodic(start, period, degree, num_basis) => {
            crate::basis::periodic_bspline_function_gram(*start, start + period, *degree, *num_basis)?
        }
        Marginal::Cubic(knots) => crate::basis::cubic_regression_function_gram(knots)?,
    };
    let gram = to_chart(gram)?;
    let slope_energy = move || {
        let raw = match marginal {
            Marginal::Open(knots, degree) => {
                crate::basis::bspline_derivative_penalty_matrix(knots.view(), degree, 1)?
            }
            Marginal::Periodic(_, period, degree, num_basis) => {
                crate::basis::cyclic_bspline_derivative_penalty_matrix(degree, num_basis, period, 1)?
            }
            Marginal::Cubic(knots) => crate::basis::cubic_regression_slope_energy(knots)?,
        };
        to_chart(raw)
    };
    Ok((gram, slope_energy))
}

/// Per-level penalties `GΦ_gΦ_gᵀG` of the marginal null components (see
/// [`crate::basis::null_function_mass_components`]).
fn factor_smooth_null_component_penalties(
    marginal_penalty: &Array2<f64>,
    metadata: &BasisMetadata,
    fallback_degree: Option<usize>,
    term_name: &str,
) -> Result<Vec<Array2<f64>>, BasisError> {
    let width = marginal_penalty.nrows();
    let (gram, slope_energy) =
        factor_smooth_marginal_function_metrics(metadata, fallback_degree, width, term_name)?;
    let components = crate::basis::null_function_mass_components(
        marginal_penalty,
        &gram,
        slope_energy,
        "factor-smooth null components",
    )?;
    Ok(components
        .iter()
        .map(|factor| factor.t().dot(factor))
        .collect())
}

/// Build a factor-smooth interaction basis (`bs="fs"`/`"sz"`/`"re"`).
///
/// A factor smooth replicates a shared marginal smooth in the continuous
/// covariate(s) once per level of a grouping factor, coupling all level blocks
/// through a *single* set of smoothing parameters (one per marginal penalty).
/// This is mgcv's `smooth.construct.fs.smooth.spec` realization and the
/// random-effect interpretation of a smooth: the per-level deviations are an
/// exchangeable family whose joint wiggliness/shrinkage is governed by the
/// shared λ, so the construction scales to many levels with a fixed parameter
/// count.
///
/// Flavours:
/// * `Fs` — full random factor-smooth. The marginal carries its wiggliness
///   penalty *and* a null-space ridge (double penalty), so the replicated
///   design is a proper full-rank random effect: each level's curve is shrunk
///   toward zero (intercept + linear trend included), recovering the mgcv
///   `bs="fs"` penalty structure `I_L ⊗ S_j` for every marginal penalty `S_j`.
/// * `Sz` — sum-to-zero factor smooth. Delegates to the existing
///   [`SmoothBasisSpec::FactorSumToZero`] construction (`L-1` deviation blocks,
///   coefficient-wise zero sum across levels).
/// * `Re` — pure random effect / random slope (`bs="re"`). A degree-1 marginal
///   gives the per-level `[1, x]` span; the penalty is the identity over each
///   level block (iid Gaussian coefficients), matching mgcv's `bs="re"` ridge.
///
/// The grouping levels are resolved once at fit time (sorted unique bit
/// patterns of the factor column) and frozen into the returned metadata so the
/// predict-time rebuild evaluates every row against its own level's block.
pub(crate) fn build_factor_smooth(
    data: ArrayView2<'_, f64>,
    spec: &FactorSmoothSpec,
    term_name: &str,
    workspace: &mut crate::basis::BasisWorkspace,
) -> Result<LocalSmoothTermBuild, BasisError> {
    if spec.continuous_cols.len() != 1 {
        crate::bail_invalid_basis!(
            "factor smooth term '{}' currently supports exactly one continuous covariate; found {}",
            term_name,
            spec.continuous_cols.len()
        );
    }
    let feature_col = spec.continuous_cols[0];
    let group_col = spec.group_col;
    if feature_col >= data.ncols() || group_col >= data.ncols() {
        crate::bail_dim_basis!(
            "factor smooth term '{}' references columns ({}, {}) out of bounds for {} columns",
            term_name,
            feature_col,
            group_col,
            data.ncols()
        );
    }

    // `Sz` is exactly the existing sum-to-zero factor smooth: reuse it verbatim
    // so there is a single source of truth for the zero-sum construction.
    if matches!(spec.flavour, FactorSmoothFlavour::Sz) {
        let levels = resolve_factor_smooth_levels(data, group_col, spec, term_name)?;
        let inner = SmoothBasisSpec::BSpline1D {
            feature_col,
            spec: factor_smooth_marginal_for_replay(&spec.marginal),
        };
        let sz_term = SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: term_name.to_string(),
            basis: SmoothBasisSpec::FactorSumToZero {
                inner: Box::new(inner),
                by_col: group_col,
                levels: levels.clone(),
                frozen_global_orthogonality: None,
            },
            shape: ShapeSpec::None,
            joint_null_rotation: None,
        };
        let mut built = build_single_local_smooth_term(data, &sz_term, workspace)?;
        // The delegated `FactorSumToZero` build returns the BARE inner B-spline
        // metadata (`BasisMetadata::BSpline1D`), but the term that owns this
        // build carries a `SmoothBasisSpec::FactorSmooth { Sz }` spec. Two
        // things break if we hand that mismatched pair downstream:
        //   1. `freeze_smooth_basis_from_metadata` matches on (spec, metadata)
        //      and has no `(FactorSmooth, BSpline1D)` arm, so any refit / spatial
        //      re-optimization that freezes the basis aborts with a "smooth
        //      metadata/spec type mismatch" error.
        //   2. The bare B-spline metadata carries no grouping levels, so a
        //      predict-time rebuild cannot replay the SAME replicated design.
        // Re-wrap the marginal geometry as `FactorSmooth` metadata exactly as
        // the Fs/Re path below does, giving all three factor-smooth flavours a
        // single, freeze-consistent metadata shape that also pins the levels.
        // Since #1605 the sz marginal is ALWAYS the penalized B-spline the `fs`
        // sibling uses (a natural cubic regression marginal hard-enforces f''=0
        // at the boundary and cannot represent curved deviations — a consistency
        // failure). The `CubicRegression1D` arm below is therefore unreachable on
        // a freshly-built sz spec; it is retained only as defense / backward
        // compatibility for a frozen spec that still carries a cr marginal, so
        // the predict-time freeze restores whatever marginal class it finds.
        let (knots, degree, periodic, marginal_is_cr) = match &built.metadata {
            BasisMetadata::BSpline1D {
                knots,
                periodic,
                degree,
                ..
            } => (
                knots.clone(),
                degree.unwrap_or(spec.marginal.degree),
                *periodic,
                false,
            ),
            BasisMetadata::CubicRegression1D { knots, .. } => {
                (knots.clone(), spec.marginal.degree, None, true)
            }
            other => {
                crate::bail_invalid_basis!(
                    "sz factor smooth term '{}' produced an unexpected marginal metadata variant {:?}",
                    term_name,
                    other
                );
            }
        };
        built.metadata = BasisMetadata::FactorSmooth {
            continuous_cols: spec.continuous_cols.clone(),
            group_col,
            knots,
            degree,
            periodic,
            group_levels: levels,
            flavour: "sz".to_string(),
            marginal_is_cr,
        };
        return Ok(built);
    }

    let levels = resolve_factor_smooth_levels(data, group_col, spec, term_name)?;
    let n_levels = levels.len();
    if n_levels < 2 {
        crate::bail_invalid_basis!(
            "factor smooth term '{}' requires at least two grouping levels; found {}",
            term_name,
            n_levels
        );
    }

    // `Fs` is the random-effect flavour: it penalizes each null-space dimension
    // of the marginal wiggliness penalty separately below (mgcv's `bs="fs"`
    // construction), which REPLACES the marginal's single *combined* double
    // penalty. `spec.marginal.double_penalty` — the DSL `double_penalty=` — is
    // the one switch for "is the null space penalized at all" (#2791). The
    // combined spelling of that same penalty is not separately reachable,
    // because the per-dimension form strictly generalizes it (equal λ’s recover
    // it) and REML picks; it used to be reachable as `m=0`, which cost `m` its
    // meaning as the marginal penalty order.
    let use_per_dim_null =
        matches!(&spec.flavour, FactorSmoothFlavour::Fs { .. }) && spec.marginal.double_penalty;

    // Build the shared marginal design + penalties from the 1-D B-spline.
    // `Re` forces a degree-1 marginal (linear span) and replaces the marginal
    // wiggliness with an identity ridge below; `Fs` keeps the user's marginal
    // (cubic by default) and, under the per-dimension null path, gets its null
    // space penalized one dimension at a time after replication.
    // The marginal is always built WITHOUT its combined null ridge on this path.
    // Under `Fs` the per-dimension null penalties below supply the null-space
    // shrinkage when it is switched on (building both would penalize the null
    // space twice); under `Re` the whole marginal penalty set is discarded and
    // replaced by one identity ridge per parametric coordinate.
    let mut marginal_spec = factor_smooth_marginal_for_replay(&spec.marginal);
    marginal_spec.double_penalty = false;
    let inner_term = SmoothTermSpec {
            frozen_parametric_residualization: None,
        name: format!("{term_name}::marginal"),
        basis: SmoothBasisSpec::BSpline1D {
            feature_col,
            spec: marginal_spec,
        },
        shape: ShapeSpec::None,
        joint_null_rotation: None,
    };
    let inner = build_single_local_smooth_term(data, &inner_term, workspace)?;
    if matches!(spec.flavour, FactorSmoothFlavour::LevelSlopes) {
        return build_factor_level_slopes(data, spec, term_name, levels, inner);
    }
    let mut base = inner
        .design
        .try_to_dense_by_chunks("factor smooth marginal")
        .map_err(BasisError::InvalidInput)?;
    if matches!(spec.flavour, FactorSmoothFlavour::Re) {
        // `bs="re"` is a parametric random intercept+slope, not a B-spline
        // smooth evaluated through clamped knot support.  A degree-1 B-spline
        // with no internal knots spans the training rows, but outside the
        // boundary knots its basis is not the model matrix for `(1 + x | g)`;
        // held-out extrapolation then loses the random slope contribution.
        // Build the random-effect marginal directly as `[1, x - c]`, centered
        // at the frozen marginal domain, so fit-time and replay-time rows use
        // the same well-conditioned parametric columns on and off the training
        // interval.
        let center = factor_smooth_marginal_center(&inner.metadata);
        let mut linear = Array2::<f64>::ones((data.nrows(), 2));
        linear
            .column_mut(1)
            .assign(&data.column(feature_col).mapv(|x| x - center));
        base = linear;
    }
    let n = base.nrows();
    let p = base.ncols();
    let q = p * n_levels;

    // Block-diagonal replicated design: row i contributes its marginal row to
    // the column block owned by its grouping level, zeros elsewhere.
    let mut dense = Array2::<f64>::zeros((n, q));
    for i in 0..n {
        let bits = gam_data::canonical_level_bits(data[[i, group_col]]);
        let Some(level_idx) = levels.iter().position(|b| *b == bits) else {
            // Held-out-group contract (#2365): `bs="re"` is a genuine random
            // effect, so in the frozen (predict/replay) context a row whose
            // group is outside the training vocabulary carries NO fitted
            // deviation — its row stays all-zero across every group block and
            // the prediction is the population component, mirroring
            // `build_random_effect_block`'s lenient `group_id = None` rows.
            // `fs`/`sz` estimate a per-level deviation FUNCTION (an unseen
            // level has no zero-deviation fallback that means "population"),
            // and the fit path derives `levels` from this very data, so both
            // stay strict.
            if matches!(spec.flavour, FactorSmoothFlavour::Re) && spec.group_frozen_levels.is_some()
            {
                continue;
            }
            return Err(BasisError::InvalidInput(format!(
                "factor smooth term '{term_name}' saw an unseen grouping level at row {}",
                i + 1
            )));
        };
        let start = level_idx * p;
        dense
            .slice_mut(s![i, start..start + p])
            .assign(&base.row(i));
    }

    // Penalties: replicate each marginal penalty into a block-diagonal
    // `I_L ⊗ S_j` so every level shares the same smoothing parameter λ_j (one
    // λ per marginal penalty), the defining feature of a factor smooth. For
    // `Re` the marginal penalty is replaced by one ridge per parametric
    // coordinate so intercept and slope variances can be learned separately.
    // These coefficient ridges are precisely the function penalty (SPEC rule 5):
    // `c` is the midpoint of the marginal domain `[a, b]`, so under the domain's
    // uniform measure a level's function `b₀ + b₁(x − c)` has mass
    // `b₀² + b₁²(b − a)²/12`, the cross term vanishing. The two ridges are the
    // masses of its constant and slope components, and the constant `(b − a)²/12`
    // is absorbed by the slope's own λ and by the penalty normalization.
    let marginal_penalties: Vec<(Array2<f64>, PenaltySource, f64)> =
        if matches!(spec.flavour, FactorSmoothFlavour::Re) {
            (0..p)
                .map(|j| {
                    let mut matrix = Array2::<f64>::zeros((p, p));
                    matrix[[j, j]] = 1.0;
                    (matrix, PenaltySource::Primary, 1.0)
                })
                .collect()
        } else {
            inner
                .active_penalties
                .iter()
                .map(|penalty| {
                    (
                        penalty.matrix.clone(),
                        penalty.info.source.clone(),
                        penalty.info.normalization_scale,
                    )
                })
                .collect()
        };

    let mut candidates = Vec::<PenaltyCandidate>::with_capacity(marginal_penalties.len());
    for (s_inner, source, base_scale) in marginal_penalties {
        let mut s_big = Array2::<f64>::zeros((q, q));
        for level in 0..n_levels {
            let start = level * p;
            s_big
                .slice_mut(s![start..start + p, start..start + p])
                .assign(&s_inner);
        }
        let (s_big, factor_smooth_scale) = normalize_penalty_in_constrained_space(&s_big)?;
        candidates.push(PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                s_big,
                "factor-smooth shared penalty",
            )?,
            source,
            normalization_scale: base_scale * factor_smooth_scale,
            kronecker_factors: None,
            op: None,
        });
    }

    // `Fs` is the random-effect flavour of a smooth: the per-group curve is an
    // exchangeable Gaussian *function*, so EVERY coefficient — including the
    // {const, linear} null space of the marginal wiggliness penalty — must be
    // shrinkable toward zero under its own shared variance. The wiggliness
    // penalty `S_wiggle` shapes curvature but leaves the per-group intercept and
    // slope (its null space) completely UNPENALIZED. With the null space free,
    // each group fits its own intercept and slope with NO partial pooling, so
    // the held-out per-subject forecast inherits the full no-pooling variance
    // and curves away from the true per-group line (gam#712 real arm, gam#713;
    // gam#903 sleepstudy forecast ran ~74% over the lme4 BLUP bar).
    //
    // A single *combined* null penalty (one λ for intercept and slope together)
    // cannot express the typically very different intercept and slope
    // variances, which is the residual forecast gap, so each null COMPONENT gets
    // its own penalty, replicated block-diagonally across levels under one
    // shared smoothing parameter: REML then fits a distinct random-intercept
    // variance and random-slope variance.
    //
    // A null component is a set of functions, so the split is made in function
    // space (SPEC rule 5), not along coefficient axes: the null space is split
    // into `L²`-orthonormal functions ordered by slope energy (the constant, the
    // centred linear function, …), and each component's penalty charges the
    // `L²` mass of the level's curve along it (`null_function_mass_components`).
    // Coefficient-axis directions would make "the intercept variance" depend on
    // how the marginal happens to be parameterized. The marginal's combined
    // double penalty was disabled above, so the null space is penalized once,
    // per component. With linear data REML drives the curvature λ up and
    // degrades `fs` to a linear random slope (edf → ≈2/group); with genuine
    // curvature the wiggliness λ stays small and the wiggle survives
    // (data-adaptive, not a cap). Gated by `marginal.double_penalty` (the DSL
    // `double_penalty=`), which on this flavour means exactly "penalize the null
    // space too".
    if use_per_dim_null && let Some(wiggliness) = inner.active_penalties.first() {
        let components = factor_smooth_null_component_penalties(
            &wiggliness.matrix,
            &inner.metadata,
            Some(spec.marginal.degree),
            term_name,
        )?;
        for p_k in components {
            // `I_L ⊗ R_k`: one shared variance for this null component across
            // all groups.
            let mut s_null = Array2::<f64>::zeros((q, q));
            for level in 0..n_levels {
                let start = level * p;
                s_null
                    .slice_mut(s![start..start + p, start..start + p])
                    .assign(&p_k);
            }
            let (s_null, null_scale) = normalize_penalty_in_constrained_space(&s_null)?;
            candidates.push(PenaltyCandidate {
                matrix: ConstructiveQuadratic::try_from_dense_psd(
                    s_null,
                    "factor-smooth null-function penalty",
                )?,
                source: PenaltySource::Primary,
                normalization_scale: null_scale,
                kronecker_factors: None,
                op: None,
            });
        }
    }
    let filtered = crate::basis::filter_penalty_candidates(candidates)?;
    let joint_null_rotation = crate::basis::compute_joint_null_rotation(&filtered.active)?;
    let mut dropped_penalties = inner.dropped_penalties;
    dropped_penalties.extend(filtered.dropped);

    // Metadata: carry the marginal knot geometry + frozen levels so prediction
    // reconstructs an identical replicated design.
    let (knots, degree, periodic) = match &inner.metadata {
        BasisMetadata::BSpline1D {
            knots,
            periodic,
            degree,
            ..
        } => (
            knots.clone(),
            degree.unwrap_or(spec.marginal.degree),
            *periodic,
        ),
        other => {
            crate::bail_invalid_basis!(
                "factor smooth term '{}' produced an unexpected marginal metadata variant {:?}",
                term_name,
                other
            );
        }
    };
    let flavour_tag = match &spec.flavour {
        FactorSmoothFlavour::Fs { .. } => "fs",
        FactorSmoothFlavour::Sz => "sz",
        FactorSmoothFlavour::Re => "re",
        FactorSmoothFlavour::LevelSlopes => {
            crate::bail_invalid_basis!(
                "factor smooth term '{}': level slopes are built by build_factor_level_slopes, \
                 not the replicated-marginal path",
                term_name
            );
        }
    }
    .to_string();
    let metadata = BasisMetadata::FactorSmooth {
        continuous_cols: spec.continuous_cols.clone(),
        group_col,
        knots,
        degree,
        periodic,
        group_levels: levels,
        flavour: flavour_tag,
        // fs/re marginals are always B-spline; the cr marginal is sz-only and
        // handled on the dedicated Sz path above.
        marginal_is_cr: false,
    };

    Ok(LocalSmoothTermBuild {
        dim: q,
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(dense)),
        // Exactly one group block is active on every row, so a common
        // marginal anchor contributes its lift once for that row.
        affine_offset: inner.affine_offset,
        active_penalties: filtered.active,
        joint_null_rotation,
        dropped_penalties,
        metadata,
        linear_constraints: None,
        shape_lower_bounds: None,
    })
}

/// Midpoint `c` of a factor smooth's frozen marginal domain `[a, b]`, the
/// centering point of the `re` and level-slope columns `x − c`.
fn factor_smooth_marginal_center(metadata: &BasisMetadata) -> f64 {
    match metadata {
        BasisMetadata::BSpline1D { knots, .. } if !knots.is_empty() => {
            0.5 * (knots[0] + knots[knots.len() - 1])
        }
        _ => 0.0,
    }
}

/// Orthonormal Helmert contrasts: a `G×(G−1)` matrix `Q` with `1ᵀQ = 0` and
/// `QᵀQ = I`, so `QQᵀ = I − 11ᵀ/G`. Column `k` is
/// `(1, …, 1, −(k+1), 0, …)/√((k+1)(k+2))` with `k + 1` leading ones. It
/// depends only on `G`, so a replay on the frozen levels rebuilds it exactly.
pub(crate) fn orthonormal_helmert_contrasts(n_levels: usize) -> Array2<f64> {
    let mut q = Array2::<f64>::zeros((n_levels, n_levels.saturating_sub(1)));
    for k in 0..n_levels.saturating_sub(1) {
        let m = (k + 1) as f64;
        let norm = (m * (m + 1.0)).sqrt();
        for j in 0..=k {
            q[[j, k]] = 1.0 / norm;
        }
        q[[k + 1, k]] = -m / norm;
    }
    q
}

/// The [`FactorSmoothFlavour::LevelSlopes`] block: row `i` of level `g` is
/// `(x_i − c)·Q[g, ·]`, one identity penalty over the `G − 1` contrasts.
///
/// The penalty is the gauge-invariant exchangeable prior on the level slopes
/// `b = Qγ`: `‖γ‖² = bᵀ(I − 11ᵀ/G)b = Σ_g (b_g − b̄)²`. The common slope `b̄`
/// is not in this block at all — it is the linear `x` term — so no second
/// strength can trade against this one (docs/convergence_theory, Thm 4.1).
/// An unseen level at replay has no slope deviation to evaluate and is an
/// error, as for `fs`/`sz`.
fn build_factor_level_slopes(
    data: ArrayView2<'_, f64>,
    spec: &FactorSmoothSpec,
    term_name: &str,
    levels: Vec<u64>,
    inner: LocalSmoothTermBuild,
) -> Result<LocalSmoothTermBuild, BasisError> {
    let feature_col = spec.continuous_cols[0];
    let group_col = spec.group_col;
    let n_levels = levels.len();
    if n_levels < 2 {
        crate::bail_invalid_basis!(
            "level-slope term '{}' needs at least two grouping levels, found {}",
            term_name,
            n_levels
        );
    }
    let center = factor_smooth_marginal_center(&inner.metadata);
    let contrasts = orthonormal_helmert_contrasts(n_levels);
    let q = n_levels - 1;
    let n = data.nrows();
    let mut dense = Array2::<f64>::zeros((n, q));
    for i in 0..n {
        let bits = gam_data::canonical_level_bits(data[[i, group_col]]);
        let Some(level_idx) = levels.iter().position(|b| *b == bits) else {
            return Err(BasisError::InvalidInput(format!(
                "level-slope term '{term_name}' saw an unseen grouping level at row {}",
                i + 1
            )));
        };
        let dx = data[[i, feature_col]] - center;
        dense
            .row_mut(i)
            .assign(&(&contrasts.row(level_idx) * dx));
    }
    let (penalty, scale) = normalize_penalty_in_constrained_space(&Array2::<f64>::eye(q))?;
    let filtered = crate::basis::filter_penalty_candidates(vec![PenaltyCandidate {
        matrix: ConstructiveQuadratic::try_from_dense_psd(penalty, "level-slope contrast penalty")?,
        source: PenaltySource::Primary,
        normalization_scale: scale,
        kronecker_factors: None,
        op: None,
    }])?;
    let joint_null_rotation = crate::basis::compute_joint_null_rotation(&filtered.active)?;
    let (knots, degree, periodic) = match &inner.metadata {
        BasisMetadata::BSpline1D {
            knots,
            periodic,
            degree,
            ..
        } => (
            knots.clone(),
            degree.unwrap_or(spec.marginal.degree),
            *periodic,
        ),
        other => {
            crate::bail_invalid_basis!(
                "level-slope term '{}' produced an unexpected marginal metadata variant {:?}",
                term_name,
                other
            );
        }
    };
    // The marginal only fixes `c`; its own penalties are not this block's.
    Ok(LocalSmoothTermBuild {
        dim: q,
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(dense)),
        affine_offset: None,
        active_penalties: filtered.active,
        joint_null_rotation,
        dropped_penalties: filtered.dropped,
        metadata: BasisMetadata::FactorSmooth {
            continuous_cols: spec.continuous_cols.clone(),
            group_col,
            knots,
            degree,
            periodic,
            group_levels: levels,
            flavour: "level_slopes".to_string(),
            marginal_is_cr: false,
        },
        linear_constraints: None,
        shape_lower_bounds: None,
    })
}

/// Resolve the grouping levels for a factor smooth: replay the frozen level
/// list when present (predict path), otherwise discover the sorted unique bit
/// patterns of the factor column (fit path).
pub(crate) fn resolve_factor_smooth_levels(
    data: ArrayView2<'_, f64>,
    group_col: usize,
    spec: &FactorSmoothSpec,
    term_name: &str,
) -> Result<Vec<u64>, BasisError> {
    if let Some(frozen) = &spec.group_frozen_levels {
        if frozen.is_empty() {
            crate::bail_invalid_basis!(
                "factor smooth term '{}' has an empty frozen level list",
                term_name
            );
        }
        return Ok(frozen
            .iter()
            .map(|&b| gam_data::canonical_level_bits(f64::from_bits(b)))
            .collect());
    }
    let mut bits: Vec<u64> = data
        .column(group_col)
        .iter()
        .map(|v| gam_data::canonical_level_bits(*v))
        .collect();
    bits.sort_by(|a, b| {
        f64::from_bits(*a)
            .partial_cmp(&f64::from_bits(*b))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    bits.dedup();
    Ok(bits)
}

/// Build a shape-constrained 1-D B-spline directly in its exact cone chart.
///
/// The raw clamped basis is built first to realize knots and degree; the cone
/// chart `β = C δ` from [`bspline_shape_cone_chart`] is then replayed through
/// the builder as a `FrozenTransform`, so the design, the penalty congruence,
/// the constrained-chart null ridge, and the prediction-time freeze all share
/// one transform. Under the default sum-to-zero identifiability the chart drops
/// the level coordinate — the one the model intercept already carries — and
/// centres the rest on the fitting rows, which leaves every control-point
/// difference, and hence the cone, unchanged.
fn build_shape_cone_bspline_basis_1d(
    x: ArrayView1<'_, f64>,
    spec: &BSplineBasisSpec,
    term: &SmoothTermSpec,
    atom: ShapeConstraint,
    realize_penalties: bool,
) -> Result<BasisBuildResult, BasisError> {
    let centring_weights = match &spec.identifiability {
        // A frozen spec already carries the realized cone chart.
        BSplineIdentifiability::FrozenTransform { .. } => {
            return build_bspline_basis_1d_realizing(x, spec, realize_penalties);
        }
        BSplineIdentifiability::None => None,
        BSplineIdentifiability::WeightedSumToZero { weights } => Some(weights.clone()),
        BSplineIdentifiability::RemoveLinearTrend
        | BSplineIdentifiability::OrthogonalToDesignColumns { .. } => {
            crate::bail_invalid_basis!(
                "shape={} on term '{}' supports only sum-to-zero or no identifiability constraint; removing a linear trend or projecting out design columns does not preserve the shape cone",
                term.shape,
                term.name
            );
        }
    };
    let mut raw_spec = spec.clone();
    raw_spec.identifiability = BSplineIdentifiability::None;
    let raw = build_bspline_basis_1d(x, &raw_spec)?;
    let BasisMetadata::BSpline1D {
        knots,
        degree: Some(degree),
        periodic: None,
        auto_shrink_note,
        ..
    } = &raw.metadata
    else {
        crate::bail_invalid_basis!(
            "shape-constrained term '{}' requires realized open B-spline knot and degree metadata",
            term.name
        );
    };
    let raw_column_means = match centring_weights {
        None => None,
        Some(weights) => {
            let n = raw.design.nrows();
            let weights = weights.unwrap_or_else(|| Array1::ones(n));
            if weights.len() != n {
                crate::bail_dim_basis!(
                    "sum-to-zero weights for term '{}' have length {} but the basis has {} rows",
                    term.name,
                    weights.len(),
                    n
                );
            }
            let total = weights.sum();
            if !(total.is_finite() && total > 0.0) {
                crate::bail_invalid_basis!(
                    "sum-to-zero weights for term '{}' must have a finite positive total; got {total}",
                    term.name
                );
            }
            Some(raw.design.transpose_vector_multiply(&weights) / total)
        }
    };
    let chart = bspline_shape_cone_chart(
        atom,
        knots.view(),
        *degree,
        raw_column_means.as_ref().map(|means| means.view()),
    )?;
    let mut chart_spec = spec.clone();
    chart_spec.knotspec = BSplineKnotSpec::Provided(knots.clone());
    chart_spec.degree = *degree;
    chart_spec.identifiability = BSplineIdentifiability::FrozenTransform { transform: chart };
    let mut built = build_bspline_basis_1d(x, &chart_spec)?;
    if let BasisMetadata::BSpline1D {
        auto_shrink_note: note,
        ..
    } = &mut built.metadata
    {
        *note = auto_shrink_note.clone();
    }
    Ok(built)
}

/// Marginal B-spline spec for a factor-smooth block. The marginal always builds
/// without an identifiability constraint (the per-level replication, not a
/// sum-to-zero side constraint, provides identifiability against the parametric
/// block). At predict time the marginal's knot geometry has already been pinned
/// into `marginal.knotspec` by the metadata replay, so the spec is used
/// verbatim aside from clearing the identifiability transform.
pub(crate) fn factor_smooth_marginal_for_replay(marginal: &BSplineBasisSpec) -> BSplineBasisSpec {
    let mut m = marginal.clone();
    m.identifiability = BSplineIdentifiability::None;
    m
}

pub fn build_single_local_smooth_term(
    data: ArrayView2<'_, f64>,
    term: &SmoothTermSpec,
    workspace: &mut crate::basis::BasisWorkspace,
) -> Result<LocalSmoothTermBuild, BasisError> {
    build_single_local_smooth_term_for(data, term, workspace, SmoothPenaltyDemand::Realize)
}

/// [`build_single_local_smooth_term`] for a caller that states which parts it
/// consumes. Under [`SmoothPenaltyDemand::DesignOnly`] a term whose coefficient
/// chart is already frozen returns no penalties; a numeric or level `by=`
/// passes the demand to its inner term. `BySmooth` and factor smooths build
/// their inner term with the full penalty set, because their outer design is
/// placed from the inner penalties.
pub(crate) fn build_single_local_smooth_term_for(
    data: ArrayView2<'_, f64>,
    term: &SmoothTermSpec,
    workspace: &mut crate::basis::BasisWorkspace,
    demand: SmoothPenaltyDemand,
) -> Result<LocalSmoothTermBuild, BasisError> {
    term.basis.validate_scale_configuration()?;
    validate_shape_request(term)?;
    if let SmoothBasisSpec::ByVariable {
        inner,
        by_col,
        kind,
        by,
    } = &term.basis
    {
        ensure_by_variable_specs_match(kind, by, &term.name)?;
        let mut inner_basis = (**inner).clone();
        // Factor-level `by=` owns model-space centering (it centers the gated
        // block against the level indicator downstream). Defer the inner
        // basis's default pooled centering so the level block is not
        // double-centered down to `k-2` columns (#1427). Numeric-by smooths are
        // untouched: they are not row-gated to a level and keep ordinary
        // intercept centering.
        if matches!(by, ByVariableSpec::Level { .. }) {
            defer_inner_model_centering_to_factor_level_wrapper(&mut inner_basis);
        }
        // The inner build is the one that decides this term's joint-null
        // rotation, so it carries the term's frozen rotation decision: the
        // persisted `Q` and the frozen residualization that states the fit
        // applied none (#3001). Row gating only rescales the inner design, so
        // the inner term needs exactly the penalties the caller needs.
        let inner_term = SmoothTermSpec {
            frozen_parametric_residualization: term.frozen_parametric_residualization.clone(),
            name: term.name.clone(),
            basis: inner_basis,
            shape: term.shape.clone(),
            joint_null_rotation: term.joint_null_rotation.clone(),
        };
        let built = build_single_local_smooth_term_for(data, &inner_term, workspace, demand)?;
        return apply_by_variable_to_local_build(built, data, *by_col, by, &term.name);
    }

    // BySmooth: a `by=` smooth that unifies numeric or factor modulation into a
    // single term.  Lower it here so the downstream match does not need an arm.
    if let SmoothBasisSpec::BySmooth { smooth, by_kind } = &term.basis {
        return build_by_smooth_local(data, term, smooth, by_kind, workspace);
    }

    // A frozen chart needs no penalty to place its design: the joint-null
    // rotation is the only penalty-derived design input, and a frozen spec
    // persists it or has none. The condition is the one under which the
    // rotation below is derived rather than taken from the spec.
    let realize_penalties = demand == SmoothPenaltyDemand::Realize
        || (term.joint_null_rotation.is_none()
            && !smooth_has_frozen_identifiability(term)
            && term.frozen_parametric_residualization.is_none());
    let mut built: BasisBuildResult = match &term.basis {
        SmoothBasisSpec::FactorSumToZero {
            inner,
            by_col,
            levels,
            ..
        } => {
            if *by_col >= data.ncols() {
                crate::bail_dim_basis!(
                    "term '{}' by column {} out of bounds for {} columns",
                    term.name,
                    by_col,
                    data.ncols()
                );
            }
            if levels.len() < 2 {
                crate::bail_invalid_basis!(
                    "sum-to-zero factor smooth term '{}' requires at least two levels",
                    term.name
                );
            }
            if term.shape != ShapeConstraint::None {
                crate::bail_invalid_basis!(
                    "shape={} is unsupported for sum-to-zero factor smooth term '{}'",
                    term.shape,
                    term.name
                );
            }
            let inner_term = SmoothTermSpec {
            frozen_parametric_residualization: None,
                name: format!("{}::inner", term.name),
                basis: (**inner).clone(),
                shape: ShapeSpec::None,
                joint_null_rotation: None,
            };
            let mut inner_built = build_single_local_smooth_term(data, &inner_term, workspace)?;
            if inner_built.affine_offset.is_some() {
                crate::bail_invalid_basis!(
                    "sum-to-zero factor smooth term '{}' cannot contain a non-zero endpoint anchor: a shared fixed affine lift would violate the per-covariate zero-sum deviation identity",
                    term.name
                );
            }
            // The marginal's `double_penalty=` decides whether the deviation
            // null space is penalized, and that null penalty has exactly ONE
            // representation here: the pooled `(I + 11ᵀ) ⊗ R_k` ridges below
            // (#3969). The marginal's own null-space ridge `R` is therefore
            // never replicated per level. Its function components satisfy
            // `Σ_k R_k = R` and the per-level structures `E_k` satisfy
            // `Σ_k E_k = I + 11ᵀ`, so carrying both `E_k ⊗ R` and
            // `(I + 11ᵀ) ⊗ R_k` would make the total null penalty
            // `Σ_{k,j} (μ_k + ν_j) E_k ⊗ R_j`, whose smoothing parameters
            // cannot be identified (`μ_k += c`, `ν_j -= c` leaves it unchanged).
            let null_space_penalized = inner_built
                .active_penalties
                .iter()
                .any(|penalty| {
                    matches!(penalty.info.source, PenaltySource::DoublePenaltyNullspace)
                });
            // Split the marginal curvature penalty's null space into its
            // function components BEFORE the penalty vector is rebuilt below;
            // the sum-to-zero null-space ridges replicate these into the
            // contrast space.
            let inner_degree = match inner.as_ref() {
                SmoothBasisSpec::BSpline1D { spec, .. } => Some(spec.degree),
                _ => None,
            };
            let inner_primary = inner_built
                .active_penalties
                .iter()
                .find(|penalty| matches!(penalty.info.source, PenaltySource::Primary));
            let inner_null_components = match (null_space_penalized, inner_primary) {
                (true, Some(penalty)) => factor_smooth_null_component_penalties(
                    &penalty.matrix,
                    &inner_built.metadata,
                    inner_degree,
                    &term.name,
                )?,
                _ => Vec::new(),
            };
            let base = inner_built
                .design
                .try_to_dense_by_chunks("sum-to-zero factor smooth")
                .map_err(BasisError::InvalidInput)?;
            let n = base.nrows();
            let p = base.ncols();
            let l_minus_one = levels.len() - 1;
            // Canonicalize the stored level keys once so signed-zero / NaN codes
            // match regardless of how the level set was interned (#2145/#2146).
            let canon_levels: Vec<u64> = levels
                .iter()
                .map(|&b| gam_data::canonical_level_bits(f64::from_bits(b)))
                .collect();
            let mut dense = Array2::<f64>::zeros((n, p * l_minus_one));
            for i in 0..n {
                let bits = gam_data::canonical_level_bits(data[[i, *by_col]]);
                let level_idx = canon_levels
                    .iter()
                    .position(|b| *b == bits)
                    .ok_or_else(|| {
                        BasisError::InvalidInput(format!(
                            "sum-to-zero factor smooth term '{}' saw an unseen level at row {}",
                            term.name,
                            i + 1
                        ))
                    })?;
                if level_idx < l_minus_one {
                    let start = level_idx * p;
                    dense
                        .slice_mut(s![i, start..start + p])
                        .assign(&base.row(i));
                } else {
                    for level in 0..l_minus_one {
                        let start = level * p;
                        dense
                            .slice_mut(s![i, start..start + p])
                            .assign(&base.row(i).mapv(|v| -v));
                    }
                }
            }
            let mut candidates = Vec::<PenaltyCandidate>::with_capacity(
                inner_built.active_penalties.len() * levels.len(),
            );
            // Replicate each marginal penalty into the sum-to-zero contrast
            // space. With `L-1` free deviation blocks and the reference level
            // `d_L = -Σ_{k<L} d_k`, the marginal penalty summed over ALL `L`
            // levels, `Σ_{k=1}^{L} d_kᵀ S d_k`, expands to the `(I + 11ᵀ) ⊗ S`
            // contrast form (factor 2 on the diagonal blocks, 1 off-diagonal).
            //
            // PER-GROUP SMOOTHING PARAMETERS (#1074). mgcv's `bs="sz"` does NOT
            // pool that sum under one λ: `smooth.construct.sz` emits ONE penalty
            // matrix per factor level (here 6 separate `S`s, each with its own
            // smoothing parameter), so REML can shrink a low-amplitude group's
            // deviation curve hard while leaving a high-amplitude group nearly
            // unpenalized. A single shared wiggliness λ (the old construction)
            // forces every group to the SAME curvature budget, so a group whose
            // true curve is flat drags curvature into the noise of the busy
            // groups and vice-versa — systematic truth-recovery loss even when
            // the pooled total edf matches mgcv's (the observed `sz` 1.23× gap).
            //
            // We therefore split the per-marginal penalty
            // `Σ_{k=1}^{L} d_kᵀ S d_k` back into its `L` independent
            // rank-controlled summands BEFORE mapping to the contrast space, each
            // carrying its own λ:
            //   * level k < L (free block):  `d_kᵀ S d_k` → block-diagonal
            //     `(e_k e_kᵀ) ⊗ S`  (only the (k,k) block is `S`).
            //   * level L (reference):       `d_Lᵀ S d_L = (Σ_{j<L} d_j)ᵀ S (·)`
            //     → the fully-coupled `(11ᵀ) ⊗ S` block.
            // Summed at equal λ these `L` blocks recover the old `(I + 11ᵀ) ⊗ S`
            // exactly (`Σ_k e_k e_kᵀ = I`), so this is a strict generalization:
            // the pooled fit is still reachable, REML only GAINS the freedom to
            // spend curvature per group. The zero-sum reparameterization (hence
            // the `sz` vs `fs` identifiability) is untouched.
            //
            // `which_level ∈ 0..=l_minus_one`: `< l_minus_one` selects the single
            // free deviation block; `== l_minus_one` selects the reference-level
            // coupling block.
            let stz_per_group_penalty =
                |s_inner: &Array2<f64>, which_level: usize| -> Array2<f64> {
                    let mut s_big = Array2::<f64>::zeros((p * l_minus_one, p * l_minus_one));
                    if which_level < l_minus_one {
                        // (e_k e_kᵀ) ⊗ S: a single diagonal block.
                        let k = which_level;
                        let mut block = s_big.slice_mut(s![k * p..(k + 1) * p, k * p..(k + 1) * p]);
                        block.assign(s_inner);
                    } else {
                        // (11ᵀ) ⊗ S: every block (diagonal and off-diagonal) is S.
                        for a in 0..l_minus_one {
                            for b in 0..l_minus_one {
                                let mut block =
                                    s_big.slice_mut(s![a * p..(a + 1) * p, b * p..(b + 1) * p]);
                                block.assign(s_inner);
                            }
                        }
                    }
                    s_big
                };
            let curvature_penalties = inner_built
                .active_penalties
                .iter()
                .filter(|penalty| {
                    !matches!(penalty.info.source, PenaltySource::DoublePenaltyNullspace)
                });
            for base_penalty in curvature_penalties {
                // Emit `L` independent per-level blocks for this marginal
                // curvature penalty (the null-space ridge is pooled below).
                for which_level in 0..=l_minus_one {
                    let raw = stz_per_group_penalty(&base_penalty.matrix, which_level);
                    let (s_big, group_scale) = normalize_penalty_in_constrained_space(&raw)?;
                    candidates.push(PenaltyCandidate {
                        matrix: ConstructiveQuadratic::try_from_dense_psd(
                            s_big,
                            "grouped factor-smooth penalty",
                        )?,
                        source: base_penalty.info.source.clone(),
                        normalization_scale: base_penalty.info.normalization_scale * group_scale,
                        kronecker_factors: None,
                        op: None,
                    });
                }
            }

            // Null-space ridges (#1605, same defect class as #700/#712/#713).
            // The marginal wiggliness penalty `S` shapes curvature but leaves the
            // {const, linear} null space of each deviation curve COMPLETELY
            // unpenalized. With that null space free, the single combined
            // wiggliness smoothing parameter cannot separate the per-group
            // intercept/slope variance from the curvature variance, so REML
            // parks the wiggliness `λ` high — over-smoothing (under-fitting) the
            // deviation blocks even when the truth lives in their span. Each
            // function component `R_k` of the marginal null space (the constant,
            // the centred linear function, …; see `null_function_mass_components`)
            // gets its own `λ`, mapped into the SAME `(I + 11ᵀ)` sum-to-zero
            // contrast space, so the constraint (and the identifiability of `sz`
            // vs `fs`) is preserved. The split is made with the marginal's
            // function metric, so which deviations each `λ` shrinks does not
            // depend on the coefficient chart (SPEC rule 5). The components are
            // empty unless the marginal requests its null-space penalty
            // (`double_penalty=`, on by default), so `double_penalty=false`
            // really leaves the deviation null space unpenalized.
            for p_k in &inner_null_components {
                // Null ridges stay POOLED (the `(I + 11ᵀ) ⊗ R_k` form): each is
                // one shared variance for that null component of every level's
                // deviation, the exchangeable random-effect structure; only the
                // curvature (wiggliness) penalty is split per group above.
                let stz_pooled_null = {
                    let mut s_big = Array2::<f64>::zeros((p * l_minus_one, p * l_minus_one));
                    for a in 0..l_minus_one {
                        for b in 0..l_minus_one {
                            let factor = if a == b { 2.0 } else { 1.0 };
                            let mut block =
                                s_big.slice_mut(s![a * p..(a + 1) * p, b * p..(b + 1) * p]);
                            block.assign(&p_k.mapv(|v| v * factor));
                        }
                    }
                    s_big
                };
                let (s_null, null_scale) =
                    normalize_penalty_in_constrained_space(&stz_pooled_null)?;
                candidates.push(PenaltyCandidate {
                    matrix: ConstructiveQuadratic::try_from_dense_psd(
                        s_null,
                        "grouped factor-smooth null penalty",
                    )?,
                    source: PenaltySource::DoublePenaltyNullspace,
                    normalization_scale: null_scale,
                    kronecker_factors: None,
                    op: None,
                });
            }
            let filtered = crate::basis::filter_penalty_candidates(candidates)?;
            let mut dropped_penalties = std::mem::take(&mut inner_built.dropped_penalties);
            dropped_penalties.extend(filtered.dropped);
            inner_built.dim = p * l_minus_one;
            inner_built.design =
                DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(dense));
            inner_built.active_penalties = filtered.active;
            inner_built.dropped_penalties = dropped_penalties;
            inner_built.joint_null_rotation =
                crate::basis::compute_joint_null_rotation(&inner_built.active_penalties)?;
            return Ok(inner_built);
        }
        SmoothBasisSpec::BSpline1D { feature_col, spec } => {
            if *feature_col >= data.ncols() {
                crate::bail_dim_basis!(
                    "term '{}' feature column {} out of bounds for {} columns",
                    term.name,
                    feature_col,
                    data.ncols()
                );
            }
            if let Some(atom) = term.shape.single_atom() {
                build_shape_cone_bspline_basis_1d(
                    data.column(*feature_col),
                    spec,
                    term,
                    atom,
                    realize_penalties,
                )?
            } else {
                // A conjunction keeps the spec's own identifiability chart; its
                // cone rows are mapped through that chart after the build.
                // Endpoint boundary conditions are structural for B-splines: the
                // basis builder bakes their homogeneous nullspace transform into
                // the design, penalties, and stored raw-basis transform.
                build_bspline_basis_1d_realizing(
                    data.column(*feature_col),
                    spec,
                    realize_penalties,
                )?
            }
        }
        SmoothBasisSpec::ThinPlate {
            feature_cols,
            spec,
            input_scale,
        } => {
            let mut spec_local = spec.clone();
            let frame = term.basis.scale_contract().normalize_euclidean_frame(
                select_columns(data, feature_cols)?,
                *input_scale,
                Some(spec.length_scale),
                &mut spec_local.center_strategy,
            )?;
            let x = frame.coordinates;
            let realized_input_scale = frame.input_scale;
            let length_scale_eff = frame
                .length_scale
                .expect("ThinPlate declares a required length-scale coordinate");
            spec_local.length_scale = length_scale_eff.standardized_value();
            if matches!(
                spec_local.identifiability,
                SpatialIdentifiability::OrthogonalToParametric
            ) {
                spec_local.identifiability = SpatialIdentifiability::None;
            }
            let mut result = build_thin_plate_basis(x.view(), &spec_local).map_err(|err| {
                let err = rewrite_thin_plate_knots_error(err, &term.name, feature_cols.len(), spec);
                name_thin_plate_outlier_span(err, &term.name, data, feature_cols)
            })?;
            // Inject the input scale into metadata; also restore the user's
            // original length_scale (not the σ_geom-compensated one) so a
            // metadata-driven rebuild that re-applies compensation does not
            // double-divide. The build may auto-promote to Duchon when
            // canonical TPS is infeasible (k < polynomial-nullspace size);
            // in that case patch the Duchon metadata variant so predict-time
            // round-trips through the same standardized data path.
            match &mut result.metadata {
                BasisMetadata::ThinPlate {
                    input_scale: metadata_scale,
                    length_scale,
                    ..
                } => {
                    *metadata_scale = realized_input_scale;
                    *length_scale = crate::OriginalUnits::new(spec.length_scale);
                }
                BasisMetadata::Duchon {
                    input_scale: metadata_scale,
                    length_scale,
                    ..
                } => {
                    // Auto-promotion (canonical TPS infeasible at this (d, k)).
                    // Since #1091 the promotion does NOT forward the incoming
                    // σ_geom-compensated `spec_local.length_scale` to the Duchon
                    // builder — it DISCARDS it and substitutes the geometric mean
                    // of the center pairwise distances (`promotion_length_scale`,
                    // the natural radial-kernel scale where κ·r ≈ O(1)). So the
                    // realized kernel bandwidth recorded in this metadata bears no
                    // fixed relation to the user's `spec.length_scale`; clobbering
                    // it to the user-facing value (the pre-#1091 behavior) makes
                    // freeze→replay re-derive `compensate(spec.length_scale, σ) ≠
                    // promotion_length_scale`, evaluating the kernel at the wrong
                    // bandwidth and corrupting the replayed design (#1091 broke the
                    // e7ff5ed83 freeze contract for the auto-promoted path).
                    //
                    // The freeze→replay round trip rebuilds through the Duchon arm,
                    // which re-applies σ_geom compensation:
                    //   replay_eff = compensate(metadata.length_scale, σ)
                    //              = metadata.length_scale / σ_geom.
                    // For replay_eff to reproduce the realized `promotion_length_scale`
                    // we must store the UN-compensated value `promotion_length_scale
                    // · σ_geom`. `compensate(1.0, σ) = 1/σ_geom`, so divide the
                    // realized scale by it to multiply back through σ_geom. With no
                    // standardization. Restore original units before freezing.
                    if let Some(promoted) = *length_scale {
                        // The promotion builder tagged its output against its
                        // own `input_scale: ONE`, but the coordinates it saw
                        // were already standardized by `realized_input_scale`.
                        // So the value is a STANDARDIZED length wearing the
                        // builder's local tag; re-base it onto the scale this
                        // metadata is about to carry. Same arithmetic as
                        // before (multiply through by σ_geom), now stated as
                        // the frame conversion it always was.
                        let promoted = crate::StandardizedUnits::new(promoted.original_value());
                        *length_scale = Some(realized_input_scale.to_original_units(promoted));
                    }
                    *metadata_scale = realized_input_scale;
                }
                // `build_thin_plate_basis` emits exactly one of the two arms
                // above (TPS, or its Duchon auto-promotion). Any other metadata
                // means the standardized-coordinate patch above silently did not
                // run, which would leave the frozen input scale unset and break
                // freeze→replay; refuse instead of shipping the unpatched design.
                _ => {
                    crate::bail_invalid_basis!(
                        "term '{}' thin-plate build produced metadata that is neither ThinPlate \
                         nor its Duchon auto-promotion, so the realized input scale cannot be frozen",
                        term.name
                    );
                }
            }
            result
        }
        SmoothBasisSpec::Sphere { feature_cols, spec } => {
            if term.shape != ShapeConstraint::None {
                crate::bail_invalid_basis!(
                    "shape={} for term '{}' is not supported on spherical splines",
                    term.shape,
                    term.name
                );
            }
            let x = select_columns(data, feature_cols)?;
            build_spherical_spline_basis(x.view(), spec)?
        }
        SmoothBasisSpec::ConstantCurvature { feature_cols, spec } => {
            if term.shape != ShapeConstraint::None {
                crate::bail_invalid_basis!(
                    "shape={} for term '{}' is not supported on constant-curvature smooths",
                    term.shape,
                    term.name
                );
            }
            // Chart coordinates are consumed verbatim: NO auto-standardization.
            // Rescaling axes would change the chart gauge `1 + κ‖x‖²` and
            // silently redefine which curvature κ refers to (the same point
            // cloud at a different chart scale has a different κ̂); the user's
            // coordinates ARE the geometry here, exactly as for the sphere
            // smooth's (lat, lon).
            let x = select_columns(data, feature_cols)?;
            build_constant_curvature_basis(x.view(), spec)?
        }
        SmoothBasisSpec::MeasureJet {
            feature_cols,
            spec,
            input_scale,
        } => {
            if term.shape != ShapeConstraint::None {
                crate::bail_invalid_basis!(
                    "shape={} for term '{}' is not supported on measure-jet smooths",
                    term.shape,
                    term.name
                );
            }
            // The typed scale contract owns the intentionally asymmetric
            // fresh/replay rule: fresh explicit ranges are in original units,
            // while a frozen MeasureJet range is already in its realized frame.
            let mut spec_local = spec.clone();
            let frame = term.basis.scale_contract().normalize_euclidean_frame(
                select_columns(data, feature_cols)?,
                *input_scale,
                Some(spec.length_scale),
                &mut spec_local.center_strategy,
            )?;
            let x = frame.coordinates;
            let realized_input_scale = frame.input_scale;
            let length_scale_eff = frame
                .length_scale
                .expect("MeasureJet declares a required length-scale coordinate");
            spec_local.length_scale = length_scale_eff.standardized_value();
            let mut result = build_measure_jet_basis(x.view(), &spec_local)?;
            if let BasisMetadata::MeasureJet {
                input_scale: metadata_scale,
                ..
            } = &mut result.metadata
            {
                *metadata_scale = realized_input_scale;
            }
            result
        }
        SmoothBasisSpec::Matern {
            feature_cols,
            spec,
            input_scale,
        } => {
            if term.shape != ShapeConstraint::None {
                if feature_cols.len() != 1 {
                    crate::bail_invalid_basis!(
                        "shape={} for term '{}' on Matern basis requires exactly 1 feature axis; found {}",
                        term.shape,
                        term.name,
                        feature_cols.len()
                    );
                }
            }
            let original_length_scale = spec.length_scale.resolved().ok_or_else(|| {
                BasisError::InvalidInput(format!(
                    "term '{}' reached Matérn construction before its Auto length scale was resolved",
                    term.name
                ))
            })?;
            let mut spec_local = spec.clone();
            let frame = term.basis.scale_contract().normalize_euclidean_frame(
                select_columns(data, feature_cols)?,
                *input_scale,
                Some(original_length_scale),
                &mut spec_local.center_strategy,
            )?;
            let x = frame.coordinates;
            let realized_input_scale = frame.input_scale;
            let length_scale_eff = frame
                .length_scale
                .expect("Matérn declares a required length-scale coordinate");
            spec_local
                .length_scale
                .set_resolved(length_scale_eff.standardized_value());
            let mut result = build_matern_basiswithworkspace(x.view(), &spec_local, workspace)?;
            if let BasisMetadata::Matern {
                input_scale: metadata_scale,
                length_scale,
                ..
            } = &mut result.metadata
            {
                *metadata_scale = realized_input_scale;
                *length_scale = crate::OriginalUnits::new(original_length_scale);
            }
            result
        }
        SmoothBasisSpec::Duchon {
            feature_cols,
            spec,
            input_scale,
        } => {
            if term.shape != ShapeConstraint::None {
                if feature_cols.len() != 1 {
                    crate::bail_invalid_basis!(
                        "shape={} for term '{}' on Duchon basis requires exactly 1 feature axis; found {}",
                        term.shape,
                        term.name,
                        feature_cols.len()
                    );
                }
            }
            let mut spec_local = spec.clone();
            let original_length_scale = spec.hybrid_length_scale()?;
            let frame = term.basis.scale_contract().normalize_euclidean_frame(
                select_columns(data, feature_cols)?,
                *input_scale,
                original_length_scale,
                &mut spec_local.center_strategy,
            )?;
            let x = frame.coordinates;
            let realized_input_scale = frame.input_scale;
            // The standardized-frame value replaces the numeric scale only; its
            // owner (Auto / Fixed) travels with it unchanged.
            if let (Some(scale), Some(standardized)) =
                (spec_local.length_scale.as_mut(), frame.length_scale)
            {
                scale.set_resolved(standardized.standardized_value());
            }
            // The Duchon input axis is standardized in place above (`x → x/σ`,
            // scale-only, no centering). A 1-D cyclic boundary `[start, end)`
            // declared in ORIGINAL covariate units must move into that same
            // standardized frame, or the periodic wrap in
            // `build_periodic_duchon_basis_1d` (which the cyclic-boundary
            // dispatch in `build_duchon_basis_uncached` normalizes onto) folds
            // the standardized coordinate against an original-unit period: the
            // seam never closes and the basis silently degrades to
            // non-periodic (#1074: `duchon(x, periodic=true)` predictions
            // diverged across the wrap, f(0) ≠ f(2π)). Rescale by the same
            // 1/σ applied to the data so training and predict share one
            // periodic geometry.
            if let crate::basis::OneDimensionalBoundary::Cyclic { start, end } =
                spec_local.boundary.clone()
            {
                spec_local.boundary = crate::basis::OneDimensionalBoundary::Cyclic {
                    start: realized_input_scale
                        .to_standardized_units(crate::OriginalUnits::new(start))
                        .standardized_value(),
                    end: realized_input_scale
                        .to_standardized_units(crate::OriginalUnits::new(end))
                        .standardized_value(),
                };
            }
            // The SAME original-units-vs-standardized-frame reasoning applies
            // to `spec.periodic` (the per-axis period vector the position API
            // and mixed-periodicity tensor paths use): each declared period is
            // in original covariate units and must be divided by that axis's
            // uniform input scale, or the wrap folds standardized coordinates against an
            // original-unit period (the #1074 seam failure, previously fixed
            // only for the 1-D `boundary` spelling above).
            if let Some(periods) = spec_local.periodic.as_mut() {
                for axis_period in periods {
                    if let Some(period) = axis_period.as_mut() {
                        *period = realized_input_scale
                            .to_standardized_units(crate::OriginalUnits::new(*period))
                            .standardized_value();
                    }
                }
            }
            if matches!(
                spec_local.identifiability,
                SpatialIdentifiability::OrthogonalToParametric
            ) {
                spec_local.identifiability = SpatialIdentifiability::None;
            }
            let mut result = build_duchon_basiswithworkspace(x.view(), &spec_local, workspace)?;
            if let BasisMetadata::Duchon {
                input_scale: metadata_scale,
                length_scale,
                periodic,
                ..
            } = &mut result.metadata
            {
                *metadata_scale = realized_input_scale;
                *length_scale = original_length_scale.map(crate::OriginalUnits::new);
                // Same convention as `length_scale`: metadata (and hence the
                // frozen replay spec design_freezing copies it into) always
                // stores the period in ORIGINAL covariate units, and the
                // standardization rescale above recomputes the standardized
                // period fresh from `input_scale` on EVERY build — fresh fit
                // and frozen replay alike — so the compensation stays
                // idempotent with no fit-vs-replay branch. Leaving the
                // builder-resolved (standardized-frame) period here would
                // double-divide on replay. Invariant this relies on: every
                // producer that sets a Cyclic `boundary` also sets
                // `spec.periodic` from the same original-units source (the
                // formula DSL does; see `parse_periodic_axes_option` /
                // `parse_cyclic_boundary` in term_builder.rs), so the pristine
                // `spec.periodic` is a valid original-units record for the
                // boundary spelling too.
                if spec.periodic.is_some() || spec.boundary.period().is_some() {
                    *periodic = spec
                        .periodic
                        .clone()
                        .or_else(|| spec.boundary.period().map(|(_, _, p)| vec![Some(p)]));
                }
            }
            result
        }
        SmoothBasisSpec::Pca {
            feature_cols,
            basis_matrix,
            centered,
            center_mean,
            pca_basis_path,
            chunk_size,
        } => {
            if term.shape != ShapeConstraint::None {
                crate::bail_invalid_basis!(
                    "shape={} for term '{}' is not supported on Pca basis",
                    term.shape,
                    term.name
                );
            }
            build_pca_smooth_basis(
                data,
                feature_cols,
                basis_matrix,
                *centered,
                center_mean.as_ref(),
                pca_basis_path.as_ref(),
                *chunk_size,
            )?
        }
        SmoothBasisSpec::TensorBSpline { feature_cols, spec } => {
            build_tensor_bspline_basis(data, feature_cols, spec, realize_penalties)?
        }
        SmoothBasisSpec::ByVariable { .. } => {
            crate::bail_invalid_basis!(
                "internal: ByVariable smooths must return before inner basis dispatch"
            );
        }
        SmoothBasisSpec::BySmooth { .. } => {
            crate::bail_invalid_basis!("internal: BySmooth smooths must be lowered to ByVariable before inner basis dispatch"
                    .to_string(),);
        }
        SmoothBasisSpec::FactorSmooth { spec } => {
            if term.shape != ShapeConstraint::None {
                crate::bail_invalid_basis!(
                    "shape={} is unsupported for factor smooth term '{}'",
                    term.shape,
                    term.name
                );
            }
            return build_factor_smooth(data, spec, &term.name, workspace);
        }
    };

    // The Matérn design ALWAYS uses the operator-collocation {mass, tension,
    // stiffness} penalty triplet, overriding whatever penalty
    // `build_matern_basis_seeded` produced for the `double_penalty` flag.
    //
    // #1074 investigated swapping this for the genuine RKHS kernel penalty
    // `β' K_CC β` (mgcv `bs="gp"` / fields kriging) on the theory that the
    // operator triplet under-smooths the rougher half-integer kernels. MSI
    // truth-recovery measurement REFUTED that: the kernel penalty did NOT
    // improve ν=3/2 recovery (`matern(x,nu=1.5)` RMSE-vs-truth stayed 0.0554)
    // and it REGRESSED the high-frequency-init guard — `matern(x,nu≥5/2)` on
    // sin(2π·8·x) collapsed (span 0.53, RMSE 0.70) because the single RKHS
    // norm over-smooths a high-frequency truth where the Sobolev-order operator
    // dials do not. The operator triplet is therefore retained as the Matérn
    // penalty, and the κ-optimizer re-key / ψ-derivative paths route through the
    // same triplet builder so the block count stays ψ-stable (#1270).
    //
    // A design-only build of a frozen chart skips the override and the
    // renormalization below.
    if !realize_penalties {
        built.active_penalties.clear();
        built.dropped_penalties.clear();
    } else if let SmoothBasisSpec::Matern { .. } = &term.basis {
        let filtered = matern_operator_penalty_triplet_from_metadata(&built.metadata)?;
        built.active_penalties = filtered.active;
        built.dropped_penalties = filtered.dropped;
    }

    if built.affine_offset.is_some() && term.shape != ShapeConstraint::None {
        crate::bail_invalid_basis!(
            "non-zero endpoint anchors cannot be combined with shape={} on term '{}': the coefficient cone constrains only the homogeneous spline and would not certify the final affine function",
            term.shape,
            term.name
        );
    }
    let p_local = built.design.ncols();
    let affine_offset = built.affine_offset;
    let mut metadata = built.metadata.clone();
    let design_t = built.design;
    let penalties_t = built.active_penalties;
    let mut dropped_penalties_t = built.dropped_penalties;
    if matches!(
        spatial_identifiability_policy(term),
        Some(SpatialIdentifiability::OrthogonalToParametric)
    ) {
        metadata = freeze_raw_spatial_metadata(metadata, design_t.ncols());
    }

    // The re-filter below numbers its input from zero, and its input is this
    // build's active penalties, so it hands back their numbering (#2953).
    let build_numbering: Vec<usize> = penalties_t
        .iter()
        .map(|penalty| penalty.info.original_index)
        .collect();
    let penalty_candidates = penalties_t
        .into_iter()
        .map(|penalty| -> Result<PenaltyCandidate, BasisError> {
            let ActivePenalty {
                matrix,
                op: op_in,
                info,
                ..
            } = penalty;
            let (matrix, c_new) = normalize_penalty_in_constrained_space(&matrix)?;
            let normalization_scale = info.normalization_scale * c_new;
            let op_scale = 1.0 / c_new;
            let kronecker_scale = 1.0 / c_new;
            // Frobenius rescale: wrap inner op in `ScaledPenaltyOp(1/c_new)`
            // so `op.as_dense() == matrix` post-normalization.
            let scaled_op = if op_scale > 0.0 && op_scale.is_finite() {
                op_in.map(|op| {
                    std::sync::Arc::new(crate::analytic_penalties::ScaledPenaltyOp::new(
                        op, op_scale,
                    ))
                        as std::sync::Arc<dyn crate::analytic_penalties::PenaltyOp>
                })
            } else {
                None
            };
            let kronecker_factors = info.kronecker_factors.map(|mut factors| {
                if let Some(first) = factors.first_mut() {
                    first.mapv_inplace(|v| v * kronecker_scale);
                }
                factors
            });
            // Re-attach the structural null frame the basis factory declared
            // (#2445, extended in #2761). This is the SECOND chokepoint where
            // `try_from_dense_psd` sees only a dense matrix — the first, in
            // `term_design`, already re-attaches — and a declaration dropped
            // here never reaches the double-penalty rebuild, which then decides
            // the ridge's existence by a rank test on the shipped matrix. For a
            // basis whose Primary loses numerical rank as an outer coordinate
            // moves (measure-jet's representer range: rank 47 of 48 at the auto
            // seed, 14 of 48 at 8x it), that turns the penalty TOPOLOGY into a
            // function of ψ and aborts the incremental realizer mid-search.
            // A positive Frobenius rescale does not move a null space, so the
            // frame transports verbatim through this chart.
            let structural_null_frame = info.structural_null_frame;
            let matrix = ConstructiveQuadratic::try_from_dense_psd(
                matrix,
                "shape-constrained transformed penalty",
            )?;
            let matrix = match structural_null_frame {
                Some(frame) => matrix.with_structural_null_frame(
                    frame,
                    "renormalized smooth penalty structural frame",
                )?,
                None => matrix,
            };
            Ok(PenaltyCandidate {
                matrix,
                source: info.source,
                normalization_scale,
                kronecker_factors,
                op: scaled_op,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let filtered = crate::basis::filter_penalty_candidates(penalty_candidates)?
        .with_build_numbering(&build_numbering)?;
    dropped_penalties_t.extend(filtered.dropped);
    // A single 1-D atom was built in its centred cone chart and is realized as
    // coordinate bounds there; conjunctions and per-margin tensor cones enter
    // the solver as exact inequality rows mapped into this build's chart.
    let (shape_lower_bounds, shape_linear_constraints) =
        match plan_shape_realization(term, &metadata, p_local)? {
            ShapeRealization::Unconstrained => (None, None),
            ShapeRealization::Box(bounds) => (Some(bounds), None),
            ShapeRealization::Linear(constraints) => (None, Some(constraints)),
        };
    // Joint-null absorption rotation. Fresh fit specs compute Q from the final
    // per-smooth penalty set (after all in-smooth reparameterizations have
    // already been applied). Frozen specs already carry the complete realized
    // coefficient chart in their `FrozenTransform`; recomputing Q there would
    // rotate an already-frozen chart a second time and desynchronize value
    // rebuilds from derivative operators.
    // A frozen parametric residualization is the fit's whole collection-chart
    // decision, `Q` included: its spec carries the fit's rotation, so an absent
    // one means the fit applied none (#3001).
    let joint_null_rotation = match term.joint_null_rotation.clone() {
        Some(persisted) => Some(persisted),
        None if smooth_has_frozen_identifiability(term) => None,
        None if term.frozen_parametric_residualization.is_some() => None,
        None => crate::basis::compute_joint_null_rotation(&filtered.active)?,
    };

    Ok(LocalSmoothTermBuild {
        dim: p_local,
        design: design_t,
        affine_offset,
        active_penalties: filtered.active,
        joint_null_rotation,
        dropped_penalties: dropped_penalties_t,
        metadata,
        linear_constraints: shape_linear_constraints,
        shape_lower_bounds,
    })
}

pub(crate) fn build_smooth_design_withworkspace_unvalidated(
    data: ArrayView2<'_, f64>,
    terms: &[SmoothTermSpec],
    workspace: &mut crate::basis::BasisWorkspace,
) -> Result<RawSmoothDesign, BasisError> {
    let mut planned_blocks = plan_joint_spatial_centers_for_term_blocks(data, &[terms.to_vec()])?;
    let planned_terms = planned_blocks.pop().ok_or_else(|| {
        BasisError::InvalidInput(
            "joint spatial center planner returned no smooth blocks".to_string(),
        )
    })?;
    build_smooth_design_from_planned_terms(
        data,
        &planned_terms,
        workspace,
        SmoothPenaltyDemand::Realize,
    )
}

/// Build smooth terms after the sweep-level spatial planner has already run.
///
/// Joint model construction plans all response blocks together so compatible
/// spatial terms share one center selection. Re-entering the ordinary builder
/// used to plan each block a second time, repeating feature standardization,
/// center selection, and automatic length-scale initialization before every
/// block build.
pub(crate) fn build_smooth_design_from_planned_terms(
    data: ArrayView2<'_, f64>,
    planned_terms: &[SmoothTermSpec],
    workspace: &mut crate::basis::BasisWorkspace,
    demand: SmoothPenaltyDemand,
) -> Result<RawSmoothDesign, BasisError> {
    let policy = workspace.policy().clone();
    let local_builds: Vec<LocalSmoothTermBuild> = {
        use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
        planned_terms
            .par_iter()
            .map(|term| {
                let mut term_workspace = crate::basis::BasisWorkspace::with_policy(policy.clone());
                build_single_local_smooth_term_for(data, &term, &mut term_workspace, demand)
            })
            .collect::<Result<Vec<_>, _>>()?
    };

    let total_p: usize = local_builds.iter().map(|built| built.dim).sum();

    let mut local_designs: Vec<DesignMatrix> = Vec::with_capacity(local_builds.len());
    let mut affine_offset = Array1::<f64>::zeros(data.nrows());
    let mut terms_out = Vec::<SmoothTerm>::with_capacity(planned_terms.len());
    let mut penalties_global = Vec::<BlockwisePenalty>::new();
    let mut nullspace_dims_global = Vec::<usize>::new();
    let mut penaltyinfo_global = Vec::<PenaltyBlockInfo>::new();
    let mut dropped_penaltyinfo_global = Vec::<DroppedPenaltyBlockInfo>::new();
    let mut coefficient_lower_bounds = Array1::<f64>::from_elem(total_p, f64::NEG_INFINITY);
    let mut any_bounds = false;
    // Each linear-constraint row only touches the current term's column slice.
    // Track `(col_start, col_end, local_row_values)` and assemble the final
    // dense `Array2` in one pass, avoiding per-row `Array1::zeros(total_p)`
    // allocation plus a row-by-row copy at the end.
    let mut linear_constraintsrows: Vec<(usize, usize, Array1<f64>)> = Vec::new();
    let mut linear_constraints_b: Vec<f64> = Vec::new();

    let mut col_start = 0usize;
    for (term, mut built) in planned_terms.iter().zip(local_builds.into_iter()) {
        let p_local = built.dim;
        let col_end = col_start + p_local;
        let lb_local = built.shape_lower_bounds.take();

        // Stage-2 joint-null absorption rotation. Fired *before* the
        // penalty / design / global aggregation loops below so that every
        // subsequent reference to `built.active_penalties` and `built.design`
        // sees the post-rotation values.
        //
        // The math: when the smooth's joint penalty `Σ_k S_k` has a
        // non-trivial null space, eigh selects `Q = [U_range | U_null]`
        // with null columns at the tail. Setting `β_raw = Q · γ` and
        // applying:
        //     design        ← X · Q
        //     penalties[k]  ← Qᵀ · S_k · Q   (block-diag, zero null tail)
        // yields a model whose fitted γ is invariant to the rotation
        // (since likelihood depends only on `X · β_raw = X · Q · γ`), but
        // whose penalty is full-rank on the range columns. The large-scale
        // failing case (cert refusal in the joint-Newton inner solve)
        // resolves because `H_pen = H_loglik + S` becomes full rank on
        // the smooth's range columns.
        //
        // Rotation is suppressed when the smooth carries coordinate-wise
        // shape constraints (`lb_local` or `built.linear_constraints`):
        // those encode a cone in the original coordinate system and a
        // general orthogonal rotation breaks the cone geometry. Smooths
        // with shape constraints typically have full-rank joint penalty
        // (their structural shape comes from the cone, not from null
        // directions in the penalty), so suppression is rarely a loss.
        //
        // `applied_rotation` carries the Q that was applied (or `None`
        // if no rotation fired). It is persisted onto `SmoothTerm` below
        // so prediction-side `X_new_raw · Q` replay can reproduce the
        // exact rotation. Persistence through the saved-model artifact
        // is a follow-up — see the doc on `SmoothTerm.joint_null_rotation`.
        let applied_rotation: Option<crate::basis::JointNullRotation> = match (
            built.joint_null_rotation.take(),
            lb_local.is_some(),
            built.linear_constraints.is_some(),
        ) {
            (Some(rot), false, false) => {
                let q = &rot.rotation;
                built.design =
                    apply_smooth_transform_to_design(built.design.clone(), q, &term.name)?;
                for penalty in &mut built.active_penalties {
                    let qt_s = gam_linalg::faer_ndarray::fast_atb(q, &penalty.matrix);
                    penalty.matrix = gam_linalg::faer_ndarray::fast_ab(&qt_s, q);
                    penalty.null_eigenvectors = penalty
                        .null_eigenvectors
                        .as_ref()
                        .map(|basis| gam_linalg::faer_ndarray::fast_atb(q, basis));
                    // The energy factor is a congruence away exactly as the
                    // matrix is: coordinates transform as `v = Q v′`, so a factor
                    // whose rows act on the old coordinates acts as `A·Q` on the
                    // new ones, and `(AQ)ᵀ(AQ) = QᵀAᵀAQ = QᵀSQ` is the rotated
                    // matrix above. Left behind, it would describe a different
                    // chart's penalty and the rank read from it would be a rank
                    // for a block nobody prices.
                    penalty.info.energy_factor = penalty
                        .info
                        .energy_factor
                        .as_ref()
                        .map(|factor| gam_linalg::faer_ndarray::fast_ab(factor, q));
                    // `Q` is orthogonal, so `null(Qᵀ S Q) = Qᵀ null(S)` and the
                    // image of an orthonormal frame is orthonormal — a declared
                    // structural null frame transports EXACTLY here (unlike the
                    // non-orthogonal shape-constraint chart in
                    // `build_single_local_smooth_term`, which has to withdraw
                    // it). Rotating it alongside `null_eigenvectors`
                    // is what keeps the declaration a statement about the same
                    // subspace after the rotation instead of a stale frame in
                    // the pre-rotation coordinates (#2761).
                    penalty.info.structural_null_frame = penalty
                        .info
                        .structural_null_frame
                        .as_ref()
                        .map(|frame| gam_linalg::faer_ndarray::fast_atb(q, frame));
                    penalty.op = None;
                    penalty.info.kronecker_factors = None;
                }
                Some(rot)
            }
            (Some(_), _, _) => None,
            (None, _, _) => None,
        };

        for active_penalty in &built.active_penalties {
            let global_index = penalties_global.len();
            penalties_global.push(
                BlockwisePenalty::new(col_start..col_end, active_penalty.matrix.clone())
                    .with_op(active_penalty.op.clone())
                    .with_energy_factor(active_penalty.info.energy_factor.clone()),
            );
            nullspace_dims_global.push(active_penalty.nullity);
            penaltyinfo_global.push(PenaltyBlockInfo {
                global_index,
                termname: Some(term.name.clone()),
                penalty: active_penalty.info.clone(),
            });
        }
        for info in &built.dropped_penalties {
            dropped_penaltyinfo_global.push(DroppedPenaltyBlockInfo {
                termname: Some(term.name.clone()),
                penalty: info.clone(),
            });
        }

        if let Some(lin_local) = &built.linear_constraints {
            for r in 0..lin_local.a.nrows() {
                linear_constraintsrows.push((col_start, col_end, lin_local.a.row(r).to_owned()));
                linear_constraints_b.push(lin_local.b[r]);
            }
        }
        if let Some(lb_local) = &lb_local {
            coefficient_lower_bounds
                .slice_mut(s![col_start..col_end])
                .assign(lb_local);
            any_bounds = true;
        }

        if let Some(term_offset) = built.affine_offset.as_ref() {
            if term_offset.len() != data.nrows() {
                crate::bail_dim_basis!(
                    "smooth term '{}' affine offset has {} rows but the realized data has {}",
                    term.name,
                    term_offset.len(),
                    data.nrows()
                );
            }
            affine_offset += term_offset;
        }

        // Move the per-term design out of `built` rather than cloning it.
        local_designs.push(built.design);

        terms_out.push(SmoothTerm {
            parametric_residualization: None,
            name: term.name.clone(),
            coeff_range: col_start..col_end,
            shape: term.shape.clone(),
            active_penalties: built.active_penalties,
            dropped_penalties: built.dropped_penalties,
            metadata: built.metadata,
            lower_bounds_local: lb_local,
            linear_constraints_local: built.linear_constraints,
            joint_null_rotation: applied_rotation,
            unabsorbed_global_orthogonality: None,
            // The RAW build precedes the global step, so it decides no gauge;
            // `apply_global_smooth_identifiability` fills this in (#2747).
            collection_gauge: None,
        });

        col_start = col_end;
    }

    assert_eq!(
        penalties_global.len(),
        nullspace_dims_global.len(),
        "global smooth penalty/nullspace bookkeeping diverged"
    );
    assert_eq!(
        penalties_global.len(),
        penaltyinfo_global.len(),
        "global smooth penalty metadata bookkeeping diverged"
    );

    Ok(RawSmoothDesign {
        term_designs: local_designs,
        affine_offset,
        penalties: penalties_global,
        nullspace_dims: nullspace_dims_global,
        penaltyinfo: penaltyinfo_global,
        dropped_penaltyinfo: dropped_penaltyinfo_global,
        terms: terms_out,
        coefficient_lower_bounds: if any_bounds {
            Some(coefficient_lower_bounds)
        } else {
            None
        },
        linear_constraints: if linear_constraintsrows.is_empty() {
            None
        } else {
            let mut a = Array2::<f64>::zeros((linear_constraintsrows.len(), total_p));
            for (i, (cs, ce, values)) in linear_constraintsrows.iter().enumerate() {
                a.row_mut(i).slice_mut(s![*cs..*ce]).assign(values);
            }
            Some(LinearInequalityConstraints {
                a,
                b: Array1::from_vec(linear_constraints_b),
            })
        },
    })
}

// The unit-test modules of this file live in a sibling part-file so the
// production module stays under the `build.rs` line-count gate (#780). They
// are inlined here, in this module's own scope, so every `use super::…`
// inside them resolves exactly as it did before the move.
include!("term_specs_tests.rs");
