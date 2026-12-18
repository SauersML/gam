//! One spelling per behavior (SPEC R25).
//!
//! The formula surface accepts exactly one spelling for each smooth type,
//! option key, option value and term function. The tables below list the
//! other spellings that once meant the same thing, or mean it in mgcv or
//! pyGAM, each paired with its canonical spelling. They are not accepted:
//! parsing refuses them with an error that names the canonical spelling, so a
//! user who types one learns the single supported form instead of getting a
//! silent alias.

use std::collections::BTreeMap;

use crate::inference::formula_dsl::option_entries;

/// `(refused spelling, canonical spelling)`.
pub(crate) type RemovedSpelling = (&'static str, &'static str);

/// `bs=` smooth-type values (also tensor-margin `bs=` vector entries).
pub(crate) const SMOOTH_TYPES: &[RemovedSpelling] = &[
    ("tp", "tps"),
    ("thinplate", "tps"),
    ("thin-plate", "tps"),
    ("bs", "ps"),
    ("bspline", "ps"),
    ("p-spline", "ps"),
    ("ds", "duchon"),
    ("sos", "sphere"),
    ("s2", "sphere"),
    ("gp", "matern"),
    ("cs", "cr"),
    ("cc", "cyclic"),
    ("cp", "cyclic"),
    ("cyclic-ps", "cyclic"),
    ("periodic", "cyclic"),
    ("curvature", "curv"),
    ("constant_curvature", "curv"),
    ("mkappa", "curv"),
    // A smooth of its own once; `duchon` serves the data it was for.
    ("mjs", "duchon"),
];

/// Option keys of smooth terms.
pub(crate) const SMOOTH_OPTION_KEYS: &[RemovedSpelling] = &[
    ("type", "bs"),
    ("basis_dim", "k"),
    ("basis-dim", "k"),
    ("basisdim", "k"),
    ("m", "penalty_order"),
    ("kernel", "method"),
    ("cyclic", "periodic"),
    ("periods", "period"),
    ("origins", "origin"),
    ("period_origin", "origin"),
    ("domain_origin", "origin"),
    ("boundary", "bc"),
    ("boundary_conditions", "bc"),
    ("left_bc", "bc_left"),
    ("start_bc", "bc_left"),
    ("bc_start", "bc_left"),
    ("right_bc", "bc_right"),
    ("end_bc", "bc_right"),
    ("bc_end", "bc_right"),
    ("anchor_value", "anchor"),
    ("left_anchor", "anchor_left"),
    ("right_anchor", "anchor_right"),
    ("knotplacement", "knot_placement"),
    ("l", "max_degree"),
    ("l_max", "lmax"),
    ("p", "power"),
    ("nullspace_order", "order"),
    ("n_splines", "k"),
    ("spline_order", "degree"),
    ("constraints", "shape"),
];

/// Smooth options that said in two keys, or for one end, what other options say,
/// and options of other packages that never did anything here.
const REPLACED_SMOOTH_OPTIONS: &[(&[&str], &str)] = &[
    (
        &["period_start", "period_end", "start", "end"],
        "give the length of the period and where it starts, e.g. period=24, origin=0",
    ),
    (&["side"], "use `bc_left` or `bc_right`"),
    (&["units"], "angles are in degrees unless radians=true"),
    (
        &["sp", "fx", "lam"],
        "REML chooses how smooth every term is; k= limits how far it can bend",
    ),
    (
        &["d"],
        "every margin of te() has one variable; duchon(x, y, t, scale_dims=true) takes them \
         together and learns how much each one matters",
    ),
    (
        &["pc"],
        "a curve averages to zero over the rows; bc_left=anchored or bc_right=anchored fixes \
         it at one end",
    ),
    (&["xt"], "write the options of a basis in the term itself"),
    (
        &["id"],
        "every smooth has its own smoothing parameters; s(x, g, bs=\"fs\") shares them between \
         the levels of g",
    ),
    (
        &["ordered"],
        "by= fits one curve per level; s(x) + s(g, x, bs=\"sz\") fits a common curve and the \
         deviation of every level from it",
    ),
];

/// `method=` values of the sphere smooth.
pub(crate) const SPHERE_METHODS: &[RemovedSpelling] = &[
    ("wahba", "sobolev"),
    ("wahba_sobolev", "sobolev"),
    ("wahba-sobolev", "sobolev"),
    ("spherical_harmonic", "harmonic"),
    ("spherical-harmonic", "harmonic"),
];

/// `shape=` values.
pub(crate) const SHAPES: &[RemovedSpelling] = &[
    ("monotone-increasing", "monotone_increasing"),
    ("monotonic_increasing", "monotone_increasing"),
    ("increasing", "monotone_increasing"),
    ("mono_inc", "monotone_increasing"),
    ("mpi", "monotone_increasing"),
    ("monotone-decreasing", "monotone_decreasing"),
    ("monotonic_decreasing", "monotone_decreasing"),
    ("decreasing", "monotone_decreasing"),
    ("mono_dec", "monotone_decreasing"),
    ("mpd", "monotone_decreasing"),
    ("cvx", "convex"),
    ("cx", "convex"),
    ("ccv", "concave"),
    ("cv", "concave"),
];

/// Formula term functions.
pub(crate) const TERM_FUNCTIONS: &[RemovedSpelling] = &[
    ("smooth", "s"),
    ("thinplate", "tps"),
    ("thin_plate", "tps"),
    ("sos", "sphere"),
    ("spherical", "sphere"),
    ("s2", "sphere"),
    ("constrain", "linear"),
    ("constraint", "linear"),
    ("box", "linear"),
    ("nonnegative_coef", "nonnegative"),
    ("nonpositive_coef", "nonpositive"),
    ("re", "group"),
    ("tensor", "te"),
    ("interaction", "te"),
    ("periodic", "cyclic"),
    ("cc", "cyclic"),
    ("cp", "cyclic"),
    // A smooth of its own once; `duchon` serves the data it was for.
    ("mjs", "duchon"),
    ("curvature", "curv"),
    ("constant_curvature", "curv"),
    ("mkappa", "curv"),
];

/// Option keys of the parametric term functions (`linear()`, `bounded()`).
pub(crate) const TERM_OPTION_KEYS: &[RemovedSpelling] =
    &[("lower", "min"), ("upper", "max"), ("pull", "prior")];

/// `bounded(..., prior=)` values. `none` was a second spelling of the flat
/// prior on the box of the coefficient, which is `uniform` (gam#3479).
pub(crate) const BOUNDED_PRIORS: &[RemovedSpelling] = &[
    ("none", "uniform"),
    ("log-jacobian", "uniform"),
    ("log_jacobian", "uniform"),
    ("jacobian", "uniform"),
];

/// The canonical spelling of a refused `spelling`, if `table` lists it.
pub(crate) fn canonical_for(table: &[RemovedSpelling], spelling: &str) -> Option<&'static str> {
    table
        .iter()
        .find(|(removed, _)| *removed == spelling)
        .map(|(_, canonical)| *canonical)
}

/// The error for a refused smooth-type value.
pub(crate) fn smooth_type_error(spelling: &str, canonical: &str) -> String {
    format!("unknown smooth type `{spelling}`; use `{canonical}`")
}

/// Strip surrounding whitespace and one layer of quotes from an option value.
fn bare_value(raw: &str) -> String {
    raw.trim()
        .trim_matches(|c| c == '"' || c == '\'')
        .trim()
        .to_ascii_lowercase()
}

/// Refuse every removed spelling in a smooth term's option map: removed option
/// keys, removed `bs=` smooth types (scalar or per-margin vector) and removed
/// sphere `method=` values.
///
/// `term` is the function the user wrote (`s`, `te`, `sphere`, ...), used only
/// in the message.
pub(crate) fn reject_removed_smooth_spellings(
    term: &str,
    options: &BTreeMap<String, String>,
) -> Result<(), String> {
    for key in options.keys() {
        if let Some(canonical) = canonical_for(SMOOTH_OPTION_KEYS, key) {
            return Err(format!("unknown option `{key}` in {term}(); use `{canonical}`"));
        }
        if let Some((_, advice)) =
            REPLACED_SMOOTH_OPTIONS.iter().find(|(keys, _)| keys.contains(&key.as_str()))
        {
            return Err(format!("unknown option `{key}` in {term}(); {advice}"));
        }
    }
    if let Some(raw) = options.get("bs") {
        for entry in option_entries(raw) {
            let entry = entry.to_ascii_lowercase();
            if let Some(canonical) = canonical_for(SMOOTH_TYPES, &entry) {
                return Err(smooth_type_error(&entry, canonical));
            }
        }
    }
    if let Some(raw) = options.get("method") {
        let value = bare_value(raw);
        if let Some(canonical) = canonical_for(SPHERE_METHODS, &value) {
            return Err(format!(
                "unknown sphere method `{value}` in {term}(); use `{canonical}`"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn every_table_maps_to_a_spelling_it_does_not_also_refuse() {
        for table in [
            SMOOTH_TYPES,
            SMOOTH_OPTION_KEYS,
            SPHERE_METHODS,
            TERM_FUNCTIONS,
            TERM_OPTION_KEYS,
            BOUNDED_PRIORS,
        ] {
            for (removed, canonical) in table {
                assert_ne!(removed, canonical);
                assert!(
                    canonical_for(table, canonical).is_none(),
                    "canonical `{canonical}` is itself refused"
                );
            }
        }
    }

    #[test]
    fn removed_smooth_spellings_name_the_canonical_one() {
        let cases: &[(&[(&str, &str)], &str)] = &[
            (&[("bs", "tp")], "unknown smooth type `tp`; use `tps`"),
            (&[("bs", "'gp'")], "unknown smooth type `gp`; use `matern`"),
            (&[("bs", "c('cc','ps')")], "unknown smooth type `cc`; use `cyclic`"),
            (&[("bs", "[ps, cs]")], "unknown smooth type `cs`; use `cr`"),
            (&[("basis_dim", "10")], "unknown option `basis_dim` in s(); use `k`"),
            (&[("type", "ps")], "unknown option `type` in s(); use `bs`"),
            (&[("m", "2")], "unknown option `m` in s(); use `penalty_order`"),
            (&[("kernel", "sobolev")], "unknown option `kernel` in s(); use `method`"),
            (&[("method", "wahba")], "unknown sphere method `wahba` in s(); use `sobolev`"),
            (&[("periods", "[7, none]")], "unknown option `periods` in s(); use `period`"),
            (&[("start_bc", "clamped")], "unknown option `start_bc` in s(); use `bc_left`"),
            (
                &[("period_end", "24")],
                "unknown option `period_end` in s(); give the length of the period and where it \
                 starts, e.g. period=24, origin=0",
            ),
            (&[("side", "left")], "unknown option `side` in s(); use `bc_left` or `bc_right`"),
            (&[("n_splines", "20")], "unknown option `n_splines` in s(); use `k`"),
            (
                &[("fx", "true")],
                "unknown option `fx` in s(); REML chooses how smooth every term is; k= limits how \
                 far it can bend",
            ),
            (
                &[("id", "1")],
                "unknown option `id` in s(); every smooth has its own smoothing parameters; \
                 s(x, g, bs=\"fs\") shares them between the levels of g",
            ),
        ];
        for (pairs, expected) in cases {
            let err = reject_removed_smooth_spellings("s", &opts(pairs)).unwrap_err();
            assert_eq!(&err, expected);
        }
    }

    #[test]
    fn canonical_smooth_spellings_pass() {
        for pairs in [
            &[("bs", "tps"), ("k", "10")][..],
            &[("bs", "c('cyclic','ps')"), ("penalty_order", "2")][..],
            &[("method", "sobolev"), ("bc", "clamped"), ("origin", "0")][..],
        ] {
            assert_eq!(reject_removed_smooth_spellings("s", &opts(pairs)), Ok(()));
        }
    }
}
