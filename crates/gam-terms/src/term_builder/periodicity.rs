//! Where the axes of a smooth wrap.
//!
//! `period=` gives the length of a wrapping axis and `origin=` the start of its
//! interval, each with one entry per variable. A period is itself the
//! declaration, so `period=[2*pi, none]` needs nothing beside it. `periodic=`
//! (`true`, or the indices of the wrapping axes) names an axis without giving its
//! length, for the smooths that can take the length from the data.

use std::collections::BTreeMap;

use super::parse_numeric_expr;
use crate::inference::formula_dsl::option_entries;

/// One wrapping axis, as far as the formula declares it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Wrap {
    pub(super) origin: Option<f64>,
    pub(super) period: Option<f64>,
}

impl Wrap {
    /// `(start, length)` for a basis that wraps by definition, whose interval is
    /// the observed one unless declared.
    pub(super) fn or_observed(self, (min, max): (f64, f64)) -> Result<(f64, f64), String> {
        let period = self.period.unwrap_or(max - min);
        if !(period.is_finite() && period > 0.0) {
            return Err(format!(
                "the smooth takes its period from the data, which only span [{min}, {max}]; give \
                 the period, e.g. period=24"
            ));
        }
        Ok((self.origin.unwrap_or(min), period))
    }

    /// `(start, length)` for an axis that is open unless the formula says
    /// otherwise. The observed range is not a stand-in there: it falls short of
    /// the period by the gap at the seam, and by a different amount in each sample.
    pub(super) fn declared(self, min: f64, variable: &str) -> Result<(f64, f64), String> {
        let period = self.period.ok_or_else(|| {
            format!(
                "`{variable}` wraps but the formula does not give its period, which the smooth \
                 requires; add period=<length>, e.g. period=2*pi"
            )
        })?;
        Ok((self.origin.unwrap_or(min), period))
    }
}

/// Whether the options make some axis wrap. An entry that does not parse counts,
/// and is refused when the smooth is built.
pub(super) fn declares_a_wrap(options: &BTreeMap<String, String>) -> bool {
    options.contains_key("period")
        || options.get("periodic").is_some_and(|raw| {
            option_entries(raw).iter().any(|entry| !entry.eq_ignore_ascii_case("false"))
        })
}

/// The wrap of each variable, `None` for an open axis. `cyclic` marks the axes
/// whose basis wraps by definition.
pub(super) fn parse_wraps(
    options: &BTreeMap<String, String>,
    vars: &[String],
    cyclic: &[bool],
) -> Result<Vec<Option<Wrap>>, String> {
    let flags = parse_periodic_flags(options, vars)?;
    let named: Vec<bool> = (0..vars.len())
        .map(|axis| cyclic[axis] || flags.as_ref().is_some_and(|flags| flags[axis]))
        .collect();
    let periods = parse_axis_numbers(options, "period", vars, &named)?;
    let mut wraps = Vec::with_capacity(vars.len());
    for (axis, var) in vars.iter().enumerate() {
        if let Some(period) = periods[axis].filter(|period| *period <= 0.0) {
            return Err(format!("the period of `{var}` must be positive, got {period}"));
        }
        let wraps_anyway = cyclic[axis] || periods[axis].is_some();
        if wraps_anyway && flags.as_ref().is_some_and(|flags| !flags[axis]) {
            return Err(format!(
                "periodic= leaves `{var}` open, but the smooth gives it a {}; drop one of the two",
                if cyclic[axis] { "cyclic basis" } else { "period" }
            ));
        }
        wraps.push(
            (named[axis] || wraps_anyway).then_some(Wrap { origin: None, period: periods[axis] }),
        );
    }
    let wrapping: Vec<bool> = wraps.iter().map(Option::is_some).collect();
    let origins = parse_axis_numbers(options, "origin", vars, &wrapping)?;
    for ((wrap, origin), var) in wraps.iter_mut().zip(origins).zip(vars) {
        match (wrap, origin) {
            (Some(wrap), origin) => wrap.origin = origin,
            (None, None) => {}
            (None, Some(_)) => {
                return Err(format!(
                    "origin= is the start of a period, and `{var}` declares no period; add \
                     period=<length> or drop origin="
                ));
            }
        }
    }
    Ok(wraps)
}

/// `periodic=`: one flag for every axis, one per axis, or the indices of the axes
/// that wrap.
fn parse_periodic_flags(
    options: &BTreeMap<String, String>,
    vars: &[String],
) -> Result<Option<Vec<bool>>, String> {
    let Some(raw) = options.get("periodic") else {
        return Ok(None);
    };
    let entries = option_entries(raw);
    let flags: Option<Vec<bool>> =
        entries.iter().map(|entry| entry.to_ascii_lowercase().parse::<bool>().ok()).collect();
    match flags {
        Some(flags) if flags.len() == 1 => return Ok(Some(vec![flags[0]; vars.len()])),
        Some(flags) if flags.len() == vars.len() && !flags.is_empty() => return Ok(Some(flags)),
        _ => {}
    }
    let mut wraps = vec![false; vars.len()];
    for entry in &entries {
        match entry.parse::<usize>().ok().and_then(|axis| wraps.get_mut(axis)) {
            Some(wrap) if !*wrap => *wrap = true,
            _ => {
                return Err(format!(
                    "option `periodic={raw}` must be true, false, or a list of different axis \
                     numbers from 0 to {}, such as periodic=[0]",
                    vars.len() - 1
                ));
            }
        }
    }
    if entries.is_empty() {
        return Err(format!("option `periodic={raw}` names no axis"));
    }
    Ok(Some(wraps))
}

/// A numeric option with one entry per variable, `none` where it does not apply.
/// A single entry belongs to the only variable, or to the only one in `wrapping`.
fn parse_axis_numbers(
    options: &BTreeMap<String, String>,
    key: &str,
    vars: &[String],
    wrapping: &[bool],
) -> Result<Vec<Option<f64>>, String> {
    let Some(raw) = options.get(key) else {
        return Ok(vec![None; vars.len()]);
    };
    let values = option_entries(raw)
        .into_iter()
        .map(|entry| {
            if entry.eq_ignore_ascii_case("none") {
                return Ok(None);
            }
            match parse_numeric_expr(entry) {
                Ok(value) if value.is_finite() => Ok(Some(value)),
                _ => Err(format!(
                    "option `{key}={raw}` is not a valid number; use a finite value such as 24 \
                     or 2*pi"
                )),
            }
        })
        .collect::<Result<Vec<_>, String>>()?;
    if values.len() == vars.len() {
        return Ok(values);
    }
    let mut axes = (0..vars.len()).filter(|&axis| wrapping[axis]);
    if let (&[value], Some(axis), None) = (values.as_slice(), axes.next(), axes.next()) {
        let mut out = vec![None; vars.len()];
        out[axis] = value;
        return Ok(out);
    }
    Err(format!(
        "option `{key}={raw}` does not say which variable each value belongs to; write one entry \
         per variable ({}), with none where it does not apply",
        vars.join(", ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wraps(pairs: &[(&str, &str)], cyclic: &[bool]) -> Result<Vec<Option<Wrap>>, String> {
        let options = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        let vars: Vec<String> = ["theta", "h"][..cyclic.len()].iter().map(|v| v.to_string()).collect();
        parse_wraps(&options, &vars, cyclic)
    }

    fn wrap(origin: Option<f64>, period: Option<f64>) -> Option<Wrap> {
        Some(Wrap { origin, period })
    }

    #[test]
    fn a_period_is_the_declaration() {
        let tau = std::f64::consts::TAU;
        for (options, expected) in [
            (&[("k", "8")][..], None),
            (&[("period", "24")], wrap(None, Some(24.0))),
            (&[("period", "2*pi"), ("origin", "0")], wrap(Some(0.0), Some(tau))),
            (&[("period", "[2π]"), ("periodic", "[0]")], wrap(None, Some(tau))),
            (&[("periodic", "true")], wrap(None, None)),
            (&[("periodic", "false")], None),
            (&[("period", "none")], None),
        ] {
            assert_eq!(wraps(options, &[false]), Ok(vec![expected]), "{options:?}");
        }
        for (options, expected) in [
            (&[("period", "[2*pi, None]")][..], [wrap(None, Some(tau)), None]),
            (&[("period", "c(none, 24)"), ("origin", "[none, -12]")], [None, wrap(Some(-12.0), Some(24.0))]),
            (&[("periodic", "[0]"), ("period", "2*pi"), ("origin", "0")], [wrap(Some(0.0), Some(tau)), None]),
            (&[("periodic", "[true, false]")], [wrap(None, None), None]),
            (&[("periodic", "[0, 1]"), ("period", "[τ, 7]")], [wrap(None, Some(tau)), wrap(None, Some(7.0))]),
        ] {
            assert_eq!(wraps(options, &[false; 2]), Ok(expected.to_vec()), "{options:?}");
        }
        assert_eq!(wraps(&[("origin", "3")], &[true]), Ok(vec![wrap(Some(3.0), None)]));
        assert_eq!(wraps(&[("period", "24")], &[false, true]), Ok(vec![None, wrap(None, Some(24.0))]));
    }

    #[test]
    fn a_declaration_that_cannot_be_honoured_is_refused() {
        for (options, cyclic, expected) in [
            (&[("period", "24")][..], &[false, false][..], "which variable"),
            (&[("origin", "0")], &[false], "declares no period"),
            (&[("period", "[7, none]"), ("origin", "[0, 0]")], &[false, false], "`h` declares no period"),
            (&[("periodic", "false"), ("period", "24")], &[false], "drop one of the two"),
            (&[("periodic", "[0]"), ("period", "[7, 24]")], &[false, false], "leaves `h` open"),
            (&[("periodic", "[0]")], &[false, true], "cyclic basis"),
            (&[("period", "-1")], &[false], "must be positive"),
            (&[("period", "banana")], &[false], "`period=banana` is not a valid number"),
            // Were this a 0/1 mask, `[0, 1]` would have two meanings.
            (&[("periodic", "c(1, 1)")], &[false, false], "different axis numbers"),
            (&[("periodic", "[2]")], &[false, false], "from 0 to 1"),
            (&[("periodic", "[]")], &[false], "names no axis"),
            (&[("periodic", "maybe")], &[false], "must be true, false"),
        ] {
            let error = wraps(options, cyclic).expect_err(&format!("{options:?}"));
            assert!(error.contains(expected), "{options:?}: {error}");
        }
    }

    #[test]
    fn only_a_cyclic_basis_takes_its_period_from_the_data() {
        assert_eq!(Wrap::default().or_observed((1.0, 13.0)), Ok((1.0, 12.0)));
        assert!(Wrap::default().or_observed((1.0, 1.0)).is_err());
        assert_eq!(Wrap { origin: None, period: Some(24.0) }.declared(0.5, "t"), Ok((0.5, 24.0)));
        let error = Wrap::default().declared(0.0, "t").expect_err("no period");
        assert!(error.contains("`t`") && error.contains("period=<length>"), "{error}");
    }
}
