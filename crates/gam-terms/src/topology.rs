//! The candidates of a topology race: what each one writes into the
//! `s(..., bs=auto)` term of a formula.

use std::collections::BTreeMap;

use serde::Deserialize;

use crate::inference::automatic_formula::assemble_formula;
use crate::inference::formula_dsl::{
    CallArgSpec, SmoothKind, formula_rhs_terms, parse_function_call, strip_quotes,
};
use crate::smooth_descriptor::SmoothDescriptor;
use crate::term_builder::{
    PERIOD_ENDPOINT_OPTION_KEYS, PERIOD_LENGTH_OPTION_KEYS, PERIOD_ORIGIN_OPTION_KEYS,
    smooth_options_declare_periodic, split_list_option,
};

/// A topology with a name; its smooth has the formula's defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Topology {
    Euclidean,
    Circle,
    Sphere,
    Torus,
    Cylinder,
}

impl Topology {
    pub const ALL: [Self; 5] =
        [Self::Euclidean, Self::Circle, Self::Sphere, Self::Torus, Self::Cylinder];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Euclidean => "euclidean",
            Self::Circle => "circle",
            Self::Sphere => "sphere",
            Self::Torus => "torus",
            Self::Cylinder => "cylinder",
        }
    }

    /// Whether a smooth of `columns` columns can have this topology.
    pub const fn takes(self, columns: usize) -> bool {
        match self {
            Self::Euclidean => true,
            Self::Circle => columns == 1,
            Self::Sphere | Self::Torus | Self::Cylinder => columns == 2,
        }
    }
}

/// One entry of a race: a named topology, or a smooth with its settings.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "serde_json::Value")]
pub enum TopologyCandidate {
    Named(Topology),
    Smooth(SmoothDescriptor),
}

impl TryFrom<serde_json::Value> for TopologyCandidate {
    type Error = serde_json::Error;

    fn try_from(value: serde_json::Value) -> Result<Self, Self::Error> {
        if value.is_string() {
            serde_json::from_value(value).map(Self::Named)
        } else {
            serde_json::from_value(value).map(Self::Smooth)
        }
    }
}

/// A formula with one `s(..., bs=auto)` term.
///
/// The term's `period` and `origin` say how a closed axis wraps and `radians`
/// is the unit of a sphere, so they reach the named topologies that use them
/// and no other candidate. Every other option goes to every candidate.
pub struct AutoSmooth {
    response: String,
    terms: Vec<String>,
    position: usize,
    function: String,
    columns: Vec<String>,
    options: BTreeMap<String, String>,
}

impl AutoSmooth {
    /// The `bs=auto` term of `formula`, or `None` if it has none.
    pub fn find(formula: &str) -> Result<Option<Self>, String> {
        let (response, terms) = formula_rhs_terms(formula)?;
        let mut found = None;
        for (position, term) in terms.iter().enumerate() {
            // A term that is no call has no options.
            let Ok(call) = parse_function_call(term) else {
                continue;
            };
            let (mut columns, mut options) = (Vec::new(), BTreeMap::new());
            for argument in call.args {
                match argument {
                    CallArgSpec::Positional(column) => columns.push(column),
                    CallArgSpec::Named { key, value } => drop(options.insert(key, value)),
                }
            }
            let is_auto = |basis: &String| strip_quotes(basis).eq_ignore_ascii_case("auto");
            if !options.get("bs").is_some_and(is_auto) {
                continue;
            }
            options.remove("bs");
            let closes_an_axis = smooth_options_declare_periodic(&options)
                || PERIOD_ENDPOINT_OPTION_KEYS
                    .iter()
                    .chain(&PERIOD_LENGTH_OPTION_KEYS)
                    .chain(&PERIOD_ORIGIN_OPTION_KEYS)
                    .any(|key| !matches!(*key, "period" | "origin") && options.contains_key(*key));
            if closes_an_axis {
                return Err("the candidates of a topology race decide which axes close, so a \
                            bs=auto smooth takes `period` and `origin` and no other option for it"
                    .to_string());
            }
            if found.replace((position, call.name, columns, options)).is_some() {
                return Err("a topology race fills one bs=auto smooth, and the formula has more"
                    .to_string());
            }
        }
        Ok(found.map(|(position, function, columns, options)| Self {
            response,
            terms,
            position,
            function,
            columns,
            options,
        }))
    }

    /// The number of columns that the term smooths over.
    pub fn columns(&self) -> usize {
        self.columns.len()
    }

    /// The formula with the term that `candidate` makes of `bs=auto`.
    pub fn fill(&self, candidate: &TopologyCandidate) -> Result<String, String> {
        use Topology::{Circle, Cylinder, Euclidean, Sphere, Torus};
        let mut options = self.options.clone();
        let mut tensor = false;
        if !matches!(candidate, TopologyCandidate::Named(Circle | Torus | Cylinder)) {
            options.remove("period");
            options.remove("origin");
        }
        if !matches!(candidate, TopologyCandidate::Named(Sphere)) {
            options.remove("radians");
        }
        match candidate {
            TopologyCandidate::Named(topology) => {
                if !topology.takes(self.columns()) {
                    return Err(format!(
                        "a {} smooth takes {} column(s), and the bs=auto term has {} ({})",
                        topology.name(),
                        if *topology == Circle { 1 } else { 2 },
                        self.columns(),
                        self.columns.join(", "),
                    ));
                }
                tensor = matches!(topology, Torus | Cylinder);
                let basis = match topology {
                    Euclidean => "duchon",
                    Circle => "cyclic",
                    Sphere => "sphere",
                    Torus => "[cyclic, cyclic]",
                    Cylinder => close_one_column(&mut options),
                };
                options.insert("bs".to_string(), basis.to_string());
            }
            TopologyCandidate::Smooth(smooth) => {
                tensor |= matches!(smooth, SmoothDescriptor::TensorBSpline(_));
                let kind = if tensor { SmoothKind::Te } else { SmoothKind::S };
                smooth.write_options(kind, &mut options)?;
            }
        }
        let options = options.iter().map(|(key, value)| format!("{key}={value}"));
        let arguments: Vec<String> = self.columns.iter().cloned().chain(options).collect();
        let function = if tensor { "te" } else { &self.function };
        let filled = format!("{function}({})", arguments.join(", "));
        let mut terms: Vec<&str> = self.terms.iter().map(String::as_str).collect();
        terms[self.position] = &filled;
        Ok(assemble_formula(&self.response, &terms))
    }
}

/// The `bs` of a cylinder. It closes the only column with a period, or else the
/// first; the other column loses its period and origin, which would close it too.
fn close_one_column(options: &mut BTreeMap<String, String>) -> &'static str {
    let is_open = |entry: &String| entry.eq_ignore_ascii_case("none");
    let periods = options.get("period").map_or_else(Vec::new, |raw| split_list_option(raw));
    let closed = match periods.as_slice() {
        [first, second] if is_open(first) && !is_open(second) => 1,
        _ => 0,
    };
    for key in ["period", "origin"] {
        if let Some(raw) = options.get_mut(key) {
            let mut entries = split_list_option(raw);
            if entries.len() == 2 {
                entries[1 - closed] = "none".to_string();
                *raw = format!("[{}]", entries.join(", "));
            }
        }
    }
    if closed == 0 { "[cyclic, ps]" } else { "[ps, cyclic]" }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::formula_dsl::parse_formula;
    use serde_json::json;

    fn filled(formula: &str, candidate: serde_json::Value) -> Result<String, String> {
        let candidate = serde_json::from_value(candidate).map_err(|error| error.to_string())?;
        AutoSmooth::find(formula)?.expect("a bs=auto term").fill(&candidate)
    }

    #[test]
    fn each_candidate_writes_its_own_term() {
        let line = "y ~ x + s(`day of year`, k=12, bs='AUTO', period=365.25) + s(z, bs=tps)";
        let plane = "y ~ s(a, b, bs=auto, radians=true, period=[7, none], by=g)";
        let second = "y ~ s(a, b, bs=auto, period=[none, 7], origin=[none, 1])";
        let both = "y ~ s(a, b, bs=auto, period=c(2*pi, 7), origin=[0, 1])";
        for (formula, candidate, expected) in [
            (line, json!("euclidean"), "y ~ x + s(`day of year`, bs=duchon, k=12) + s(z, bs=tps)"),
            (
                line,
                json!("circle"),
                "y ~ x + s(`day of year`, bs=cyclic, k=12, period=365.25) + s(z, bs=tps)",
            ),
            (
                line,
                json!({"BSpline": {"degree": 2}}),
                "y ~ x + s(`day of year`, bs=ps, degree=2, k=12) + s(z, bs=tps)",
            ),
            (plane, json!("sphere"), "y ~ s(a, b, bs=sphere, by=g, radians=true)"),
            (plane, json!("torus"), "y ~ te(a, b, bs=[cyclic, cyclic], by=g, period=[7, none])"),
            (plane, json!("cylinder"), "y ~ te(a, b, bs=[cyclic, ps], by=g, period=[7, none])"),
            (
                second,
                json!("cylinder"),
                "y ~ te(a, b, bs=[ps, cyclic], origin=[none, 1], period=[none, 7])",
            ),
            (
                both,
                json!("cylinder"),
                "y ~ te(a, b, bs=[cyclic, ps], origin=[0, none], period=[2*pi, none])",
            ),
            (
                plane,
                json!({"TensorBSpline": {"marginals": [{"period": 2, "knots": 9}, {"knots": 4}]}}),
                "y ~ te(a, b, bs=[cyclic, ps], by=g, k=[9, 8], period=[2, none])",
            ),
        ] {
            assert_eq!(filled(formula, candidate).as_deref(), Ok(expected));
            parse_formula(expected).expect("a filled formula parses");
        }
    }

    #[test]
    fn a_race_without_one_term_for_the_candidate_is_refused() {
        assert!(AutoSmooth::find("y ~ s(x, bs=ps) + z").expect("no bs=auto").is_none());
        assert!(AutoSmooth::find("y ~ s(x, bs=auto) + s(z, bs=auto)").is_err());
        for option in ["periods=[none, 7]", "periodic=[1]", "bc=['periodic', 'open']", "end=7"] {
            let formula = format!("y ~ s(a, b, bs=auto, {option})");
            let error = AutoSmooth::find(&formula).err().expect(option);
            assert!(error.contains("decide which axes close"), "{option}: {error}");
        }
        for (candidate, reason) in [
            (json!("circle"), "takes 1 column(s), and the bs=auto term has 2 (a, b)"),
            (json!("klein"), "expected one of `euclidean`, `circle`"),
            (json!({"Duchon": {"centers": 9}}), "sets `k`, so the smooth cannot set `centers`"),
        ] {
            let error = filled("y ~ s(a, b, k=5, bs=auto)", candidate).expect_err(reason);
            assert!(error.contains(reason), "{error}");
        }
    }
}
