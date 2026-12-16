//! Reads the analytic penalties of a fit document: one JSON object per penalty, each on one
//! latent block. The fit and the language bindings all read them here.

use ndarray::{Array2, Array3, Axis, ShapeError};
use serde::Deserialize;
use serde_json::Value as JsonValue;
use std::fmt::Display;
use std::sync::Arc;

use gam_math::special::softplus_inverse;
use gam_terms::{
    ARDPenalty, AnalyticPenaltyKind, AnalyticPenaltyRegistry, BlockOrthogonalityPenalty,
    BlockSparsityPenalty, DifferenceOpKind, IvaeRidgeMeanGauge, NuclearNormPenalty,
    OrthogonalityPenalty, ParametricRowPrecisionPriorPenalty, PenaltyConcavity, PsiSlice,
    RowPrecisionPriorPenalty, ScadMcpPenalty, ShapeMonotonicityPenalty, SparsityPenalty,
    TotalVariationPenalty,
};

/// The fields of one JSON object. Every field is read by name, so [`Fields::finish`] can
/// refuse the ones that nothing asked for, and every error names the field's path.
struct Fields<'a> {
    path: String,
    map: &'a serde_json::Map<String, JsonValue>,
    known: Vec<&'static str>,
}

impl<'a> Fields<'a> {
    fn new(raw: &'a JsonValue, path: String) -> Result<Self, String> {
        match raw.as_object() {
            Some(map) => Ok(Self { path, map, known: Vec::new() }),
            None => Err(format!("{path} must be an object")),
        }
    }

    fn error(&self, key: &str, reason: impl Display) -> String {
        format!("{}.{key} {reason}", self.path)
    }

    /// The value of `key`, or `None` when it is absent or `null`.
    fn read<T: Deserialize<'a>>(&mut self, key: &'static str) -> Result<Option<T>, String> {
        self.known.push(key);
        match self.map.get(key) {
            None | Some(JsonValue::Null) => Ok(None),
            Some(raw) => match T::deserialize(raw) {
                Ok(value) => Ok(Some(value)),
                Err(error) => Err(self.error(key, format!("cannot be read: {error}"))),
            },
        }
    }

    fn required<T: Deserialize<'a>>(&mut self, key: &'static str) -> Result<T, String> {
        self.read(key)?.ok_or_else(|| self.error(key, "is required"))
    }

    fn flag(&mut self, key: &'static str) -> Result<bool, String> {
        Ok(self.read(key)?.unwrap_or(false))
    }

    fn positive(&mut self, key: &'static str, default: f64) -> Result<f64, String> {
        let value = self.read(key)?.unwrap_or(default);
        if value > 0.0 {
            Ok(value)
        } else {
            Err(self.error(key, format!("must be > 0; got {value}")))
        }
    }

    fn count(&mut self, key: &'static str) -> Result<Option<usize>, String> {
        match self.read(key)? {
            Some(0) => Err(self.error(key, "must be > 0")),
            count => Ok(count),
        }
    }

    /// Refuses a field that nothing has read.
    fn finish(self) -> Result<(), String> {
        let unknown = |(key, value): &(&String, &JsonValue)| {
            !value.is_null() && !self.known.contains(&key.as_str())
        };
        match self.map.iter().find(unknown) {
            None => Ok(()),
            Some((key, _)) => Err(self.error(
                key,
                format!("is not a field here; the fields are {}", self.known.join(", ")),
            )),
        }
    }
}

/// A matrix written as a list of rows.
#[derive(Deserialize)]
#[serde(try_from = "Vec<Vec<f64>>")]
struct Matrix(Array2<f64>);

impl TryFrom<Vec<Vec<f64>>> for Matrix {
    type Error = String;

    fn try_from(rows: Vec<Vec<f64>>) -> Result<Self, String> {
        let shape = (rows.len(), rows.first().map_or(0, Vec::len));
        if rows.iter().any(|row| row.len() != shape.1) {
            return Err("the rows must have equal lengths".to_string());
        }
        Array2::from_shape_vec(shape, rows.into_iter().flatten().collect())
            .map(Self)
            .map_err(|error| error.to_string())
    }
}

/// A list of equally shaped matrices.
#[derive(Deserialize)]
#[serde(try_from = "Vec<Matrix>")]
struct Matrices(Array3<f64>);

impl TryFrom<Vec<Matrix>> for Matrices {
    type Error = ShapeError;

    fn try_from(list: Vec<Matrix>) -> Result<Self, ShapeError> {
        let views: Vec<_> = list.iter().map(|matrix| matrix.0.view()).collect();
        ndarray::stack(Axis(0), &views).map(Self)
    }
}

/// A latent block of `n` rows and `d` axes.
struct LatentBlock {
    name: String,
    n: usize,
    d: usize,
    len: usize,
}

fn latent_blocks(latents: Option<&JsonValue>) -> Result<Vec<LatentBlock>, String> {
    let Some(raw) = latents.filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    let map = raw
        .as_object()
        .ok_or("latents must be a JSON object keyed by formula symbol")?;
    map.iter()
        .map(|(key, block)| {
            let mut fields = Fields::new(block, format!("latents['{key}']"))?;
            let name = fields.read("name")?.unwrap_or_else(|| key.clone());
            let n = fields.count("n")?.ok_or_else(|| fields.error("n", "is required"))?;
            let d = fields.count("d")?.ok_or_else(|| fields.error("d", "is required"))?;
            let len = n
                .checked_mul(d)
                .ok_or_else(|| format!("{}: n * d overflows", fields.path))?;
            Ok(LatentBlock { name, n, d, len })
        })
        .collect()
}

/// The block that `target` names, or the only block when there is no `target`.
fn target_block<'b>(
    fields: &mut Fields<'_>,
    blocks: &'b [LatentBlock],
) -> Result<&'b LatentBlock, String> {
    let names = || blocks.iter().map(|block| block.name.as_str()).collect::<Vec<_>>().join(", ");
    match (fields.read::<String>("target")?, blocks) {
        (None, [only]) => Ok(only),
        (None, _) => Err(fields.error("target", format!("must name one of [{}]", names()))),
        (Some(name), _) => blocks.iter().find(|block| block.name == name).ok_or_else(|| {
            fields.error("target", format!("is {name:?}, but latents declares [{}]", names()))
        }),
    }
}

/// Builds the penalties of a fit on its latent blocks.
pub fn build_analytic_penalty_registry_from_descriptors(
    latents: Option<&JsonValue>,
    penalties: Option<&JsonValue>,
) -> Result<AnalyticPenaltyRegistry, String> {
    let mut registry = AnalyticPenaltyRegistry::new();
    let Some(raw) = penalties.filter(|value| !value.is_null()) else {
        return Ok(registry);
    };
    let items = raw.as_array().ok_or("penalties must be a list of analytic penalties")?;
    let blocks = latent_blocks(latents)?;
    if !items.is_empty() && blocks.is_empty() {
        return Err("penalties requires latents with at least one latent block".to_string());
    }
    for (index, item) in items.iter().enumerate() {
        let mut fields = Fields::new(item, format!("penalties[{index}]"))?;
        let block = target_block(&mut fields, &blocks)?;
        registry.push(read_penalty(&mut fields, block)?);
        fields.finish()?;
    }
    Ok(registry)
}

fn read_penalty(
    fields: &mut Fields<'_>,
    block: &LatentBlock,
) -> Result<AnalyticPenaltyKind, String> {
    use AnalyticPenaltyKind as Kind;

    let &LatentBlock { n, d, len, .. } = block;
    let slice = PsiSlice::full(len, Some(d));
    let kind: String = fields.required("kind")?;
    let penalty = match kind.as_str() {
        "ard" => {
            let mut penalty = ARDPenalty::new(slice, d);
            penalty.weight = fields.positive("weight", 1.0)?;
            Ok(Kind::Ard(Arc::new(penalty)))
        }
        "orthogonality" => OrthogonalityPenalty::new(
            slice,
            d,
            fields.positive("weight", 1.0)?,
            n,
            fields.flag("learnable")?,
        )
        .map(|penalty| Kind::Orthogonality(Arc::new(penalty))),
        "block_orthogonality" => BlockOrthogonalityPenalty::new(
            slice,
            fields.required("groups")?,
            fields.positive("weight", 1.0)?,
            n,
            fields.flag("learnable")?,
        )
        .map(|penalty| Kind::BlockOrthogonality(Arc::new(penalty))),
        "sparsity" => {
            let variant: Option<String> = fields.read("variant")?;
            let weight = fields.positive("weight", 1.0)?;
            let learnable = fields.flag("learnable")?;
            let learnable_smoothing = fields.flag("learnable_smoothing_eps")?;
            let penalty = match variant.as_deref() {
                None | Some("smooth_l1") => SparsityPenalty::smoothed_l1(
                    fields.positive("smoothing_eps", 1.0e-3)?,
                ),
                Some("log") => {
                    SparsityPenalty::log(fields.positive("smoothing_eps", 1.0e-3)?)
                }
                Some("hoyer") if len < 2 => {
                    let reason = format!("\"hoyer\" needs more than one value; '{}' has {len}", block.name);
                    return Err(fields.error("variant", reason));
                }
                Some("hoyer") => Ok(SparsityPenalty::hoyer()),
                Some(other) => {
                    let reason =
                        format!("must be \"smooth_l1\", \"log\" or \"hoyer\"; got {other:?}");
                    return Err(fields.error("variant", reason));
                }
            };
            penalty.and_then(|mut penalty| {
                penalty.weight = weight;
                if learnable {
                    penalty = penalty.with_learnable_weight()?;
                }
                if learnable_smoothing {
                    penalty = penalty.with_learnable_smoothing()?;
                }
                Ok(Kind::Sparsity(Arc::new(penalty)))
            })
        }
        "scad_mcp" => {
            let variant: Option<String> = fields.read("variant")?;
            let (variant, gamma) = match variant.as_deref() {
                None | Some("mcp") => (PenaltyConcavity::Mcp, 2.5),
                Some("scad") => (PenaltyConcavity::Scad, 3.7),
                Some(other) => {
                    let reason = format!("must be \"mcp\" or \"scad\"; got {other:?}");
                    return Err(fields.error("variant", reason));
                }
            };
            ScadMcpPenalty::new(
                slice,
                fields.positive("weight", 1.0)?,
                n,
                fields.positive("gamma", gamma)?,
                fields.positive("smoothing_eps", 1.0e-6)?,
                variant,
                fields.flag("learnable")?,
            )
            .map(|penalty| Kind::ScadMcp(Arc::new(penalty)))
        }
        "total_variation" => TotalVariationPenalty::new(
            fields.positive("weight", 1.0)?,
            n,
            match fields.read("edges")? {
                None => DifferenceOpKind::ForwardDiff1D,
                Some(edges) => DifferenceOpKind::GraphEdges(edges),
            },
            fields.positive("smoothing_eps", 1.0e-6)?,
            fields.flag("learnable")?,
        )
        .map(|penalty| Kind::TotalVariation(Arc::new(penalty))),
        "monotonicity" => ShapeMonotonicityPenalty::new(
            fields.positive("weight", 1.0)?,
            n,
            fields.read("direction")?.unwrap_or(1.0),
            fields.positive("smoothing_eps", 1.0e-3)?,
            fields.flag("learnable")?,
        )
        .map(|penalty| Kind::Monotonicity(Arc::new(penalty))),
        "nuclear_norm" => NuclearNormPenalty::new(
            slice,
            fields.positive("weight", 1.0)?,
            n,
            fields.positive("smoothing_eps", 1.0e-6)?,
            fields.read("max_rank")?,
            fields.flag("learnable")?,
        )
        .map(|penalty| Kind::NuclearNorm(Arc::new(penalty))),
        "block_sparsity" => BlockSparsityPenalty::new(
            slice,
            fields.required("groups")?,
            fields.positive("weight", 1.0)?,
            n,
            fields.positive("smoothing_eps", 1.0e-6)?,
            fields.flag("learnable")?,
        )
        .map(|penalty| Kind::BlockSparsity(Arc::new(penalty))),
        "row_precision_prior" => RowPrecisionPriorPenalty::new(
            slice,
            fields.required::<Matrices>("lambda_per_row")?.0,
            fields.positive("weight", 1.0)?,
            n,
            fields.flag("learnable")?,
        )
        .map(|penalty| Kind::RowPrecisionPrior(Arc::new(penalty))),
        "ivae_ridge_mean_gauge" => IvaeRidgeMeanGauge::new(
            slice,
            fields.required::<Matrix>("aux")?.0,
            fields.positive("ridge_eps", 1.0e-6)?,
            fields.positive("weight", 1.0)?,
            n,
            fields.flag("learnable")?,
        )
        .map(|penalty| Kind::IvaeRidgeMeanGauge(Arc::new(penalty))),
        "parametric_row_precision_prior" => {
            let aux = fields.required::<Matrix>("aux")?.0;
            let alpha: Vec<f64> = fields.required("alpha")?;
            let beta: Vec<f64> = fields.required("beta")?;
            for (key, values) in [("alpha", &alpha), ("beta", &beta)] {
                if let Some(value) = values.iter().find(|value| **value <= 0.0) {
                    return Err(fields.error(key, format!("must be > 0; got {value}")));
                }
            }
            ParametricRowPrecisionPriorPenalty::new(
                slice,
                aux,
                alpha.into_iter().map(f64::ln).collect(),
                beta.into_iter().map(softplus_inverse).collect(),
                fields.required::<Matrix>("mu")?.0,
                fields.positive("weight", 1.0)?,
                n,
                fields.flag("learnable")?,
            )
            .map(|penalty| Kind::ParametricRowPrecisionPrior(Arc::new(penalty)))
        }
        other => return Err(fields.error("kind", format!("{other:?} is not an analytic penalty"))),
    };
    penalty.map_err(|error| format!("{}: {error}", fields.path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn build(penalties: JsonValue) -> Result<AnalyticPenaltyRegistry, String> {
        let latents = json!({
            "z": { "name": "z", "n": 4, "d": 3 },
            "w": { "name": "w", "n": 5, "d": 2 },
            "one": { "name": "one", "n": 1, "d": 1 },
        });
        build_analytic_penalty_registry_from_descriptors(Some(&latents), Some(&penalties))
    }

    fn reject(mut penalty: JsonValue) -> String {
        penalty["target"] = json!("z");
        build(json!([penalty])).err().expect("the penalty must be refused")
    }

    #[test]
    fn every_kind_builds_the_penalty_it_names() {
        let identity = json!([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let aux = json!([[0.1], [0.4], [-0.3], [1.0]]);
        let penalties = json!([
            { "kind": "ard" },
            { "kind": "orthogonality", "learnable": true },
            { "kind": "block_orthogonality", "groups": [[0, 1], [2]] },
            { "kind": "sparsity", "smoothing_eps": 1.0e-2, "learnable_smoothing_eps": true },
            { "kind": "sparsity", "variant": "log" },
            { "kind": "sparsity", "variant": "hoyer" },
            { "kind": "scad_mcp", "variant": "scad" },
            { "kind": "total_variation" },
            { "kind": "total_variation", "edges": [[0, 2], [1, 3]] },
            { "kind": "monotonicity", "direction": -1.0 },
            { "kind": "nuclear_norm", "max_rank": 2 },
            { "kind": "block_sparsity", "groups": [[0], [1, 2]] },
            { "kind": "row_precision_prior", "lambda_per_row": vec![&identity; 4] },
            { "kind": "ivae_ridge_mean_gauge", "aux": aux },
            {
                "kind": "parametric_row_precision_prior", "aux": aux,
                "alpha": [1.0, 2.0, 3.0], "beta": [0.5, 0.5, 0.5], "mu": [[0.0], [0.0], [0.0]]
            },
        ]);
        for mut penalty in penalties.as_array().expect("a list").clone() {
            penalty["target"] = json!("z");
            let kind = penalty["kind"].clone();
            let registry =
                build(json!([penalty])).unwrap_or_else(|error| panic!("{kind}: {error}"));
            assert_eq!(registry.penalties.len(), 1);
            assert_eq!(json!(registry.penalties[0].kind_tag()), kind);
        }
    }

    #[test]
    fn fields_reach_the_penalty() {
        let registry = build(json!([
            { "kind": "ard", "target": "z", "weight": 2.5 },
            {
                "kind": "parametric_row_precision_prior", "target": "z",
                "aux": [[0.1], [0.4], [-0.3], [1.0]],
                "alpha": [1.0, 2.0, 3.0], "beta": [0.5, 1.0, 40.0], "mu": [[0.0], [0.1], [0.2]]
            },
        ]))
        .expect("both penalties are valid");
        let [AnalyticPenaltyKind::Ard(ard), AnalyticPenaltyKind::ParametricRowPrecisionPrior(prior)] =
            registry.penalties.as_slice()
        else {
            panic!("expected an ARD penalty and a row precision prior");
        };
        assert_eq!(ard.weight, 2.5);
        assert_eq!(prior.log_alpha.to_vec(), [0.0, 2.0_f64.ln(), 3.0_f64.ln()]);
        for (raw, beta) in prior.raw_beta.iter().zip([0.5, 1.0, 40.0]) {
            assert!((gam_math::special::softplus(*raw) - beta).abs() <= 1e-14 * beta);
        }
    }

    #[test]
    fn a_penalty_names_its_block_unless_there_is_only_one() {
        assert_eq!(
            build(json!([{ "kind": "ard" }])).err().as_deref(),
            Some("penalties[0].target must name one of [one, w, z]")
        );
        assert_eq!(
            build(json!([{ "kind": "ard", "target": "missing" }])).err().as_deref(),
            Some("penalties[0].target is \"missing\", but latents declares [one, w, z]")
        );
        let ard = json!([{ "kind": "ard" }]);
        let build = |latents| build_analytic_penalty_registry_from_descriptors(latents, Some(&ard));
        let one = json!({ "z": { "n": 4, "d": 3 } });
        assert!(build(Some(&one)).is_ok());
        assert_eq!(
            build(None).err().as_deref(),
            Some("penalties requires latents with at least one latent block")
        );
        let misnamed = json!({ "z": { "name": 7, "n": 4, "d": 3 } });
        assert!(
            build(Some(&misnamed))
                .is_err_and(|error| error.starts_with("latents['z'].name cannot be read"))
        );
    }

    #[test]
    fn no_penalties_build_an_empty_registry() {
        for penalties in [json!([]), json!(null)] {
            assert!(build(penalties).is_ok_and(|registry| registry.penalties.is_empty()));
        }
    }

    /// A field is refused by name when nothing reads it (#3689), and one of the wrong type is
    /// never replaced by its default (#3521).
    #[test]
    fn a_bad_field_is_refused_by_name() {
        for (penalty, reason) in [
            (json!({ "kind": "bogus" }), ".kind \"bogus\" is not an analytic penalty"),
            (json!({ "kind": "ard", "nonsense": 1 }), ".nonsense is not a field here"),
            (json!({ "kind": "ard", "weight_schedule": {} }), ".weight_schedule is not a field"),
            (
                json!({ "kind": "sparsity", "variant": "hoyer", "smoothing_eps": 0.1 }),
                ".smoothing_eps is not a field here",
            ),
            (json!({ "kind": "block_sparsity" }), ".groups is required"),
            (json!({ "kind": "ard", "weight": "auto" }), ".weight cannot be read"),
            (json!({ "kind": "orthogonality", "weight": 0.0 }), ".weight must be > 0; got 0"),
            (json!({ "kind": "sparsity", "weight": -1.0 }), ".weight must be > 0; got -1"),
            (json!({ "kind": "orthogonality", "learnable": "true" }), ".learnable cannot be read"),
            (json!({ "kind": "nuclear_norm", "max_rank": -3 }), ".max_rank cannot be read"),
            (json!({ "kind": "scad_mcp", "variant": 1 }), ".variant cannot be read"),
            (json!({ "kind": "scad_mcp", "variant": "l1" }), ".variant must be \"mcp\" or"),
            (
                json!({ "kind": "ivae_ridge_mean_gauge", "aux": [[1.0, 2.0], [3.0], [4.0], [5.0]] }),
                ".aux cannot be read: the rows must have equal lengths",
            ),
        ] {
            let error = reject(penalty);
            assert!(error.starts_with(&format!("penalties[0]{reason}")), "{error}");
        }
    }

    /// What only the penalty itself can judge is refused with the penalty's own reason.
    #[test]
    fn a_penalty_that_cannot_exist_is_refused_with_its_place() {
        for (penalty, reason) in [
            (
                json!({
                    "kind": "sparsity", "variant": "hoyer", "learnable_smoothing_eps": true
                }),
                "smoothing",
            ),
            (
                json!({ "kind": "block_sparsity", "groups": [[0], [1]] }),
                "groups must partition the latent axes; missing axis 2",
            ),
        ] {
            let error = reject(penalty);
            assert!(error.starts_with("penalties[0]: ") && error.contains(reason), "{error}");
        }
        let one = json!([{ "kind": "sparsity", "variant": "hoyer", "target": "one" }]);
        let error = build(one).err().expect("one value has no sparsity");
        assert!(error.contains("needs more than one value; 'one' has 1"), "{error}");
    }
}
