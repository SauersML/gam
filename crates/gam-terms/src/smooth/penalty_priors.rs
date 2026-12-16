//! Priors on the smoothing parameters of a term collection, each named by the penalty it is for.

use super::{PenaltyBlockInfo, TermCollectionDesign};
use crate::basis::BasisError;
use gam_problem::RhoPrior;
use std::collections::{BTreeMap, BTreeSet};

/// Every label a penalty block answers to, grouped by specificity, most
/// specific tier first:
///
/// 0. the block itself: `penalty:{global}`, `{global}`, `{term}:{local}`;
/// 1. the whole term: `{term}`;
/// 2. the penalty's source label, which may be shared across terms.
///
/// A label appears only in the most specific tier that produces it.
fn penalty_block_label_tiers(info: &PenaltyBlockInfo) -> [Vec<String>; 3] {
    let mut block = vec![
        format!("penalty:{}", info.global_index),
        info.global_index.to_string(),
    ];
    let mut term = Vec::<String>::new();
    if let Some(termname) = info.termname.as_ref() {
        block.push(format!("{termname}:{}", info.penalty.original_index));
        term.push(termname.clone());
    }
    let mut source = Vec::<String>::new();
    if let crate::basis::PenaltySource::Other(label) = &info.penalty.source {
        source.push(label.clone());
    }
    source.push(format!("{:?}", info.penalty.source));
    let mut seen = BTreeSet::<String>::new();
    [block, term, source].map(|tier| {
        tier.into_iter()
            .filter(|label| seen.insert(label.clone()))
            .collect::<Vec<String>>()
    })
}

/// The Gamma(shape, rate) priors by the label they name. Each must be valid, be named once and
/// name one of the `available` penalties.
pub fn keyed_gamma_precision_priors<'a>(
    priors: &'a [(String, f64, f64)],
    available: &BTreeSet<&str>,
) -> Result<BTreeMap<&'a str, RhoPrior>, BasisError> {
    let mut keyed = BTreeMap::<&str, RhoPrior>::new();
    for (label, shape, rate) in priors {
        let (shape, rate) = (*shape, *rate);
        if !shape.is_finite() || shape <= 0.0 {
            crate::bail_invalid_basis!(
                "Gamma precision hyperprior for penalty block '{label}' requires shape > 0, got {shape}"
            );
        }
        if !rate.is_finite() || rate < 0.0 {
            crate::bail_invalid_basis!(
                "Gamma precision hyperprior for penalty block '{label}' requires rate >= 0, got {rate}"
            );
        }
        if keyed.insert(label.as_str(), RhoPrior::GammaPrecision { shape, rate }).is_some() {
            crate::bail_invalid_basis!(
                "duplicate Gamma precision hyperprior for penalty block label '{label}'"
            );
        }
    }
    let unknown: Vec<&str> =
        keyed.keys().filter(|label| !available.contains(*label)).copied().collect();
    if !unknown.is_empty() {
        crate::bail_invalid_basis!(
            "unknown Gamma precision hyperprior penalty block label(s): {}; available labels: {}",
            unknown.join(", "),
            available.iter().copied().collect::<Vec<_>>().join(", ")
        );
    }
    Ok(keyed)
}

/// The Gamma(shape, rate) priors on the precisions of a design's penalties, in their order. A
/// penalty that no label names has a flat prior.
pub fn realize_keyed_penalty_block_gamma_priors(
    design: &TermCollectionDesign,
    priors: &[(String, f64, f64)],
) -> Result<RhoPrior, BasisError> {
    let tiers: Vec<[Vec<String>; 3]> =
        design.penaltyinfo.iter().map(penalty_block_label_tiers).collect();
    // A label is unknown only when no block answers to it. One whose blocks all have a more
    // specific label of their own is known and shadowed.
    let available: BTreeSet<&str> = tiers.iter().flatten().flatten().map(String::as_str).collect();
    let keyed = keyed_gamma_precision_priors(priors, &available)?;
    // Each block takes its prior from the most specific tier that has a key. Two keys in that
    // tier name the block equally specifically, so neither can win over the other.
    let of_block = |(index, tiers): (usize, &[Vec<String>; 3])| {
        for tier in tiers {
            let named: Vec<&str> =
                tier.iter().map(String::as_str).filter(|label| keyed.contains_key(label)).collect();
            match named[..] {
                [] => continue,
                [label] => return Ok(keyed[label].clone()),
                _ => crate::bail_invalid_basis!(
                    "ambiguous Gamma precision hyperprior for penalty block {index}: labels '{}' all \
                     name it at the same specificity",
                    named.join("', '")
                ),
            }
        }
        Ok(RhoPrior::Flat)
    };
    let priors: Result<Vec<RhoPrior>, BasisError> = tiers.iter().enumerate().map(of_block).collect();
    Ok(RhoPrior::Independent(priors?))
}
