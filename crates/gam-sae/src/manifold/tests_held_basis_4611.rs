#![cfg(test)]
//! #4611 — an evidence evaluation holds the basis widths of the state it is handed.
//!
//! Two softmax atoms share one mixture on an interval. Atom B carries a second-derivative
//! roughness `diag(0, 0, κ)` on `[1, s, s²]`, so its walk passes through near-collapsed
//! coordinates. The refine re-entries used to reduce an atom's basis there for good.

use super::*;
use crate::basis::EuclideanPatchEvaluator;
use gam_terms::latent::LatentManifold;
use ndarray::{Array2, array};
use std::sync::Arc;

const SEPARATED: [[f64; 2]; 3] = [[0.02, -0.15], [-0.03, 0.7], [0.01, -0.3]];
const BLURRED: [[f64; 2]; 3] = [[0.30, 0.26], [0.42, 0.38], [0.14, 0.10]];

fn two_atom_interval_fixture(
    decoder_b: [[f64; 2]; 3],
    roughness_b: [f64; 3],
) -> (SaeManifoldTerm, Array2<f64>, SaeManifoldRho) {
    let evaluator = Arc::new(EuclideanPatchEvaluator::new(1, 2).expect("patch basis"));
    let decoder_a = [[0.12, 0.01], [1.0, 0.03], [0.25, -0.02]];
    let truth_a = [-0.7, -0.3, 0.1, 0.4, 1.6, 1.8, 2.0, 0.8];
    let truth_b = [0.8, 2.0, 1.8, 1.6, 0.4, 0.1, -0.3, -0.7];
    let n = truth_a.len();
    let target = Array2::from_shape_fn((n, 2), |(row, o)| {
        let curve = |d: &[[f64; 2]; 3], s: f64| d[0][o] + d[1][o] * s + d[2][o] * s * s;
        0.5 * curve(&decoder_a, truth_a[row])
            + 0.5 * curve(&decoder_b, truth_b[row])
            + 0.03 * (1.7 * row as f64 + 0.9 * o as f64).sin()
    });
    let mut atoms = Vec::new();
    let mut coords = Vec::new();
    for (name, decoder, roughness, truth) in [
        ("interval_a", decoder_a, [1.0; 3], truth_a),
        ("interval_b", decoder_b, roughness_b, truth_b),
    ] {
        let start = Array2::from_shape_fn((n, 1), |(row, _)| 0.8 * truth[row].clamp(-0.9, 0.9));
        let (phi, jet) = evaluator.evaluate(start.view()).expect("coords evaluate");
        atoms.push(
            SaeManifoldAtom::new_with_provided_function_gram(
                name,
                SaeAtomBasisKind::EuclideanPatch,
                1,
                phi,
                jet,
                Array2::from_shape_fn((3, 2), |(b, o)| decoder[b][o]),
                Array2::from_diag(&ndarray::arr1(&roughness)),
            )
            .expect("atom shapes agree")
            .with_basis_second_jet(evaluator.clone()),
        );
        coords.push(start);
    }
    let assignment = SaeAssignment::from_blocks_with_mode_and_manifolds(
        Array2::zeros((n, 2)),
        coords,
        vec![LatentManifold::Interval { lo: -1.0, hi: 1.0 }; 2],
        AssignmentMode::softmax(1.0),
    )
    .expect("assignment");
    let term = SaeManifoldTerm::new(atoms, assignment).expect("term");
    let rho = SaeManifoldRho::new(0.0, 1.0, vec![array![-3.0], array![-3.0]]);
    (term, target, rho)
}

#[test]
fn evidence_refine_rounds_hold_the_supplied_basis_4611() {
    for (label, decoder_b, roughness_b) in [
        ("separated k=1e6", SEPARATED, [0.0, 0.0, 1.0e6]),
        ("blurred k=1e4", BLURRED, [0.0, 0.0, 1.0e4]),
        ("blurred k=1e6", BLURRED, [0.0, 0.0, 1.0e6]),
        ("blurred k=1e8", BLURRED, [0.0, 0.0, 1.0e8]),
        ("separated k=1e6 proper linear row", SEPARATED, [0.0, 1.0, 1.0e6]),
        ("blurred k=1e6 proper linear row", BLURRED, [0.0, 1.0, 1.0e6]),
    ] {
        for budget in [60, 240] {
            let (mut term, target, rho) = two_atom_interval_fixture(decoder_b, roughness_b);
            let started = std::time::Instant::now();
            let outcome = term.penalized_quasi_laplace_criterion_with_cache(
                target.view(),
                &rho,
                None,
                budget,
                0.4,
                1.0e-8,
                1.0e-8,
            );
            let seconds = started.elapsed().as_secs_f64();
            let verdict = match &outcome {
                Ok((value, _, _)) => format!("value {value:.9e}"),
                Err(error) => error.to_string().chars().take(420).collect(),
            };
            let mut grams = term.empty_decoder_gram_accumulator();
            term.accumulate_decoder_gram(&mut grams).expect("grams");
            for (k, atom) in term.atoms.iter().enumerate() {
                let (evals, _) = grams[k].eigh(Side::Lower).expect("eigh");
                let rms = (term.assignment.coords[k].as_matrix().iter().map(|t| t * t).sum::<f64>()
                    / 8.0)
                    .sqrt();
                println!(
                    "M4611 {label} budget={budget} {seconds:.1}s atom={k} width={} rms_t={rms:.4e} \
                     decoder={:.4?} evals={evals:.3e} | {verdict}",
                    atom.basis_size(),
                    atom.decoder_coefficients().iter().collect::<Vec<_>>(),
                );
            }
            let widths: Vec<usize> = term.atoms.iter().map(|atom| atom.basis_size()).collect();
            assert_eq!(widths, [3, 3], "{label}: the evaluation changed a basis width");
        }
    }
}

/// Measurement: does a production-seeded open-chart atom keep its coordinate scale?
#[test]
fn production_open_charts_keep_their_scale_4611() {
    let n = 48;
    let target = Array2::from_shape_fn((n, 4), |(row, o)| {
        let s = -1.0 + 2.0 * row as f64 / (n - 1) as f64;
        let noise = 0.02 * (1.7 * row as f64 + 0.9 * o as f64).sin();
        [s, 0.6 * s * s - 0.2, 0.4 * s, 0.25 * (2.0 * s).sin()][o] + noise
    });
    for kind in ["duchon", "euclidean", "linear"] {
        for log_lambda in [0.0, 4.0] {
            for budget in [10, 40, 160] {
                let mut term = super::tests_gauge_posterior_flatness_2720::seeded_term_of_kind(
                    target.view(),
                    kind,
                    1,
                );
                term.prepare_entry_stages().expect("entry stages");
                let rms = |term: &SaeManifoldTerm| {
                    let coords = term.assignment.coords[0].as_matrix();
                    (coords.iter().map(|t| t * t).sum::<f64>() / n as f64).sqrt()
                };
                let seeded = rms(&term);
                let rho = SaeManifoldRho::new(0.0, log_lambda, vec![array![0.0]])
                    .for_assignment(&term.assignment);
                let started = std::time::Instant::now();
                let verdict = match term.penalized_quasi_laplace_criterion_with_cache(
                    target.view(),
                    &rho,
                    None,
                    budget,
                    0.4,
                    1.0e-8,
                    1.0e-8,
                ) {
                    Ok((value, _, _)) => format!("value {value:.9e}"),
                    Err(error) => error.to_string().chars().take(420).collect(),
                };
                let decoder = term.atoms[0].decoder_coefficients();
                let norms: Vec<f64> =
                    decoder.rows().into_iter().map(|row| row.dot(&row).sqrt()).collect();
                println!(
                    "M4611 open {kind} loglam={log_lambda} budget={budget} {:.1}s rms_t \
                     {seeded:.4e} -> {:.4e} width={} row_norms={norms:.3?} | {verdict}",
                    started.elapsed().as_secs_f64(),
                    rms(&term),
                    term.atoms[0].basis_size(),
                );
            }
        }
    }
}
