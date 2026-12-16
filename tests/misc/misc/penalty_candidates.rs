//! Candidates for penalties that are zero are dropped, and the others keep their numbers
//! (#2315).

use gam::terms::basis::{
    ConstructiveQuadratic, PenaltyCandidate, PenaltyDropReason, PenaltySource,
    filter_penalty_candidates,
};
use ndarray::{Array1, Array2};

#[test]
fn a_dropped_candidate_does_not_move_the_others_2315() {
    let zoo: [&[&[f64]]; 5] = [
        &[&[0.0, 0.0, 0.0], &[4.0, 0.0, 0.0], &[0.0, 3.0, 2.0]],
        &[&[1.0, 2.0], &[0.0, 3.0], &[0.0, 0.0]],
        &[&[0.0, 0.0], &[2.0, 0.0], &[0.0, 0.0], &[1.0, 1.0], &[0.0, 0.0]],
        &[&[1.0, 0.0, 0.0], &[2.0, 3.0, 0.0], &[1.0, 1.0, 1.0]],
        &[&[0.0, 0.0], &[0.0, 0.0], &[5.0, 0.0], &[0.0, 0.0]],
    ];
    for diagonals in zoo {
        let matrix = |i: usize| Array2::from_diag(&Array1::from(diagonals[i].to_vec()));
        let name = |i: usize| PenaltySource::Other(format!("candidate {i}"));
        let scale = |i: usize| 1.5 + i as f64;
        let rank = |i: usize| diagonals[i].iter().filter(|value| **value != 0.0).count();
        let candidates = (0..diagonals.len())
            .map(|i| PenaltyCandidate {
                matrix: match rank(i) {
                    0 => ConstructiveQuadratic::zero(diagonals[i].len()),
                    _ => ConstructiveQuadratic::try_from_dense_psd(matrix(i), "diagonal")
                        .expect("a positive semidefinite matrix"),
                },
                source: name(i),
                normalization_scale: scale(i),
                kronecker_factors: None,
                op: None,
            })
            .collect();
        let found = filter_penalty_candidates(candidates).expect("a partition");
        let (zero, rest): (Vec<usize>, Vec<usize>) =
            (0..diagonals.len()).partition(|&i| rank(i) == 0);
        let active: Vec<_> = found.active.iter().map(|one| one.info.original_index).collect();
        let dropped: Vec<_> = found.dropped.iter().map(|one| one.original_index).collect();
        assert_eq!((active, dropped), (rest, zero), "{diagonals:?}");
        for one in &found.active {
            let i = one.info.original_index;
            assert_eq!(one.info.effective_rank, rank(i));
            assert_eq!(one.nullity, diagonals[i].len() - rank(i));
            assert_eq!((&one.info.source, one.info.normalization_scale), (&name(i), scale(i)));
            let error = (&one.matrix - &matrix(i)).mapv(f64::abs).fold(0.0, |a, &b| b.max(a));
            assert!(error <= 32.0 * f64::EPSILON * 5.0, "{diagonals:?}, {i}: {error}");
        }
        for one in &found.dropped {
            let i = one.original_index;
            assert_eq!(one.reason, PenaltyDropReason::ZeroMatrix);
            assert_eq!((&one.source, one.normalization_scale), (&name(i), scale(i)));
        }
    }
}
