//! What one penalty and all else hold of a fit's curvature, direction by direction, at any strength.
//!
//! With `Z·Zᵀ = H⁻¹` the curvature of a fit is one along every unit vector `v` of the basis `Z`. Penalty `k`
//! holds `‖Q_k·v‖²` of it, with `Q_k = √λ_k·R_k·Z`, and the data and the other penalties hold the rest.
//! The singular vectors of `Q_k` are therefore directions of the rest too, and another strength `λ`
//! changes nothing but the penalty's own part, by `λ/λ_k`.
//!
//! So `Z` at the fitted strengths serves all others. A Hessian formed for each of them has the
//! rounding of its largest penalty, which is above the curvature of the data once that penalty is
//! at its limit. In the basis `Z` no penalty is larger than one.

use gam_linalg::faer_ndarray::{
    FaerCholesky, FaerEigh, fast_ab, fast_abt, fast_ata, fast_atb, inverse_of_upper,
};
use gam_linalg::matrix::symmetrize_in_place;
use gam_linalg::roundoff::accumulation_growth;
use gam_terms::construction::CanonicalPenalty;
use ndarray::{Array1, Array2, Axis, s};

/// `H = G + Σ_k λ_k R_kᵀR_k` and a basis where it is one.
pub(crate) struct Whitened<'a> {
    /// `G`, the curvature of the data.
    pub(crate) gram: &'a Array2<f64>,
    /// How many rows `G` is a sum over.
    pub(crate) rows: usize,
    pub(crate) penalties: &'a [CanonicalPenalty],
    pub(crate) strengths: &'a Array1<f64>,
    /// `Z` with `Z·Zᵀ = H⁻¹`, or with that of `H` along some directions alone.
    pub(crate) root: Array2<f64>,
}

/// The directions that one penalty sees. Along each, `own + others = 1`.
pub(crate) struct PenaltyDirections {
    /// The coefficients of each direction.
    pub(crate) coefficients: Array2<f64>,
    /// `U`, orthogonal, with `√λ_k·R_k` along the directions equal to `U·√own`.
    pub(crate) turn: Array2<f64>,
    pub(crate) own: Array1<f64>,
    pub(crate) others: Array1<f64>,
    /// The part of `others` that the data hold.
    pub(crate) data: Array1<f64>,
}

fn square_sums(matrix: &Array2<f64>) -> Array1<f64> {
    matrix.map_axis(Axis(0), |column| column.dot(&column))
}

fn eigen(mut matrix: Array2<f64>) -> Result<(Array1<f64>, Array2<f64>), String> {
    symmetrize_in_place(&mut matrix);
    matrix
        .eigh(faer::Side::Lower)
        .map_err(|error| format!("the directions of a penalty have no spectrum: {error}"))
}

impl<'a> Whitened<'a> {
    /// `√λ_k·R_k` times `coefficients`.
    fn rows_of(&self, index: usize, coefficients: &Array2<f64>) -> Array2<f64> {
        let penalty = &self.penalties[index];
        let seen = fast_ab(&penalty.root, &coefficients.slice(s![penalty.col_range.clone(), ..]));
        seen * self.strengths[index].sqrt()
    }

    /// The same penalties beside data with the curvature `information`.
    pub(crate) fn beside<'b>(&self, information: &'b Array2<f64>) -> Result<Whitened<'b>, String>
    where
        'a: 'b,
    {
        let mut whole = fast_atb(&self.root, &fast_ab(information, &self.root));
        for index in 0..self.penalties.len() {
            whole += &fast_ata(&self.rows_of(index, &self.root));
        }
        symmetrize_in_place(&mut whole);
        let lower = whole
            .cholesky(faer::Side::Lower)
            .map_err(|error| format!("the penalized information is not positive: {error}"))?
            .lower_triangular();
        let root = fast_ab(&self.root, &inverse_of_upper(&lower.reversed_axes()));
        Ok(Whitened { gram: information, root, ..*self })
    }

    /// The directions of penalty `index`. `None` where the coefficients can't move along one of its rows.
    pub(crate) fn directions(&self, index: usize) -> Result<Option<PenaltyDirections>, String> {
        let held = self.rows_of(index, &self.root);
        let (own, mut turn) = eigen(fast_abt(&held, &held))?;
        if own.iter().any(|&own| !(own > 0.0)) {
            return Ok(None);
        }
        let mut modes = fast_atb(&held, &turn);
        let mut own = square_sums(&modes);
        modes /= &own.mapv(f64::sqrt);
        let mut others = own.mapv(|own| 1.0 - own);

        // Where the penalty holds more than half, the others have the smaller part. At a strength near its
        // limit that part is below the rounding of `own`, so there the directions are those of the others.
        let most: Vec<usize> = (0..own.len()).filter(|&at| own[at] > 0.5).collect();
        let beside = |coefficients: &Array2<f64>| -> Vec<Array2<f64>> {
            let others = (0..self.penalties.len()).filter(|&other| other != index);
            others.map(|other| self.rows_of(other, coefficients)).collect()
        };
        if !most.is_empty() {
            let along = modes.select(Axis(1), &most);
            let coefficients = fast_ab(&self.root, &along);
            let mut rest = fast_atb(&coefficients, &fast_ab(self.gram, &coefficients));
            for rows in beside(&coefficients) {
                rest += &fast_ata(&rows);
            }
            let (_, rotation) = eigen(rest)?;
            for (&at, column) in most.iter().zip(fast_ab(&along, &rotation).columns()) {
                modes.column_mut(at).assign(&column);
            }
        }

        let coefficients = fast_ab(&self.root, &modes);
        // Zero where it is only the rounding of its sums, those over the rows in `G` too. A level that is
        // the sum of the groups' leaves nothing else, of either sign.
        let sizes = coefficients.mapv(f64::abs);
        let terms = (fast_ab(&self.gram.mapv(f64::abs), &sizes) * &sizes).sum_axis(Axis(0));
        let mut data = (fast_ab(self.gram, &coefficients) * &coefficients).sum_axis(Axis(0));
        data.zip_mut_with(&terms, |data, &terms| {
            if data.abs() <= accumulation_growth(self.rows + self.gram.nrows()) * terms {
                *data = 0.0;
            }
        });
        if !most.is_empty() {
            let rows = self.rows_of(index, &coefficients);
            let rest = beside(&coefficients).iter().fold(data.clone(), |rest, rows| rest + square_sums(rows));
            for at in most {
                (own[at], others[at]) = (1.0 - rest[at], rest[at]);
                turn.column_mut(at).assign(&(&rows.column(at) / own[at].sqrt()));
            }
        }
        Ok(Some(PenaltyDirections { coefficients, turn, own, others, data }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Everything is diagonal in one basis, so each part is known. The first penalty goes from far below
    /// the data to thousands of times the largest strength of a search, which is `1/√ε` times the data, and
    /// what the others hold beside it keeps its digits. `√λ·R·Z` is rounded at `√λ·ε`, and the square
    /// of that is a share of `1e-10` there.
    #[test]
    fn the_shares_of_a_direction_keep_their_digits_at_any_strength() {
        let size = 5;
        let axes = Array2::from_shape_fn((size, size), |(row, at)| {
            let angle = std::f64::consts::PI * at as f64 * (row as f64 + 0.5) / size as f64;
            angle.cos() * (if at == 0 { 1.0_f64 } else { 2.0 } / size as f64).sqrt()
        });
        let curvatures = [40.0_f64, 3.0, 0.5, 0.0, 0.2];
        let held = [[0.0_f64, 1.0, 0.3, 2.0, 0.7], [0.0, 0.0, 0.8, 0.1, 1.1]];
        let gram = (&axes * &Array1::from(curvatures.to_vec())).dot(&axes.t());
        let penalties = held.map(|held| {
            let own: Vec<usize> = (0..size).filter(|&at| held[at] > 0.0).collect();
            let lengths = Array1::from_iter(own.iter().map(|&at| held[at].sqrt()));
            let root = (axes.select(Axis(1), &own) * &lengths).reversed_axes();
            CanonicalPenalty::from_dense_root(root, size)
        });
        let [first, second] = held;
        for strength in [1e-9_f64, 1.0, 1e6, 1e12] {
            let strengths = Array1::from(vec![strength, 1.0]);
            let lengths = Array1::from_shape_fn(size, |at| {
                (curvatures[at] + second[at] + strength * first[at]).sqrt().recip()
            });
            let root = &axes * &lengths;
            let whitened = Whitened {
                gram: &gram,
                rows: size,
                penalties: &penalties,
                strengths: &strengths,
                root,
            };
            let found = whitened.directions(0).expect("a spectrum").expect("directions");
            // What the others and the data hold, for each unit of the penalty.
            let mut exact: Vec<[f64; 2]> = (0..size)
                .filter(|&at| first[at] > 0.0)
                .map(|at| [curvatures[at] + second[at], curvatures[at]].map(|held| held / first[at]))
                .collect();
            let mut shares: Vec<[f64; 2]> = (0..found.own.len())
                .map(|at| {
                    assert!((found.own[at] + found.others[at] - 1.0).abs() < 1e-12);
                    [found.others[at], found.data[at]].map(|held| held / found.own[at] * strength)
                })
                .collect();
            for shares in [&mut exact, &mut shares] {
                shares.sort_by(|one, other| one[0].total_cmp(&other[0]));
            }
            for (found, exact) in shares.iter().flatten().zip(exact.iter().flatten()) {
                let gap = (found - exact).abs();
                assert!(gap <= 1e-6 * (1.0 + exact.abs()), "at {strength:e}: {shares:?}");
            }
        }
    }
}
