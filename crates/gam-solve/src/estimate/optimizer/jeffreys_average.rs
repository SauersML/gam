//! The Jeffreys prior of a separated fit, averaged over a normal law of its coefficients.
//!
//! `Φ = ½ log|XᵀWX|` ties all rows together, so no average over one row's linear predictor gives its
//! part of the nearest normal. The nodes here lie in all directions of the coefficients at once.

use super::posterior_center::pseudo_inverse;
use super::*;
use crate::estimate::reml::{FirthDenseOperator, FirthDesignFactor};
use gam_linalg::faer_ndarray::{FaerSvd, fast_ab, fast_atv, fast_av};
use gam_linalg::matrix::symmetrize_in_place;
use gam_linalg::roundoff::accumulation_growth;
use gam_linalg::utils::splitmix64;
use gam_math::probability::standard_normal_quantile;
use gam_problem::InverseLink;
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
use std::sync::Arc;

/// The fewest directions of a rule. Every frame has as many as the law.
const DIRECTIONS: usize = 32;

/// The prior of one design under one link.
pub(super) struct JeffreysPrior {
    design: Arc<FirthDesignFactor>,
    link: InverseLink,
}

/// A law of the coefficients as the prior needs it.
pub(super) struct PriorLaw {
    /// `X·R` of the law's root `R`.
    rows: Array2<f64>,
    /// `R⁺`.
    inverse: Array2<f64>,
    nodes: Vec<Node>,
}

impl PriorLaw {
    /// `R⁺ᵀ·curvature·R⁺·way`: `curvature` is in the frame of the root.
    pub(super) fn along(&self, curvature: &Array2<f64>, way: &Array1<f64>) -> Array1<f64> {
        fast_atv(&self.inverse, &curvature.dot(&fast_av(&self.inverse, way)))
    }
}

struct Node {
    place: Array1<f64>,
    weight: f64,
}

impl JeffreysPrior {
    pub(super) fn of(state: &RemlState<'_>, link: &InverseLink) -> Result<Self, EstimationError> {
        let x = state
            .x()
            .try_to_dense_arc("the average of the Jeffreys prior")
            .map_err(EstimationError::InvalidInput)?;
        let weights = Some(state.weights);
        Ok(Self {
            design: FirthDenseOperator::build_design_factor_with_observation_weights(&x, weights)?,
            link: link.clone(),
        })
    }

    /// `∂Φ/∂η` of every row.
    pub(super) fn score(&self, eta: &Array1<f64>) -> Result<Array1<f64>, EstimationError> {
        let prior = FirthDenseOperator::build_from_design_factor(&self.design, &self.link, eta)?;
        Ok(prior.pirls_jeffreys_eta_score())
    }

    /// The law with the covariance `(T·root)(T·root)ᵀ`, `turn` being the orthogonal `T`.
    ///
    /// A root is one of many, turned against each other, and which one a fit has follows from the
    /// units of its penalties. The nodes lie along [`triangle_axes`], so the average is that of the
    /// law, and weights give what repeated rows give (gam#4639).
    pub(super) fn law(&self, turn: &Array2<f64>, root: &Array2<f64>) -> Result<PriorLaw, String> {
        let root_of_design = fast_ab(turn, root);
        let axes = triangle_axes(&root_of_design);
        let mut nodes = nodes(root.ncols())?;
        for node in &mut nodes {
            node.place = axes.dot(&node.place);
        }
        let rows = fast_ab(self.design.x(), &root_of_design);
        Ok(PriorLaw { rows, inverse: pseudo_inverse(root)?, nodes })
    }

    /// `E[∂Φ/∂η]` of every row around the linear predictor `center`, and `E[Rᵀ·∇²Φ·R]`.
    ///
    /// The second is `E[Rᵀ∇Φ·zᵀ]` for the coefficients `m + R·z`, which needs no second derivative.
    pub(super) fn averages(
        &self,
        center: &Array1<f64>,
        law: &PriorLaw,
    ) -> Result<(Array1<f64>, Array2<f64>), EstimationError> {
        let mut score = Array1::<f64>::zeros(center.len());
        let mut curvature = Array2::<f64>::zeros((law.rows.ncols(), law.rows.ncols()));
        for some in law.nodes.chunks(rayon::current_num_threads()) {
            let scores = some
                .par_iter()
                .map(|node| self.score(&(center + &law.rows.dot(&node.place))))
                .collect::<Result<Vec<_>, _>>()?;
            for (node, found) in some.iter().zip(scores) {
                score.scaled_add(node.weight, &found);
                let pulled = fast_atv(&law.rows, &found) * node.weight;
                for (mut row, &pulled) in curvature.rows_mut().into_iter().zip(&pulled) {
                    row.scaled_add(pulled, &node.place);
                }
            }
        }
        symmetrize_in_place(&mut curvature);
        Ok((score, curvature))
    }
}

/// The orthogonal `Q` that makes `root·Q` a lower triangle with a positive diagonal, which all roots
/// of one covariance share. A row that depends on those above it, as that of a held coefficient,
/// gives no axis. The axes that are then missing come last, and the root is zero along them.
fn triangle_axes(root: &Array2<f64>) -> Array2<f64> {
    let side = root.ncols();
    let length = |row: ArrayView1<'_, f64>| row.dot(&row).sqrt();
    let longest = root.rows().into_iter().map(length).fold(0.0, f64::max);
    let floor = accumulation_growth(root.nrows().max(side)) * longest;
    let any = Array2::from_diag_elem(side, if longest > 0.0 { longest } else { 1.0 });
    let mut axes = Array2::<f64>::zeros((side, side));
    let mut found = 0;
    for row in root.rows().into_iter().chain(any.rows()) {
        if found == side {
            break;
        }
        let mut rest = row.to_owned();
        // The second pass takes out what rounding left of the axes in the first.
        for _ in 0..2 {
            let known = axes.slice(s![.., ..found]);
            rest -= &known.dot(&known.t().dot(&rest));
        }
        let apart = length(rest.view());
        if apart > floor {
            axes.column_mut(found).assign(&(rest / apart));
            found += 1;
        }
    }
    axes
}

/// Nodes for the average over a standard normal in `side` directions. Along a ray they are the two of
/// the Gauss rule for its length, exact to the seventh power. The rays are the axes of turned frames,
/// which are exact to the third power together, and beyond it as far as the frames are many.
fn nodes(side: usize) -> Result<Vec<Node>, String> {
    let half = 0.5 * side as f64;
    let apart = (half + 1.0).sqrt();
    let frames = DIRECTIONS.div_ceil(side);
    let mut random = 0_u64;
    let mut nodes = Vec::with_capacity(4 * side * frames);
    for _ in 0..frames {
        let mut normals = Array2::<f64>::zeros((side, side));
        for normal in &mut normals {
            let uniform = ((splitmix64(&mut random) >> 11) as f64 + 0.5) / (1_u64 << 53) as f64;
            *normal = standard_normal_quantile(uniform)?;
        }
        let (Some(frame), _, _) = normals.svd(true, false).map_err(|error| format!("{error:?}"))?
        else {
            return Err("a random frame has no axes".to_string());
        };
        for axis in frame.columns() {
            for end in [1.0, -1.0] {
                let length = (2.0 * (half + 1.0 + end * apart)).sqrt();
                let weight = (apart - end) / (4.0 * apart * (side * frames) as f64);
                nodes.push(Node { place: &axis * length, weight });
                nodes.push(Node { place: &axis * -length, weight });
            }
        }
    }
    Ok(nodes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_problem::StandardLink;
    use ndarray::array;

    /// One law has many roots, turned against each other, and a coefficient that is held has no width.
    #[test]
    fn the_average_is_that_of_the_law_for_every_root_4639() {
        let x = Array2::from_shape_fn((12, 3), |(row, column)| {
            (0.4 * row as f64 - 2.0).powi(column as i32)
        });
        let weights = Array1::from_shape_fn(12, |row| (row % 3) as f64);
        let design =
            FirthDenseOperator::build_design_factor_with_observation_weights(&x, Some(weights.view()))
                .expect("a design");
        let prior = JeffreysPrior { design, link: InverseLink::Standard(StandardLink::Logit) };
        let center = x.dot(&array![0.3, 1.0, -0.2]);
        let turn = array![[0.6, 0.8, 0.0], [-0.8, 0.6, 0.0], [0.0, 0.0, 1.0]];
        let other = array![[1.0, 0.0, 0.0], [0.0, -0.28, 0.96], [0.0, 0.96, 0.28]].dot(&turn);
        let way = array![0.7, -0.4, 1.1];
        for held in [None, Some(0), Some(1), Some(2)] {
            let mut root = array![[1.5, 0.0, 0.0], [-0.6, 1.2, 0.0], [0.3, 0.2, 0.8]];
            if let Some(held) = held {
                root.row_mut(held).fill(0.0);
            }
            // The basis of the fit is turned by `turn` against that of the design.
            let averages = |root: &Array2<f64>| {
                let law = prior.law(&turn, &turn.t().dot(root)).expect("a law");
                let (score, curvature) = prior.averages(&center, &law).expect("averages");
                (score, law.along(&curvature, &way))
            };
            let (score, bend) = averages(&root);
            let (score_of_other, bend_of_other) = averages(&root.dot(&other));
            for (one, two) in score.iter().zip(&score_of_other).chain(bend.iter().zip(&bend_of_other)) {
                assert!((one - two).abs() < 1e-12, "held {held:?}: {one} and {two}");
            }
            assert!(bend.dot(&bend) > 1e-6 && score.dot(&score) > 1e-6, "held {held:?}");
        }
    }

    /// Third powers in every direction, and the sixth power of the length.
    #[test]
    fn the_nodes_average_polynomials() {
        for side in [1_usize, 2, 7, 40] {
            let nodes = nodes(side).expect("nodes");
            let average = |value: &dyn Fn(&Array1<f64>) -> f64| {
                nodes.iter().map(|node| node.weight * value(&node.place)).sum::<f64>()
            };
            assert!((average(&|_| 1.0) - 1.0).abs() < 1e-12, "{side}");
            for i in 0..side {
                assert!(average(&|z| z[i] + z[i].powi(3)).abs() < 1e-12, "{side}: {i}");
                for j in 0..=i {
                    let wanted = if i == j { 1.0 } else { 0.0 };
                    let found = average(&|z| z[i] * z[j]);
                    assert!((found - wanted).abs() < 1e-12, "{side}: {i}, {j}: {found}");
                }
            }
            let count = side as f64;
            for (power, wanted) in [(2, count * (count + 2.0)), (3, count * (count + 2.0) * (count + 4.0))]
            {
                let found = average(&|z| z.dot(z).powi(power));
                assert!((found / wanted - 1.0).abs() < 1e-12, "{side}, power {power}: {found}");
            }
        }
    }
}
