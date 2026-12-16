//! Weighted Gram matrices of the CTN tensor design.
//!
//! Every curvature the family publishes is a sum over rows of
//!
//! ```text
//! Σ_i  b_i b_iᵀ ⊗ X_i,      X_i = c_i x_i x_iᵀ   or   X_i = l_i r_iᵀ + r_i l_iᵀ,
//! ```
//!
//! where `b_i` is the response value row `[1, I_1(y_i), …, I_K(y_i)]` or the
//! response slope row `[0, M_1(y_i), …, M_K(y_i)]` and the `x`, `l`, `r` are
//! rows of the covariate design or of one of its ψ derivatives. This module is
//! the one place that sum is formed.
//!
//! # Locality
//!
//! A slope row has at most `degree + 1` non-zero entries. A value row has none
//! of that sparsity, because an I-spline stays at one past its support, but its
//! steps `I_j − I_{j+1}` do: `I_j = Σ_{l ≥ j} (I_l − I_{l+1})`, and a step is
//! zero wherever both columns have saturated. Both rows are therefore carried
//! as a window of `width` consecutive shape columns, rows are grouped by where
//! the window starts, and each group contributes one dense
//! `(width · p_cov)²` product. The value Gram is recovered from the Gram of the
//! steps by suffix sums over its shape blocks, which is exact and costs `p²`.
//!
//! Without it the same matrix takes a pass over all `n` rows for each of the
//! `p_resp (p_resp + 1) / 2` response pairs.

use super::*;
use faer::linalg::matmul::triangular::{BlockStructure, matmul as triangular_matmul};
use gam_linalg::faer_ndarray::{FaerArrayView, array2_to_matmut, pool_parallelism};
use gam_linalg::pairwise_reduce::par_deterministic_block_fold_by_work;
use gam_runtime::resource::byte_balanced_row_chunk;
use std::ops::Range;

/// Which response row a Gram is taken over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResponseChannel {
    /// `[1, I_1(y), …, I_K(y)]`, the row of `h`.
    Value,
    /// `[0, M_1(y), …, M_K(y)]`, the row of `h'`.
    Slope,
}

/// The covariate side of one Gram term.
#[derive(Clone, Copy)]
pub(crate) enum CovariateTerm<'a> {
    /// `X_i = c_i x_i x_iᵀ`.
    Square {
        weights: &'a Array1<f64>,
        rows: &'a Array2<f64>,
    },
    /// `X_i = l_i r_iᵀ + r_i l_iᵀ`.
    Symmetrized {
        left: &'a Array2<f64>,
        right: &'a Array2<f64>,
    },
}

/// The response rows of one fit in their local windows. Fixed by the response
/// basis, so one instance serves every covariate geometry and every β.
#[derive(Debug)]
pub(crate) struct ResponseWindows {
    /// Shape columns `K` (response columns without the location column).
    shapes: usize,
    /// Consecutive shape columns every row's non-zero entries fit in.
    width: usize,
    /// Data row held at each position; positions are grouped by window start.
    order: Vec<usize>,
    /// `(first shape column of the window, positions)`, covering all positions.
    groups: Vec<(usize, Range<usize>)>,
    /// `I_j − I_{j+1}` over the window, by position (`n × width`).
    steps: Array2<f64>,
    /// `M_j` over the window, by position (`n × width`).
    slopes: Array2<f64>,
}

impl ResponseWindows {
    pub(crate) fn new(value: &Array2<f64>, slope: &Array2<f64>) -> Self {
        assert_eq!(value.dim(), slope.dim(), "response value and slope rows");
        let n = value.nrows();
        let shapes = value.ncols().saturating_sub(CTN_LOCATION_COLUMNS);
        let step = |row: usize, shape: usize| {
            let column = CTN_LOCATION_COLUMNS + shape;
            let above = if shape + 1 < shapes {
                value[[row, column + 1]]
            } else {
                0.0
            };
            value[[row, column]] - above
        };
        let slope_at = |row: usize, shape: usize| slope[[row, CTN_LOCATION_COLUMNS + shape]];
        let spans: Vec<Range<usize>> = (0..n)
            .map(|row| {
                let mut occupied =
                    (0..shapes).filter(|&j| step(row, j) != 0.0 || slope_at(row, j) != 0.0);
                match occupied.next() {
                    Some(first) => first..occupied.last().unwrap_or(first) + 1,
                    None => 0..0,
                }
            })
            .collect();
        let width = spans.iter().map(|span| span.len()).max().unwrap_or(0);
        let starts: Vec<usize> = spans
            .iter()
            .map(|span| span.start.min(shapes - width))
            .collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&row| starts[row]);
        let mut groups: Vec<(usize, Range<usize>)> = Vec::new();
        for (position, &row) in order.iter().enumerate() {
            match groups.last_mut() {
                Some((start, positions)) if *start == starts[row] => positions.end = position + 1,
                _ => groups.push((starts[row], position..position + 1)),
            }
        }
        let steps = Array2::from_shape_fn((n, width), |(position, offset)| {
            let row = order[position];
            step(row, starts[row] + offset)
        });
        let slopes = Array2::from_shape_fn((n, width), |(position, offset)| {
            let row = order[position];
            slope_at(row, starts[row] + offset)
        });
        Self {
            shapes,
            width,
            order,
            groups,
            steps,
            slopes,
        }
    }

    fn p_resp(&self) -> usize {
        CTN_LOCATION_COLUMNS + self.shapes
    }

    /// Rows per block for a lifted block `columns` wide. The row-chunk rule
    /// bounds its memory; eight rows per column already make the product
    /// dominate the `columns²` scatter, and shorter blocks stay in cache and
    /// divide evenly among the workers.
    fn block_rows(&self, columns: usize) -> usize {
        byte_balanced_row_chunk(columns, self.order.len())
            .min(8 * columns.max(1))
    }

    /// Row blocks of at most `rows` positions, none crossing a window group.
    fn blocks(&self, rows: usize) -> Vec<(usize, Range<usize>)> {
        self.groups
            .iter()
            .flat_map(|(start, positions)| {
                positions
                    .clone()
                    .step_by(rows)
                    .map(move |from| (*start, from..(from + rows).min(positions.end)))
            })
            .collect()
    }

    /// The rows `b_i ⊗ x_i` at `positions`, restricted to the window. The value
    /// channel leads with the location column.
    fn lifted(
        &self,
        channel: ResponseChannel,
        positions: &Range<usize>,
        design: &Array2<f64>,
        weights: Option<&Array1<f64>>,
    ) -> Array2<f64> {
        let p_cov = design.ncols();
        let (local, lead) = match channel {
            ResponseChannel::Value => (&self.steps, CTN_LOCATION_COLUMNS),
            ResponseChannel::Slope => (&self.slopes, 0),
        };
        let mut out = Array2::<f64>::zeros((positions.len(), (lead + self.width) * p_cov));
        for (position, mut lifted) in positions.clone().zip(out.rows_mut()) {
            let row = self.order[position];
            let scale = weights.map_or(1.0, |weights| weights[row]);
            let covariate = design.row(row);
            let response = std::iter::repeat_n(1.0, lead).chain(local.row(position).into_iter().copied());
            for (coefficient, mut block) in
                response.zip(lifted.exact_chunks_mut(p_cov.max(1)).into_iter())
            {
                let factor = scale * coefficient;
                for (entry, &x) in block.iter_mut().zip(covariate) {
                    *entry = factor * x;
                }
            }
        }
        out
    }

    /// `Σ_i b_i b_iᵀ ⊗ X_i`, a symmetric `(p_resp · p_cov)²` matrix.
    pub(crate) fn gram(&self, channel: ResponseChannel, term: CovariateTerm<'_>) -> Array2<f64> {
        let p_cov = match term {
            CovariateTerm::Square { weights, rows } => {
                assert_eq!(rows.nrows(), self.order.len(), "Gram design rows");
                assert_eq!(weights.len(), self.order.len(), "Gram weights");
                rows.ncols()
            }
            CovariateTerm::Symmetrized { left, right } => {
                assert_eq!(left.dim(), right.dim(), "Gram design factors");
                assert_eq!(left.nrows(), self.order.len(), "Gram design rows");
                left.ncols()
            }
        };
        let p_total = self.p_resp() * p_cov;
        let lead = match channel {
            ResponseChannel::Value => CTN_LOCATION_COLUMNS,
            ResponseChannel::Slope => 0,
        };
        let local_blocks = lead + self.width;
        let block_rows = self.block_rows(local_blocks * p_cov);
        let blocks = self.blocks(block_rows);
        let accumulate = |range: Range<usize>, par: faer::Par| {
            let mut sum = Array2::<f64>::zeros((p_total, p_total));
            for (start, positions) in &blocks[range] {
                let local = self.local_gram(channel, term, positions, par);
                // Increasing in the local index, so the lower triangle of the
                // window lands in the lower triangle of the full matrix.
                let column = |block: usize| {
                    if block < lead {
                        block
                    } else {
                        CTN_LOCATION_COLUMNS + start + block - lead
                    }
                };
                for a in 0..local_blocks {
                    for b in 0..=a {
                        let (row, col) = (column(a) * p_cov, column(b) * p_cov);
                        let mut target = sum.slice_mut(s![row..row + p_cov, col..col + p_cov]);
                        target += &local.slice(s![
                            a * p_cov..(a + 1) * p_cov,
                            b * p_cov..(b + 1) * p_cov
                        ]);
                    }
                }
            }
            sum
        };
        // Every partial sum of the fold holds the whole matrix. Where that is
        // more than one row chunk, one sum is kept and each block's product is
        // shared among the workers instead.
        let mut gram = if byte_balanced_row_chunk(p_total, p_total) < p_total {
            accumulate(0..blocks.len(), pool_parallelism())
        } else {
            par_deterministic_block_fold_by_work(
                blocks.len(),
                block_rows,
                |range| accumulate(range, faer::Par::Seq),
                |mut left: Array2<f64>, right: Array2<f64>| {
                    left += &right;
                    left
                },
            )
            .unwrap_or_else(|| Array2::zeros((p_total, p_total)))
        };
        mirror_lower_triangle(&mut gram);
        if channel == ResponseChannel::Value {
            self.steps_to_values(&mut gram, p_cov);
        }
        gram
    }

    /// Lower triangle of one row block's `Σ b bᵀ ⊗ X` over its window.
    fn local_gram(
        &self,
        channel: ResponseChannel,
        term: CovariateTerm<'_>,
        positions: &Range<usize>,
        par: faer::Par,
    ) -> Array2<f64> {
        let add_product = |out: &mut Array2<f64>, left: &Array2<f64>, right: &Array2<f64>| {
            triangular_matmul(
                array2_to_matmut(out),
                BlockStructure::TriangularLower,
                faer::Accum::Add,
                FaerArrayView::new(left).as_ref().transpose(),
                BlockStructure::Rectangular,
                FaerArrayView::new(right).as_ref(),
                BlockStructure::Rectangular,
                1.0,
                par,
            );
        };
        match term {
            CovariateTerm::Square { weights, rows } => {
                let plain = self.lifted(channel, positions, rows, None);
                let weighted = self.lifted(channel, positions, rows, Some(weights));
                let mut out = Array2::<f64>::zeros((plain.ncols(), plain.ncols()));
                add_product(&mut out, &weighted, &plain);
                out
            }
            CovariateTerm::Symmetrized { left, right } => {
                let left = self.lifted(channel, positions, left, None);
                let right = self.lifted(channel, positions, right, None);
                let mut out = Array2::<f64>::zeros((left.ncols(), left.ncols()));
                add_product(&mut out, &left, &right);
                add_product(&mut out, &right, &left);
                out
            }
        }
    }

    /// Turn the Gram of `[1, I_1 − I_2, …, I_K]` into the Gram of
    /// `[1, I_1, …, I_K]`: `I_j` is the sum of the steps from `j` up, so each
    /// shape block row, then each shape block column, takes a suffix sum.
    fn steps_to_values(&self, gram: &mut Array2<f64>, p_cov: usize) {
        let first = CTN_LOCATION_COLUMNS * p_cov;
        let last = (self.p_resp() * p_cov).saturating_sub(p_cov);
        for row in (first..last).rev() {
            let (mut head, tail) = gram.view_mut().split_at(ndarray::Axis(0), row + p_cov);
            let mut target = head.row_mut(row);
            target += &tail.row(0);
        }
        for mut row in gram.rows_mut() {
            for column in (first..last).rev() {
                let above = row[column + p_cov];
                row[column] += above;
            }
        }
        mirror_lower_triangle(gram);
    }

    /// `Σ_k m_ik (x_iᵀ D_{k,·})` for every row `i` and every coefficient vector
    /// in the columns of `directions`: the rate of `h'` along each direction.
    /// The result is handed to `reduce` one row block at a time, as
    /// `(data rows, block of rates)`, so no `n × columns` table is formed.
    fn slope_rates<T: Send>(
        &self,
        design: &Array2<f64>,
        directions: &Array2<f64>,
        reduce: impl Fn(&[usize], Array2<f64>) -> T + Sync,
    ) -> Vec<T> {
        use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
        let p_cov = design.ncols();
        assert_eq!(directions.nrows(), self.p_resp() * p_cov, "direction length");
        self.blocks(self.block_rows(self.width * p_cov + directions.ncols()))
            .par_iter()
            .map(|(start, positions)| {
                gam_problem::with_nested_parallel(|| {
                    let lifted = self.lifted(ResponseChannel::Slope, positions, design, None);
                    let from = (CTN_LOCATION_COLUMNS + start) * p_cov;
                    let window = directions.slice(s![from..from + self.width * p_cov, ..]);
                    reduce(&self.order[positions.clone()], fast_ab(&lifted, &window))
                })
            })
            .collect()
    }

    /// `‖Fᵀ (m_i ⊗ x_i)‖²` for every row `i`: the row's share of
    /// `trace(Fᵀ [Σ_i m_i m_iᵀ ⊗ x_i x_iᵀ] F)`.
    pub(crate) fn slope_leverages(&self, design: &Array2<f64>, factor: &Array2<f64>) -> Array1<f64> {
        let parts = self.slope_rates(design, factor, |rows, rates| {
            rows.iter()
                .zip(rates.rows())
                .map(|(&row, rate)| (row, rate.dot(&rate)))
                .collect::<Vec<_>>()
        });
        let mut out = Array1::<f64>::zeros(self.order.len());
        for (row, leverage) in parts.into_iter().flatten() {
            out[row] = leverage;
        }
        out
    }

    /// `h'` rates along every column of `directions` (`n × columns`).
    pub(crate) fn slope_rate_table(
        &self,
        design: &Array2<f64>,
        directions: &Array2<f64>,
    ) -> Array2<f64> {
        let parts = self.slope_rates(design, directions, |rows, rates| (rows.to_vec(), rates));
        let mut out = Array2::<f64>::zeros((self.order.len(), directions.ncols()));
        for (rows, rates) in parts {
            for (row, rate) in rows.into_iter().zip(rates.rows()) {
                out.row_mut(row).assign(&rate);
            }
        }
        out
    }
}

fn mirror_lower_triangle(matrix: &mut Array2<f64>) {
    for row in 0..matrix.nrows() {
        for column in 0..row {
            matrix[[column, row]] = matrix[[row, column]];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Response rows as the family builds them: a smooth cubic response basis
    /// on enough knots that the windows do not cover every shape column, with
    /// rows below, inside and above the knot range.
    fn response_rows() -> (Array2<f64>, Array2<f64>) {
        let knots = Array1::from_vec(vec![
            -1.0, -1.0, -1.0, -1.0, -1.0, -0.6, -0.3, 0.1, 0.4, 0.7, 1.0, 1.0, 1.0, 1.0, 1.0,
        ]);
        let response = Array1::from_shape_fn(61, |i| -1.3 + 2.6 * ((i * 37) % 61) as f64 / 60.0);
        CtnResponseChart::new(knots, 3, 0.0)
            .and_then(|chart| chart.bases_at(response.view()))
            .expect("response rows")
    }

    fn covariate_rows(n: usize, p: usize, seed: f64) -> Array2<f64> {
        Array2::from_shape_fn((n, p), |(i, j)| {
            (seed + 0.37 * i as f64 + 1.1 * j as f64).sin() + 0.2 * (seed * i as f64).cos()
        })
    }

    /// The definition: a sum over rows of Kronecker products of outer products.
    fn direct_gram(basis: &Array2<f64>, blocks: impl Fn(usize) -> Array2<f64>) -> Array2<f64> {
        let p_cov = blocks(0).nrows();
        let p_resp = basis.ncols();
        let mut out = Array2::<f64>::zeros((p_resp * p_cov, p_resp * p_cov));
        for i in 0..basis.nrows() {
            let block = blocks(i);
            for k in 0..p_resp {
                for l in 0..p_resp {
                    for a in 0..p_cov {
                        for b in 0..p_cov {
                            out[[k * p_cov + a, l * p_cov + b]] +=
                                basis[[i, k]] * basis[[i, l]] * block[[a, b]];
                        }
                    }
                }
            }
        }
        out
    }

    fn outer(left: ArrayView1<'_, f64>, right: ArrayView1<'_, f64>) -> Array2<f64> {
        Array2::from_shape_fn((left.len(), right.len()), |(a, b)| left[a] * right[b])
    }

    fn assert_close(what: &str, produced: &Array2<f64>, expected: &Array2<f64>) {
        assert_eq!(produced.dim(), expected.dim(), "{what}: shape");
        let scale = expected.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for ((at, &got), &want) in produced.indexed_iter().zip(expected) {
            assert!(
                (got - want).abs() <= 1.0e-12 * scale,
                "{what}{at:?}: {got} against {want} on scale {scale}"
            );
        }
    }

    #[test]
    fn grams_equal_their_definition_on_both_response_channels() {
        let (value, slope) = response_rows();
        let windows = ResponseWindows::new(&value, &slope);
        assert!(
            windows.width < windows.shapes,
            "the fixture must exercise windows narrower than the shape block"
        );
        assert!(windows.groups.len() > 1);
        let n = value.nrows();
        let left = covariate_rows(n, 3, 0.4);
        let right = covariate_rows(n, 3, 1.9);
        // Signed weights: the ψ and β derivatives of the curvature carry them.
        let weights = Array1::from_shape_fn(n, |i| (0.8 * i as f64).cos());
        for (channel, basis) in [
            (ResponseChannel::Value, &value),
            (ResponseChannel::Slope, &slope),
        ] {
            let square = windows.gram(
                channel,
                CovariateTerm::Square {
                    weights: &weights,
                    rows: &left,
                },
            );
            let expected = direct_gram(basis, |i| outer(left.row(i), left.row(i)) * weights[i]);
            assert_close(&format!("{channel:?} square"), &square, &expected);

            let mixed = windows.gram(
                channel,
                CovariateTerm::Symmetrized {
                    left: &left,
                    right: &right,
                },
            );
            let expected = direct_gram(basis, |i| {
                outer(left.row(i), right.row(i)) + outer(right.row(i), left.row(i))
            });
            assert_close(&format!("{channel:?} symmetrized"), &mixed, &expected);
        }
    }

    #[test]
    fn a_gram_larger_than_one_row_chunk_equals_the_lifted_product() {
        let (value, slope) = response_rows();
        let windows = ResponseWindows::new(&value, &slope);
        let n = value.nrows();
        let p_cov = (1..)
            .find(|p| byte_balanced_row_chunk(value.ncols() * p, value.ncols() * p) < value.ncols() * p)
            .expect("a width past one row chunk");
        let rows = covariate_rows(n, p_cov, 0.4);
        let weights = Array1::from_shape_fn(n, |i| (0.8 * i as f64).cos());
        let gram_on = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| {
                    windows.gram(
                        ResponseChannel::Value,
                        CovariateTerm::Square {
                            weights: &weights,
                            rows: &rows,
                        },
                    )
                })
        };
        let gram = gram_on(1);
        assert_eq!(gram, gram_on(4), "a fit must not depend on the thread count");
        let lifted = dense_rowwise_kronecker(value.view(), rows.view());
        let directions = covariate_rows(lifted.ncols(), 2, 2.3);
        let mut rates = lifted.dot(&directions);
        for (mut rate, &weight) in rates.rows_mut().into_iter().zip(&weights) {
            rate *= weight;
        }
        assert_close("wide Gram", &gram.dot(&directions), &lifted.t().dot(&rates));
    }

    #[test]
    fn slope_rates_and_leverages_equal_the_lifted_products() {
        let (value, slope) = response_rows();
        let windows = ResponseWindows::new(&value, &slope);
        let n = value.nrows();
        let design = covariate_rows(n, 3, 0.4);
        let directions = covariate_rows(slope.ncols() * 3, 5, 2.3);
        let lifted = dense_rowwise_kronecker(slope.view(), design.view());
        let expected = lifted.dot(&directions);
        assert_close(
            "slope rates",
            &windows.slope_rate_table(&design, &directions),
            &expected,
        );
        let leverages = windows.slope_leverages(&design, &directions);
        for (i, &leverage) in leverages.iter().enumerate() {
            let want = expected.row(i).dot(&expected.row(i));
            assert!((leverage - want).abs() <= 1.0e-12 * (1.0 + want), "row {i}");
        }
    }
}
