//! Sums over a table's rows that come out the same at every thread count.

use gam_linalg::pairwise_reduce::par_deterministic_try_block_fold_by_work;
use std::convert::Infallible;

/// Rows per tile of a sum over rows.
///
/// A tile is summed in row order, and the tiles combine in an order fixed by their
/// number, so the floating-point reduction tree is the same for every Rayon worker
/// count and work-stealing decision. A consumer that tiles its rows by itself keeps a
/// multiple of this constant.
pub const ARROW_ROW_CHUNK: usize = 256;

/// Number of `ARROW_ROW_CHUNK`-sized tiles covering `n_rows`.
#[inline]
pub fn arrow_row_chunk_count(n_rows: usize) -> usize {
    n_rows.div_ceil(ARROW_ROW_CHUNK)
}

/// Fold the rows `0..n_rows` in parallel. `init` produces a fresh accumulator,
/// `fold` adds one row, `reduce` combines two accumulators.
///
/// Each [`ARROW_ROW_CHUNK`] tile folds its rows in order, and the tiles combine in the
/// fixed tree of [`par_deterministic_try_block_fold_by_work`]. The result therefore does
/// not depend on the worker count, and the accumulators alive at once follow the running
/// tasks and the tree's depth, not the number of tiles.
#[inline]
pub fn par_reduce_rows<T, I, F, R>(n_rows: usize, init: I, fold: F, reduce: R) -> T
where
    T: Send,
    I: Fn() -> T + Send + Sync,
    F: Fn(T, usize) -> T + Send + Sync,
    R: Fn(T, T) -> T + Send + Sync,
{
    let Ok(total) = par_try_reduce_rows(
        n_rows,
        init,
        |acc, row| Ok::<T, Infallible>(fold(acc, row)),
        |left, right| Ok(reduce(left, right)),
    );
    total
}

/// Fallible [`par_reduce_rows`] on the same tree. It returns the first error in row order.
#[inline]
pub fn par_try_reduce_rows<T, E, I, F, R>(
    n_rows: usize,
    init: I,
    fold: F,
    reduce: R,
) -> Result<T, E>
where
    T: Send,
    E: Send,
    I: Fn() -> T + Send + Sync,
    F: Fn(T, usize) -> Result<T, E> + Send + Sync,
    R: Fn(T, T) -> Result<T, E> + Send + Sync,
{
    let total = par_deterministic_try_block_fold_by_work(
        arrow_row_chunk_count(n_rows),
        ARROW_ROW_CHUNK,
        |tiles| {
            let end = (tiles.end * ARROW_ROW_CHUNK).min(n_rows);
            (tiles.start * ARROW_ROW_CHUNK..end).try_fold(init(), &fold)
        },
        reduce,
    )?;
    Ok(total.unwrap_or_else(init))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every row is folded exactly once, in one order at every pool width, and the first
    /// failing row's error is the one returned.
    #[test]
    fn row_reduction_covers_many_tiles_the_same_way_at_every_pool_width() {
        let n = 9 * ARROW_ROW_CHUNK + 17;
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| {
                    let visited = par_reduce_rows(
                        n,
                        Vec::new,
                        |mut acc, row| {
                            acc.push(row);
                            acc
                        },
                        |mut a, b| {
                            a.extend(b);
                            a
                        },
                    );
                    assert!(visited.into_iter().eq(0..n));
                    let failed = par_try_reduce_rows(
                        n,
                        || (),
                        |(), row| if row % 700 == 699 { Err(row) } else { Ok(()) },
                        |(), ()| Ok(()),
                    );
                    assert_eq!(failed, Err(699));
                    par_reduce_rows(n, || 0.0_f64, |acc, row| acc + 1.0 / (1.0 + row as f64), |a, b| a + b)
                })
        };
        let serial = run(1);
        let harmonic: f64 = (1..=n).rev().map(|k| 1.0 / k as f64).sum();
        assert!((serial - harmonic).abs() < 1e-12);
        assert_eq!(serial.to_bits(), run(4).to_bits());
    }
}
