//! Sums and folds over an index range whose result is a pure function of the ordered input.
//!
//! Floating-point addition is not associative, so a sum depends on which terms are added to
//! which. Rayon's own `fold(..).reduce(..)` groups them by which worker was idle, and a naive
//! loop lets the error grow with the number of terms. Here the range is split over a binary tree
//! whose shape depends on its length alone, never on a value, on the threads or on the platform:
//! the same ordered terms give the same bits everywhere, and the error grows with the depth of
//! the tree.
//!
//! A leaf is a run of at most [`BASE_CHUNK`] rows, folded from left to right. Above it the left
//! subtree holds the largest power-of-two multiple of a leaf that is less than the whole.

use std::convert::Infallible;
use std::ops::Range;

/// The rows of one leaf. Fixed at compile time, because another value is another sum; it keeps a
/// leaf in cache and its sequential error small.
pub const BASE_CHUNK: usize = 128;

/// The indices of the left subtree over `len > leaf` indices: the largest `leaf·2ᵖ` below `len`.
#[inline]
const fn left_split(len: usize, leaf: usize) -> usize {
    assert!(leaf >= 1 && len > leaf, "a leaf is not split");
    let mut left = leaf;
    while left.saturating_mul(2) < len {
        left = left.saturating_mul(2);
    }
    left
}

/// The indices of one leaf when each carries `rows_per_index` rows of work: at most
/// [`BASE_CHUNK`] rows, and at least one index.
#[inline]
const fn leaf_indices_for_work(rows_per_index: usize) -> usize {
    if rows_per_index >= BASE_CHUNK {
        1
    } else if rows_per_index == 0 {
        BASE_CHUNK
    } else {
        BASE_CHUNK / rows_per_index
    }
}

/// The sum of `xs`, which is `0.0` when there are none.
pub fn pairwise_sum(xs: &[f64]) -> f64 {
    let Ok(sum) = try_block_fold::<false, _, Infallible, _, _>(
        xs.len(),
        1,
        &|leaf: Range<usize>| Ok(xs[leaf].iter().fold(0.0, |sum, x| sum + x)),
        &|left: f64, right: f64| Ok(left + right),
    );
    sum.unwrap_or(0.0)
}

/// The largest number of floating-point additions any one summand passes through in
/// [`pairwise_sum`] of `len` values, and in every fold below at one row per index whose leaves
/// add from left to right (#2933 F08).
///
/// A leaf takes `len − 1` additions and an internal node adds one to the deeper of its two
/// subtrees. Higham's per-summand bound then gives `|ŝ − s| ≤ γ_d·Σ|xᵢ|`, with `d` this depth
/// and `γ_d = d·u/(1 − d·u)`.
pub fn pairwise_sum_max_depth(len: usize) -> usize {
    if len <= BASE_CHUNK {
        return len.saturating_sub(1);
    }
    let left = left_split(len, BASE_CHUNK);
    pairwise_sum_max_depth(left).max(pairwise_sum_max_depth(len - left)) + 1
}

/// Folds `0..n` in parallel: `base` folds a leaf from left to right, `combine` merges the two
/// partials of an internal node. `None` for `n == 0`.
pub fn par_deterministic_block_fold<T, B, F>(n: usize, base: B, combine: F) -> Option<T>
where
    T: Send,
    B: Fn(Range<usize>) -> T + Sync,
    F: Fn(T, T) -> T + Sync,
{
    par_deterministic_block_fold_by_work(n, 1, base, combine)
}

/// [`par_deterministic_block_fold`] on the same tree with steps that may fail; the first error in
/// the order of the tree is returned.
pub fn par_deterministic_try_block_fold<T, E, B, F>(
    n: usize,
    base: B,
    combine: F,
) -> Result<Option<T>, E>
where
    T: Send,
    E: Send,
    B: Fn(Range<usize>) -> Result<T, E> + Sync,
    F: Fn(T, T) -> Result<T, E> + Sync,
{
    par_deterministic_try_block_fold_by_work(n, 1, base, combine)
}

/// [`par_deterministic_block_fold`] over indices that each carry `rows_per_index` rows of work,
/// such as row chunks or tiles.
///
/// A leaf holds at most [`BASE_CHUNK`] rows of work, so a few heavy indices still fan out across
/// the workers. Counted as one row each, up to [`BASE_CHUNK`] of them would be one sequential
/// leaf, whatever they cost (#979).
pub fn par_deterministic_block_fold_by_work<T, B, F>(
    n: usize,
    rows_per_index: usize,
    base: B,
    combine: F,
) -> Option<T>
where
    T: Send,
    B: Fn(Range<usize>) -> T + Sync,
    F: Fn(T, T) -> T + Sync,
{
    let Ok(folded) = par_deterministic_try_block_fold_by_work(
        n,
        rows_per_index,
        |range| Ok::<T, Infallible>(base(range)),
        |left, right| Ok(combine(left, right)),
    );
    folded
}

/// [`par_deterministic_block_fold_by_work`] with steps that may fail; the first error in the order
/// of the tree is returned.
pub fn par_deterministic_try_block_fold_by_work<T, E, B, F>(
    n: usize,
    rows_per_index: usize,
    base: B,
    combine: F,
) -> Result<Option<T>, E>
where
    T: Send,
    E: Send,
    B: Fn(Range<usize>) -> Result<T, E> + Sync,
    F: Fn(T, T) -> Result<T, E> + Sync,
{
    try_block_fold::<true, _, _, _, _>(n, rows_per_index, &base, &combine)
}

/// [`par_deterministic_try_block_fold_by_work`] on the calling thread alone: the same bits, with
/// one leaf in memory and one partial per level of the tree.
pub fn deterministic_try_block_fold_by_work<T, E, B, F>(
    n: usize,
    rows_per_index: usize,
    base: B,
    combine: F,
) -> Result<Option<T>, E>
where
    T: Send,
    E: Send,
    B: Fn(Range<usize>) -> Result<T, E> + Sync,
    F: Fn(T, T) -> Result<T, E> + Sync,
{
    try_block_fold::<false, _, _, _, _>(n, rows_per_index, &base, &combine)
}

fn try_block_fold<const PARALLEL: bool, T, E, B, F>(
    n: usize,
    rows_per_index: usize,
    base: &B,
    combine: &F,
) -> Result<Option<T>, E>
where
    T: Send,
    E: Send,
    B: Fn(Range<usize>) -> Result<T, E> + Sync,
    F: Fn(T, T) -> Result<T, E> + Sync,
{
    if n == 0 {
        return Ok(None);
    }
    let leaf = leaf_indices_for_work(rows_per_index);
    fold_range::<PARALLEL, _, _, _, _>(0..n, leaf, base, combine).map(Some)
}

fn fold_range<const PARALLEL: bool, T, E, B, F>(
    range: Range<usize>,
    leaf: usize,
    base: &B,
    combine: &F,
) -> Result<T, E>
where
    T: Send,
    E: Send,
    B: Fn(Range<usize>) -> Result<T, E> + Sync,
    F: Fn(T, T) -> Result<T, E> + Sync,
{
    if range.len() <= leaf {
        return fold_leaf(base, range);
    }
    let middle = range.start + left_split(range.len(), leaf);
    let left = || fold_range::<PARALLEL, T, E, B, F>(range.start..middle, leaf, base, combine);
    let right = || fold_range::<PARALLEL, T, E, B, F>(middle..range.end, leaf, base, combine);
    let (left, right) = if PARALLEL {
        // The subtrees are nested work, whoever runs them.
        gam_runtime::parallel::fan_out(|| rayon::join(left, right))
    } else {
        (left(), right())
    };
    combine_pair(combine, left?, right?)
}

/// A leaf, evaluated out of line (gam#2967).
///
/// Every level of the recursion waits at a `rayon::join`, and a worker that steals while it waits
/// stacks one recursion frame per nesting level. A leaf inlined into the recursion puts its whole
/// frame (32 KiB for one caller's closure in a release build) into every level. Called through
/// this function it is live at most once per stack.
#[inline(never)]
fn fold_leaf<R, B: Fn(Range<usize>) -> R>(base: &B, range: Range<usize>) -> R {
    base(range)
}

/// The merge of an internal node, out of line for the reason [`fold_leaf`] gives: it runs in the
/// frame that the join keeps live.
#[inline(never)]
fn combine_pair<T, R, F: Fn(T, T) -> R>(combine: &F, left: T, right: T) -> R {
    combine(left, right)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Traced through the real recursion with one addition per merge, on both sides of a leaf and
    /// of the powers of two.
    #[test]
    fn the_depth_is_that_of_the_tree() {
        assert_eq!((pairwise_sum(&[]), pairwise_sum(&[3.5])), (0.0, 3.5));
        for n in [1, 2, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 1_000_003] {
            let deepest =
                par_deterministic_block_fold(n, |leaf| leaf.len() - 1, |a: usize, b| a.max(b) + 1);
            assert_eq!(deepest, Some(pairwise_sum_max_depth(n)), "{n} terms");
        }
    }

    /// Indices are split by the work they declare (#979), and the bits are those of the walk on
    /// one thread for every number of workers.
    #[test]
    fn a_fold_has_the_same_bits_on_any_number_of_threads() {
        for (n, rows_per_index, leaves) in [(777, 1, 7), (32, 1, 1), (32, 64, 16), (9, 8192, 9)] {
            let seen = std::sync::atomic::AtomicUsize::new(0);
            let base = |leaf: Range<usize>| -> Result<[f64; 2], usize> {
                seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(leaf.fold([0.0; 2], |[a, b], i| {
                    let x = (i as f64 * 0.7318 - 41.0).sin() * 1e6 / (i + 1) as f64;
                    [a + x, b + x * x]
                }))
            };
            let add = |a: [f64; 2], b: [f64; 2]| Ok([a[0] + b[0], a[1] + b[1]]);
            let bits = |folded: Result<Option<[f64; 2]>, usize>| {
                folded.expect("no step fails").expect("indices").map(f64::to_bits)
            };
            let alone = bits(deterministic_try_block_fold_by_work(n, rows_per_index, base, add));
            let seen = seen.load(std::sync::atomic::Ordering::Relaxed);
            assert_eq!(seen, leaves, "{n} indices of {rows_per_index} rows");
            for threads in [1, 2, 5] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("pool");
                let fold = || par_deterministic_try_block_fold_by_work(n, rows_per_index, base, add);
                assert_eq!(bits(pool.install(fold)), alone, "{threads} threads");
            }
        }
        let terms: Vec<f64> = (0..777).map(|i| (i as f64 * 0.317).sin()).collect();
        let folded = par_deterministic_block_fold(
            777,
            |leaf| terms[leaf].iter().fold(0.0, |sum, x| sum + x),
            |a: f64, b| a + b,
        );
        assert_eq!(folded.map(f64::to_bits), Some(pairwise_sum(&terms).to_bits()));
    }

    #[test]
    fn a_fold_returns_its_first_error_and_nothing_for_no_indices() {
        let base = |leaf: Range<usize>| if leaf.end > 300 { Err(leaf.start) } else { Ok(0) };
        assert_eq!(par_deterministic_try_block_fold(777, base, |a, b| Ok(a + b)), Err(256));
        assert_eq!(deterministic_try_block_fold_by_work(777, 1, base, |a, b| Ok(a + b)), Err(256));
        assert_eq!(par_deterministic_try_block_fold(0, base, |a, b| Ok(a + b)), Ok(None));
    }
}
