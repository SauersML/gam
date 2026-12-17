//! The invariant sorted-profile tie-break shared by both farthest-point center
//! selectors (#2420).
//!
//! Both [`select_thin_plate_knots`](super::duchon_thinplate::select_thin_plate_knots)
//! and [`select_spherical_farthest_point_centers`](super::workspace_cache::select_spherical_farthest_point_centers)
//! are greedy maximin recursions whose per-step key is a lexicographic composite:
//! two `O(1)` scalars (a fill-distance extremum and a centrality key) refined, on
//! an exact tie, by the *sorted pairwise profile* of a row — the multiset
//! `{κ(i, l) : l = 1..n}` of that row's pairwise kernel against the whole
//! support, in ascending total order.
//!
//! The profile is the only key that is simultaneously
//!
//! * **isometry invariant** — it is a function of the unordered pairwise
//!   geometry alone, so a rigid motion of the cloud leaves it fixed (a
//!   rotation-invariant kernel `k(r)` demands a knot SET that rotates rigidly
//!   with the data), and
//! * **row-permutation invariant** — it is a sorted multiset, so it cannot see
//!   the order the rows arrived in.
//!
//! It is also the only key that costs `O(n log n)`, so
//! [`resolve_sorted_profile_tie`] builds it only where it can decide something.
//! A lone row has already won every refinement of the keys it attains. Rows at
//! the same place have the same profile, so a tie costs one profile per distinct
//! place, and none at all when the tied rows all lie at one, which is what a
//! rounded covariate produces at every step.
//!
//! Every row the resolver returns has a profile bit-identical to every other, so
//! which one a caller treats as the representative cannot change any subsequent
//! key comparison. A tie that survives this key is a genuine symmetry orbit:
//! no row-permutation-equivariant rule can choose one member of it, so callers
//! take the class atomically.

use rayon::prelude::*;
use std::cmp::Ordering;

/// One row's sorted pairwise profile, with the thread pool spent on the row axis.
///
/// `total_cmp` is a total order and the elements are plain values, so an
/// unstable parallel sort produces the identical sequence a sequential `sort_by`
/// would; only the order of equal-comparing bit patterns could differ, and equal
/// bit patterns are indistinguishable to every consumer.
fn sorted_profile_row_parallel<K>(n: usize, anchor: usize, pair_key: &K) -> Vec<f64>
where
    K: Fn(usize, usize) -> f64 + Sync,
{
    let mut profile: Vec<f64> = (0..n)
        .into_par_iter()
        .map(|row| pair_key(anchor, row))
        .collect();
    profile.par_sort_unstable_by(f64::total_cmp);
    profile
}

/// [`sorted_profile_row_parallel`] with the pool spent on the CANDIDATES
/// instead of on one profile's rows. Bit-identical to the parallel form: the
/// mapped sequence is index-ordered either way, and sorting `f64` by `total_cmp`
/// can only permute identical bit patterns.
fn sorted_profile_serial<K>(n: usize, anchor: usize, pair_key: &K) -> Vec<f64>
where
    K: Fn(usize, usize) -> f64 + Sync,
{
    let mut profile: Vec<f64> = (0..n).map(|row| pair_key(anchor, row)).collect();
    profile.sort_unstable_by(f64::total_cmp);
    profile
}

/// Lexicographic order on two sorted profiles. `Equal` means the unordered
/// geometry cannot distinguish the two rows: choosing one by row index would
/// violate permutation invariance, so the selector must treat their whole class
/// atomically.
pub(crate) fn sorted_profile_cmp(a: &[f64], b: &[f64]) -> Ordering {
    for (x, y) in a.iter().zip(b.iter()) {
        let ordering = x.total_cmp(y);
        if !ordering.is_eq() {
            return ordering;
        }
    }
    Ordering::Equal
}

/// Reduce a candidate list that is already tied on every `O(1)` invariant key to
/// the sub-list attaining the lexicographically LEAST sorted pairwise profile,
/// in ascending row order.
///
/// `n` is the support size (the profile's length) and `pair_key(anchor, row)` the
/// isometry-invariant pairwise scalar whose multiset over `row` forms the profile
/// — a dot product on the sphere, a squared distance in the plane. `place_cmp`
/// orders rows by their coordinates: rows it calls equal must have the same
/// `pair_key` against every row.
///
/// `on_profile_builds` observes the number of `O(n log n)` profiles this
/// actually constructs, so that tests can state the cost in operation counts
/// rather than in wall-clock noise.
pub(crate) fn resolve_sorted_profile_tie<P, K, F>(
    n: usize,
    tied: &[usize],
    place_cmp: P,
    pair_key: K,
    on_profile_builds: &mut F,
) -> Vec<usize>
where
    P: Fn(usize, usize) -> Ordering,
    K: Fn(usize, usize) -> f64 + Sync,
    F: FnMut(usize),
{
    let mut rows = tied.to_vec();
    rows.sort_unstable_by(|&a, &b| place_cmp(a, b));
    let places: Vec<&[usize]> = rows.chunk_by(|&a, &b| place_cmp(a, b).is_eq()).collect();
    if places.len() <= 1 {
        return tied.to_vec();
    }
    on_profile_builds(places.len());
    // Spend the pool on whichever axis actually has work: across places while
    // there are enough of them to fill the pool, otherwise across each profile's
    // rows. Both forms produce bit-identical profiles, so this is a scheduling
    // choice only.
    let threads = rayon::current_num_threads();
    let mut least: Vec<f64> = Vec::new();
    let mut winners: Vec<&[usize]> = Vec::new();
    for batch in places.chunks(threads) {
        let profiles: Vec<Vec<f64>> = if batch.len() == threads {
            batch.par_iter().map(|place| sorted_profile_serial(n, place[0], &pair_key)).collect()
        } else {
            batch.iter().map(|place| sorted_profile_row_parallel(n, place[0], &pair_key)).collect()
        };
        for (&place, profile) in batch.iter().zip(profiles) {
            let ordering = if winners.is_empty() {
                Ordering::Less
            } else {
                sorted_profile_cmp(&profile, &least)
            };
            if ordering.is_lt() {
                winners.clear();
                least = profile;
            }
            if ordering.is_le() {
                winners.push(place);
            }
        }
    }
    let mut winners = winners.concat();
    winners.sort_unstable();
    winners
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The resolver must agree, row for row, with the running-incumbent
    /// comparator scan it replaces — that equivalence is the entire licence for
    /// the cheaper form. Checked on a fixture with a genuine four-fold orbit
    /// (the corners of a square), two rows at one place, and asymmetric filler.
    #[test]
    fn extremum_then_refine_matches_the_incumbent_comparator_scan() {
        let points: Vec<[f64; 2]> = vec![
            [-1.0, -1.0],
            [-1.0, 1.0],
            [1.0, -1.0],
            [1.0, 1.0],
            [0.0, 0.0],
            [0.25, -0.5],
            [-0.75, 0.125],
            [0.0, 0.0],
        ];
        let n = points.len();
        let pair_key = |i: usize, j: usize| {
            let dx = points[i][0] - points[j][0];
            let dy = points[i][1] - points[j][1];
            dx * dx + dy * dy
        };
        let profile = |i: usize| sorted_profile_serial(n, i, &pair_key);
        // Row 7 lies where row 4 does.
        let place = |i: usize| if i == 7 { 4 } else { i };

        for tied in [
            vec![0_usize, 1, 2, 3],
            vec![0, 1, 2, 3, 4],
            vec![4, 5, 6, 7],
            vec![4, 7],
            vec![5],
            vec![1, 3],
            (0..n).collect::<Vec<usize>>(),
        ] {
            // The shape this replaces: a two-profile comparator behind a running
            // incumbent, then a filter against that incumbent.
            let pivot = tied
                .iter()
                .copied()
                .reduce(|a, b| {
                    if sorted_profile_cmp(&profile(a), &profile(b)).is_lt() {
                        a
                    } else {
                        b
                    }
                })
                .expect("non-empty tie class");
            let expected: Vec<usize> = tied
                .iter()
                .copied()
                .filter(|&i| sorted_profile_cmp(&profile(i), &profile(pivot)).is_eq())
                .collect();

            let mut builds = 0usize;
            let got = resolve_sorted_profile_tie(
                n,
                &tied,
                |a, b| place(a).cmp(&place(b)),
                &pair_key,
                &mut |b| builds += b,
            );
            assert_eq!(got, expected, "tie class {tied:?} resolved differently");
            // The equivalence above is only worth having at the advertised
            // cost, so hold every class the scan agrees on to the operation
            // count the module claims: one profile per distinct place, none at all
            // for a lone one — against the `4·|C| − 2` the comparator built.
            let mut places: Vec<usize> = tied.iter().map(|&i| place(i)).collect();
            places.sort_unstable();
            places.dedup();
            assert_eq!(
                builds,
                if places.len() > 1 { places.len() } else { 0 },
                "tie class {tied:?} built {builds} profiles"
            );
        }
    }

    /// A singleton class is the case that dominates real data, and it must cost
    /// nothing: the replaced comparator form still built two `O(n log n)`
    /// profiles there to establish that a row equals itself.
    #[test]
    fn a_singleton_tie_class_builds_no_profile() {
        let mut builds = 0usize;
        let got =
            resolve_sorted_profile_tie(1_000, &[7], |a, b| a.cmp(&b), |i, j| (i as f64) - (j as f64), &mut |b| {
                builds += b
            });
        assert_eq!(got, vec![7]);
        assert_eq!(
            builds, 0,
            "a lone candidate needs no profile to win a refinement"
        );
    }

    /// A real class charges exactly one profile per candidate — used for both the
    /// choice and the class filter — not the `4·|C| − 2` of the comparator form.
    #[test]
    fn a_real_tie_class_builds_exactly_one_profile_per_candidate() {
        let mut builds = 0usize;
        let tied = [0_usize, 1, 2, 3, 4];
        let resolved =
            resolve_sorted_profile_tie(64, &tied, |a, b| a.cmp(&b), |i, j| ((i * j) % 7) as f64, &mut |b| {
                builds += b
            });
        assert_eq!(builds, tied.len());
        // The resolution is a subset of the class it was handed, and never empty:
        // a tie must resolve to at least one of its own members, whatever the key.
        assert!(!resolved.is_empty());
        assert!(resolved.iter().all(|index| tied.contains(index)));
    }
}
