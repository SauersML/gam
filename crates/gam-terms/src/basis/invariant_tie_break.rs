//! The last key by which both farthest-point selectors of centers choose among rows (#2420).
//!
//! [`select_thin_plate_knots`](super::duchon_thinplate::select_thin_plate_knots) and
//! [`select_spherical_farthest_point_centers`](super::sphere_centers::select_spherical_farthest_point_centers)
//! take at each step the rows that are best by two numbers. Rows that tie on both are told apart by
//! their *profile*: their pairwise values `κ(i, l)` against all rows `l`, sorted.
//!
//! It depends on the pairwise geometry alone, so a rigid motion of the data does not change it, as a
//! kernel `k(r)` needs a set of knots that moves with the data. And being sorted, it does not see
//! the order of the rows.
//!
//! It costs `O(n log n)`, so [`resolve_sorted_profile_tie`] builds it only where it can decide
//! something: not for a lone row, and once for all rows at one place, which is what a rounded
//! covariate gives at every step.
//!
//! Rows that tie here as well have profiles of the same bits, so each can stand for the others in
//! every later comparison. They are images of each other under a symmetry of the data. No rule that
//! ignores the order of the rows can choose one of them, so the callers take them all.

use rayon::prelude::*;
use std::cmp::Ordering;

/// The pairwise values of row `anchor`, sorted. What an unstable sort by `total_cmp` exchanges has
/// the same bits, so the order of the work does not show.
fn sorted_profile<K>(n: usize, anchor: usize, pair_key: &K) -> Vec<f64>
where
    K: Fn(usize, usize) -> f64 + Sync,
{
    let mut profile: Vec<f64> =
        (0..n).into_par_iter().map(|row| pair_key(anchor, row)).collect();
    profile.par_sort_unstable_by(f64::total_cmp);
    profile
}

/// The lexicographic order of two profiles. `Equal` if the unordered geometry cannot tell the rows
/// apart.
fn sorted_profile_cmp(a: &[f64], b: &[f64]) -> Ordering {
    let mut orders = a.iter().zip(b).map(|(x, y)| x.total_cmp(y));
    orders.find(|order| order.is_ne()).unwrap_or(Ordering::Equal)
}

/// The rows of `tied` with the least profile, in ascending order.
///
/// `n` is the number of all rows and `pair_key(anchor, row)` the pairwise value: a dot product on
/// the sphere, a squared distance in the plane. `place_cmp` orders rows by their coordinates; rows
/// it calls equal must have the same `pair_key` against every row. `on_profile_builds` is told how
/// many profiles were built, so that tests can count the work and not the time.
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
    let mut least: Vec<f64> = Vec::new();
    let mut winners: Vec<&[usize]> = Vec::new();
    for batch in places.chunks(rayon::current_num_threads()) {
        let profiles: Vec<Vec<f64>> =
            batch.par_iter().map(|place| sorted_profile(n, place[0], &pair_key)).collect();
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
        let profile = |i: usize| sorted_profile(n, i, &pair_key);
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
