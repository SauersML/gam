#![cfg(test)]
//! The product rule summed over subsets and the chain rule summed over set
//! partitions, and the towers' written-out formulas checked against both sums.

use crate::jet_scalar::{JetField, Order2};
use crate::jet_tower::{Tower3, Tower4};
use crate::roundoff::accumulation_growth;
use std::array::from_fn;

/// `Σ_π f^{(|π|)}(u) · Π_{B ∈ π} u_B` over the set partitions `π` of `slots`,
/// with `derivs[r] = f^{(r)}(u)` and `inner(B) = u_B`.
fn partition_sum(
    slots: &[usize],
    derivs: &[f64],
    inner: &dyn Fn(&[usize]) -> f64,
) -> f64 {
    fn place(
        slots: &[usize],
        blocks: &mut Vec<Vec<usize>>,
        derivs: &[f64],
        inner: &dyn Fn(&[usize]) -> f64,
    ) -> f64 {
        let Some((&slot, rest)) = slots.split_first() else {
            return blocks
                .iter()
                .fold(derivs[blocks.len()], |product, block| product * inner(block));
        };
        let mut total = 0.0;
        for index in 0..blocks.len() {
            blocks[index].push(slot);
            total += place(rest, blocks, derivs, inner);
            blocks[index].pop();
        }
        blocks.push(vec![slot]);
        total += place(rest, blocks, derivs, inner);
        blocks.pop();
        total
    }
    place(slots, &mut Vec::new(), derivs, inner)
}

/// `Σ_{T ⊆ slots} a_T · b_{slots∖T}`.
fn subset_sum(
    slots: &[usize],
    a: &dyn Fn(&[usize]) -> f64,
    b: &dyn Fn(&[usize]) -> f64,
) -> f64 {
    (0..1usize << slots.len())
        .map(|mask| {
            let pick = |inside: bool| -> Vec<usize> {
                (0..slots.len())
                    .filter(|bit| (mask >> bit & 1 == 1) == inside)
                    .map(|bit| slots[bit])
                    .collect()
            };
            a(&pick(true)) * b(&pick(false))
        })
        .sum()
}

const K: usize = 3;

/// A tower whose entries are all different, up to the symmetry of the indices.
fn dense_tower(phase: f64) -> Tower4<K> {
    let entry = |axes: &[usize]| {
        let multiset: usize = axes.iter().map(|&axis| [1, 5, 25][axis]).sum();
        (phase + 1.7 * multiset as f64).sin()
    };
    Tower4 {
        v: entry(&[]),
        g: from_fn(|i| entry(&[i])),
        h: from_fn(|i| from_fn(|j| entry(&[i, j]))),
        t3: from_fn(|i| from_fn(|j| from_fn(|k| entry(&[i, j, k])))),
        t4: from_fn(|i| from_fn(|j| from_fn(|k| from_fn(|l| entry(&[i, j, k, l]))))),
    }
}

fn read(tower: &Tower4<K>, axes: &[usize]) -> f64 {
    match *axes {
        [] => tower.v,
        [i] => tower.g[i],
        [i, j] => tower.h[i][j],
        [i, j, k] => tower.t3[i][j][k],
        [i, j, k, l] => tower.t4[i][j][k][l],
        _ => panic!("a tower stops at fourth order"),
    }
}

/// Every entry of `got` is `rule(false)` up to the rounding of the widest
/// entry's sum on both sides: 15 terms of at most four products each.
/// `rule(true)` is the same sum over absolute values.
fn assert_entries(got: &Tower4<K>, name: &str, rule: impl Fn(&[usize], bool) -> f64) {
    for order in 0..=4u32 {
        for code in 0..K.pow(order) {
            let axes: Vec<usize> = (0..order).map(|place| code / K.pow(place) % K).collect();
            let want = rule(&axes, false);
            let bound = 2.0 * accumulation_growth(16 * 5) * rule(&axes, true);
            assert!(
                (read(got, &axes) - want).abs() <= bound,
                "{name} {axes:?}: {:.17e} against {want:.17e}, bound {bound:.3e}",
                read(got, &axes),
            );
        }
    }
}

#[test]
fn towers_follow_the_subset_and_partition_rules() {
    let a = dense_tower(0.3);
    let b = dense_tower(1.1);
    let derivs = [0.7, -1.3, 0.9, 2.1, -0.6];
    let truncate3 = |t: &Tower4<K>| Tower3 { v: t.v, g: t.g, h: t.h, t3: t.t3 };
    let truncate2 = |t: &Tower4<K>| Order2 { v: t.v, g: t.g, h: t.h };
    let size = |value: f64, absolute: bool| if absolute { value.abs() } else { value };

    let product = a.mul(&b);
    assert_entries(&product, "product", |axes, absolute| {
        subset_sum(
            axes,
            &|t| size(read(&a, t), absolute),
            &|t| size(read(&b, t), absolute),
        )
    });
    let composed = a.compose_unary(derivs);
    assert_entries(&composed, "composition", |axes, absolute| {
        partition_sum(
            axes,
            &derivs.map(|d| size(d, absolute)),
            &|block| size(read(&a, block), absolute),
        )
    });

    // The shorter towers are the same formulas cut off at their order.
    for (full, third, second) in [
        (
            product,
            truncate3(&a).mul(&truncate3(&b)),
            truncate2(&a).mul(&truncate2(&b)),
        ),
        (
            composed,
            truncate3(&a).compose_unary([derivs[0], derivs[1], derivs[2], derivs[3]]),
            truncate2(&a).compose_unary(derivs),
        ),
    ] {
        assert_eq!((third.v, third.g, third.h, third.t3), (full.v, full.g, full.h, full.t3));
        assert_eq!((second.v, second.g, second.h), (full.v, full.g, full.h));
    }
}
