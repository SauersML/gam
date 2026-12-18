//! The flexible row, read directly: its calibration, its root and its likelihood against sums over
//! the law that share no code with it, and every order of its derivatives against differences of
//! the order below, with the intercept solved again at every displaced point.

use super::flex_index::CalibrationLaw;
use super::flex_row::{FOURTH_DEGREE, FlexRow, GRADIENT_DEGREE, HESSIAN_DEGREE, THIRD_DEGREE};
use super::hessian_paths::BernoulliMarginalSlopeRowExactContext;
use super::test_support::{FlexFixture, difference_misses_at, five_point_law};
use super::*;
use crate::latent_anchor::{anchor_residual_rounding, smaller_tail_log_target};

/// One row at its primaries `p = (q, b, β_h, β_w)`, without the deviations the fit leaves out.
struct Case {
    name: String,
    fixture: FlexFixture,
    row: usize,
    p: Array1<f64>,
}

/// Rows whose index stays inside the link deviation's support, falls along the score and leaves the
/// support at both ends, bends strongly, has one deviation only, does not move with the score at all, or
/// lies so deep in a tail that no node's density is a number, each under the normal law and a finite
/// one.
fn cases() -> Vec<Case> {
    let states = [
        ("inside the support", [true; 2], 3, 3, [0.18, 0.32], 0.02),
        ("past both ends of the support", [true; 2], 3, 3, [0.2, -4.6], 0.02),
        ("strong deviations", [true; 2], 8, 4, [-0.4, 0.9], 0.15),
        ("score warp alone", [true, false], 3, 2, [0.5, -0.7], 0.1),
        ("link deviation alone", [false, true], 5, 5, [-0.9, 1.1], 0.1),
        ("zero slope", [true; 2], 3, 1, [0.4, 0.0], 0.05),
        ("lower tail, event seen", [true; 2], 3, 0, [-39.0, 0.3], 0.02),
        ("upper tail, no event seen", [true; 2], 3, 1, [39.0, 0.3], 0.02),
    ];
    let laws = [
        ("normal", LatentMeasureKind::StandardNormal),
        ("finite", LatentMeasureKind::GlobalEmpirical { grid: five_point_law() }),
    ];
    laws.iter()
        .flat_map(|(law_name, law)| {
            states.map(|(name, kept, link_knots, row, [q, b], amplitude)| {
                let fixture = FlexFixture::new(law.clone(), link_knots).keep(kept);
                let width = fixture.beta.len() - 4;
                let deviations = (0..width).map(|k| amplitude * (1.3 * k as f64 + 0.4).sin());
                let p = [q, b].into_iter().chain(deviations).collect();
                Case { name: format!("{law_name} law, {name}"), fixture, row, p }
            })
        })
        .collect()
}

impl Case {
    fn deviations(&self) -> [Option<&DeviationRuntime>; 2] {
        [self.fixture.family.score_warp.as_ref(), self.fixture.family.link_dev.as_ref()]
    }

    /// `[β_h, β_w]` at the primaries `p`.
    fn coefficients(&self, p: &Array1<f64>) -> [Option<Array1<f64>>; 2] {
        let mut end = 2;
        self.deviations().map(|deviation| {
            let start = end;
            end += deviation?.basis_dim();
            Some(p.slice(s![start..end]).to_owned())
        })
    }

    /// The knots of a deviation, none where the fit leaves it out.
    fn knots(&self, deviation: usize) -> Vec<f64> {
        self.deviations()[deviation].map_or_else(Vec::new, |runtime| runtime.breakpoints().to_vec())
    }

    fn root(&self, p: &Array1<f64>) -> BernoulliMarginalSlopeRowExactContext {
        let [beta_h, beta_w] = self.coefficients(p);
        let (intercept, m_a) = self
            .fixture
            .family
            .solve_row_intercept_base(self.row, p[0], p[1], beta_h.as_ref(), beta_w.as_ref())
            .unwrap_or_else(|error| panic!("{}: {error}", self.name));
        BernoulliMarginalSlopeRowExactContext { intercept, m_a }
    }

    /// Reads the row at the primaries `p`, with its intercept solved there.
    fn read<T>(&self, p: &Array1<f64>, degree: usize, read: impl FnOnce(&FlexRow<'_>) -> T) -> T {
        let [beta_h, beta_w] = self.coefficients(p);
        let (beta_h, beta_w, root) = (beta_h.as_ref(), beta_w.as_ref(), self.root(p));
        self.fixture
            .family
            .with_flex_row_at(self.row, p[0], p[1], beta_h, beta_w, &root, degree, read)
            .unwrap_or_else(|error| panic!("{}: {error}", self.name))
    }

    /// The index at the scores `z`, each deviation read from its design.
    fn index(&self, a: f64, z: &Array1<f64>) -> Array1<f64> {
        let (b, [beta_h, beta_w]) = (self.p[1], self.coefficients(&self.p));
        let [warp, link] = self.deviations();
        let read = |deviation: Option<&DeviationRuntime>, beta: Option<Array1<f64>>, at: &Array1<f64>| {
            deviation.zip(beta).map_or_else(
                || Array1::zeros(z.len()),
                |(deviation, beta)| deviation.design(at).expect("design").dot(&beta),
            )
        };
        let u = z.mapv(|z| a + b * z);
        let index = &u + &(read(warp, beta_h, z) * b) + &read(link, beta_w, &u);
        index * self.fixture.family.probit_frailty_scale()
    }

    /// The law as scores and log weights. The normal law's are Simpson's between the score warp's
    /// breakpoints.
    fn law(&self) -> (Array1<f64>, Vec<f64>) {
        if let LatentMeasureKind::GlobalEmpirical { grid } = &self.fixture.family.latent_measure {
            return (grid.nodes.iter().copied().collect(), grid.weights.iter().map(|w| w.ln()).collect());
        }
        let mut ends = vec![-40.0];
        ends.extend(self.knots(0));
        ends.push(40.0);
        let mut nodes = Vec::new();
        for ends in ends.windows(2) {
            let panels = 2 * (128.0 * (ends[1] - ends[0])).ceil() as usize;
            let step = (ends[1] - ends[0]) / panels as f64;
            for k in 0..=panels {
                let z = ends[0] + step * k as f64;
                let share = if k == 0 || k == panels { 1.0 } else { (2 + 2 * (k % 2)) as f64 };
                let log_density = -0.5 * (z * z + std::f64::consts::TAU.ln());
                nodes.push((z, (share * step / 3.0).ln() + log_density));
            }
        }
        let (scores, log_weights): (Vec<_>, Vec<_>) = nodes.into_iter().unzip();
        (scores.into(), log_weights)
    }

    /// A step within which no node of a finite law and no observed score meets a link knot, where
    /// the row has no fourth derivative. The index moves by less than 20 for every unit along a
    /// direction whose entries are at most one.
    fn difference_step(&self) -> f64 {
        let family = &self.fixture.family;
        let mut scores = vec![family.z[self.row]];
        if let LatentMeasureKind::GlobalEmpirical { grid } = &family.latent_measure {
            scores.extend(&grid.nodes);
        }
        let (a, b) = (self.root(&self.p).intercept, self.p[1]);
        let knots = self.knots(1);
        let nearest = scores
            .iter()
            .flat_map(|z| knots.iter().map(move |knot| (a + b * z - knot).abs()))
            .fold(f64::INFINITY, f64::min);
        (nearest / 20.0).min(1e-3)
    }
}

/// The matrix whose upper triangle `upper` holds row by row.
fn symmetric(upper: &[f64], r: usize) -> Array2<f64> {
    Array2::from_shape_fn((r, r), |(i, j)| upper[i.min(j) * r + i.max(j)])
}

/// One column of `entries` for every direction.
fn columns(directions: &[Array1<f64>], entries: impl Fn(&Array1<f64>) -> Vec<f64>) -> Array2<f64> {
    let columns: Vec<Array1<f64>> = directions.iter().map(|d| entries(d).into()).collect();
    let views: Vec<_> = columns.iter().map(|column| column.view()).collect();
    ndarray::stack(ndarray::Axis(1), &views).expect("columns of one length")
}

fn assert_no_misses(misses: &[String]) {
    assert!(misses.is_empty(), "{} entries miss their bar:\n{}", misses.len(), misses.join("\n"));
}

fn assert_close(what: &str, got: &Array2<f64>, want: &Array2<f64>) {
    let largest = want.iter().fold(0.0_f64, |largest, value| largest.max(value.abs()));
    let apart = (got - want).iter().fold(0.0_f64, |apart, value| apart.max(value.abs()));
    assert!(largest > 0.0 && apart <= 1e-9 * largest, "{what}: {apart:e} apart, largest {largest:e}");
}

/// Both tails of the calibration, the root and the likelihood, against the law's own sums in log
/// space.
#[test]
fn a_flexible_row_is_its_likelihood_at_the_root_of_its_calibration() {
    let mut past_both_ends = false;
    for case in cases() {
        let (family, name) = (&case.fixture.family, &case.name);
        let (q, b, [beta_h, beta_w]) = (case.p[0], case.p[1], case.coefficients(&case.p));
        let a = case.root(&case.p).intercept;
        let deviations =
            family.flex_deviations(beta_h.as_ref(), beta_w.as_ref()).expect("deviations");
        let grid = family.training_row_grid(case.row).expect("the row's law");
        let (scores, log_weights) = case.law();
        if let (Some(grid), Some(link)) = (&grid, &family.link_dev) {
            let (left, right) = link.support_interval().expect("support");
            let ends = [grid.nodes[0], grid.nodes[grid.nodes.len() - 1]].map(|z| a + b * z);
            past_both_ends |= ends[0].min(ends[1]) < left && ends[0].max(ends[1]) > right;
        }
        let eta = case.index(a, &scores);
        for sign in [1.0, -1.0] {
            let terms: Vec<f64> =
                eta.iter().zip(&log_weights).map(|(eta, w)| w + normal_logcdf(sign * eta)).collect();
            let top = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let log_tail = top + terms.iter().map(|term| (term - top).exp()).sum::<f64>().ln();
            let [own, ..] = family
                .with_row_law(case.row, |law| deviations.at_slope(b).log_tail(law, a, sign))
                .expect("tail");
            assert!((own - log_tail).abs() <= 1e-9, "{name}: log tail {own} against {log_tail}");
            let marginal = normal_logcdf(sign * q);
            assert!(
                (log_tail - marginal).abs() <= 1e-9,
                "{name}: log tail {log_tail} at the root, the marginal's {marginal}"
            );
        }
        let observed = case.index(a, &Array1::from_elem(1, family.z[case.row]))[0];
        let sign = 2.0 * family.y[case.row] - 1.0;
        let value = -family.weights[case.row] * normal_logcdf(sign * observed);
        let own = case.read(&case.p, GRADIENT_DEGREE, |row| row.neglog());
        assert!((own - value).abs() <= 1e-11 * (1.0 + value), "{name}: {own} against {value}");
    }
    assert!(past_both_ends, "no finite law reaches past both ends of a link deviation");
}

/// gam#3333: the root is a function of the coefficients, not of the seed, however deep in a tail.
#[test]
fn the_root_of_a_flexible_row_does_not_depend_on_its_seed_3333() {
    for case in cases() {
        let family = &case.fixture.family;
        let (q, b, [beta_h, beta_w]) = (case.p[0], case.p[1], case.coefficients(&case.p));
        let root = case.root(&case.p).intercept;
        let deviations =
            family.flex_deviations(beta_h.as_ref(), beta_w.as_ref()).expect("deviations");
        let index = deviations.at_slope(b);
        let sign = if q >= 0.0 { -1.0 } else { 1.0 };
        family
            .with_row_law(case.row, |law| {
                let [_, by_a, .., summed] = index.log_tail(law, root, sign)?;
                let rounding = summed + anchor_residual_rounding(smaller_tail_log_target(q), 0);
                let resolution = 4.0 * rounding / by_a.abs();
                for shift in [-0.75, 0.75, 3.0] {
                    let (other, _) = index.solve(law, q, root + shift)?;
                    assert!(
                        (other - root).abs() <= resolution,
                        "{}: {other} from a seed {shift} away, {root} before (resolution \
                         {resolution:e})",
                        case.name
                    );
                }
                Ok(())
            })
            .expect("a root from every seed");
    }
}

/// gam#4504: with its deviations at zero a row's index is `a + b·z` on every cell between its
/// edges, so its tail is `T = Φ(h)` with `h = ±a/s`, `s = √(1 + b²)`. With `λ = φ/Φ` at `h`, `T_a/T`
/// is `±λ/s`, `T_aa/T` is `−h·λ/s²` and `T_b/T` is `−h·b·λ/s²`. The sum over nodes returns all four
/// on both sides of `|h| ≈ 37.5`, where the tail leaves the numbers. With deviations, what the
/// cells' windows leave out stays small beside the tail there.
#[test]
fn the_normal_tail_is_exact_on_both_sides_of_the_underflow_4504() {
    let mut fixture = FlexFixture::new(LatentMeasureKind::StandardNormal, 3);
    fixture.family.gaussian_frailty_sd = None;
    let family = &fixture.family;
    let states = fixture.states(&fixture.beta);
    let [warp, link] = [2, 3].map(|block| &states[block].beta * 10.0);
    let [no_warp, no_link] = [&warp, &link].map(|beta| Array1::zeros(beta.len()));
    let straight = family.flex_deviations(Some(&no_warp), Some(&no_link)).expect("deviations");
    let bent = family.flex_deviations(Some(&warp), Some(&link)).expect("deviations");
    let law = CalibrationLaw::declared(None);
    for b in [0.35_f64, 3.0, -2.0] {
        let s = b.hypot(1.0);
        for sign in [1.0, -1.0] {
            for h in [-1.0_f64, -8.0, -20.0, -40.0, -60.0] {
                let a = sign * h * s;
                let [log_tail, by_a, by_aa, _, by_b, summed] =
                    straight.at_slope(b).log_tail(law, a, sign).expect("tail");
                let (exact, mills) = signed_probit_logcdf_and_mills_ratio(h);
                let band = summed + anchor_residual_rounding(exact, 300);
                let bend = h * mills / (s * s);
                for (what, got, want, size) in [
                    ("ln T", log_tail, exact, 1.0),
                    ("T_a/T", by_a, sign * mills / s, mills / s),
                    ("T_aa/T", by_aa, -bend, bend.abs()),
                    ("T_b/T", by_b, -bend * b, mills / s + (bend * b).abs()),
                ] {
                    assert!(
                        (got - want).abs() <= band * size,
                        "b={b} sign={sign} h={h}: {what} {got:+.17e} against {want:+.17e}"
                    );
                }
                // With bent cells there is no closed form, but a sum as good, however deep the tail.
                let [log_tail, .., summed] =
                    bent.at_slope(b).log_tail(law, a, sign).expect("tail");
                assert!(
                    log_tail.is_finite() && summed <= 1e-13,
                    "b={b} sign={sign} h={h}: ln T {log_tail}, held to {summed:e}"
                );
            }
        }
    }
}

/// The entries of one order: of the order below at a point, or of the order itself along a direction.
type Order<'a> = &'a dyn Fn(&Array1<f64>) -> Vec<f64>;

#[test]
fn every_order_of_a_flexible_row_is_the_derivative_of_the_order_below() {
    let mut misses = Vec::new();
    for case in cases() {
        let (p, r, step) = (&case.p, case.p.len(), case.difference_step());
        let mixed = Array1::from_shape_fn(r, |k| 0.6 * (1.7 * k as f64 + 0.4).cos());
        let mut directions: Vec<Array1<f64>> = (0..r)
            .map(|axis| Array1::from_shape_fn(r, |k| f64::from(k == axis)))
            .collect();
        directions.push(mixed.clone());

        let value = |p: &Array1<f64>| vec![case.read(p, GRADIENT_DEGREE, |row| row.neglog())];
        let gradient =
            |p: &Array1<f64>| case.read(p, GRADIENT_DEGREE, |row| row.order2(false).gradient);
        let hessian =
            |p: &Array1<f64>| case.read(p, HESSIAN_DEGREE, |row| symmetric(&row.order2(true).hessian, r));
        let third = |p: &Array1<f64>, along: &Array1<f64>| -> Vec<f64> {
            case.read(p, THIRD_DEGREE, |row| row.third(&[along]).remove(0)).into_iter().collect()
        };
        let fourth = |along: &Array1<f64>| -> Vec<f64> {
            case.read(p, FOURTH_DEGREE, |row| row.fourth(&[(&mixed, along)]).remove(0))
                .into_iter()
                .collect()
        };
        let (at_gradient, at_hessian) = (Array1::from(gradient(p)), hessian(p));
        let orders: [(Order<'_>, Order<'_>); 4] = [
            (&value, &|along| vec![at_gradient.dot(along)]),
            (&gradient, &|along| at_hessian.dot(along).to_vec()),
            (&|p| hessian(p).into_iter().collect(), &|along| third(p, along)),
            (&|p| third(p, &mixed), &fourth),
        ];
        for (order, (below, exact)) in orders.into_iter().enumerate() {
            misses.extend(difference_misses_at(
                &format!("{}, order {}", case.name, order + 1),
                &columns(&directions, exact),
                step,
                &|t| columns(&directions, |along| below(&(p + &(along * t)))),
            ));
        }
    }
    assert_no_misses(&misses);
}

/// A contraction is the same alone and beside others, and the traces are sums of contractions.
#[test]
fn a_flexible_rows_contractions_and_traces_are_one_tensor() {
    for case in cases() {
        let (r, name) = (case.p.len(), &case.name);
        let wave = |phase: f64| Array1::from_shape_fn(r, |k| (1.3 * k as f64 + phase).sin());
        let directions = [wave(0.2), wave(1.1), Array1::zeros(r), wave(2.9), wave(4.0)];
        let together: Vec<&Array1<f64>> = directions.iter().collect();
        let pairs: Vec<_> = (0..5).map(|k| (together[k], together[(k + 1) % 5])).collect();
        // Neither symmetric nor definite.
        let gram =
            Array2::from_shape_fn((r, r), |(i, j)| (1.0 + 0.7 * i as f64 + 1.3 * j as f64).sin());
        let root = Array2::from_shape_fn((r, 5), |(i, k)| directions[k][i]);
        let flat = |matrix: &Array2<f64>| matrix.iter().copied().collect::<Vec<f64>>();
        case.read(&case.p, FOURTH_DEGREE, |row| {
            for (direction, third) in together.iter().zip(row.third(&together)) {
                assert_eq!(row.third(&[*direction])[0], third, "{name}");
            }
            for (pair, fourth) in pairs.iter().zip(row.fourth(&pairs)) {
                assert_eq!(row.fourth(&[*pair])[0], fourth, "{name}");
            }
            let thirds = (0..r).map(|axis| {
                let axis_direction = Array1::from_shape_fn(r, |k| f64::from(k == axis));
                row.third(&[&axis_direction]).remove(0).dot(&gram.row(axis))
            });
            let want = thirds.fold(Array1::zeros(r), |sum: Array1<f64>, third| sum + third);
            let got = row.third_trace(&flat(&gram));
            assert_close(
                &format!("{name}, third trace"),
                &got.insert_axis(ndarray::Axis(0)),
                &want.insert_axis(ndarray::Axis(0)),
            );
            let fourths = together.iter().map(|along| row.fourth(&[(*along, *along)]).remove(0));
            let want = fourths.fold(Array2::zeros((r, r)), |sum: Array2<f64>, fourth| sum + fourth);
            assert_close(&format!("{name}, fourth trace"), &row.fourth_trace(&flat(&root), 5), &want);
        });
    }
}

/// The joint log likelihood, its gradient, its Hessian and that Hessian's first and second drift, each
/// the derivative of the one before, with both deviations, with either alone and with none (gam#932).
/// The Hessians of the blocks are the joint one's diagonal blocks.
#[test]
fn every_joint_derivative_is_the_derivative_of_the_one_before_932() {
    let mut misses = Vec::new();
    let laws = [
        ("normal", LatentMeasureKind::StandardNormal),
        ("finite", LatentMeasureKind::GlobalEmpirical { grid: five_point_law() }),
    ];
    let layouts = [
        ("both deviations", [true, true]),
        ("score warp alone", [true, false]),
        ("link deviation alone", [false, true]),
        ("no deviation", [false, false]),
    ];
    for ((law_name, law), (layout, kept)) in
        laws.iter().flat_map(|law| layouts.map(|layout| (law, layout)))
    {
        let name = |what: &str| format!("{law_name} law, {layout}, {what}");
        let fixture = FlexFixture::new(law.clone(), 3).keep(kept);
        let (family, beta) = (&fixture.family, &fixture.beta);
        let r = beta.len();
        let axes: Vec<Array1<f64>> =
            (0..r).map(|axis| Array1::from_shape_fn(r, |k| f64::from(k == axis))).collect();
        let u = Array1::from_shape_fn(r, |i| ((i * 7 + 3) % 11) as f64 / 11.0 - 0.45);
        let v = Array1::from_shape_fn(r, |i| ((i * 5 + 1) % 13) as f64 / 13.0 - 0.5);
        let moved = |along: &Array1<f64>, t: f64| fixture.states(&(beta + &(along * t)));
        let value = |states: &[ParameterBlockState]| {
            vec![family.log_likelihood_only(states).expect("log likelihood")]
        };
        let blocks = |states: &[ParameterBlockState]| -> Vec<(Array1<f64>, Array2<f64>)> {
            let evaluation = family.evaluate(states).expect("evaluation");
            let newton = evaluation.blockworking_sets.into_iter().map(|set| match set {
                BlockWorkingSet::ExactNewton { gradient, hessian } => (gradient, hessian.to_dense()),
                _ => panic!("every block takes exact Newton steps"),
            });
            newton.collect()
        };
        let gradient = |states: &[ParameterBlockState]| -> Vec<f64> {
            blocks(states).into_iter().flat_map(|(gradient, _)| gradient).collect()
        };
        let hessian = |states: &[ParameterBlockState]| {
            family.exact_newton_joint_hessian(states).expect("joint Hessian").expect("there is one")
        };
        let drift = |states: &[ParameterBlockState]| {
            family
                .exact_newton_joint_hessian_directional_derivative(states, &v)
                .expect("first drift")
                .expect("there is one")
        };
        let states = fixture.states(beta);
        let joint = hessian(&states);
        let second = family
            .exact_newton_joint_hessiansecond_directional_derivative(&states, &u, &v)
            .expect("second drift")
            .expect("there is one");

        let at_beta = Array1::from(gradient(&states)).insert_axis(ndarray::Axis(0));
        misses.extend(difference_misses_at(&name("gradient"), &at_beta, 1e-4, &|t| {
            columns(&axes, |along| value(&moved(along, t)))
        }));
        // The Hessian is that of the negative log likelihood.
        misses.extend(difference_misses_at(&name("Hessian"), &joint, 1e-4, &|t| {
            -columns(&axes, |along| gradient(&moved(along, t)))
        }));
        misses.extend(difference_misses_at(&name("first drift"), &drift(&states), 1e-4, &|t| {
            hessian(&moved(&v, t))
        }));
        misses.extend(difference_misses_at(&name("second drift"), &second, 1e-4, &|t| {
            drift(&moved(&u, t))
        }));
        let mut start = 0;
        for (_, block) in blocks(&states) {
            let end = start + block.nrows();
            assert_close(&name("block"), &block, &joint.slice(s![start..end, start..end]).to_owned());
            start = end;
        }
        assert_eq!(start, r, "{}", name("the blocks cover the coefficients"));
    }
    assert_no_misses(&misses);
}

fn link_deviation(seed: &Array1<f64>) -> DeviationRuntime {
    let config = DeviationBlockConfig { num_internal_knots: 2, ..DeviationBlockConfig::default() };
    build_link_deviation_block_from_knots_design_seed_and_weights(seed, seed, &config)
        .expect("link deviation")
        .runtime
}

/// The largest first or second derivative of a column at the two ends of the support, from inside it,
/// over the largest coefficient of a column.
fn largest_step_at_the_ends(runtime: &DeviationRuntime) -> f64 {
    let (left, right) = runtime.support_interval().expect("support");
    let ends = Array1::from(vec![left, right]);
    let largest = |tables: &[Array2<f64>]| {
        tables.iter().flatten().fold(0.0_f64, |largest, value| largest.max(value.abs()))
    };
    let derivatives = [1, 2]
        .map(|order| runtime.evaluate_span_polynomial_design_raw(&ends, order).expect("the ends"));
    largest(&derivatives) / largest(&runtime.power_tables()[1..])
}

/// gam#3011: the link deviation is read at an index that moves with the coefficients, so it is flat
/// to second order at its ends. The score warp is read at scores, which do not move, and keeps its
/// clamped ends: there the same check sees the step.
#[test]
fn the_link_deviation_is_flat_to_second_order_at_its_support_ends_3011() {
    let seed = Array1::linspace(-1.2, 1.2, 16);
    let link = link_deviation(&seed);
    // Such ramps represent no polynomial, so the penalty drops none of them.
    assert_eq!(link.basis_dim(), 2 + 3);
    let step = largest_step_at_the_ends(&link);
    assert!(step <= 1e-12, "the link deviation steps by {step:e}");
    let config = DeviationBlockConfig { num_internal_knots: 2, ..DeviationBlockConfig::default() };
    let score = build_score_warp_deviation_block_from_seed(&seed, &config).expect("score warp");
    let step = largest_step_at_the_ends(&score.runtime);
    assert!(step > 1e-2, "the clamped ends step by {step:e} only");
}

/// The largest component of `g(q + ε) − g(q − ε)` at `ε = 1e-5` and `1e-8`, for the row's gradient `g`
/// and the marginal index `q` at which the law's last node meets the link deviation's right end.
fn gradient_gaps_at_the_right_end(link: DeviationRuntime) -> [f64; 2] {
    let grid = five_point_law();
    let top_node = grid.nodes[grid.nodes.len() - 1];
    let (_, right_end) = link.support_interval().expect("support");
    let mut fixture = FlexFixture::new(LatentMeasureKind::GlobalEmpirical { grid }, 3);
    let warp = fixture.family.score_warp.as_ref().expect("a score warp").basis_dim();
    let width = link.basis_dim();
    fixture.family.link_dev = Some(link);
    let mut p = Array1::zeros(2 + warp + width);
    p[1] = 1.0;
    p.slice_mut(s![2 + warp..]).assign(&Array1::linspace(-0.05, 0.05, width));
    let case = Case { name: "a node on the link's right end".to_string(), fixture, row: 3, p };
    let at = |q: f64| {
        let mut p = case.p.clone();
        p[0] = q;
        p
    };
    let past_the_end = |q: f64| case.root(&at(q)).intercept + top_node > right_end;
    let (mut below, mut above) = (-3.0_f64, 3.0_f64);
    assert!(!past_the_end(below) && past_the_end(above), "the end {right_end} is not crossed");
    for _ in 0..200 {
        let middle = 0.5 * (below + above);
        if past_the_end(middle) {
            above = middle;
        } else {
            below = middle;
        }
    }
    let gradient =
        |q: f64| Array1::from(case.read(&at(q), GRADIENT_DEGREE, |row| row.order2(false).gradient));
    [1e-5, 1e-8].map(|by| {
        (gradient(above + by) - gradient(above - by))
            .iter()
            .fold(0.0_f64, |largest, value| largest.max(value.abs()))
    })
}

/// gam#3011: a gradient that steps where a node crosses the support's end leaves a mode there with
/// no stationary point. The link deviation's gap falls with the distance; clamped ends step.
#[test]
fn a_rows_gradient_is_continuous_where_a_node_crosses_the_link_support_end_3011() {
    let seed = Array1::linspace(-1.2, 1.2, 16);
    let [wide, narrow] = gradient_gaps_at_the_right_end(link_deviation(&seed));
    assert!(narrow <= 1e-2 * wide, "the gradient steps by {narrow:e}, {wide:e} further out");
    let knots =
        gam_terms::basis::initializewiggle_knots_from_seed(seed.view(), 3, 2).expect("knots");
    let clamped = DeviationRuntime::try_new(knots, 3, 0.0, 3).expect("clamped ends");
    let [wide, narrow] = gradient_gaps_at_the_right_end(clamped);
    assert!(narrow >= 0.5 * wide, "clamped ends step, but {narrow:e} fell against {wide:e}");
}
