//! gam#2922: every derivative of the expected information is held to a difference of the producer
//! one order below it, on the rigid kernel and with both flexible blocks.

use super::super::test_support::{FlexFixture, difference_misses};
use super::InformationSlot::{Coefficients, Design, LogFrailtyScale};
use super::*;
use crate::test_support::design_derivative;
use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix};
use gam_math::probability::normal_logcdf_derivatives;
use ndarray::array;
use std::sync::Arc;

/// A family at its states: a point where the expected information is read.
struct Point {
    family: BernoulliMarginalSlopeFamily,
    states: Vec<ParameterBlockState>,
}

impl Point {
    fn information(&self, slots: &[InformationSlot<'_>]) -> Array2<f64> {
        self.information_with(slots, None)
    }

    fn information_with(
        &self,
        slots: &[InformationSlot<'_>],
        second_design: Option<&PsiDesignMap>,
    ) -> Array2<f64> {
        self.family.expected_information(&self.states, slots, second_design).unwrap()
    }

    fn axes(&self, slots: &[InformationSlot<'_>]) -> Vec<Array2<f64>> {
        self.axes_with(slots, None)
    }

    fn axes_with(
        &self,
        slots: &[InformationSlot<'_>],
        second_design: Option<&PsiDesignMap>,
    ) -> Vec<Array2<f64>> {
        let family = &self.family;
        let axes = family.expected_information_all_axes(&self.states, slots, second_design).unwrap();
        assert_eq!(axes.len(), block_slices(family).total);
        axes
    }

    fn axis(
        &self,
        blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi: usize,
    ) -> PsiAxisSpec {
        self.family.psi_axis(blocks, psi).unwrap().expect("the axis moves a design")
    }

    /// The first row, or `None` where it carries no resolved information.
    fn first_row(&self) -> Option<InformationRow> {
        let cache = self.family.build_exact_eval_cache(&self.states).unwrap();
        let mut scratch = BernoulliMarginalSlopeFlexRowScratch::new(cache.primary.total);
        self.family
            .information_row(0, 0, &self.states, &cache, &[], &[], false, &mut scratch)
            .unwrap()
    }

    /// The point with the log frailty scale moved by `t`.
    fn with_scale(&self, t: f64) -> Self {
        let mut family = self.family.clone();
        family.gaussian_frailty_sd = family.gaussian_frailty_sd.map(|sigma| sigma * t.exp());
        Self { family, states: self.states.clone() }
    }

    /// The point with the marginal (0) or slope (1) design moved to `X + t·∂X` at its coefficients.
    fn with_design(&self, block: usize, motion: &Array2<f64>, t: f64) -> Self {
        let (mut family, mut states) = (self.family.clone(), self.states.clone());
        let design =
            if block == 0 { &mut family.marginal_design } else { &mut family.slope_design };
        let moved = design.as_dense_ref().expect("a dense design") + &(motion * t);
        states[block].eta = moved.dot(&states[block].beta);
        *design = DesignMatrix::Dense(DenseDesignMatrix::from(moved));
        Self { family, states }
    }
}

/// The shared six rows under the standard normal, on the rigid kernel or with both flexible blocks.
struct SixRows {
    fixture: FlexFixture,
    here: Point,
    p: usize,
}

impl SixRows {
    fn new(flexible: bool) -> Self {
        let fixture = FlexFixture::new(LatentMeasureKind::StandardNormal, 3).keep([flexible; 2]);
        let (family, states) = (fixture.family.clone(), fixture.states(&fixture.beta));
        let p = fixture.beta.len();
        Self { fixture, here: Point { family, states }, p }
    }

    /// The point with the coefficients moved by `t·direction`.
    fn along(&self, direction: &Array1<f64>, t: f64) -> Point {
        let beta = &self.fixture.beta + &(direction * t);
        Point { family: self.here.family.clone(), states: self.fixture.states(&beta) }
    }

    fn direction(&self, stride: usize, offset: usize, modulus: usize, shift: f64) -> Array1<f64> {
        let entry = |i: usize| ((i * stride + offset) % modulus) as f64 / modulus as f64 - shift;
        Array1::from_shape_fn(self.p, entry)
    }

    fn unit(&self, axis: usize) -> Array1<f64> {
        Array1::from_shape_fn(self.p, |i| f64::from(i == axis))
    }
}

/// How the first hyperparameter of the tests moves the marginal design.
fn marginal_motion() -> Array2<f64> {
    Array2::from_shape_fn((6, 2), |(i, j)| 0.3 * ((i + 2 * j) as f64 * 0.41).sin())
}

/// The entries of analytic derivatives that their differences do not confirm.
#[derive(Default)]
struct Misses(Vec<String>);

impl Misses {
    fn compare(&mut self, what: &str, analytic: &Array2<f64>, at: impl Fn(f64) -> Array2<f64>) {
        self.0.extend(difference_misses(what, analytic, &at));
    }

    /// Compares a derivative along each coefficient, `at(axis, t)` being the producer below it.
    fn compare_axes(
        &mut self,
        what: &str,
        analytic: &[Array2<f64>],
        at: impl Fn(usize, f64) -> Array2<f64>,
    ) {
        for (axis, analytic) in analytic.iter().enumerate() {
            self.compare(&format!("{what} along e_{axis}"), analytic, |t| at(axis, t));
        }
    }

    fn assert_none(self) {
        assert!(self.0.is_empty(), "{} entries miss their bar:\n{}", self.0.len(), self.0.join("\n"));
    }
}

/// The comparison has teeth: it refuses the motion of the OBSERVED Hessian, so a hook that kept the
/// observed default would fail.
fn assert_refused(what: &str, observed: &Array2<f64>, at: impl Fn(f64) -> Array2<f64>) {
    assert!(!difference_misses(what, observed, &at).is_empty(), "{what} passes for the expected one");
}

/// `κ(ℓ)·(dℓ/dη)²` equals `φ(η)²/(Φ(η)Φ(−η))` at saturating margins, for both outcomes, compared in
/// logs because the weight itself is far below one. Past the underflow of `Φ(−η)` the row is
/// unresolved, and on the misclassified side past the overflow of `expm1(−ℓ)` the weight is zero;
/// in both the true weight is below the smallest normal double.
#[test]
fn expected_information_odds_route_matches_the_probability_route_2922() {
    let log_weight = |margin: f64| {
        let log_pdf = -0.5 * margin * margin - 0.5 * std::f64::consts::TAU.ln();
        let log_cdf = |margin: f64| normal_logcdf_derivatives(margin)[0];
        2.0 * log_pdf - log_cdf(margin) - log_cdf(-margin)
    };
    for margin in [5.0, 10.0, 20.0, 37.0] {
        for outcome in [1.0, -1.0] {
            let stack = normal_logcdf_derivatives(outcome * margin);
            assert!(stack[0] <= 0.0, "ln Φ({}) = {:e}", outcome * margin, stack[0]);
            let odds = expected_information_odds(stack[0]).expect("a resolved margin");
            let weight = (odds * stack[1]) * stack[1];
            assert!(
                weight > 0.0 && (weight.ln() - log_weight(margin)).abs() <= 1e-10,
                "margin {margin}, outcome {outcome}: weight {weight:e}, ln {}",
                log_weight(margin)
            );
        }
    }
    let misclassified = normal_logcdf_derivatives(-40.0);
    assert_eq!(expected_information_odds(misclassified[0]), Some(0.0));
    assert!(misclassified[1].is_finite());
    assert!(expected_information_odds(normal_logcdf_derivatives(38.6)[0]).is_none());
    for margin in [-40.0, 38.6] {
        assert!(log_weight(margin) < f64::MIN_POSITIVE.ln(), "the weight at {margin} is a double");
    }
}

/// The first, second and third coefficient derivatives are derivatives of the information the value
/// path returns, and that information is positive semidefinite to its spectrum's rounding band.
#[test]
fn expected_information_derivatives_differentiate_the_expected_information_2922() {
    let mut misses = Misses::default();
    for flexible in [true, false] {
        let rows = SixRows::new(flexible);
        let here = &rows.here;
        assert_eq!(here.family.effective_flex_active(&here.states).unwrap(), flexible);
        let (u, v) = (rows.direction(7, 3, 11, 0.45), rows.direction(5, 1, 13, 0.5));
        let both = [Coefficients(&u), Coefficients(&v)];
        misses.compare(&format!("flexible {flexible}: D I[v]"), &here.information(&both[1..]), |t| {
            rows.along(&v, t).information(&[])
        });
        misses.compare(&format!("flexible {flexible}: D2 I[u, v]"), &here.information(&both), |t| {
            rows.along(&u, t).information(&both[1..])
        });
        let third = here.axes(&both);
        misses.compare_axes(&format!("flexible {flexible}: D3 I[u, v]"), &third, |axis, t| {
            rows.along(&rows.unit(axis), t).information(&both)
        });
        let information = here.information(&[]);
        let spectrum = gam_linalg::faer_ndarray::FaerEigh::eigh(&information, faer::Side::Lower);
        let eigenvalues = spectrum.unwrap().0.to_vec();
        let band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(&eigenvalues);
        assert!(
            eigenvalues.iter().all(|&value| value >= -band),
            "flexible {flexible}: eigenvalues {eigenvalues:?}, band {band:e}"
        );
    }
    misses.assert_none();
}

#[test]
fn observed_hessian_drift_fails_the_expected_information_gate_2922() {
    let rows = SixRows::new(true);
    let direction = rows.direction(5, 1, 13, 0.5);
    let observed = rows
        .here
        .family
        .exact_newton_joint_hessian_directional_derivative(&rows.here.states, &direction)
        .unwrap()
        .expect("the flexible arm publishes D H");
    assert_refused("observed D H[v]", &observed, |t| rows.along(&direction, t).information(&[]));
}

/// The slope of `tr(W·I)` is `tr(W·DI[e_a])` and its Hessian `tr(W·D²I[e_a, e_b])`, entry by entry.
/// Both routes accumulate the same row terms in different orders, so they agree to rounding of the
/// summed magnitudes.
#[test]
fn expected_information_contracted_trace_hessian_is_the_pairwise_trace_2922() {
    for flexible in [true, false] {
        let rows = SixRows::new(flexible);
        let here = &rows.here;
        let weight = Array2::from_shape_fn((rows.p, rows.p), |(a, b)| {
            ((3 * (a + b) + 5 * a * b) % 17) as f64 / 17.0 - 0.5
        });
        let slope = here.family.expected_information_trace_slope(&here.states, &weight).unwrap();
        for (axis, (entry, drift)) in slope.iter().zip(here.axes(&[])).enumerate() {
            let products = &weight * &drift;
            let (trace, magnitude) = (products.sum(), products.mapv(f64::abs).sum());
            assert!(magnitude > 1e-6, "flexible {flexible} [{axis}]: no drift on this fixture");
            assert!(
                (entry - trace).abs() <= 1e-10 * magnitude,
                "flexible {flexible} [{axis}]: slope {entry:e}, trace {trace:e}"
            );
        }
        let contracted =
            here.family.expected_information_trace_hessian(&here.states, &weight).unwrap();
        let scale = contracted.iter().fold(0.0_f64, |largest, value| largest.max(value.abs()));
        assert!(scale > 1e-6, "flexible {flexible}: no curvature on this fixture ({scale:e})");
        for a in 0..rows.p {
            for b in a..rows.p {
                let (e_a, e_b) = (rows.unit(a), rows.unit(b));
                let products =
                    &weight * &here.information(&[Coefficients(&e_a), Coefficients(&e_b)]);
                let (trace, entry) = (products.sum(), contracted[[a, b]]);
                let magnitude = products.mapv(f64::abs).sum().max(scale);
                assert!(
                    (entry - trace).abs() <= 1e-10 * magnitude,
                    "flexible {flexible} [{a}, {b}]: contracted {entry:e}, pairwise {trace:e}"
                );
            }
        }
    }
}

/// The drifts along all coefficients from one cache are the ones along each, `D I[e_a]` and
/// `D²I[v, e_a]` with its arguments in the other order, to rounding of what they accumulate.
#[test]
fn expected_information_all_axes_drifts_are_the_per_axis_drifts_2922() {
    for flexible in [true, false] {
        let rows = SixRows::new(flexible);
        let direction = rows.direction(7, 3, 11, 0.45);
        let along = [Coefficients(&direction)];
        for slots in [&along[..0], &along[..]] {
            let one_by_one: Vec<Array2<f64>> = (0..rows.p)
                .map(|axis| {
                    let unit = rows.unit(axis);
                    let mut reversed = vec![Coefficients(&unit)];
                    reversed.extend(slots);
                    rows.here.information(&reversed)
                })
                .collect();
            let entries = one_by_one.iter().flatten();
            let scale = entries.fold(0.0_f64, |largest, value| largest.max(value.abs()));
            assert!(scale > 1e-6, "flexible {flexible}: no curvature on this fixture ({scale:e})");
            for (axis, (ours, theirs)) in rows.here.axes(slots).iter().zip(&one_by_one).enumerate() {
                let close = (ours - theirs).iter().all(|gap| gap.abs() <= 1e-10 * scale);
                let order = slots.len() + 1;
                assert!(close, "flexible {flexible}, order {order}, e_{axis}: {ours} or {theirs}");
            }
        }
    }
}

/// `∂_ψ I` and its coefficient drift are derivatives of the expected information along a design
/// motion at fixed `β`. The observed `∂_ψ H` fails the same comparison.
#[test]
fn expected_information_psi_derivatives_differentiate_along_the_design_motion_2922() {
    let mut misses = Misses::default();
    let motion = marginal_motion();
    let blocks = vec![vec![design_derivative(0, motion.clone(), Vec::new())], Vec::new()];
    for flexible in [true, false] {
        let rows = SixRows::new(flexible);
        let here = &rows.here;
        let axis = here.axis(&blocks, 0);
        let displaced = |t: f64| here.with_design(0, &motion, t);
        let value = here.information(&[Design(&axis)]);
        misses.compare(&format!("flexible {flexible}: d_psi I"), &value, |t| {
            displaced(t).information(&[])
        });
        let drifts = here.axes(&[Design(&axis)]);
        misses.compare_axes(&format!("flexible {flexible}: d_psi D I"), &drifts, |axis, t| {
            displaced(t).information(&[Coefficients(&rows.unit(axis))])
        });
        if flexible {
            let cache = here.family.build_exact_eval_cache(&here.states).unwrap();
            let observed = here
                .family
                .exact_newton_joint_psi_terms_from_cache(&here.states, &blocks, 0, &cache)
                .unwrap()
                .expect("the axis publishes psi terms")
                .hessian_psi;
            assert_refused("observed d_psi H", &observed, |t| displaced(t).information(&[]));
        }
    }
    misses.assert_none();
}

/// `∂_{ψ_i}∂_{ψ_j} I`, its coefficient drift and the ψ drift's second coefficient derivative are
/// derivatives of the first-order ψ producers. The pairs are two marginal axes with a second design
/// map, a marginal and a slope axis, and a slope axis with itself.
#[test]
fn expected_information_psi_second_derivatives_differentiate_the_first_2922() {
    let x_a = marginal_motion();
    let x_b = Array2::from_shape_fn((6, 2), |(i, j)| 0.25 * ((2 * i + j) as f64 * 0.37).cos());
    let x_ab = Array2::from_shape_fn((6, 2), |(i, j)| 0.2 * ((i + j + 1) as f64 * 0.53).sin());
    let x_c = Array2::from_shape_fn((6, 2), |(i, j)| 0.35 * ((3 * i + j) as f64 * 0.29).cos());
    // Axes 0 and 1 move the marginal design, axis 0 along the second design map `x_ab` as axis 1
    // moves; axis 2 moves the slope design. `t_ab` displaces axis 0's own map.
    let blocks_at = |t_ab: f64| {
        let second = vec![Array2::zeros((6, 2)), x_ab.clone()];
        vec![
            vec![
                design_derivative(0, &x_a + &(&x_ab * t_ab), second),
                design_derivative(1, x_b.clone(), Vec::new()),
            ],
            vec![design_derivative(0, x_c.clone(), Vec::new())],
        ]
    };
    let blocks = blocks_at(0.0);
    let mut misses = Misses::default();
    for flexible in [true, false] {
        let rows = SixRows::new(flexible);
        let here = &rows.here;
        for (i, j, block, motion) in [(0, 1, 0, &x_b), (0, 2, 1, &x_c), (2, 2, 1, &x_c)] {
            let [first, second] = [i, j].map(|psi| here.axis(&blocks, psi));
            let map = here.family.psi_second_design(&blocks, &first, &second).unwrap();
            let pair = [Design(&first), Design(&second)];
            let what = format!("flexible {flexible}: d_psi{j} d_psi{i} I");
            misses.compare(&what, &here.information_with(&pair, map.as_ref()), |t| {
                let t_ab = if (i, j) == (0, 1) { t } else { 0.0 };
                let first = here.axis(&blocks_at(t_ab), i);
                here.with_design(block, motion, t).information(&[Design(&first)])
            });
            misses.compare_axes(&what, &here.axes_with(&pair, map.as_ref()), |axis, t| {
                rows.along(&rows.unit(axis), t).information_with(&pair, map.as_ref())
            });
        }
        let v = rows.direction(3, 1, 7, 0.4);
        for psi in [0, 2] {
            let axis = here.axis(&blocks, psi);
            let drifts = here.axes(&[Design(&axis), Coefficients(&v)]);
            let what = format!("flexible {flexible}: d_psi{psi} D2 I[v]");
            misses.compare_axes(&what, &drifts, |coefficient, t| {
                rows.along(&v, t).axes(&[Design(&axis)]).swap_remove(coefficient)
            });
        }
    }
    misses.assert_none();
}

/// Along the log Gaussian frailty scale `t = log σ` of the rigid kernel: each derivative, alone,
/// twice, mixed with a design axis, and on every coefficient axis, differentiates the producer one
/// order below at a displaced σ or β. A flexible fit publishes none, as the observed route
/// publishes none.
#[test]
fn expected_information_log_frailty_derivatives_differentiate_along_the_scale_2922() {
    let mut misses = Misses::default();
    let rows = SixRows::new(false);
    let here = &rows.here;
    let blocks = vec![vec![design_derivative(0, marginal_motion(), Vec::new())], Vec::new()];
    let axis = here.axis(&blocks, 0);
    let design = [Design(&axis)];
    let twice = [LogFrailtyScale; 2];
    let once = &twice[..1];
    misses.compare("d_t I", &here.information(once), |t| here.with_scale(t).information(&[]));
    misses.compare("d2_t I", &here.information(&twice), |t| here.with_scale(t).information(once));
    let mixed = [LogFrailtyScale, Design(&axis)];
    misses.compare("d_t d_psi I", &here.information(&mixed), |t| {
        here.with_scale(t).information(&design)
    });
    misses.compare_axes("d_t D I", &here.axes(once), |coefficient, t| {
        here.with_scale(t).information(&[Coefficients(&rows.unit(coefficient))])
    });
    misses.compare_axes("d2_t D I", &here.axes(&twice), |coefficient, t| {
        here.with_scale(t).axes(once).swap_remove(coefficient)
    });
    let reversed = here.axes(&[Design(&axis), LogFrailtyScale]);
    misses.compare_axes("d_t d_psi D I", &reversed, |coefficient, t| {
        here.with_scale(t).axes(&design).swap_remove(coefficient)
    });
    let v = rows.direction(3, 1, 7, 0.4);
    let along = here.axes(&[LogFrailtyScale, Coefficients(&v)]);
    misses.compare_axes("d_t D2 I[v]", &along, |coefficient, t| {
        rows.along(&v, t).axes(once).swap_remove(coefficient)
    });
    misses.assert_none();

    let slices = block_slices(&here.family);
    let observed = here
        .family
        .pull_back_row_matrices(1, &slices, |row| {
            Ok(vec![here.family.row_sigma_primary_terms(row, &here.states, false)?.2])
        })
        .unwrap();
    assert_refused("observed d_t H", &observed[0].to_dense(&slices), |t| {
        here.with_scale(t).information(&[])
    });

    // In a layout whose only hyperparameter is the family's own.
    let motion = |point: &Point| {
        let blocks = point.states.iter().map(|_| Vec::new()).collect();
        let layout = CustomFamilyHyperLayout::new(blocks, vec![0], Array1::zeros(1)).unwrap();
        let spec = |state: &ParameterBlockState| {
            let design = Array2::zeros((6, state.beta.len()));
            gam_problem::test_support::spec_from_dense("block", design)
        };
        let specs = point.states.iter().map(spec).collect::<Vec<_>>();
        ExpectedInformationMotion::new(&point.family, &point.states, &specs, &layout)
    };
    let rigid = motion(here).unwrap().information(&[0]).unwrap();
    assert_eq!(rigid, here.information(once));
    let refusal = motion(&SixRows::new(true).here).err().expect("a flexible fit has none");
    assert!(
        matches!(&refusal, CustomFamilyError::UnsupportedConfiguration { reason }
            if reason.contains("is the log Gaussian frailty scale")),
        "{refusal}"
    );
}

/// One rigid row with score 1, unit weight, a centred marginal, this slope and this outcome.
fn one_row(slope: f64, y: f64) -> Point {
    let mut family = SixRows::new(false).here.family;
    family.y = Arc::new(array![y]);
    family.weights = Arc::new(array![1.0]);
    family.z = Arc::new(array![1.0]);
    let design = DesignMatrix::Dense(DenseDesignMatrix::from(array![[1.0]]));
    family.marginal_design = design.clone();
    family.slope_design = design;
    let state = |value: f64| ParameterBlockState { beta: array![value], eta: array![value] };
    Point { family, states: vec![state(0.0), state(slope)] }
}

/// The frailty-scale derivatives stay finite in the probit tail for both outcomes, where `κ` grows
/// on the well-classified side and the frailty-scale slots multiply its powers. A row whose
/// `expm1(−ℓ)` rounds to zero, as at a slope of 40, contributes exactly nothing.
#[test]
fn expected_information_log_frailty_derivatives_stay_finite_in_the_tail_2922() {
    let blocks = vec![vec![design_derivative(0, array![[0.3]], Vec::new())], Vec::new()];
    let direction = array![0.6, -0.8];
    let produced = |point: &Point| {
        let axis = point.axis(&blocks, 0);
        let mut produced = Vec::new();
        for slots in [
            &[LogFrailtyScale][..],
            &[LogFrailtyScale, LogFrailtyScale],
            &[LogFrailtyScale, Design(&axis)],
            &[LogFrailtyScale, Coefficients(&direction)],
        ] {
            produced.push(point.information(slots));
            produced.extend(point.axes(slots));
        }
        produced
    };
    for slope in [5.0, 10.0, 20.0, 37.0] {
        for y in [1.0, 0.0] {
            let produced = produced(&one_row(slope, y));
            let finite = produced.iter().flatten().all(|value| value.is_finite());
            assert!(finite, "slope {slope} y {y}: {produced:?}");
        }
    }
    let unresolved = one_row(40.0, 1.0);
    assert!(unresolved.first_row().is_none());
    let produced = produced(&unresolved);
    assert!(produced.iter().flatten().all(|&value| value == 0.0), "{produced:?}");
}

/// #3164: every coefficient derivative stays finite across the band of the well-classified tail
/// where `κ ≈ 1/Φ(−m)` is within a factor of two of the largest double and every derivative of `ℓ`
/// is below `1e-300`. There `2κ` overflows, and a formula that scales `κ` by a constant, by `sᵀx`,
/// or by a product of two derivative factors returned `∞·0 = NaN` for the whole row; the Jeffreys
/// completion of a separated fit read it and refused the inner solve.
#[test]
fn expected_information_coefficient_derivatives_stay_finite_where_kappa_nears_overflow_3164() {
    let (first, second) = (array![0.6, -0.8], array![-0.3, 0.9]);
    let along = [Coefficients(&first), Coefficients(&second)];
    let weight = array![[2.0e-3, 0.54], [0.54, 318.6]];
    let mut band_hits = 0;
    for step in 0..2500 {
        let slope = 36.0 + 0.002 * f64::from(step);
        for y in [1.0, 0.0] {
            let point = one_row(slope, y);
            let Some(row) = point.first_row() else {
                continue;
            };
            band_hits += usize::from(row.odds > 0.5 * f64::MAX);
            let trace_hessian =
                point.family.expected_information_trace_hessian(&point.states, &weight);
            let mut produced = vec![trace_hessian.unwrap()];
            for order in 0..=2 {
                produced.push(point.information(&along[..order]));
                produced.extend(point.axes(&along[..order]));
            }
            let finite = produced.iter().flatten().all(|value| value.is_finite());
            assert!(finite, "slope {slope} y {y} odds {:e}: {produced:?}", row.odds);
        }
    }
    assert!(band_hits > 0, "the sweep never reached the band where 2κ overflows");
}
