//! Every derivative a fit reads, against central differences of the one before it.

use super::*;
use crate::family::Directional;
use crate::marginal::{Coefficients, SubjectOutput};
use crate::scalar::TwoSeed;
use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix};
use gam_problem::ParameterBlockSpec;
use gam_problem::custom_family::CustomFamily;

/// A subject's marginal with its derivatives in the node log-intensities themselves, mark by
/// mark, then the loadings and the log noise scales, at the default quadrature tolerance, the
/// accuracy a fit certifies its grid to.
pub(super) fn node_derivatives<S: Jet>(inputs: &SubjectInputs<'_, S>) -> Result<SubjectOutput<S>, EventHistoryError> {
    let identity = Array2::eye(inputs.nodes.len());
    let coefficients = Coefficients {
        designs: &vec![identity.view(); inputs.nodes.counts.ncols()],
        normaliser_slopes: None,
    };
    let tolerance = EventHistorySpec::new(Vec::new()).quadrature_tolerance;
    subject_marginal(inputs, Evaluation::Derivatives { tolerance, coefficients })
}

/// The log-likelihood of a two-mark subject as a function of one vector `θ`: the node
/// log-intensities mark by mark, the loadings, the rates, and the log noise scale of every mark
/// in `measured`.
pub(super) struct TwoMarks<'a> {
    pub nodes: &'a SubjectNodes,
    pub atoms: usize,
    pub measured: &'a [usize],
    pub gh: GaussHermite,
}

impl TwoMarks<'_> {
    pub fn at<S: Jet, R>(&self, theta: &[S], read: impl FnOnce(&SubjectInputs<'_, S>) -> R) -> R {
        let n = self.nodes.len();
        let eta0: Vec<S> = (0..2 * n).map(|at| theta[(at % 2) * n + at / 2].clone()).collect();
        let (loadings, rest) = theta[2 * n..].split_at(2 * self.atoms);
        let (rates, scales) = rest.split_at(self.atoms);
        let log_noise: Vec<(usize, S)> = self.measured.iter().copied().zip(scales.iter().cloned()).collect();
        read(&SubjectInputs { log_noise: &log_noise, ..inputs_of(self.nodes, &eta0, loadings, rates, &self.gh) })
    }

    pub fn derivatives<S: Jet>(&self, theta: &[S]) -> SubjectOutput<S> {
        self.at(theta, node_derivatives).expect("marginal")
    }

    /// The log-likelihood with its own slope in every one of the `P` entries of `theta`, as a
    /// fit takes its gradient.
    pub fn slopes<const P: usize>(&self, theta: &[f64]) -> Rows<f64, P> {
        assert_eq!(theta.len(), P);
        let seed = |(q, x): (usize, &f64)| Rows::seed(*x, std::array::from_fn(|k| f64::from(k == q)));
        let jets: Vec<Rows<f64, P>> = theta.iter().enumerate().map(seed).collect();
        self.at(&jets, loglik)
    }

    /// The entries of `θ` that [`node_derivatives`] are taken in: all but the rates.
    pub fn curved(&self, width: usize) -> Vec<usize> {
        let rates = 2 * (self.nodes.len() + self.atoms);
        (0..width).filter(|q| !(rates..rates + self.atoms).contains(q)).collect()
    }

    /// Where the derivatives at `theta` disagree with central differences: the marginal's own
    /// slopes and the smoother's posterior scores of the nodes with those of the value, to
    /// `tolerance`; Louis' Hessian with those of the slopes, to 1e-3. Louis' Hessian
    /// interpolates the smoother residual with a cubic spline, and that interpolation error is
    /// what separates the two.
    pub fn mismatches<const P: usize>(&self, theta: &[f64], tolerance: f64) -> Vec<String> {
        let (own, base) = (self.slopes::<P>(theta), self.derivatives(theta));
        let (n, curved) = (self.nodes.len(), self.curved(P));
        let mut mismatches = Vec::new();
        let mut compare = |what: String, value: f64, difference: f64, tolerance: f64| {
            if !(apart(value, difference) < tolerance) {
                mismatches.push(format!("{what} is {value}, its central difference {difference}"));
            }
        };
        let h = 1e-4;
        for i in 0..P {
            let [plus, minus] = [h, -h].map(|step| {
                let mut theta = theta.to_vec();
                theta[i] += step;
                self.slopes::<P>(&theta)
            });
            let difference = (plus.base - minus.base) / (2.0 * h);
            compare(format!("slope {i}"), own.rows[i], difference, tolerance);
            if i < 2 * n && !self.measured.contains(&(i / n)) {
                compare(format!("posterior score {i}"), base.scores[(i % n) * 2 + i / n], difference, tolerance);
            }
            let Some(row) = curved.iter().position(|&q| q == i) else { continue };
            for (column, &j) in curved.iter().enumerate() {
                let difference = (plus.rows[j] - minus.rows[j]) / (2.0 * h);
                let [entry, mirrored] = [(row, column), (column, row)].map(|(a, b)| base.hessian[a * curved.len() + b]);
                compare(format!("Hessian entry {i}, {j}"), entry, difference, 1e-3);
                compare(format!("Hessian entry {j}, {i}"), mirrored, entry, 1e-9);
            }
        }
        mismatches
    }
}

/// The node log-intensities, the loadings and the rates of [`four_nodes`] on two atoms.
const THETA: [f64; 14] = [0.2, 0.4, -0.3, 0.1, -0.1, 0.0, 0.5, 0.2, 0.8, -0.4, 0.3, 0.6, 0.82, 1.65];

#[test]
fn gradient_and_hessian_match_central_differences() {
    // At order 17 this subject's value is within 1e-9 of order 31's, so 15 points leave the
    // limits room.
    let nodes = four_nodes([0.0, 0.4, 1.1, 1.6]);
    let subject = TwoMarks { nodes: &nodes, atoms: 2, measured: &[], gh: GaussHermite::new(15).expect("rule") };
    assert_eq!(subject.mismatches::<14>(&THETA, 1e-6), Vec::<String>::new());
}

/// Gaps of a few thousandths of the time scale drive `1 − φ²` to 1e-3, and the
/// innovation-coordinate gap algebra must stay bounded there. At such gaps the backward step is
/// pure interpolation with no kernel smoothing, so the agreement is limited by the Lagrange
/// interpolation error of the exponential likelihood factors on a 31-node grid, about 1e-4.
#[test]
fn gradient_and_hessian_match_central_differences_at_tiny_gaps() {
    let nodes = four_nodes([0.0, 0.004, 0.011, 0.016]);
    let subject = TwoMarks { nodes: &nodes, atoms: 2, measured: &[], gh: GaussHermite::new(31).expect("rule") };
    let theta = [0.2, -0.1, 0.4, 0.0, -0.3, 0.5, 0.1, 0.2, 0.8, -0.4, 0.3, 0.6, 0.82, 1.65];
    assert_eq!(subject.mismatches::<14>(&theta, 1e-4), Vec::<String>::new());
}

/// The third and fourth derivatives: the Hessian's slope along `u`, and that slope's along `v`.
#[test]
fn directional_duals_match_finite_differences_of_the_hessian() {
    let nodes = four_nodes([0.0, 0.4, 1.1, 1.6]);
    let subject = TwoMarks { nodes: &nodes, atoms: 2, measured: &[], gh: GaussHermite::new(21).expect("rule") };
    let u: [f64; 14] = std::array::from_fn(|i| 0.3 * (i as f64 * 0.7).sin() + 0.1);
    let v: [f64; 14] = std::array::from_fn(|i| 0.2 * (i as f64 * 1.3).cos() - 0.05);
    let jets: [TwoSeed; 14] = std::array::from_fn(|q| TwoSeed::seeded(THETA[q], u[q], v[q]));
    let exact = subject.derivatives(&jets).hessian;
    let h = 1e-4;
    let moved = |along: &[f64; 14], by: f64| -> [f64; 14] { std::array::from_fn(|q| THETA[q] + by * along[q]) };
    let hessian = |by: f64| subject.derivatives(&moved(&u, by)).hessian;
    let slope = |by: f64| -> Vec<f64> {
        let at = moved(&v, by);
        let jets: [OneSeed; 14] = std::array::from_fn(|q| OneSeed::seeded(at[q], u[q], 0.0));
        subject.derivatives(&jets).hessian.iter().map(Directional::eps).collect()
    };
    let (third, fourth) = ([hessian(h), hessian(-h)], [slope(h), slope(-h)]);
    for (i, dual) in exact.iter().enumerate() {
        for (what, value, [plus, minus], bar) in [("D H[u]", dual.eps(), &third, 2e-5), ("D²H[u, v]", dual.eps_del(), &fourth, 5e-5)] {
            let difference = (plus[i] - minus[i]) / (2.0 * h);
            assert!(apart(value, difference) < bar, "{what} at {i}: {value} against {difference}");
        }
    }
}

/// Six people with one recurrent mark, a loading of 0.8 on it.
fn six_people() -> EventHistoryCohort {
    let marks: &[(f64, &[f64], MarkKind)] = &[(-0.5, &[0.8], MarkKind::Recurrent)];
    Simulation { people: 6, follow_up: 3.0, marks, slope: 0.4, rates: &[0.5], seed: 11 }.run().0
}

/// The information behind Jeffreys' prior and every derivative of it the engine reads, each
/// against central differences of the one before.
#[test]
fn the_information_behind_jeffreys_prior_matches_its_derivatives() {
    let OneMark { family, design } = OneMark::new(&six_people(), 3, 0, 3);
    let specs = [ParameterBlockSpec {
        name: "mark".to_string(),
        design: DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(design.clone()))),
        offset: Array1::zeros(design.nrows()),
        gauge_priority: 150,
        ..ParameterBlockSpec::defaults()
    }];
    let states = |beta: &Array1<f64>| vec![ParameterBlockState { beta: beta.clone(), eta: design.dot(beta) }];
    let read = |matrix: Result<Option<Array2<f64>>, String>| matrix.expect("evaluated").expect("supplied");
    let beta = array![-0.4, 0.3];
    let (u, v) = (array![0.7, -0.2], array![-0.1, 0.9]);
    let weight = array![[1.0, 0.3], [0.3, -2.0]];
    let axes = [array![1.0, 0.0], array![0.0, 1.0]];
    let largest = |matrix: &Array2<f64>| matrix.iter().fold(0.0_f64, |most, x| most.max(x.abs()));
    let check = |what: &str, exact: &Array2<f64>, of: &dyn Fn(&Array1<f64>) -> Array2<f64>, along: &Array1<f64>| {
        let h = 1e-4;
        let difference = (of(&(&beta + &(along * h))) - of(&(&beta - &(along * h)))) / (2.0 * h);
        assert!(largest(&(exact - &difference)) < 1e-6 * largest(exact), "{what}: {exact} against {difference}");
    };

    let object = |at: &Array1<f64>| family.joint_jeffreys_information(&states(at), &specs);
    let information = |at: &Array1<f64>| object(at).matrix(&[]).expect("evaluated");
    let first = |at: &Array1<f64>| object(at).matrix(&[&u]).expect("evaluated");
    let second = |at: &Array1<f64>, a: &Array1<f64>, b: &Array1<f64>| object(at).matrix(&[a, b]).expect("evaluated");
    check("first", &first(&beta), &information, &u);
    check("second", &second(&beta, &u, &v), &first, &v);
    let whole = Array2::<f64>::eye(2);
    let along_axes = object(&beta).along_each_within(&[&u, &v], whole.view()).expect("evaluated");
    for (row, axis) in along_axes.outer_iter().zip(&axes) {
        let matrix = Array2::from_shape_fn((2, 2), |(i, j)| row[2 * i + j]);
        check("third", &matrix, &|at| second(at, &u, &v), axis);
    }

    let gradient = object(&beta).trace_gradient(&weight).expect("evaluated").expect("supplied");
    for (slope, axis) in gradient.iter().zip(&axes) {
        let exact = (&weight * &object(&beta).matrix(&[axis]).expect("evaluated")).sum();
        assert!((slope - exact).abs() < 1e-12 * exact.abs(), "trace gradient: {slope} against {exact}");
    }
    let trace = |at: &Array1<f64>| read(object(at).trace_curvature(&weight, &[]));
    let contracted = Array2::from_shape_fn((2, 2), |(a, b)| (&weight * &second(&beta, &axes[a], &axes[b])).sum());
    let gap = largest(&(&trace(&beta) - &contracted));
    assert!(gap < 1e-12 * trace(&beta).sum().abs(), "{} against {contracted}", trace(&beta));
    let along = |at: &Array1<f64>| read(object(at).trace_curvature(&weight, &[&u]));
    check("trace, first", &along(&beta), &trace, &u);
    let twice = read(object(&beta).trace_curvature(&weight, &[&u, &v]));
    check("trace, second", &twice, &along, &v);
}

/// The whole cohort's gradient, Hessian (to the spline's interpolation error) and the Hessian's
/// slope along a direction.
#[test]
fn family_joint_hessian_matches_finite_differences_of_its_gradient() {
    let model = OneMark::new(&six_people(), 3, 1, 31);
    let theta = [-0.4, 0.3, 0.5, 0.8];
    let base = model.joint(&theta);
    let h = 1e-4;
    let moved = |along: [f64; 4], by: f64| {
        let at: [f64; 4] = std::array::from_fn(|i| theta[i] + by * along[i]);
        model.joint(&at)
    };
    for i in 0..4 {
        let axis = std::array::from_fn(|j| f64::from(j == i));
        let (plus, minus) = (moved(axis, h), moved(axis, -h));
        let slope = (plus.log_likelihood - minus.log_likelihood) / (2.0 * h);
        assert!(apart(base.gradient[i], slope) < 1e-6, "gradient {i}: {} against {slope}", base.gradient[i]);
        for j in 0..4 {
            let (entry, curvature) = (base.hessian[[i, j]], (minus.gradient[j] - plus.gradient[j]) / (2.0 * h));
            assert!(apart(entry, curvature) < 1e-3, "Hessian {i}, {j}: {entry} against {curvature}");
        }
    }
    let u = [0.2, -0.1, 0.3, 0.15];
    let along = model.family.directional_hessian(&model.states(&theta), &Array1::from(u.to_vec())).expect("directional");
    let (plus, minus) = (moved(u, h), moved(u, -h));
    for ((at, entry), (plus, minus)) in along.indexed_iter().zip(plus.hessian.iter().zip(&minus.hessian)) {
        let difference = (plus - minus) / (2.0 * h);
        assert!(apart(*entry, difference) < 2e-5, "D H[u] at {at:?}: {entry} against {difference}");
    }
}

/// Louis' identity is the Hessian of the exact marginal, and a difference of the gradient that of
/// the computed one, so the two differ by the quadrature error, and a higher order must shrink
/// it. The gradient itself is the exact derivative of the computed value and meets its own
/// difference to rounding. The state is where the fixed-λ inner solve lands on eighty people of
/// one shared risk, whose population intercept is `−0.9485 + ½ · 1.2054²`.
#[test]
fn louis_hessian_converges_to_the_computed_curvature_as_the_quadrature_resolves() {
    let (cohort, _) = recurrent(80, 1.0, 7);
    let loading = 1.2054_f64;
    let theta = [-0.9485 + 0.5 * loading * loading, 0.5452, loading, 1.0587_f64.exp()];
    let gaps = [11, 21].map(|order| {
        let model = OneMark::new(&cohort, 9, 1, order);
        let base = model.joint(&theta);
        assert_eq!(base.log_likelihood, model.loglik(&theta), "the value depends on whether derivatives are asked for");
        let h = 1e-5;
        let mut worst = 0.0_f64;
        for i in 0..4 {
            let [plus, minus] = [h, -h].map(|step| {
                let mut theta = theta;
                theta[i] += step;
                (model.loglik(&theta), model.joint(&theta))
            });
            let slope = (plus.0 - minus.0) / (2.0 * h);
            assert!(apart(base.gradient[i], slope) < 1e-6, "order {order}: gradient {i} {} against {slope}", base.gradient[i]);
            for j in 0..4 {
                let gap = apart(base.hessian[[i, j]], (minus.1.gradient[j] - plus.1.gradient[j]) / (2.0 * h));
                assert!(gap.is_finite(), "order {order}: Hessian {i}, {j}");
                worst = worst.max(gap);
            }
        }
        worst
    });
    assert!(gaps[1] < 0.5 * gaps[0] && gaps[1] < 5e-2, "the gap is {:.4e} at order 11 and {:.4e} at order 21", gaps[0], gaps[1]);
}

/// At loading zero the computed marginal is symmetric in the loading, so its slope is zero, as
/// the nodes grow in number and the grid starts moving with the loading.
#[test]
fn a_dual_at_zero_loading_carries_the_value_and_no_slope() {
    let gh = GaussHermite::new(9).expect("rule");
    for count in 1..=4_u8 {
        let times: Vec<f64> = (0..count).map(|n| 0.7 * f64::from(n)).collect();
        let exposures: Vec<f64> = (0..count).map(|n| if n == 0 { 0.0 } else { 0.7 }).collect();
        let events: Vec<f64> = (0..count).map(|n| f64::from(n % 2)).collect();
        let nodes = subject(1, &times, &exposures, &events);
        let eta0 = vec![0.3; times.len()];
        let value = loglik(&inputs_of(&nodes, &eta0, &[0.0], &[1.2], &gh));
        let jets: Vec<OneSeed> = eta0.into_iter().map(constant).collect();
        let dual = loglik(&inputs_of(&nodes, &jets, &[Rows::seed(0.0, [1.0])], &[constant(1.2)], &gh));
        assert_eq!(dual.base, value, "{count} nodes");
        assert_near(format_args!("the slope at {count} nodes"), dual.rows[0], 0.0, 1e-9);
    }
}

/// At zero loading the curvature in the loading is a quadratic form in the residuals
/// `s = y − μ`, `Σ_{nm} s_n s_m e^{−κ|n−m|} − Σ_n y_n`, and every order integrates it exactly.
/// The density is then linear in every bound the filter holds it to, so a bound that acted on
/// rounding would change the curvature (gam#4594).
#[test]
fn the_curvature_at_zero_loading_is_exact_at_every_order_4594() {
    let still = |value: f64| -> TwoSeed { Rows::seed(constant(value), [0.0]) };
    let events: Vec<f64> = (0..40).map(|n| f64::from(n % 7 == 3)).collect();
    let times: Vec<f64> = (0..40).map(f64::from).collect();
    let exposures: Vec<f64> = events.iter().map(|event| 0.3 * (1.0 - event)).collect();
    let nodes = subject(1, &times, &exposures, &events);
    let residuals: Vec<f64> = events.iter().zip(&exposures).map(|(event, mean)| event - mean).collect();
    for kappa in [0.005, 0.1, 0.7] {
        let mut exact = -events.iter().sum::<f64>();
        for (t, a) in times.iter().zip(&residuals) {
            exact += times.iter().zip(&residuals).map(|(s, b)| a * b * (-kappa * (t - s).abs()).exp()).sum::<f64>();
        }
        for order in [5, 9, 17, 33] {
            let gh = GaussHermite::new(order).expect("rule");
            let loading = Rows::seed(Rows::seed(0.0, [1.0]), [1.0]);
            let value = loglik(&inputs_of(&nodes, &[still(0.0); 40], &[loading], &[still(kappa)], &gh));
            let curvature = value.rows[0].rows[0];
            assert!(apart(curvature, exact) < 1e-8, "kappa {kappa}, order {order}: {curvature} against {exact}");
        }
    }
}
