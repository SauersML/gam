//! User-defined families fitted through `fit_custom_family`: a Beta with softplus
//! shapes, a Dirichlet with log shapes and a Poisson whose mean is the predictor.
//! Each writes its row likelihood once; jets supply the derivatives.

use gam::basis::{
    BSplineBasisSpec, BSplineIdentifiability, BSplineKnotSpec, build_bspline_basis_1d,
};
use gam::custom_family::{
    BlockWorkingSet, BlockwiseFitOptions, CustomFamily, FamilyEvaluation, ParameterBlockSpec,
    ParameterBlockState, PenaltyMatrix, fit_custom_family,
};
use gam::load_csvwith_inferred_schema;
use gam::matrix::{DesignMatrix, SymmetricMatrix};
use gam::test_support::reference::rmse;
use gam_math::jet_scalar::JetScalar;
use gam_math::jet_tower::Tower4;
use gam_math::special::trigamma;
use ndarray::{Array1, Array2, Axis, array, s};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Beta, Distribution, Gamma, Poisson, StandardNormal, Uniform};
use std::array::from_fn;
use std::path::Path;

/// A likelihood with `K` linear predictors per row.
trait RowLikelihood<const K: usize>: Clone + Send + Sync {
    /// Negative log-density of response `row` at its linear predictors.
    fn nll<S: JetScalar<K>>(&self, row: usize, eta: &[S; K]) -> S;

    /// Expected information of each predictor, as a function of all of them. A
    /// family that has it solves its blocks by Fisher scoring, any other by Newton
    /// steps.
    fn fisher(&self) -> Option<fn([f64; K]) -> [f64; K]>;
}

/// `X_a' diag(w_ab) X_b` for one pair of predictors.
fn cross<const K: usize>(
    designs: &[Array2<f64>; K],
    weights: &[[[f64; K]; K]],
    (a, b): (usize, usize),
) -> Array2<f64> {
    let w = Array1::from_iter(weights.iter().map(|w| w[a][b]));
    designs[a].t().dot(&(&designs[b] * &w.insert_axis(Axis(1))))
}

/// The same for every pair, as one matrix over all coefficients.
fn joint<const K: usize>(designs: &[Array2<f64>; K], weights: &[[[f64; K]; K]]) -> Array2<f64> {
    let mut start = [0; K];
    for a in 1..K {
        start[a] = start[a - 1] + designs[a - 1].ncols();
    }
    let width = start[K - 1] + designs[K - 1].ncols();
    let mut joint = Array2::zeros((width, width));
    for a in 0..K {
        for b in a..K {
            let block = cross(designs, weights, (a, b));
            let rows = start[a]..start[a] + block.nrows();
            let columns = start[b]..start[b] + block.ncols();
            joint
                .slice_mut(s![rows.clone(), columns.clone()])
                .assign(&block);
            joint.slice_mut(s![columns, rows]).assign(&block.t());
        }
    }
    joint
}

/// The change of every row's predictors along a direction of all coefficients.
fn along<const K: usize>(designs: &[Array2<f64>; K], direction: &Array1<f64>) -> Vec<[f64; K]> {
    let mut start = 0;
    let changes: [Array1<f64>; K] = from_fn(|a| {
        let end = start + designs[a].ncols();
        let change = designs[a].dot(&direction.slice(s![start..end]));
        start = end;
        change
    });
    (0..designs[0].nrows())
        .map(|i| from_fn(|a| changes[a][i]))
        .collect()
}

/// The designs the solver works with, which can have fewer columns than given.
fn solver_designs<const K: usize>(specs: &[ParameterBlockSpec]) -> [Array2<f64>; K] {
    from_fn(|a| specs[a].solver_design().to_dense())
}

/// `designs` are the matrices of the parameter blocks, one per predictor.
#[derive(Clone)]
struct RowFamily<L, const K: usize> {
    likelihood: L,
    designs: [Array2<f64>; K],
}

impl<L: RowLikelihood<K>, const K: usize> RowFamily<L, K> {
    /// Every row's negative log-density with its derivatives up to fourth order.
    fn rows(&self, states: &[ParameterBlockState]) -> Vec<Tower4<K>> {
        (0..self.designs[0].nrows())
            .map(|i| {
                self.likelihood
                    .nll(i, &from_fn(|a| Tower4::variable(states[a].eta[i], a)))
            })
            .collect()
    }
}

impl<L: RowLikelihood<K>, const K: usize> CustomFamily for RowFamily<L, K> {
    /// The blocks share a design but drive different predictors, so equal columns
    /// in two blocks are not aliases (#558).
    fn output_channel_assignment(&self, specs: &[ParameterBlockSpec]) -> Option<Vec<usize>> {
        Some((0..specs.len()).collect())
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }

    /// Fifteen lavas leave directions of the joint Hessian that are barely
    /// determined; undamped Newton steps along them oscillate (#729).
    fn levenberg_on_ill_conditioning(&self) -> bool {
        true
    }

    fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let rows = self.rows(states);
        let hessians: Vec<_> = rows.iter().map(|row| row.h).collect();
        let fisher: Option<Vec<[f64; K]>> = self.likelihood.fisher().map(|information| {
            (0..rows.len())
                .map(|i| information(from_fn(|a| states[a].eta[i])))
                .collect()
        });
        let blockworking_sets = (0..K)
            .map(|a| {
                let score = Array1::from_iter(rows.iter().map(|row| -row.g[a]));
                match &fisher {
                    Some(fisher) => {
                        let weights = Array1::from_iter(fisher.iter().map(|w| w[a]));
                        BlockWorkingSet::diagonal_checked(
                            &states[a].eta + &(&score / &weights),
                            weights,
                        )
                    }
                    None => Ok(BlockWorkingSet::ExactNewton {
                        gradient: self.designs[a].t().dot(&score),
                        hessian: SymmetricMatrix::Dense(cross(&self.designs, &hessians, (a, a))),
                    }),
                }
            })
            .collect::<Result<_, _>>()?;
        Ok(FamilyEvaluation {
            log_likelihood: -rows.iter().map(|row| row.v).sum::<f64>(),
            blockworking_sets,
        })
    }

    fn exact_newton_joint_hessian_with_specs(
        &self,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Array2<f64>>, String> {
        let weights: Vec<_> = self.rows(states).iter().map(|row| row.h).collect();
        Ok(Some(joint(&solver_designs(specs), &weights)))
    }

    fn exact_newton_joint_hessian_directional_derivative_with_specs(
        &self,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let designs = solver_designs::<K>(specs);
        let weights: Vec<[[f64; K]; K]> =
            std::iter::zip(self.rows(states), along(&designs, direction))
                .map(|(row, u)| {
                    from_fn(|a| from_fn(|b| (0..K).map(|c| row.t3[a][b][c] * u[c]).sum()))
                })
                .collect();
        Ok(Some(joint(&designs, &weights)))
    }

    fn exact_newton_joint_hessian_second_directional_derivative_with_specs(
        &self,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        first: &Array1<f64>,
        second: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let designs = solver_designs::<K>(specs);
        let directions = std::iter::zip(along(&designs, first), along(&designs, second));
        let weights: Vec<[[f64; K]; K]> = std::iter::zip(self.rows(states), directions)
            .map(|(row, (u, v))| {
                from_fn(|a| {
                    from_fn(|b| {
                        (0..K * K)
                            .map(|cd| (cd / K, cd % K))
                            .map(|(c, d)| row.t4[a][b][c][d] * u[c] * v[d])
                            .sum()
                    })
                })
            })
            .collect();
        Ok(Some(joint(&designs, &weights)))
    }
}

/// The least a user can write: `evaluate`, and the default for everything else.
#[derive(Clone)]
struct EvaluateOnly<F>(F);

impl<F: CustomFamily> CustomFamily for EvaluateOnly<F> {
    fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        self.0.evaluate(states)
    }
}

/// One block of coefficients per predictor.
fn blocks<const K: usize>(
    designs: &[Array2<f64>; K],
    penalties: &[(PenaltyMatrix, usize)],
    start: Option<[Array1<f64>; K]>,
) -> Vec<ParameterBlockSpec> {
    designs
        .iter()
        .enumerate()
        .map(|(a, design)| ParameterBlockSpec {
            name: format!("shape{a}"),
            design: DesignMatrix::from(design.clone()),
            offset: Array1::zeros(design.nrows()),
            penalties: penalties.iter().map(|(s, _)| s.clone()).collect(),
            nullspace_dims: penalties.iter().map(|(_, nullity)| *nullity).collect(),
            initial_log_lambdas: Array1::zeros(penalties.len()),
            initial_beta: start.as_ref().map(|start| start[a].clone()),
            ..ParameterBlockSpec::defaults()
        })
        .collect()
}

/// The fitted coefficients of each block.
fn fit<L: RowLikelihood<K> + 'static, const K: usize>(
    likelihood: L,
    designs: [Array2<f64>; K],
    penalties: &[(PenaltyMatrix, usize)],
    start: Option<[Array1<f64>; K]>,
) -> [Array1<f64>; K] {
    gam::init_parallelism();
    let specs = blocks(&designs, penalties, start);
    let options = BlockwiseFitOptions {
        compute_covariance: false,
        ..BlockwiseFitOptions::default()
    };
    let family = RowFamily {
        likelihood,
        designs,
    };
    let fit = fit_custom_family(&family, &specs, &options).expect("the custom family fits");
    from_fn(|a| fit.blocks[a].beta.clone())
}

/// The predictors of every row.
fn predictors<const K: usize>(
    designs: [&Array2<f64>; K],
    beta: &[Array1<f64>; K],
) -> Vec<[f64; K]> {
    let eta: [Array1<f64>; K] = from_fn(|a| designs[a].dot(&beta[a]));
    (0..eta[0].len()).map(|i| from_fn(|a| eta[a][i])).collect()
}

/// Mean negative log-density of the responses at the given predictors.
fn mean_nll<L: RowLikelihood<K>, const K: usize>(likelihood: &L, eta: &[[f64; K]]) -> f64 {
    let nll = |i: usize| likelihood.nll(i, &eta[i].map(Tower4::<K>::constant)).v;
    (0..eta.len()).map(nll).sum::<f64>() / eta.len() as f64
}

/// Beta(a, b) responses with a = softplus(eta_0) and b = softplus(eta_1).
#[derive(Clone)]
struct SoftplusBeta(Vec<f64>);

impl RowLikelihood<2> for SoftplusBeta {
    fn nll<S: JetScalar<2>>(&self, row: usize, eta: &[S; 2]) -> S {
        let y = self.0[row];
        let [a, b] = eta.map(|eta| eta.exp().add_constant(1.0).ln());
        a.ln_gamma()
            .add(&b.ln_gamma())
            .sub(&a.add(&b).ln_gamma())
            .sub(&a.add_constant(-1.0).scale(y.ln()))
            .sub(&b.add_constant(-1.0).scale((1.0 - y).ln()))
    }

    fn fisher(&self) -> Option<fn([f64; 2]) -> [f64; 2]> {
        None
    }
}

/// The ridge is held at exp(-6): it conditions the Newton steps and must leave the
/// slopes alone, so the fit is close to maximum likelihood.
#[test]
fn beta_with_two_predictors_recovers_the_mean() {
    const N: usize = 800;
    let mut rng = StdRng::seed_from_u64(0x5eed_1234_abcd_0001);
    let truth = [Array1::from(vec![0.2, 0.4]), Array1::from(vec![0.3, 0.5])];
    let designs: [Array2<f64>; 2] = from_fn(|_| {
        Array2::from_shape_fn((N, 2), |(_, column)| match column {
            0 => 1.0,
            _ => StandardNormal.sample(&mut rng),
        })
    });
    let true_eta = predictors(designs.each_ref(), &truth);
    let shapes = |eta: &[f64; 2]| eta.map(|eta| eta.exp().ln_1p());
    let mean = |eta: &[f64; 2]| shapes(eta)[0] / shapes(eta).iter().sum::<f64>();
    let y: Vec<f64> = true_eta
        .iter()
        .map(|eta| {
            let [a, b] = shapes(eta);
            let draw: f64 = Beta::new(a, b).expect("positive shapes").sample(&mut rng);
            draw.clamp(1e-9, 1.0 - 1e-9)
        })
        .collect();

    // The first half trains, the second half is held out.
    let half = N / 2;
    let ridge = PenaltyMatrix::Dense(Array2::eye(2)).with_fixed_log_lambda(-6.0);
    let beta = fit(
        SoftplusBeta(y[..half].to_vec()),
        designs
            .each_ref()
            .map(|x| x.slice(s![..half, ..]).to_owned()),
        &[(ridge, 0)],
        None,
    );
    let eta = predictors(designs.each_ref(), &beta);
    let error = rmse(
        &eta.iter().map(mean).collect::<Vec<_>>(),
        &true_eta.iter().map(mean).collect::<Vec<_>>(),
    );
    let held_out = SoftplusBeta(y[half..].to_vec());
    let excess = mean_nll(&held_out, &eta[half..]) - mean_nll(&held_out, &true_eta[half..]);
    println!("beta: error of the mean {error:.4}, held-out excess {excess:.4} nats");
    assert!(error < 0.04, "error of the fitted mean {error:.4}");
    // Four coefficients cost 4 / (2 * 400) = 0.005 nats a row on average.
    assert!(excess < 0.02, "{excess:.4} nats worse than the truth");
}

/// Compositions of `K` parts with shapes exp(eta_k), given as logarithms.
#[derive(Clone)]
struct LogDirichlet<const K: usize>(Vec<[f64; K]>);

impl<const K: usize> RowLikelihood<K> for LogDirichlet<K> {
    fn nll<S: JetScalar<K>>(&self, row: usize, eta: &[S; K]) -> S {
        let shapes = eta.map(|eta| eta.exp());
        let total = shapes[1..].iter().fold(shapes[0], |sum, a| sum.add(a));
        std::iter::zip(&shapes, self.0[row]).fold(total.ln_gamma().neg(), |nll, (a, log_y)| {
            nll.add(&a.ln_gamma())
                .sub(&a.add_constant(-1.0).scale(log_y))
        })
    }

    fn fisher(&self) -> Option<fn([f64; K]) -> [f64; K]> {
        Some(|eta| {
            let shapes = eta.map(f64::exp);
            let total = trigamma(shapes.iter().sum());
            shapes.map(|a| (a * a * (trigamma(a) - total)).max(1e-10))
        })
    }
}

/// Intercept and centred cubic P-spline in `x` with its penalties and the number of
/// directions each leaves free.
fn p_spline(x: Vec<f64>, knots: usize) -> (Array2<f64>, Vec<(PenaltyMatrix, usize)>) {
    let range = (
        x.iter().copied().fold(f64::INFINITY, f64::min),
        x.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    );
    let spec = BSplineBasisSpec {
        degree: 3,
        penalty_order: 2,
        knotspec: BSplineKnotSpec::Generate {
            data_range: range,
            num_internal_knots: knots,
        },
        double_penalty: false,
        identifiability: BSplineIdentifiability::WeightedSumToZero { weights: None },
        boundary: Default::default(),
        boundary_conditions: Default::default(),
    };
    let basis = build_bspline_basis_1d(Array1::from(x).view(), &spec).expect("the basis builds");
    let spline = basis.design.to_dense();
    let mut design = Array2::ones((spline.nrows(), spline.ncols() + 1));
    design.slice_mut(s![.., 1..]).assign(&spline);
    let penalties = basis
        .active_penalties
        .iter()
        .map(|penalty| {
            let mut s = Array2::zeros((design.ncols(), design.ncols()));
            s.slice_mut(s![1.., 1..]).assign(&penalty.matrix);
            (PenaltyMatrix::from(s), penalty.nullity + 1)
        })
        .collect();
    (design, penalties)
}

#[test]
fn dirichlet_recovers_composition_and_concentration() {
    const N: usize = 150;
    let mut rng = StdRng::seed_from_u64(0x0D15_C0FF_EE05_2926);
    let true_eta = |x: f64| {
        [
            0.6 + 0.9 * x.sin(),
            0.2 - 0.5 * x + 0.4 * (1.3 * x).cos(),
            -0.3 + 0.7 * (0.8 * x).sin() + 0.15 * x,
        ]
    };
    let uniform = Uniform::new(-2.0, 2.0).expect("a valid range");
    let mut x: Vec<f64> = (0..N).map(|_| uniform.sample(&mut rng)).collect();
    x.sort_by(f64::total_cmp);
    let log_y = x
        .iter()
        .map(|&x| {
            let draws = true_eta(x).map(|eta| {
                let gamma = Gamma::new(eta.exp(), 1.0).expect("a positive shape");
                gamma.sample(&mut rng).max(1e-12)
            });
            let total: f64 = draws.iter().sum();
            draws.map(|draw| (draw / total).max(1e-9).ln())
        })
        .collect();

    // The grid follows the data in the design, so both have the same columns.
    let grid = (0..60).map(|i| -1.9 + 3.8 * i as f64 / 59.0);
    x.extend(grid.clone());
    let (design, penalties) = p_spline(x, 8);
    let train = design.slice(s![..N, ..]).to_owned();
    let beta = fit(
        LogDirichlet(log_y),
        from_fn(|_| train.clone()),
        &penalties,
        None,
    );
    let on_grid = design.slice(s![N.., ..]).to_owned();
    let fitted = predictors([&on_grid; 3], &beta);
    let truth: Vec<[f64; 3]> = grid.map(true_eta).collect();

    let total = |eta: &[f64; 3]| eta.iter().map(|eta| eta.exp()).sum::<f64>();
    let means = |rows: &[[f64; 3]]| -> Vec<f64> {
        rows.iter()
            .flat_map(|eta| eta.map(|part| part.exp() / total(eta)))
            .collect()
    };
    let concentration =
        |rows: &[[f64; 3]]| -> Vec<f64> { rows.iter().map(|eta| total(eta).ln()).collect() };
    let mean_error = rmse(&means(&fitted), &means(&truth));
    let concentration_error = rmse(&concentration(&fitted), &concentration(&truth));
    println!("dirichlet: mean {mean_error:.4}, log concentration {concentration_error:.4}");
    assert!(
        mean_error < 0.05,
        "error of the composition {mean_error:.4}"
    );
    assert!(
        concentration_error < 0.30,
        "error of the log concentration {concentration_error:.4}"
    );
}

/// Aitchison's 23 Skye lavas (alkali, iron, magnesia) along their differentiation
/// series. Every fourth is held out; using the series must beat ignoring it.
#[test]
fn dirichlet_on_lavas_beats_a_constant_composition() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/bench/datasets/skye_afm_lavas.csv"
    );
    let data = load_csvwith_inferred_schema(Path::new(path)).expect("the lavas load");
    let columns = data.column_map();
    let parts = ["A", "F", "M"].map(|name| data.values.column(columns[name]));
    let n = parts[0].len();
    assert_eq!(n, 23, "the table has changed");
    let log_part = |i: usize| -> [f64; 3] {
        let total: f64 = parts.iter().map(|part| part[i]).sum();
        from_fn(|k| (parts[k][i] / total).max(1e-9).ln())
    };
    let (test, train): (Vec<usize>, Vec<usize>) = (0..n).partition(|i| i % 4 == 0);
    let place = |&i: &usize| i as f64 / (n - 1) as f64;
    let (design, penalties) = p_spline(train.iter().chain(&test).map(place).collect(), 3);
    let split = train.len();
    let observed = LogDirichlet(train.into_iter().map(log_part).collect());
    let held_out = LogDirichlet(test.iter().copied().map(log_part).collect());

    let on_train = design.slice(s![..split, ..]).to_owned();
    let on_test = design.slice(s![split.., ..]).to_owned();
    let beta = fit(
        observed.clone(),
        from_fn(|_| on_train.clone()),
        &penalties,
        None,
    );
    let smooth = mean_nll(&held_out, &predictors([&on_test; 3], &beta));
    let ones = |rows: usize| Array2::<f64>::ones((rows, 1));
    let beta = fit(observed, from_fn(|_| ones(split)), &[], None);
    let constant = mean_nll(&held_out, &predictors([&ones(test.len()); 3], &beta));
    println!("lavas: held-out {smooth:.4} nats, constant {constant:.4}");
    assert!(
        smooth < constant,
        "held-out loss {smooth:.4}, constant composition {constant:.4}"
    );
}

/// Counts whose mean is the predictor itself.
#[derive(Clone)]
struct IdentityPoisson(Vec<f64>);

/// Trial steps can reach predictors that are no mean; they count as this one.
const SMALLEST_MEAN: f64 = 1e-8;

impl RowLikelihood<1> for IdentityPoisson {
    fn nll<S: JetScalar<1>>(&self, row: usize, eta: &[S; 1]) -> S {
        let mean = eta[0].with_value(eta[0].value().max(SMALLEST_MEAN));
        mean.sub(&mean.ln().scale(self.0[row]))
    }

    fn fisher(&self) -> Option<fn([f64; 1]) -> [f64; 1]> {
        Some(|[mean]| [1.0 / mean.max(SMALLEST_MEAN)])
    }
}

/// Without a penalty the fit solves the likelihood equations, with and without a
/// joint Hessian from the family. It lies within the 99.9% region of the truth, and
/// the covariance of the bare family is the inverse of the information.
#[test]
fn identity_poisson_solves_its_likelihood_equations() {
    const N: usize = 500;
    let mut rng = StdRng::seed_from_u64(0x9E37_79B9);
    let uniform = Uniform::new(-1.0, 1.0).expect("a valid range");
    let x: Vec<f64> = (0..N).map(|_| uniform.sample(&mut rng)).collect();
    let design = Array2::from_shape_fn((N, 4), |(i, power)| x[i].powi(power as i32));
    let truth = array![4.0, 1.5, 0.8, -0.6];
    let y: Vec<f64> = design
        .dot(&truth)
        .iter()
        .map(|&mean| Poisson::new(mean).expect("a mean").sample(&mut rng))
        .collect();
    let level = array![y.iter().sum::<f64>() / N as f64, 0.0, 0.0, 0.0];
    let start = Some([level]);
    let [beta] = fit(
        IdentityPoisson(y.clone()),
        [design.clone()],
        &[],
        start.clone(),
    );
    let bare = EvaluateOnly(RowFamily {
        likelihood: IdentityPoisson(y.clone()),
        designs: [design.clone()],
    });
    let options = BlockwiseFitOptions {
        compute_covariance: true,
        ..BlockwiseFitOptions::default()
    };
    let bare = fit_custom_family(&bare, &blocks(&[design.clone()], &[], start), &options)
        .expect("a family with nothing but evaluate fits");

    for (family, beta) in [("full", &beta), ("bare", &bare.blocks[0].beta)] {
        let mean = design.dot(beta);
        let residual = Array1::from_iter(y.iter().zip(&mean).map(|(y, mean)| y / mean - 1.0));
        let score = design.t().dot(&residual);
        assert!(
            score.iter().all(|s| s.abs() < 1e-4),
            "{family} family: score {score}"
        );
    }
    let mean = design.dot(&beta);
    let information = design
        .t()
        .dot(&(&design / &mean.view().insert_axis(Axis(1))));
    let covariance = bare
        .covariance_conditional
        .as_ref()
        .expect("the covariance asked for");
    // The trace of their product: one for each of the four coefficients.
    let ratio = (covariance * &information).sum() / 4.0;
    assert!(
        (ratio - 1.0).abs() < 0.1,
        "variances {ratio:.3} times the inverse information"
    );
    let distance: f64 = std::iter::zip(design.dot(&(&beta - &truth)), &mean)
        .map(|(error, mean)| error * error / mean)
        .sum();
    println!("poisson: squared distance {distance:.2} on 4 coefficients, variances {ratio:.3}");
    assert!(distance < 18.5, "squared distance {distance:.2}");
}
