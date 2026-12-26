//! Integer row weights of the multinomial Laplace criterion are row repetitions.
//!
//! A row carrying weight `k` contributes `k` copies of its log-likelihood, score
//! and information, so at every fixed joint rho the weighted family and the
//! family with that row repeated `k` times (and dropped at `k = 0`) have the same
//! criterion value, outer gradient and outer Hessian, with and without the
//! Jeffreys term. A disagreement there is a weighting defect. The last two tests
//! are for the path of the search, as is sklearn's
//! `check_sample_weight_equivalence_on_dense_data`.

use gam_custom_family::{
    BlockwiseFitOptions, CustomFamily, CustomFamilyHyperLayout, CustomFamilyJointHyperResult,
    evaluate_custom_family_joint_hyper,
};
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::MultinomialFamily;
use gam_models::fit_orchestration::FitConfig;
use gam_models::multinomial::{
    MultinomialFitRequest, fit_penalized_multinomial_formula, predict_multinomial_formula,
};
use gam_problem::{EvalMode, PenaltyMatrix};
use ndarray::{Array1, Array2, array};
use std::sync::Arc;

const N_ROWS: usize = 15;
const WEIGHTS: [usize; N_ROWS] = [3, 0, 1, 4, 2, 0, 1, 3, 2, 4, 1, 0, 2, 3, 1];
const CLASSES: [usize; N_ROWS] = [0, 1, 2, 2, 0, 1, 1, 0, 2, 1, 0, 2, 1, 0, 2];

fn covariates(row: usize) -> (f64, f64) {
    // Deterministic, irregular points in the unit square.
    let x0 = ((row as f64 + 0.5) * 0.618_033_988_749_895).fract();
    let x1 = ((row as f64 + 0.5) * 0.414_213_562_373_095).fract();
    (x0, x1)
}

fn family(rows: &[usize], weights: Array1<f64>, armed: bool) -> MultinomialFamily {
    let n = rows.len();
    let mut design = Array2::zeros((n, 3));
    let mut response = Array2::zeros((n, 3));
    for (i, &row) in rows.iter().enumerate() {
        let (x0, x1) = covariates(row);
        design[[i, 0]] = 1.0;
        design[[i, 1]] = x0;
        design[[i, 2]] = x1;
        response[[i, CLASSES[row]]] = 1.0;
    }
    let penalties = vec![
        PenaltyMatrix::Dense(array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]),
        PenaltyMatrix::Dense(array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    ];
    let family = MultinomialFamily::new(response, weights, 3, Arc::new(design), Arc::new(penalties))
        .expect("finite three-class linear design");
    if armed {
        return family;
    }
    family.coefficient_mode_homotopy_member(0.0).expect("a start").expect("the prior is on")
}

fn weighted_family(armed: bool) -> MultinomialFamily {
    let rows: Vec<usize> = (0..N_ROWS).collect();
    let weights = Array1::from_iter(WEIGHTS.iter().map(|&w| w as f64));
    family(&rows, weights, armed)
}

fn repeated_family(armed: bool) -> MultinomialFamily {
    let rows: Vec<usize> = (0..N_ROWS)
        .flat_map(|row| std::iter::repeat_n(row, WEIGHTS[row]))
        .collect();
    let n = rows.len();
    family(&rows, Array1::ones(n), armed)
}

fn evaluate(family: &MultinomialFamily, rho: &Array1<f64>) -> CustomFamilyJointHyperResult {
    let specs = family.build_block_specs();
    let layout = CustomFamilyHyperLayout::new(vec![vec![]; specs.len()], vec![], Array1::zeros(0))
        .expect("rho-only layout");
    let joint_specs =
        Arc::new(family.class_penalty_specs().expect("class-function penalties"));
    let total_p = specs.iter().map(|spec| spec.design.ncols()).sum();
    let options = BlockwiseFitOptions {
        inner_tol: 1e-12,
        use_outer_hessian: true,
        compute_covariance: false,
        joint_penalties: Some(Arc::new(
            gam_problem::JointPenaltyBundle::new(joint_specs, rho.to_vec(), total_p)
                .expect("finite joint penalty strengths"),
        )),
        ..BlockwiseFitOptions::default()
    };
    let evaluation = evaluate_custom_family_joint_hyper(
        family,
        &specs,
        &options,
        &Array1::zeros(0),
        &layout,
        None,
        EvalMode::ValueGradientHessian,
    )
    .expect("converged fixed joint-rho Laplace mode");
    assert!(evaluation.inner_converged);
    evaluation
}

fn relative_gap(a: f64, b: f64) -> f64 {
    (a - b).abs() / (1.0 + a.abs().max(b.abs()))
}

fn check_weights_equal_repeated_rows(armed: bool) {
    let weighted = weighted_family(armed);
    let repeated = repeated_family(armed);
    let count = |family: &MultinomialFamily| family.class_penalty_specs().expect("penalties").len();
    let dimension = count(&weighted);
    assert_eq!(dimension, count(&repeated));
    // Both families solve the inner mode to `inner_tol`; the criterion agrees to
    // what that mode accuracy leaves in it.
    let tolerance = 1e-8;
    for shift in [0.0, -4.0] {
        let rho = Array1::from_shape_fn(dimension, |i| shift + (i as f64 - 2.5) * 0.7);
        let w = evaluate(&weighted, &rho);
        let r = evaluate(&repeated, &rho);
        eprintln!(
            "armed={armed} shift={shift} objective weighted={:.12e} repeated={:.12e}",
            w.objective, r.objective
        );
        eprintln!("  gradient weighted={:?}\n  gradient repeated={:?}", w.gradient, r.gradient);
        assert!(
            relative_gap(w.objective, r.objective) <= tolerance,
            "armed={armed}, rho={rho:?}: weighted objective {} != repeated {}",
            w.objective,
            r.objective
        );
        for axis in 0..dimension {
            assert!(
                relative_gap(w.gradient[axis], r.gradient[axis]) <= tolerance,
                "armed={armed}, rho={rho:?}, gradient axis {axis}: weighted {} != repeated {}",
                w.gradient[axis],
                r.gradient[axis]
            );
        }
        let (Some(wh), Some(rh)) = (&w.outer_hessian, &r.outer_hessian)
        else {
            panic!("small multinomial must supply dense exact outer curvature");
        };
        for (index, (a, b)) in wh.iter().zip(rh.iter()).enumerate() {
            assert!(
                relative_gap(*a, *b) <= tolerance,
                "armed={armed}, rho={rho:?}, Hessian entry {index}: weighted {a} != repeated {b}"
            );
        }
    }
}

#[test]
fn unaugmented_criterion_weights_equal_repeated_rows() {
    check_weights_equal_repeated_rows(false);
}

#[test]
fn jeffreys_criterion_weights_equal_repeated_rows() {
    check_weights_equal_repeated_rows(true);
}

/// The columns `x0`, `x1`, the weight `w` and the class `y` of some rows.
fn table(rows: impl IntoIterator<Item = (f64, f64, usize, usize)>) -> EncodedDataset {
    let records = rows
        .into_iter()
        .map(|(x0, x1, weight, class)| {
            let [x0, x1, weight] = [x0, x1, weight as f64].map(|v| v.to_string());
            csv::StringRecord::from(vec![x0, x1, weight, format!("c{class}")])
        })
        .collect();
    let headers = ["x0", "x1", "w", "y"].map(String::from).to_vec();
    encode_recordswith_inferred_schema(headers, records).expect("a table")
}

/// What `formula` fits to `data`, at the rows of `new`.
fn probabilities(
    formula: &str,
    data: &EncodedDataset,
    weight_column: Option<&str>,
    new: &EncodedDataset,
) -> Array2<f64> {
    let config =
        FitConfig { weight_column: weight_column.map(String::from), ..FitConfig::default() };
    let request = MultinomialFitRequest::new(data, formula, &config);
    let model = fit_penalized_multinomial_formula(&request).expect("a multinomial fit");
    predict_multinomial_formula(&model, new).expect("probabilities")
}

fn largest_gap(one: &Array2<f64>, two: &Array2<f64>) -> f64 {
    (one - two).fold(0.0_f64, |gap, value| gap.max(value.abs()))
}

/// The search starts at the same strengths, takes the same steps and stops at the same resolution,
/// so the fits differ by rounding alone. When it counted rows, the probabilities differed by up to
/// 7.6e-5 (gam#4639).
#[test]
fn a_fit_with_weights_is_the_fit_with_the_rows_repeated_4639() {
    let table = |rows: &[usize]| {
        table(rows.iter().map(|&row| {
            let (x0, x1) = covariates(row);
            (x0, x1, WEIGHTS[row], CLASSES[row])
        }))
    };
    let once = table(&(0..N_ROWS).collect::<Vec<_>>());
    let often = table(
        &(0..N_ROWS).flat_map(|row| std::iter::repeat_n(row, WEIGHTS[row])).collect::<Vec<_>>(),
    );
    let fit = |data, weights| probabilities("y ~ x0 + x1", data, weights, &once);
    let weighted = fit(&once, Some("w"));
    let gap = largest_gap(&weighted, &fit(&often, None));
    assert!(gap < 1e-8, "the probabilities differ by {gap:e}");
    let moved = largest_gap(&weighted, &fit(&once, None));
    assert!(moved > 1e-3, "the weights moved the probabilities by {moved:e} only");
}

/// The same with smooths, whose centring and whose range of strengths counted rows. On these data
/// the probabilities then differed by 5.8e-3 (gam#4639).
#[test]
fn a_fit_of_smooths_with_weights_is_the_fit_with_the_rows_repeated_4639() {
    let rows: Vec<_> = (200..300)
        .map(|row| {
            let (x0, x1) = covariates(row);
            let point = row as f64 + 0.5;
            let weight = (3.0 * (point * 0.236_067_977_499_79).fract()) as usize;
            let odds = [1.0, (2.0 * (std::f64::consts::TAU * x0).sin()).exp(), (2.0 * x1 - 1.0).exp()];
            let level = (point * 0.732_050_807_568_877_2).fract() * odds.iter().sum::<f64>();
            let class = usize::from(level > odds[0]) + usize::from(level > odds[0] + odds[1]);
            (x0, x1, weight, class)
        })
        .collect();
    let once = table(rows.iter().copied());
    let often = table(rows.iter().flat_map(|&row| std::iter::repeat_n(row, row.2)));
    let fit = |data, weights| probabilities("y ~ s(x0) + s(x1)", data, weights, &once);
    let gap = largest_gap(&fit(&once, Some("w")), &fit(&often, None));
    assert!(gap < 1e-6, "the probabilities differ by {gap:e}");
}
