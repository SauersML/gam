//! gam#2600, the predictive half: a conditional-transformation-normal model has
//! to be able to answer a question about its own tails.
//!
//! ## The defect
//!
//! gam#2600 removed the endpoint renormalizer, so the fitted CTN density is the
//! most-likely-transformation density `φ(h)·h'` and the model's CDF is
//! `F(y|x) = Φ(h(y|x))` on the whole real line. Nothing gave `h` anything to be
//! out there. The response basis came from the shared I-spline evaluator, which SATURATES outside its knots (`I_k` constant, and
//! gam#2695 zeroed `M_k` to match), so the entire exterior of the fitted
//! transformation was
//!
//! ```text
//! h(y) = h(y_b) + ε·(y − y_b),    ε = 1e-8,
//! ```
//!
//! the monotonicity floor and nothing else. Both inverse-transform consumers
//! then hid that by returning the SUPPORT ENDPOINT for any latent target off the
//! end of the tabulated transform — a truncation the likelihood does not
//! perform. Measured on this fixture before the fix: `Φ(h(y_lo)) = 2.4e-2` of
//! the model's own predictive mass sat below the table and was collapsed onto
//! the single point `y_lo`, so the 2.3 %, the 0.13 % and the 0.003 % predictive
//! quantiles were all the same number.
//!
//! ## What is asserted, and why these claims and not a calibration bar
//!
//! Every assertion here is an identity of the fitted model with itself, so none
//! of them needs a statistical tolerance or can be argued down:
//!
//! 1. **The reported quantile is a quantile.** `h(h⁻¹(z)|x) = z` for every `z` on
//!    the predictive ladder, evaluated by feeding the reported response back
//!    through the production observed-score path. Under the clamp this failed by
//!    the whole distance from the ladder node to the support endpoint's latent.
//! 2. **The transform is C¹ across the support boundary.** A finite difference of
//!    the score just outside the fitted support matches one just inside. This is
//!    the root cause stated directly: the old exterior slope was `1e-8` against
//!    an interior slope of order one.
//! 3. **`Φ(h)` is a usable CDF.** The response at which the model's own CDF
//!    reaches `1 − 1e-6` is within one support width of `y_hi`. With the floor it
//!    was `≈1.5e8` response units out, i.e. ten million support widths.
//! 4. **The sampler has no atoms.** Inverse-transform draws never land exactly on
//!    a support endpoint, and the share that lands outside the fitted support is
//!    the share the model itself claims.
//!
//! The law is chosen so the truth is closed-form: `Y = exp(Z)`, `Z ~ N(0,1)`
//! gives `F(y) = Φ(ln y)`, and the model's own definition `F = Φ(h)` pins
//! `h(y) = ln y` exactly, with no location/scale freedom left to quotient out.
//! Truth values are printed for context; the pass criteria are the four
//! identities above.

use gam::data::EncodedDataset;
use gam::generative::sampleobservation_seeded_replicates;
use gam::inference::model::{FittedModel, PredictModelClass};
use gam::inference::model_payload_builders::fit_formula_to_payload;
use gam::predict::input::build_predict_input_for_model;
use gam::predict::input::{
    build_transformation_normal_observed_scores, build_transformation_normal_quantile_grid,
};
use gam::predict::{
    InferenceCovarianceMode, PredictOptions, generative_spec_for_saved_model, predict_table,
};
use gam::probability::{normal_cdf, standard_normal_quantile};
use gam::test_support::synthetic::SplitMixNormalRng;
use gam::{FitConfig, encode_recordswith_inferred_schema, init_parallelism};
use ndarray::{Array1, Array2};
use std::collections::HashMap;

/// Sample size: large enough that the fitted support genuinely excludes a
/// percent-scale slice of the predictive mass (which is what the clamp used to
/// swallow), small enough that the intercept-only solve is a second.
const N: usize = 256;

/// The fitted model plus what a caller needs to drive its replay paths.
struct Fixture {
    model: FittedModel,
    table: EncodedDataset,
    col_map: HashMap<String, usize>,
    y: Vec<f64>,
}

/// The lognormal sample measured in `unit`s.
fn fit_lognormal_ctn(unit: f64) -> Fixture {
    init_parallelism();
    let mut rng = SplitMixNormalRng::new(0x2600_C7Du64);
    let y: Vec<f64> = (0..N).map(|_| unit * rng.standard_normal().exp()).collect();
    assert!(
        y.iter().all(|value| value.is_finite() && *value > 0.0),
        "the lognormal fixture must be strictly positive and finite"
    );
    let headers = vec!["y".to_string()];
    let rows: Vec<csv::StringRecord> = y
        .iter()
        .map(|value| csv::StringRecord::from(vec![format!("{value:.17e}")]))
        .collect();
    let dataset =
        encode_recordswith_inferred_schema(headers, rows).expect("encode the lognormal column");
    let config = FitConfig {
        family: Some("transformation-normal".to_string()),
        ..FitConfig::default()
    };
    let payload = fit_formula_to_payload("y ~ 1".to_string(), &dataset, &config)
        .expect("intercept-only transformation-normal fit");
    let model = FittedModel::from_payload(payload);
    assert_eq!(
        model.predict_model_class(),
        PredictModelClass::TransformationNormal,
        "the fixture must produce a transformation-normal model"
    );
    let col_map = dataset.column_map();
    Fixture {
        model,
        table: dataset,
        col_map,
        y,
    }
}

impl Fixture {
    /// A frame with `rows` rows carrying the training response column. An
    /// intercept-only covariate design does not read it, so the only thing that
    /// matters here is the row count — but a frame built from the training
    /// column keeps that count honest against the schema.
    fn frame(&self, rows: usize) -> Array2<f64> {
        Array2::from_shape_fn((rows, 1), |(i, _)| self.y[i])
    }

    /// `h(y | x)` at arbitrary responses through the PRODUCTION observed-score
    /// path — the same function `gamfit`'s `model.transformation_score(df)`
    /// calls, so a round trip through it is a statement about shipped behaviour
    /// rather than about a test's own re-derivation of the chart.
    fn scores_at(&self, y: &[f64]) -> Array1<f64> {
        let m = y.len();
        let mut frame = Array2::<f64>::zeros((m, 1));
        for (row, &value) in y.iter().enumerate() {
            frame[[row, 0]] = value;
        }
        let mut col_map: HashMap<String, usize> = HashMap::new();
        col_map.insert("y".to_string(), 0);
        build_transformation_normal_observed_scores(
            &self.model,
            frame.view(),
            &col_map,
            self.model.training_headers.as_ref(),
            &Array1::from_vec(y.to_vec()),
            &Array1::<f64>::zeros(m),
        )
        .expect("observed CTN scores")
    }
}

/// The unit of the response is the caller's choice, so the scores of the fitted transformation do
/// not depend on it. With a fixed floor of 1e-8 per unit under its slope, the transformation of a
/// response with a spread of 1e9 was mostly that floor.
#[test]
fn the_scores_do_not_depend_on_the_unit_of_the_response() {
    let scores = |unit: f64| {
        let fixture = fit_lognormal_ctn(unit);
        fixture.scores_at(&fixture.y)
    };
    let reference = scores(1.0);
    for unit in [1.0e-9, 1.0e9] {
        let gap = (&scores(unit) - &reference).iter().fold(0.0_f64, |m, d| m.max(d.abs()));
        eprintln!("#2600 unit {unit:e}: largest difference of a score {gap:.3e}");
        assert!(gap < 1.0e-10, "in units of {unit:e} a score moves by {gap:e}");
    }
}

#[test]
fn ctn_predictive_quantiles_invert_the_models_own_transform_2600() {
    let fixture = fit_lognormal_ctn(1.0);
    let frame = fixture.frame(N);
    let grid = build_transformation_normal_quantile_grid(
        &fixture.model,
        frame.view(),
        &fixture.col_map,
        fixture.model.training_headers.as_ref(),
        &Array1::<f64>::zeros(N),
    )
    .expect("CTN quantile table");

    let grid_y = grid.table.knots().to_owned();
    let g = grid_y.len();
    let (y_lo, y_hi) = (grid_y[0], grid_y[g - 1]);
    let latent = grid.table.latent();
    let (lower, upper) = (latent[[0, 0]], latent[[0, g - 1]]);
    let clamped_mass = normal_cdf(lower) + (1.0 - normal_cdf(upper));
    // The table's exterior is affine at its end slopes (`CtnTransformTable::evaluate`),
    // so the secant one support width past each end is that end's slope.
    let width = y_hi - y_lo;
    let tail_lo = (lower - grid.table.evaluate(0, y_lo - width)) / width;
    let tail_hi = (grid.table.evaluate(0, y_hi + width) - upper) / width;
    eprintln!(
        "#2600 tails: support [{y_lo:.6e}, {y_hi:.6e}] L={lower:+.6} U={upper:+.6} \
         Phi(L)+1-Phi(U)={clamped_mass:.6e} tail_slopes=({tail_lo:.6e}, {tail_hi:.6e})"
    );
    assert!(
        clamped_mass > 1.0e-3,
        "this fixture no longer exercises the defect: only {clamped_mass:.3e} of the \
         predictive mass falls outside the tabulated support, so a clamp there would be \
         invisible and the round trip below would prove nothing"
    );

    // ---- (1) the reported quantile is a quantile ---------------------------
    const LADDER_NODES: usize = 65;
    const LADDER_Z_MAX: f64 = 4.0;
    let ladder_step = 2.0 * LADDER_Z_MAX / ((LADDER_NODES - 1) as f64);
    let z_ladder: Vec<f64> = (0..LADDER_NODES)
        .map(|j| -LADDER_Z_MAX + ladder_step * (j as f64))
        .collect();
    let quantiles: Vec<f64> = z_ladder.iter().map(|&z| grid.table.invert(0, z)).collect();
    let round_trip = fixture.scores_at(&quantiles);
    let mut worst = 0.0_f64;
    let mut worst_at = 0.0_f64;
    for (j, &z) in z_ladder.iter().enumerate() {
        let gap = (round_trip[j] - z).abs();
        if gap > worst {
            worst = gap;
            worst_at = z;
        }
        if j % 8 == 0 {
            eprintln!(
                "#2600 tails: z={z:+.2} h^-1(z)={:.6e} h(h^-1(z))={:+.8} truth exp(z)={:.6e}",
                quantiles[j],
                round_trip[j],
                z.exp()
            );
        }
    }
    eprintln!(
        "#2600 tails: max|h(h^-1(z)) - z| = {worst:.6e} at z={worst_at:+.3} \
         (ladder step {ladder_step:.4})"
    );
    // The table holds the model's own polynomials, so its inverse is exact up to
    // rounding, inside the support and past it. A cubic interpolant of 257 nodes
    // was off by 1e-5 here, and the endpoint clamp by 2.03, the whole distance from
    // z = -4 to L = -1.971548.
    assert!(
        worst < 1.0e-10,
        "the reported predictive quantile is not the model's own quantile: \
         max|h(h^-1(z)) - z| = {worst:.6e} at z={worst_at:+.3}. Under the endpoint clamp every ladder node past [L, U] returned a \
         support endpoint, so this gap was the whole distance from the node to \
         L={lower:+.6} / U={upper:+.6}."
    );

    // Distinctness: a clamped ladder is CONSTANT past the support, which is how
    // the 2.3 %, 0.13 % and 0.003 % quantiles became one number.
    for j in 1..quantiles.len() {
        assert!(
            quantiles[j] > quantiles[j - 1],
            "the predictive quantile ladder is not strictly increasing at z={:+.2} -> {:+.2} \
             ({:.6e} -> {:.6e}); a flat run means the ladder saturated at a support endpoint",
            z_ladder[j - 1],
            z_ladder[j],
            quantiles[j - 1],
            quantiles[j]
        );
    }
}

#[test]
fn ctn_transform_is_c1_across_the_fitted_support_boundary_2600() {
    let fixture = fit_lognormal_ctn(1.0);
    let frame = fixture.frame(N);
    let grid = build_transformation_normal_quantile_grid(
        &fixture.model,
        frame.view(),
        &fixture.col_map,
        fixture.model.training_headers.as_ref(),
        &Array1::<f64>::zeros(N),
    )
    .expect("CTN quantile table");
    let grid_y = grid.table.knots().to_owned();
    let g = grid_y.len();
    let (y_lo, y_hi) = (grid_y[0], grid_y[g - 1]);
    let width = y_hi - y_lo;

    // ---- (2) no derivative jump at either boundary knot --------------------
    // The two secants are taken over the same short step on either side, so the
    // only thing separating their ratio from 1 is the curvature of `h` over that
    // step (second order in it) — six orders of magnitude away from the `1e-8`
    // the saturating exterior produced.
    let step = 1.0e-6 * width;
    for (name, boundary) in [("lower", y_lo), ("upper", y_hi)] {
        // Two secants of the same width, one wholly inside the fitted support
        // and one wholly outside it, straddling the boundary knot.
        let probes = vec![
            boundary - 2.0 * step,
            boundary - step,
            boundary + step,
            boundary + 2.0 * step,
        ];
        let s = fixture.scores_at(&probes);
        let (inside, outside) = if name == "lower" {
            ((s[3] - s[2]) / step, (s[1] - s[0]) / step)
        } else {
            ((s[1] - s[0]) / step, (s[3] - s[2]) / step)
        };
        eprintln!(
            "#2600 tails: {name} boundary y={boundary:.6e} h' inside={inside:.6e} \
             outside={outside:.6e} ratio={:.6e}",
            outside / inside
        );
        assert!(
            inside > 1.0e-3,
            "the {name} interior slope is already degenerate ({inside:.6e}); there is nothing \
             for the continuation to match"
        );
        assert!(
            (outside / inside - 1.0).abs() < 1.0e-3,
            "h' jumps across the {name} support boundary: inside={inside:.6e}, \
             outside={outside:.6e}. Before gam#2600's affine continuation the exterior slope \
             was the monotonicity floor 1e-8, so this ratio was ~1e-8 and the model's entire \
             tail was a numerical artefact."
        );
    }

    // ---- (3) Phi(h) is a usable CDF ----------------------------------------
    // The response at which the model's own CDF reaches 1 - 1e-6, bisected
    // inside a bracket one support width wide. With the floor the answer was
    // ~1.5e8 response units past y_hi — ten million support widths — so the
    // bracket below simply would not have contained it.
    let target = 4.753_424_308_822_899_f64; // Phi^{-1}(1 - 1e-6)
    let (mut lo, mut hi) = (y_hi, y_hi + width);
    let bracket_top = fixture.scores_at(&[hi])[0];
    eprintln!(
        "#2600 tails: h(y_hi + width) = {bracket_top:+.6} (needs >= {target:.6} for the \
         1-1e-6 quantile to sit within one support width of y_hi)"
    );
    assert!(
        bracket_top >= target,
        "the fitted model cannot reach its own 1-1e-6 quantile within one support width \
         of y_hi: h({hi:.6e}) = {bracket_top:+.6} < {target:.6}. A transformation that is \
         flat outside its knots needs O(1/eps) response units to spend its tail mass."
    );
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if fixture.scores_at(&[mid])[0] < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    eprintln!(
        "#2600 tails: 1-1e-6 quantile = {hi:.6e} = y_hi + {:.4} support widths \
         (truth exp(4.7534) = {:.6e})",
        (hi - y_hi) / width,
        target.exp()
    );
}

#[test]
fn ctn_inverse_transform_draws_have_no_atoms_at_the_support_2600() {
    let fixture = fit_lognormal_ctn(1.0);
    let n_rows = 64usize;
    let frame = fixture.frame(n_rows);
    let zero = Array1::<f64>::zeros(n_rows);
    let rows = EncodedDataset {
        values: frame.clone(),
        ..fixture.table.clone()
    };
    let spec = generative_spec_for_saved_model(&fixture.model, &rows)
        .expect("a saved CTN model exposes its inverse-transform sampler");

    let grid = build_transformation_normal_quantile_grid(
        &fixture.model,
        frame.view(),
        &fixture.col_map,
        fixture.model.training_headers.as_ref(),
        &zero,
    )
    .expect("CTN quantile table");
    let grid_y = grid.table.knots().to_owned();
    let g = grid_y.len();
    let (y_lo, y_hi) = (grid_y[0], grid_y[g - 1]);
    let latent = grid.table.latent();
    // The model's OWN statement of how much mass lies outside the tabulated
    // support, averaged over the rows drawn — this is the bar, not a constant.
    let expected_outside: f64 = (0..n_rows)
        .map(|i| normal_cdf(latent[[i, 0]]) + (1.0 - normal_cdf(latent[[i, g - 1]])))
        .sum::<f64>()
        / (n_rows as f64);

    const DRAWS: usize = 400;
    let draws = sampleobservation_seeded_replicates(&spec, 0, DRAWS, 0x2600_D7A)
        .expect("inverse-transform replicates");
    assert_eq!(draws.shape(), [DRAWS, n_rows]);
    let total = DRAWS * n_rows;
    let atoms = draws
        .iter()
        .filter(|value| **value == y_lo || **value == y_hi)
        .count();
    let outside = draws
        .iter()
        .filter(|value| **value < y_lo || **value > y_hi)
        .count();
    let observed = (outside as f64) / (total as f64);
    eprintln!(
        "#2600 tails: {DRAWS}x{n_rows} draws — {atoms} sit EXACTLY on a support endpoint, \
         {outside} land outside [{y_lo:.6e}, {y_hi:.6e}] ({observed:.5} of the sample against \
         the model's own {expected_outside:.5})"
    );
    assert_eq!(
        atoms, 0,
        "the inverse-transform sampler put {atoms}/{total} draws EXACTLY on a fitted support \
         endpoint. Those are the atoms the endpoint clamp created: a latent draw past \
         h(y_hi|x) has probability 1 - Phi(h(y_hi|x)) under the model, and returning y_hi \
         for it turns a continuous predictive law into one with two point masses."
    );
    // The sampler must spend the tail mass the model claims, not a tuned share
    // of it: four binomial standard errors around the model's own figure.
    let se = (expected_outside * (1.0 - expected_outside) / (total as f64)).sqrt();
    assert!(
        (observed - expected_outside).abs() <= 4.0 * se,
        "the fraction of draws outside the fitted support is {observed:.5}, against the \
         model's own {expected_outside:.5} +/- {:.5}",
        4.0 * se
    );
}

#[test]
fn ctn_observation_bands_are_the_models_own_quantiles_at_every_level_2600() {
    // The band a user receives, at three levels: inside the fitted support, past it, where the
    // inversion once returned its end, and past `z = 4`, where the last of the tabulated quantiles
    // stood.
    let fixture = fit_lognormal_ctn(1.0);
    let table = EncodedDataset { values: fixture.frame(1), ..fixture.table.clone() };
    let grid = build_transformation_normal_quantile_grid(
        &fixture.model,
        table.values.view(),
        &fixture.col_map,
        fixture.model.training_headers.as_ref(),
        &Array1::zeros(1),
    )
    .expect("the fitted transformation");
    // With an intercept alone the coordinates of the row are the coefficients.
    let chart = fixture.model.transformation_chart.as_ref().expect("a response chart");
    let fit = fixture.model.unified().expect("a fit");
    let covariance = fit.beta_covariance().expect("a posterior covariance");
    let predictive_level = |z: f64| {
        (0..2).fold(z, |level, _| {
            let y = grid.table.invert(0, level);
            let (basis, _) = chart.bases_at(Array1::from_vec(vec![y]).view()).expect("a basis row");
            let basis = basis.row(0);
            z * (1.0 + basis.dot(&covariance.dot(&basis))).sqrt()
        })
    };

    let mut previous: Option<(f64, f64)> = None;
    for &level in &[0.95_f64, 0.9995, 0.999_999] {
        let options = PredictOptions {
            level: Some(level),
            observation_interval: true,
            ..PredictOptions::default()
        };
        let band = predict_table(&fixture.model, &table, &options).expect("a prediction with a band");
        let limit = |name: &str| band.column(name).expect("a limit of the band")[0];
        let (lower, upper) = (limit("observation_lower"), limit("observation_upper"));
        // The band limits are posterior-predictive quantiles, the plug-in quantiles at
        // the level `z·√(1 + s²)`, so the transform the production score path reports
        // sits at or past `±Φ⁻¹((1+level)/2)`: coefficient uncertainty only widens a
        // band (SPEC rule 3).
        let z = standard_normal_quantile(0.5 * (1.0 + level)).expect("central z");
        let scores = fixture.scores_at(&[lower, upper]);
        eprintln!(
            "#2600 tails: level={level} band=[{lower:.6e}, {upper:.6e}] \
             h(band)=[{:+.6}, {:+.6}] against z=±{z:.6}",
            scores[0], scores[1]
        );
        assert!(
            lower < upper,
            "the observation band is not ordered at level {level}: [{lower}, {upper}]"
        );
        // Read off a cubic through 33 stored quantiles, a limit missed its level by up to 1e-5, and
        // by far more on a chord, which took over where the cubic could overshoot.
        for (limit, target) in [(lower, -z), (upper, z)] {
            let score = grid.table.evaluate(0, limit);
            let wider = predictive_level(target);
            assert!(wider.abs() > z, "the uncertainty of the coefficients does not widen z={target}");
            assert!(
                (score - wider).abs() <= 1.0e-9,
                "a limit at level {level} is not the quantile of its level: h = {score:+.12} for \
                 {wider:+.12}"
            );
        }
        if let Some((previous_lower, previous_upper)) = previous {
            assert!(
                lower < previous_lower && upper > previous_upper,
                "the band did not widen from the previous level: \
                 [{previous_lower:.6e}, {previous_upper:.6e}] -> [{lower:.6e}, {upper:.6e}]. \
                 Both clamps this pins showed up exactly here — as two levels reporting \
                 the same interval."
            );
        }
        previous = Some((lower, upper));
    }
}

/// What `gam predict` and Python's `predict` publish. Both ask the model which mean is its default,
/// and that used to be the plug-in; the observation band was refused with every interval.
#[test]
fn ctn_prediction_publishes_the_posterior_mean_and_the_observation_band() {
    let fixture = fit_lognormal_ctn(1.0);
    let (rows, zero) = (3, Array1::<f64>::zeros(3));
    let input = build_predict_input_for_model(
        &fixture.model,
        fixture.frame(rows).view(),
        &fixture.col_map,
        fixture.model.training_headers.as_ref(),
        &zero,
        &zero,
        false,
    )
    .expect("CTN predict input");
    let table = EncodedDataset { values: fixture.frame(rows), ..fixture.table.clone() };
    let publish = |level: Option<f64>, observation_interval: bool| {
        let options = PredictOptions { level, observation_interval, ..PredictOptions::default() };
        predict_table(&fixture.model, &table, &options)
    };
    let correction = input.auxiliary_scalar.as_ref().expect("the posterior-mean correction");
    assert!(correction.iter().all(|value| *value != 0.0), "nothing to tell apart: {correction}");

    let point = publish(None, false).expect("the point");
    let mean = point.column("mean").expect("a posterior mean");
    assert_eq!(point.column("mean_plugin"), input.offset.as_slice());
    assert_eq!(Some(mean), (&input.offset + correction).as_slice());

    let band = publish(Some(0.95), true).expect("the point with its observation band");
    assert_eq!(band.column("mean"), Some(mean), "an interval moved the point");
    let lower = band.column("observation_lower").expect("a lower limit");
    let upper = band.column("observation_upper").expect("an upper limit");
    for row in 0..rows {
        assert!(
            lower[row].is_finite() && lower[row] < mean[row] && mean[row] < upper[row],
            "row {row}: {} in [{}, {}]",
            mean[row],
            lower[row],
            upper[row]
        );
    }
    assert!(upper.iter().all(|value| value.is_finite()));
    assert_eq!(band.uncertainty_covariance, Some(InferenceCovarianceMode::Conditional));
    // The spread of the mean is not known. It is left out, not reported as zero.
    assert!(band.column("std_error").is_none() && band.column("mean_lower").is_none());

    let refusal = publish(Some(0.95), false).err().expect("no band of the mean").to_string();
    assert!(refusal.contains("no interval for the mean"), "{refusal}");
}
