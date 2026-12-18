//! A coefficient or shape constraint holds in the standard, Gaussian and dispersion fits.
//! Every other family used to accept the term and fit it as if it were free; each now names it.

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_problem::BlockRole;
use gam_math::probability::signed_probit_logcdf_and_mills_ratio;
use gam_models::fit_orchestration::{
    FitConfig, FitRequest, FitResult, StandardFitResult, fit_from_formula, fit_model, materialize,
};
use gam_models::inference::formula_validation::validate_formula;
use gam_models::multinomial::MultinomialFitRequest;
use gam_models::survival::lognormal_kernel::{FrailtyScale, FrailtySpec, HazardLoading};
use gam_test_support::rng::TestRng;
use ndarray::Array1;

const N: usize = 120;

fn encoded(names: &[&str], rows: Vec<Vec<String>>) -> EncodedDataset {
    let names = names.iter().map(|name| name.to_string()).collect();
    let rows = rows.into_iter().map(StringRecord::from).collect();
    encode_recordswith_inferred_schema(names, rows).expect("a table")
}

fn two_columns(rows: impl Iterator<Item = [f64; 2]>) -> EncodedDataset {
    encoded(&["x", "y"], rows.map(|row| row.map(|value| value.to_string()).to_vec()).collect())
}

fn column(data: &EncodedDataset, name: &str) -> Array1<f64> {
    let at = data.headers.iter().position(|header| header == name).expect("the column");
    data.values.column(at).to_owned()
}

/// `y` falls with slope one in `x`, so a nonnegative slope has to end near zero.
fn table() -> EncodedDataset {
    let mut rng = TestRng::new(0xF83);
    let mut unit = move || rng.unit();
    let rows = (0..N)
        .map(|row| {
            let x = unit();
            // An exactly standardized score: plus and minus one in equal numbers.
            let z = if row % 2 == 0 { 1.0 } else { -1.0 };
            let y = -x + 0.2 * (unit() - 0.5);
            let binary = u8::from(unit() < 0.3 + 0.4 * x);
            let event = u8::from(unit() < 0.7);
            let class = ["a", "b", "c"][(3.0 * unit()) as usize];
            let time = 1.0 + 9.0 * unit();
            let numbers = [x, z, y, f64::from(binary), y.exp(), time, f64::from(event)];
            let mut fields = numbers.map(|value| format!("{value:.17e}")).to_vec();
            fields.push(class.to_string());
            fields
        })
        .collect();
    encoded(&["x", "z", "y", "binary", "positive", "time", "event", "class"], rows)
}

fn family(name: &str) -> FitConfig {
    FitConfig {
        family: Some(name.to_string()),
        ..FitConfig::default()
    }
}

fn survival(likelihood: &str) -> FitConfig {
    // A location-scale fit with a constant scale has no baseline to choose.
    let baseline = if likelihood == "location-scale" { "linear" } else { "weibull" };
    FitConfig {
        survival_likelihood: Some(likelihood.to_string()),
        baseline_target: baseline.to_string(),
        ..FitConfig::default()
    }
}

fn latent(likelihood: &str) -> FitConfig {
    FitConfig {
        frailty: FrailtySpec::HazardMultiplier {
            scale: FrailtyScale::Fixed { sigma: 0.5 },
            loading: HazardLoading::Full,
        },
        ..survival(likelihood)
    }
}

fn with_noise(config: FitConfig, noise: &str) -> FitConfig {
    FitConfig {
        noise_formula: Some(noise.to_string()),
        ..config
    }
}

fn marginal_slope(config: FitConfig) -> FitConfig {
    FitConfig {
        z_column: Some("z".to_string()),
        slope_formula: Some("1".to_string()),
        ..config
    }
}

fn assert_refused(data: &EncodedDataset, formula: &str, config: &FitConfig) {
    let Err(error) = fit_from_formula(formula, data, config) else {
        panic!("{formula} was fitted without its constraint");
    };
    let error = error.to_string();
    assert!(error.contains("does not support constrained terms"), "{formula}: {error}");
}

#[test]
fn the_standard_fit_enforces_the_constraint() {
    let fit = standard(&table(), "y ~ nonnegative(x)", "gaussian").fit;
    // The coefficient is the mean of the posterior cut off at zero, so it lies just
    // above the bound: about 0.09^2 for a standard error of 0.09 and a free slope of -1.
    let slope = fit.beta[1];
    assert!((0.0..0.05).contains(&slope), "slope {slope:e} of a falling response");
}

/// `bounded()` has a fit of its own. What it reports is the deviance and the log-density of the
/// response at the fitted means, as every other fit does, so that `AIC` compares the two.
#[test]
fn a_bounded_fit_reports_its_deviance_and_its_log_density() {
    let data = table();
    let x = column(&data, "x");
    for (name, response) in [("gaussian", "y"), ("gamma", "positive"), ("binomial", "binary")] {
        let formula = format!("{response} ~ bounded(x, min=-3, max=4)");
        let fit = standard(&data, &formula, name).fit;
        let phi = fit.standard_deviation.powi(2);
        let (mut deviance, mut log_likelihood) = (0.0, 0.0);
        for (x, y) in x.iter().zip(column(&data, response)) {
            let eta = fit.beta[0] + fit.beta[1] * x;
            let (unit_deviance, log_density) = match name {
                "gaussian" => {
                    let square = (y - eta).powi(2);
                    (square, -0.5 * (2.0 * std::f64::consts::PI * phi).ln() - 0.5 * square / phi)
                }
                "gamma" => {
                    let (ratio, shape) = (y / eta.exp(), 1.0 / phi);
                    let log_density =
                        shape * (shape * ratio).ln() - shape * ratio - y.ln() - libm::lgamma(shape);
                    (2.0 * (ratio - 1.0 - ratio.ln()), log_density)
                }
                _ => {
                    let log_density = -(if y == 1.0 { -eta } else { eta }).exp().ln_1p();
                    (-2.0 * log_density, log_density)
                }
            };
            deviance += unit_deviance;
            log_likelihood += log_density;
        }
        let close = |got: f64, want: f64, what: &str| {
            assert!((got - want).abs() <= 1e-8 * want.abs(), "{name}: {what} {got} against {want}");
        };
        close(fit.deviance, deviance, "deviance");
        close(fit.log_likelihood, log_likelihood, "log-likelihood");
    }
}

fn standard(data: &EncodedDataset, formula: &str, name: &str) -> StandardFitResult {
    match fit_from_formula(formula, data, &family(name)) {
        Ok(FitResult::Standard(fit)) => fit,
        Ok(_) => panic!("{formula}: expected a standard fit"),
        Err(error) => panic!("{formula}: {error}"),
    }
}

/// A slope that the data pull across its bound, beside a coefficient in an interval. The posterior
/// of the slope is a normal one cut off at zero, whose mean and variance have a closed form in the
/// centre and the curvature that the fit saves.
#[test]
fn a_constraint_holds_beside_a_bounded_coefficient() {
    let data = table();
    for (response, name, sign) in
        [("y", "gaussian", 1.0), ("positive", "gamma", 1.0), ("binary", "binomial", -1.0)]
    {
        let held = if sign > 0.0 { "nonnegative(x)" } else { "nonpositive(x)" };
        let formula = format!("{response} ~ {held} + bounded(z, min=-1, max=1)");
        let fit = standard(&data, &formula, name).fit;
        assert!(-1.0 < fit.beta[2] && fit.beta[2] < 1.0, "{formula}: {}", fit.beta);
        let geometry = fit.geometry.as_ref().expect("the curvature");
        let law = geometry.constrained_posterior.as_ref().expect("the posterior cut off at zero");
        assert!(law.mode[1].abs() < 1e-8, "{formula}: the mode {} is not on the bound", law.mode);

        let h = geometry.penalized_hessian.as_array();
        let minor = |i: usize, j: usize| {
            let rows = [(i + 1) % 3, (i + 2) % 3];
            let columns = [(j + 1) % 3, (j + 2) % 3];
            h[[rows[0], columns[0]]] * h[[rows[1], columns[1]]]
                - h[[rows[0], columns[1]]] * h[[rows[1], columns[0]]]
        };
        let determinant: f64 = (0..3).map(|j| h[[1, j]] * minor(1, j)).sum();
        let scale = fit.coefficient_covariance_scale().expect("the scale");
        let error = (scale * minor(1, 1) / determinant).sqrt();
        let centre = law.unconstrained_center().expect("the centre")[1];
        let reach = sign * centre / error;
        assert!(reach < 0.0, "{formula}: the free slope {centre} satisfies the constraint");
        let (_, pull) = signed_probit_logcdf_and_mills_ratio(reach);
        let mean = centre + sign * error * pull;
        let variance = error * error * (1.0 - reach * pull - pull * pull);
        let covariance = fit.beta_covariance().expect("the covariance");
        for (what, got, want) in
            [("mean", fit.beta[1], mean), ("variance", covariance[[1, 1]], variance)]
        {
            assert!((got / want - 1.0).abs() < 1e-5, "{formula}: {what} {got:e}, not {want:e}");
        }
    }
}

/// A bound out of reach changes nothing, and one that zero does not satisfy is one like any other.
/// The dispersion is then that of the residuals at the bound, ten times those of the free fit.
#[test]
fn the_place_of_a_bound_beside_a_bounded_coefficient() {
    let data = table();
    let fit = |limits: &str| {
        let formula =
            format!("y ~ linear(x{limits}, double_penalty=false) + bounded(z, min=-1, max=1)");
        standard(&data, &formula, "gaussian").fit
    };
    let (free, far) = (fit(""), fit(", min=-50"));
    let apart = (&free.beta - &far.beta).iter().fold(0.0_f64, |most, gap| most.max(gap.abs()));
    assert!(apart < 1e-6, "{} without a bound, {} with a far one", free.beta, far.beta);
    let ratio = far.standard_deviation / free.standard_deviation;
    assert!((ratio - 1.0).abs() < 1e-6, "the far bound moves the noise by {ratio}");

    let held = fit(", min=2");
    assert!((2.0..2.1).contains(&held.beta[1]), "the slope {} under min=2", held.beta[1]);
    let rest = column(&data, "y") - column(&data, "x") * 2.0;
    let spread = rest.std(1.0);
    let ratio = held.standard_deviation / spread;
    assert!((ratio - 1.0).abs() < 0.05, "noise {} of {spread}", held.standard_deviation);
}

/// The strength of a smooth and the dispersion are chosen together beside the constraint, and the
/// smooth of a covariate without an effect takes nothing from the noise.
#[test]
fn a_smooth_beside_a_constraint_and_a_bounded_coefficient() {
    let data = table();
    let plain = "y ~ nonnegative(x) + bounded(z, min=-1, max=1)";
    let [plain, smooth] = [plain.to_string(), format!("{plain} + s(time)")]
        .map(|formula| standard(&data, &formula, "gaussian").fit);
    assert!((0.0..0.05).contains(&smooth.beta[1]), "slope {:e}", smooth.beta[1]);
    let ratio = smooth.standard_deviation / plain.standard_deviation;
    assert!((ratio - 1.0).abs() < 0.1, "the smooth changes the noise by {ratio}");
}

/// A shape is a set of constraints too. The response falls, so a rising curve ends up flat.
#[test]
fn a_shape_holds_beside_a_bounded_coefficient() {
    let data = table();
    let formula = "y ~ s(x, shape=monotone_increasing) + bounded(z, min=-1, max=1)";
    let result = standard(&data, formula, "gaussian");
    let beta = &result.fit.beta;
    let curve = result.design.design.to_dense().dot(beta) - column(&data, "z") * beta[1];
    let x = column(&data, "x");
    let mut order: Vec<usize> = (0..N).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    for pair in order.windows(2) {
        let step = curve[pair[1]] - curve[pair[0]];
        assert!(step >= -1e-6, "the curve falls by {:.2e} at x = {}", -step, x[pair[1]]);
    }
    let rise = curve[order[N - 1]] - curve[order[0]];
    assert!(rise < 0.2, "a flat curve rises by {rise}");
}

/// Without noise the posterior is the mode alone, and the slope of a constant is the bound itself.
#[test]
fn a_constant_response_beside_a_bounded_coefficient_has_the_slope_zero() {
    let row = |x: i32| [x, 7 * x % 40, 2].map(|value| value.to_string()).to_vec();
    let data = encoded(&["x", "z", "y"], (0..40).map(row).collect());
    let formula = "y ~ nonnegative(x) + bounded(z, min=-1, max=1)";
    let fit = standard(&data, formula, "gaussian").fit;
    assert!((0.0..1e-6).contains(&fit.beta[1]), "the slope {:e} of a constant", fit.beta[1]);
}

/// A constant response leaves no dispersion, and without one there is no density to report.
#[test]
fn a_bounded_fit_of_a_constant_response_reports_no_density() {
    let data = two_columns((0..40).map(|x| [f64::from(x), 2.0]));
    let fit = standard(&data, "y ~ bounded(x, min=-1, max=1)", "gaussian").fit;
    let at_the_boundary = fit.standard_deviation == 0.0;
    assert_eq!(fit.reported_log_likelihood().is_none(), at_the_boundary);
    assert!(fit.deviance < 1e-20, "deviance {:e} of a constant response", fit.deviance);
}

#[test]
fn a_family_that_reads_no_constraint_refuses_the_term() {
    let data = table();
    let models = [
        ("binary", with_noise(family("binomial"), "1")),
        ("y", family("transformation-normal")),
        ("binary", marginal_slope(family("bernoulli-marginal-slope"))),
        ("Surv(time, event)", survival("transformation")),
        ("Surv(time, event)", survival("weibull")),
        ("Surv(time, event)", survival("location-scale")),
        ("Surv(time, event)", latent("latent")),
        ("Surv(time, event)", latent("latent-binary")),
        ("Surv(time, event)", marginal_slope(survival("marginal-slope"))),
    ];
    for (response, config) in models {
        for term in [
            "nonnegative(x)",
            "linear(x, min=0, max=1)",
            "bounded(x, min=0, max=1)",
            "s(x, shape=monotone_increasing)",
        ] {
            assert_refused(&data, &format!("{response} ~ {term}"), &config);
        }
    }
    for (response, name) in [("y", "gaussian"), ("positive", "gamma")] {
        let bounded = format!("{response} ~ bounded(x, min=0, max=1)");
        let error = fit_from_formula(&bounded, &data, &with_noise(family(name), "1"))
            .err()
            .expect("the interval was not read")
            .to_string();
        assert!(error.contains("a location-scale fit does not support bounded()"), "{error}");
    }
    for link in ["linkwiggle(internal_knots=3)", "link(type=flexible(logit))"] {
        assert_refused(
            &data,
            &format!("binary ~ nonnegative(x) + z + {link}"),
            &family("binomial"),
        );
    }
}

/// The coefficients of the block that plays `role` in a location-scale fit.
fn coefficients(
    data: &EncodedDataset,
    formula: &str,
    config: &FitConfig,
    role: BlockRole,
) -> Vec<f64> {
    let fit = match fit_from_formula(formula, data, config) {
        Ok(FitResult::GaussianLocationScale(fit)) => fit.fit.fit,
        Ok(FitResult::DispersionLocationScale(fit)) => fit.fit.fit,
        Ok(FitResult::ExpectileLocationScale(fit)) => fit.location_scale.fit.fit,
        Ok(_) => panic!("{formula}: expected a location-scale fit"),
        Err(error) => panic!("{formula}: {error}"),
    };
    fit.block_by_role(role).expect("the block").beta.to_vec()
}

#[test]
fn a_location_scale_fit_holds_the_bound() {
    let data = table();
    // Free, both slopes are near -1. In a gamma fit the mean of `positive` falls the same way.
    for (response, name) in [("y", "gaussian"), ("positive", "gamma")] {
        let config = with_noise(family(name), "1");
        let formula = format!("{response} ~ nonnegative(x)");
        let slope = coefficients(&data, &formula, &config, BlockRole::Location)[1];
        assert!((0.0..0.05).contains(&slope), "{name}: slope {slope:e} of a falling mean");
    }
}

/// The curves of several levels are `μ(x) + c·σ(x)`, so what holds for `μ` holds for them only
/// while `σ` is constant. One level has no `σ`.
#[test]
fn every_expectile_curve_holds_the_bound_or_the_fit_is_refused() {
    let data = table();
    let expectiles =
        |levels: &[f64]| FitConfig { expectile_tau: Some(levels.to_vec()), ..family("expectile") };
    let levels = expectiles(&[0.2, 0.8]);
    for term in ["nonnegative(x)", "linear(x, min=0, max=1)", "s(x, shape=monotone_increasing)"] {
        let formula = format!("y ~ {term}");
        assert_refused(&data, &formula, &levels);
        let error = validate_formula(&formula, &data, &levels).err().expect("no refusal");
        let error = error.to_string();
        assert!(error.contains("does not support constrained terms"), "{formula}: {error}");
    }
    let formula = "y ~ nonnegative(x)";
    let together = coefficients(&data, formula, &with_noise(levels, "1"), BlockRole::Location)[1];
    let Ok(FitResult::Standard(one)) = fit_from_formula(formula, &data, &expectiles(&[0.2])) else {
        panic!("one level is a standard fit");
    };
    for (what, slope) in [("two levels", together), ("one level", one.fit.beta[1])] {
        assert!((0.0..0.05).contains(&slope), "{what}: slope {slope:e} of a falling response");
    }
}

#[test]
fn a_bound_is_in_the_units_of_the_response() {
    // Slope 50 on a response with a spread of about 15; the fit runs on `y / spread`.
    let mut rng = TestRng::new(0xF86);
    let data = two_columns((0..200).map(|row| {
        let x = f64::from(row) / 199.0;
        [x, 50.0 * x + 4.0 * (rng.unit() - 0.5)]
    }));
    let config = with_noise(family("gaussian"), "1");
    let slope = |formula: &str| coefficients(&data, formula, &config, BlockRole::Location)[1];
    let free = slope("y ~ linear(x, double_penalty=false)");
    let wide = slope("y ~ linear(x, min=-100, max=100, double_penalty=false)");
    assert!((free - 50.0).abs() < 1.0 && (wide - free).abs() < 1e-3, "free {free}, wide {wide}");
    let held = slope("y ~ linear(x, max=45, double_penalty=false)");
    assert!((44.0..=45.0).contains(&held), "held at 45: {held}");
}

#[test]
fn a_bound_in_the_noise_formula_holds() {
    // The spread doubles from the left end to the right: a log slope of ln 2.
    let mut rng = TestRng::new(0xF84);
    let data = two_columns((0..600).map(|row| {
        let x = f64::from(row) / 599.0;
        [x, x + 0.2 * (1.0 + x) * (rng.unit() + rng.unit() + rng.unit() - 1.5)]
    }));
    let slope = |noise: &str| {
        let config = with_noise(family("gaussian"), noise);
        coefficients(&data, "y ~ x", &config, BlockRole::Scale)[1]
    };
    assert!(slope("x") > 0.4, "the free slope is {}", slope("x"));
    let held = slope("nonpositive(x)");
    assert!((-0.1..=0.0).contains(&held), "a nonpositive slope at {held:e}");
}

#[test]
fn a_shape_holds_beside_a_noise_formula() {
    // The mean rises to x = 1/2 and falls again, so the shape binds on the right half.
    let n = 400;
    let mean = |i: usize| (std::f64::consts::PI * i as f64 / (n - 1) as f64).sin();
    let mut rng = TestRng::new(0xF85);
    let data = two_columns((0..n).map(|i| {
        let x = i as f64 / (n - 1) as f64;
        [x, mean(i) + 0.1 * (1.0 + x) * (rng.unit() + rng.unit() + rng.unit() - 1.5)]
    }));
    let formula = "y ~ s(x, k=12, shape=monotone_increasing)";
    let FitResult::GaussianLocationScale(fit) =
        fit_from_formula(formula, &data, &with_noise(family("gaussian"), "x")).expect("the fit")
    else {
        panic!("a noise formula makes a location-scale fit");
    };
    let block = fit.fit.fit.block_by_role(BlockRole::Location).expect("the mean's block");
    let curve = fit.fit.mean_design.design.to_dense().dot(&block.beta).to_vec();
    for (i, step) in curve.windows(2).enumerate() {
        let fall = step[0] - step[1];
        assert!(fall <= 1e-6, "the mean falls by {fall:.2e} at row {i}");
    }
    let gap = (0..n / 4).map(|i| (curve[i] - mean(i)).abs()).fold(0.0, f64::max);
    assert!(gap < 0.15, "the rising part is off by {gap:.3}");
    assert!(curve[n - 1] > 0.4, "the plateau is at {:.3}", curve[n - 1]);
}

#[test]
fn a_request_built_by_hand_is_refused_too() {
    let data = table();
    let config = marginal_slope(family("bernoulli-marginal-slope"));
    let model = materialize("binary ~ x", &data, &config).expect("a free slope");
    let FitRequest::BernoulliMarginalSlope(mut request) = model.request else {
        panic!("expected a marginal-slope request");
    };
    request.spec.marginalspec.linear_terms[0].coefficient_min = Some(0.0);
    let error = fit_model(FitRequest::BernoulliMarginalSlope(request))
        .err()
        .expect("the slope was fitted without its bound")
        .to_string();
    assert!(error.contains("does not support constrained terms"), "{error}");
}

#[test]
fn a_multinomial_fit_refuses_the_term() {
    let (data, config) = (table(), FitConfig::default());
    let request = MultinomialFitRequest::new(&data, "class ~ nonnegative(x)", &config);
    let error = gam_models::multinomial::fit_penalized_multinomial_formula(&request)
        .err()
        .expect("the term was fitted without its constraint")
        .to_string();
    assert!(error.contains("a multinomial fit does not support constrained terms"), "{error}");
}
