//! Wall time of the survival marginal-slope fit on the shapes whose cost has
//! regressed before. One binary, one shape per invocation:
//!
//! ```console
//! cargo build --release -p gam-models --example survival_marginal_slope_speed
//! survival_marginal_slope_speed weibull   <n> <frame>       # gam#2979
//! survival_marginal_slope_speed intercept <n> <frame>       # gam#2928
//! survival_marginal_slope_speed flex      <n> <frame>       # a score warp
//! survival_marginal_slope_speed wiggles   <n> <frame>       # gam#979: score warp, link and time wiggle
//! survival_marginal_slope_speed surface   <n> <frame> <K>   # gam#3005
//! survival_marginal_slope_speed warped    <n> <frame> <K>   # gam#932: `surface` with a score warp
//! survival_marginal_slope_speed rare      <n> <frame> <K>   # gam#3209
//! survival_marginal_slope_speed stall     <n> <frame> <centers> # gam#979
//! ```
//!
//! `<frame>` is `closed` (the Gaussian closed form), `anchored` (a finite law of
//! the score) or `auto` (the family's own choice).
//!
//! The solver's log goes to stderr with the elapsed seconds in front. Stdout
//! carries one `FIT` line (events, wall time, criterion, log-likelihood) and one `beta`
//! line per coefficient block at full precision, so two builds compare with
//! `diff`.

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_linalg::utils::splitmix64;
use gam_math::probability::{normal_cdf, standard_normal_quantile};
use gam_models::fit_orchestration::{DeclaredLatentLaw, FitConfig, FitResult, fit_from_formula};
use std::error::Error;
use std::io::Write;
use std::sync::OnceLock;
use std::time::Instant;

static START: OnceLock<Instant> = OnceLock::new();

struct ElapsedLogger;
impl log::Log for ElapsedLogger {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= log::Level::Debug
    }
    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            let elapsed = START.get_or_init(Instant::now).elapsed().as_secs_f64();
            eprintln!("{elapsed:9.3} {}", record.args());
        }
    }
    fn flush(&self) {}
}
static LOGGER: ElapsedLogger = ElapsedLogger;

fn unit(state: &mut u64) -> f64 {
    ((splitmix64(state) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn gauss(state: &mut u64) -> Result<f64, String> {
    standard_normal_quantile(unit(state))
}

/// The time at which `Φ(−(√(1+b²)·q(t) + b·z))` falls to `u` times its value at
/// entry, for the probit index `q(t) = level + trend·ln t`: a draw from the
/// family's own delayed-entry law on a standard-normal score.
fn event_time(level: f64, trend: f64, slope: f64, z: f64, entry: f64, u: f64) -> Result<f64, String> {
    let scale = (1.0 + slope * slope).sqrt();
    let entry_survival = if entry > 0.0 {
        normal_cdf(-(scale * (level + trend * entry.ln()) + slope * z))
    } else {
        1.0
    };
    let index = -standard_normal_quantile(u * entry_survival)?;
    Ok((((index - slope * z) / scale - level) / trend).exp())
}

struct Shape {
    formula: String,
    data: EncodedDataset,
    config: FitConfig,
}

fn encode(headers: &[String], rows: Vec<Vec<f64>>) -> Result<EncodedDataset, Box<dyn Error>> {
    let records = rows
        .into_iter()
        .map(|row| StringRecord::from(row.iter().map(f64::to_string).collect::<Vec<_>>()))
        .collect();
    Ok(encode_recordswith_inferred_schema(headers.to_vec(), records)?)
}

fn names(columns: &[&str]) -> Vec<String> {
    columns.iter().map(|name| name.to_string()).collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Frame {
    Closed,
    Anchored,
    Auto,
}

fn base_config(frame: Frame) -> FitConfig {
    FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        z_column: Some("z".to_string()),
        slope_formula: Some("1".to_string()),
        latent_measure: Some(
            match frame {
                Frame::Closed => "standard-normal",
                Frame::Anchored => "global-empirical",
                Frame::Auto => "auto",
            }
            .to_string(),
        ),
        ..FitConfig::default()
    }
}

/// gam#2979: a rigid slope over a monotone I-spline baseline with a learned
/// Weibull chart, delayed entry, and a skewed (standardized Gamma(4)) score.
fn weibull(n: usize, frame: Frame) -> Result<Shape, Box<dyn Error>> {
    let gamma4_quantile = |p: f64| {
        let (mut low, mut high) = (0.0_f64, 60.0_f64);
        for _ in 0..80 {
            let x = 0.5 * (low + high);
            let cdf = 1.0 - (-x).exp() * (1.0 + x + x * x / 2.0 + x * x * x / 6.0);
            if cdf < p { low = x } else { high = x }
        }
        0.5 * (low + high)
    };
    let mut state = 0x2370_2941_u64;
    let mut scores: Vec<f64> = (0..n)
        .map(|i| (gamma4_quantile((i as f64 + 0.5) / n as f64) - 4.0) / 2.0)
        .collect();
    for i in (1..n).rev() {
        scores.swap(i, (splitmix64(&mut state) % (i as u64 + 1)) as usize);
    }
    let mut rows = Vec::with_capacity(n);
    let mut exit_sum = 0.0;
    for (i, &z) in scores.iter().enumerate() {
        let sex = (i % 2) as f64;
        let entry = 20.0 + (i % 5) as f64;
        let censor = 40.0 + (i % 13) as f64;
        let time = event_time(-6.99 + 0.25 * sex, 1.706, 0.8, z, entry, unit(&mut state))?;
        let exit = time.min(censor);
        exit_sum += exit;
        rows.push(vec![entry, exit, f64::from(time <= censor), sex, z, 1.0]);
    }
    Ok(Shape {
        formula: "Surv(entry, exit, event) ~ sex".to_string(),
        data: encode(&names(&["entry", "exit", "event", "sex", "z", "weight"]), rows)?,
        config: FitConfig {
            time_num_internal_knots: 4,
            baseline_target: "weibull".to_string(),
            baseline_scale: Some(exit_sum / n as f64),
            baseline_shape: Some(1.0),
            weight_column: Some("weight".to_string()),
            ..base_config(frame)
        },
    })
}

/// gam#2928: an intercept-only index and slope, so the row kernel is the cost.
/// Both arms fit the same standard-normal scores; the anchored arm declares the
/// 41-node discretization of that law, so the two fits agree to quadrature
/// error and their times differ by the anchor's cost alone.
fn intercept(n: usize, frame: Frame) -> Result<Shape, Box<dyn Error>> {
    let raw: Vec<(f64, f64)> = (0..41)
        .map(|k| {
            let u = -5.0 + 0.25 * k as f64;
            (u, (-0.5 * u * u).exp())
        })
        .collect();
    let total: f64 = raw.iter().map(|(_, w)| w).sum();
    let sd = (raw.iter().map(|(u, w)| u * u * w).sum::<f64>() / total).sqrt();
    let nodes: Vec<f64> = raw.iter().map(|(u, _)| u / sd).collect();
    let weights: Vec<f64> = raw.iter().map(|(_, w)| w / total).collect();
    let mut state = 0x2928_0000_0001_u64;
    let mut rows = Vec::with_capacity(n);
    for _ in 0..n {
        let z = gauss(&mut state)?;
        let time = event_time(-1.15, 0.95, 1.6, z, 0.0, unit(&mut state))?;
        let censor = 0.35 + 5.0 * unit(&mut state);
        rows.push(vec![time.min(censor).clamp(1e-3, 1e3), f64::from(time <= censor), z]);
    }
    let anchored = frame == Frame::Anchored;
    let mut config = FitConfig { time_num_internal_knots: 3, ..base_config(frame) };
    if anchored {
        // The declared law fixes the latent measure by itself.
        config.latent_measure = None;
        config.declared_latent_law = Some(DeclaredLatentLaw { nodes, weights });
    }
    Ok(Shape {
        formula: "Surv(time, event) ~ 1".to_string(),
        data: encode(&names(&["time", "event", "z"]), rows)?,
        config,
    })
}

/// A score warp over an effect of the score that flattens above zero: the
/// flexible row kernel, without a time wiggle. With `wiggles` a link and a time wiggle join it, the
/// row of gam#979's survival fit at 320,000 rows.
fn flex(n: usize, frame: Frame, wiggles: bool) -> Result<Shape, Box<dyn Error>> {
    let mut state = 0x3320_0000_5EED_0001_u64;
    let mut rows = Vec::with_capacity(n);
    let mut exit_sum = 0.0;
    for _ in 0..n {
        let (x, z, noise) = (gauss(&mut state)?, gauss(&mut state)?, gauss(&mut state)?);
        let score = if z > 0.0 { 0.2 * z } else { 1.1 * z };
        let time = ((-noise + 1.15 - 0.4 * x - score) / 0.95).exp();
        let censor = 0.35 + 5.0 * unit(&mut state);
        let exit = time.min(censor).clamp(1e-3, 1e3);
        exit_sum += exit;
        rows.push(vec![exit, f64::from(time <= censor), z, x]);
    }
    let mut base = base_config(frame);
    if wiggles {
        // A time wiggle bends a parametric baseline and is the whole time structure beside it.
        base.baseline_target = "weibull".to_string();
        base.baseline_scale = Some(exit_sum / n as f64);
        base.baseline_shape = Some(1.0);
    } else {
        base.time_num_internal_knots = 3;
    }
    Ok(Shape {
        formula: if wiggles {
            "Surv(time, event) ~ x + timewiggle(internal_knots=8) + linkwiggle(internal_knots=8)"
        } else {
            "Surv(time, event) ~ x"
        }
        .to_string(),
        data: encode(&names(&["time", "event", "z", "x"]), rows)?,
        config: FitConfig {
            slope_formula: Some(
                if wiggles { "1 + linkwiggle(internal_knots=8)" } else { "1 + linkwiggle()" }.to_string(),
            ),
            frozen_score: true,
            ..base
        },
    })
}

/// The baseline level and the entry ages of a `surface` frame.
struct Cohort {
    level: f64,
    youngest: f64,
    age_range: f64,
}

/// gam#3005: about four events per hundred rows over a wide range of ages.
const COHORT: Cohort = Cohort { level: -9.6, youngest: 20.0, age_range: 45.0 };
/// gam#3209: about one event per hundred rows, everybody between 60 and 74.
const RARE_EVENTS: Cohort = Cohort { level: -10.65, youngest: 60.0, age_range: 14.0 };

/// Duchon surfaces over `pcs` coordinates on the index and on the slope, age
/// scale, delayed entry. `warped` flattens the score's effect above zero and fits a score warp:
/// flexible rows that read many coefficients, where pulling them back can show in the time.
fn surface(
    n: usize,
    frame: Frame,
    pcs: usize,
    cohort: Cohort,
    warped: bool,
) -> Result<Shape, Box<dyn Error>> {
    let mut state = 0x3005_0000_0001_u64;
    let mut headers = names(&["entry", "exit", "event", "z", "sex", "admin", "lookback"]);
    let pc_names: Vec<String> = (1..=pcs).map(|k| format!("PC{k}")).collect();
    headers.extend(pc_names.iter().cloned());
    let mut rows = Vec::with_capacity(n);
    for _ in 0..n {
        let pc = (0..pcs).map(|_| gauss(&mut state)).collect::<Result<Vec<f64>, _>>()?;
        let sex = f64::from(unit(&mut state) < 0.5);
        let admin = 2.0 + 8.0 * unit(&mut state);
        let lookback = 1.0 + 9.0 * unit(&mut state);
        let z = gauss(&mut state)?;
        let entry = cohort.youngest + cohort.age_range * unit(&mut state);
        let level = cohort.level + 0.15 * sex + 0.12 * pc[0] - 0.08 * (pc[1] * pc[1] - 1.0) + 0.01 * lookback;
        let slope = 0.30 + 0.05 * pc[0].tanh();
        let effect = if warped && z > 0.0 { 0.2 * z } else { z };
        let time = event_time(level, 2.05, slope, effect, entry, unit(&mut state))?;
        let censor = entry + admin;
        let mut row = vec![
            entry,
            time.min(censor),
            f64::from(time <= censor),
            z,
            sex,
            admin,
            lookback,
        ];
        row.extend(pc);
        rows.push(row);
    }
    let pc_list = pc_names.join(", ");
    let warp = if warped { " + linkwiggle()" } else { "" };
    Ok(Shape {
        formula: format!(
            "Surv(entry, exit, event) ~ sex + duchon({pc_list}, centers=24) + admin + lookback"
        ),
        data: encode(&headers, rows)?,
        config: FitConfig {
            slope_formula: Some(format!("1 + duchon({pc_list}, centers=20){warp}")),
            frozen_score: warped && frame == Frame::Closed,
            ..base_config(frame)
        },
    })
}

/// gam#979: event status read off a noisy score, so event times carry no
/// signal and the index surface has to be shrunk away. The draws are the
/// issue's own, bit for bit, so `600` rows with `10` centers is its fixture.
fn stall(n: usize, frame: Frame, centers: usize) -> Result<Shape, Box<dyn Error>> {
    let mut state = 0xD0E1_2345_6789_ABCD_u64;
    let uniform = |state: &mut u64| (splitmix64(state) >> 11) as f64 / (1u64 << 53) as f64;
    let normal = |state: &mut u64| {
        let radius = (-2.0 * uniform(state).max(1e-12).ln()).sqrt();
        radius * (2.0 * std::f64::consts::PI * uniform(state)).cos()
    };
    let mut rows = Vec::with_capacity(n);
    for _ in 0..n {
        let mut pc = [0.0; 3];
        for value in pc.iter_mut() {
            *value = normal(&mut state) * 0.5;
        }
        let z = normal(&mut state);
        let sex = f64::from(uniform(&mut state) < 0.5);
        let entry = 40.0 + 5.0 * uniform(&mut state);
        let exit = entry + (0.5 + 8.0 * uniform(&mut state));
        let score = 0.3 * z + 0.4 * pc[0] - 0.3 * pc[1] + 0.2 * pc[2] + 0.15 * sex
            + 0.2 * normal(&mut state);
        rows.push(vec![entry, exit, f64::from(score > 0.0), z, pc[0], pc[1], pc[2], sex]);
    }
    let smooth = format!("duchon(PC1, PC2, PC3, centers={centers}, order=1)");
    Ok(Shape {
        formula: format!("Surv(entry, exit, event) ~ {smooth} + sex"),
        data: encode(
            &names(&["entry", "exit", "event", "z", "PC1", "PC2", "PC3", "sex"]),
            rows,
        )?,
        config: FitConfig {
            slope_formula: Some(smooth),
            ..base_config(frame)
        },
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: survival_marginal_slope_speed \
                 <weibull|intercept|flex|wiggles|surface|warped|rare|stall> <n> <closed|anchored|auto> [K|centers]";
    let [shape, n, frame, rest @ ..] = args.as_slice() else {
        return Err(usage.into());
    };
    let n: usize = n.parse()?;
    let frame = match frame.as_str() {
        "closed" => Frame::Closed,
        "anchored" => Frame::Anchored,
        "auto" => Frame::Auto,
        _ => return Err(usage.into()),
    };
    let width = rest.first().map(|value| value.parse::<usize>()).transpose()?;
    let built = match (shape.as_str(), width) {
        ("weibull", None) => weibull(n, frame)?,
        ("intercept", None) => intercept(n, frame)?,
        ("flex", None) => flex(n, frame, false)?,
        ("wiggles", None) => flex(n, frame, true)?,
        ("surface", Some(pcs)) if pcs >= 2 => surface(n, frame, pcs, COHORT, false)?,
        ("warped", Some(pcs)) if pcs >= 2 => surface(n, frame, pcs, COHORT, true)?,
        ("rare", Some(pcs)) if pcs >= 2 => surface(n, frame, pcs, RARE_EVENTS, false)?,
        ("stall", Some(centers)) => stall(n, frame, centers)?,
        _ => return Err(usage.into()),
    };

    log::set_logger(&LOGGER)?;
    log::set_max_level(log::LevelFilter::Debug);
    let started = Instant::now();
    START.get_or_init(|| started);
    let outcome = fit_from_formula(&built.formula, &built.data, &built.config);
    let wall = started.elapsed().as_secs_f64();
    let event = built.data.headers.iter().position(|name| name == "event").ok_or("no event column")?;
    let label = format!("{} events={}", args.join(" "), built.data.values.column(event).sum());
    let mut out = std::io::stdout();
    match outcome {
        Ok(FitResult::SurvivalMarginalSlope(fit)) => {
            writeln!(
                out,
                "FIT {label}: wall={wall:.3} s criterion={:?} log_likelihood={:.9}",
                fit.fit.reml_score(),
                fit.fit.log_likelihood
            )?;
            for (index, block) in fit.fit.blocks.iter().enumerate() {
                let values: Vec<String> =
                    block.beta.iter().map(|value| format!("{value:.12e}")).collect();
                writeln!(out, "beta {index}: {}", values.join(" "))?;
            }
            Ok(())
        }
        Ok(_) => Err("not a survival marginal-slope fit".into()),
        Err(error) => {
            writeln!(out, "FIT {label}: wall={wall:.3} s REFUSED")?;
            Err(error.into())
        }
    }
}
