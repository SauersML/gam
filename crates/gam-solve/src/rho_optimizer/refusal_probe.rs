//! Diagnostic branch only: differences the outer objective around a refused checkpoint.

use super::*;

/// Print, at a refused checkpoint, whether the analytic gradient differentiates the value and
/// whether the analytic Hessian differentiates the gradient.
pub(crate) fn probe_refused_checkpoint(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    context: &str,
    result: &OuterResult,
) {
    let start = std::time::Instant::now();
    let x = result.rho.clone();
    let n = x.len();
    let reset = terminal_state_is_reset(obj, config);
    let (lower, upper) = outer_model_domain_bounds_template(config, n);
    let value_at = |obj: &mut dyn OuterObjective, at: &Array1<f64>| -> f64 {
        if reset {
            obj.reset();
        }
        obj.eval_cost(at).unwrap_or_else(|error| {
            let text: String = error.to_string().chars().take(330).collect();
            eprintln!("[PROBE]     refused: {text}");
            f64::NAN
        })
    };
    let v0 = value_at(obj, &x);
    let rank_of = |obj: &dyn OuterObjective| -> String {
        obj.criterion_rank().map_or_else(|| "none".to_string(), |rank| rank.to_string())
    };
    let rank0 = rank_of(obj);
    if reset {
        obj.reset();
    }
    let eval = match obj.eval_with_order(&x, OuterEvalOrder::ValueGradientHessian) {
        Ok(eval) => eval,
        Err(error) => {
            eprintln!("[PROBE] {context}: derivative evaluation failed at the checkpoint: {error}");
            return;
        }
    };
    let g = eval.gradient.clone();
    let hessian = eval.hessian.materialize_dense().ok().flatten();
    eprintln!(
        "[PROBE] {context}: n={n} V(value lane)={v0:.12e} V(derivative lane)={:.12e} difference={:.3e} reset={reset} rank={rank0}",
        eval.cost,
        eval.cost - v0
    );
    // The same point reached from the heaviest smoothing, in one jump and in ten steps. A lower
    // value means that walk carries a coefficient mode the search did not find.
    let limited = Array1::from_shape_fn(n, |k| if upper[k].is_finite() { upper[k] } else { x[k] });
    for steps in [1usize, 10] {
        let mut trail = Vec::new();
        for i in 0..=steps {
            let t = i as f64 / steps as f64;
            let at = &limited * (1.0 - t) + &x * t;
            trail.push(obj.eval_cost(&at).map_or_else(|_| "refused".to_string(), |v| format!("{v:.6e}")));
        }
        let arrived = obj.eval_cost(&x).map_or(f64::NAN, |v| v - v0);
        eprintln!("[PROBE] from the heaviest smoothing in {steps} step(s): V minus V here {arrived:.6e}; trail {}", trail.join(" "));
    }
    if reset {
        obj.reset();
    }
    // The value's own noise: the same point again, and points too close to differ by the slope.
    let shifts = [0.0, 1.0e-10, -1.0e-10, 1.0e-9, -1.0e-9, 1.0e-8, -1.0e-8];
    let noise: Vec<String> = shifts
        .iter()
        .map(|shift| {
            let at = x.mapv(|value| value + shift);
            format!("{:.2e}", value_at(obj, &at) - v0 - shift * g.sum())
        })
        .collect();
    eprintln!("[PROBE] V minus its own line at shifts 0, +-1e-10, +-1e-9, +-1e-8: {}", noise.join(" "));
    for k in 0..n {
        eprintln!(
            "[PROBE] coord {k}: theta={:.6e} box=[{:.4e}, {:.4e}] g={:.6e} Hkk={:.6e}",
            x[k],
            lower[k],
            upper[k],
            g[k],
            hessian.as_ref().map_or(f64::NAN, |h| h[[k, k]])
        );
        for h in [1.0, 1.0e-1, 1.0e-2, 1.0e-3, 1.0e-4] {
            if start.elapsed().as_secs() > 240 {
                eprintln!("[PROBE] stopped: over its time allowance");
                return;
            }
            let mut plus = x.clone();
            plus[k] += h;
            let mut minus = x.clone();
            minus[k] -= h;
            let vp = value_at(obj, &plus);
            let rank_plus = rank_of(obj);
            let vm = value_at(obj, &minus);
            let rank_minus = rank_of(obj);
            let slope = |obj: &mut dyn OuterObjective, at: &Array1<f64>| -> Array1<f64> {
                if reset {
                    obj.reset();
                }
                obj.eval_with_order(at, OuterEvalOrder::ValueAndGradient)
                    .map_or_else(|_| Array1::from_elem(n, f64::NAN), |e| e.gradient)
            };
            let (gp, gm) = (slope(obj, &plus), slope(obj, &minus));
            let column = (&gp - &gm) / (2.0 * h);
            let miss = hessian.as_ref().map_or(f64::NAN, |hess| {
                (&column - &hess.column(k)).iter().fold(0.0_f64, |a, v| a.max(v.abs()))
            });
            eprintln!(
                "[PROBE]   h={h:.0e} dV+={:.6e} dV-={:.6e} central={:.6e} g+={:.6e} g-={:.6e} dg/2h={:.6e} max|H col miss|={miss:.3e} rank+={rank_plus} rank-={rank_minus}",
                vp - v0,
                vm - v0,
                (vp - vm) / (2.0 * h),
                gp[k],
                gm[k],
                column[k]
            );
        }
    }
    // The step the search would take next: Newton on |eigenvalues|, in the box.
    if let Some(h) = hessian.as_ref()
        && let Ok((values, vectors)) =
            gam_linalg::faer_ndarray::FaerEigh::eigh(h, faer::Side::Lower)
    {
        eprintln!("[PROBE] Hessian eigenvalues {}", values.iter().map(|v| format!("{v:.3e}")).collect::<Vec<_>>().join(" "));
        let scaled = Array1::from_shape_fn(n, |j| -vectors.column(j).dot(&g) / values[j].abs().max(1.0e-300));
        let step = vectors.dot(&scaled);
        eprintln!("[PROBE] Newton step {}", step.iter().map(|v| format!("{v:.3e}")).collect::<Vec<_>>().join(" "));
        for exponent in 0..8 {
            let t = 4.0_f64.powi(-exponent);
            let mut at = &x + &(&step * t);
            for k in 0..n {
                at[k] = at[k].clamp(lower[k], upper[k]);
            }
            let d = &at - &x;
            let predicted = g.dot(&d) + 0.5 * d.dot(&h.dot(&d));
            let measured = value_at(obj, &at) - v0;
            eprintln!("[PROBE] Newton t={t:.1e} predicted={predicted:.6e} measured={measured:.6e}");
        }
    }
    let norm = g.dot(&g).sqrt();
    if norm > 0.0 {
        for exponent in 0..8 {
            let t = 10.0_f64.powi(-exponent);
            let mut at = &x - &(&g * (t / norm));
            for k in 0..n {
                at[k] = at[k].clamp(lower[k], upper[k]);
            }
            let predicted = g.dot(&(&at - &x));
            let measured = value_at(obj, &at) - v0;
            eprintln!(
                "[PROBE] steepest descent t={t:.0e} predicted={predicted:.6e} measured={measured:.6e} rank={}",
                rank_of(obj)
            );
        }
    }
    eprintln!("[PROBE] done in {:.1} s", start.elapsed().as_secs_f64());
}
