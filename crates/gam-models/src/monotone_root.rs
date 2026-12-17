/// A root of a strictly monotone calibration equation `F(a) = 0`.
#[derive(Clone, Copy, Debug)]
pub struct MonotoneRootSolution {
    pub root: f64,
    /// `|F′(root)|`, always positive, so it serves directly as the
    /// density-normalising calibration derivative.
    pub abs_deriv: f64,
    /// `F(root)`. Callers validate it against the scale of their equation.
    pub residual: f64,
    pub refine_iters: usize,
}

/// Solve `F(a) = 0` for a strictly monotone `F`, from
/// `eval(a) = (F(a), F′(a), F″(a))`.
///
/// `opt::find_root_monotone` does the work: warm-start Newton probes, a
/// geometric bracket, then safeguarded Halley, Newton and bisection steps that
/// keep the best point. The sign of `F′` at `a_init` tells it whether `F`
/// increases (the Bernoulli calibration) or decreases (the survival one).
/// `label` names the equation in an error.
pub fn solve_monotone_root(
    eval: impl Fn(f64) -> Result<(f64, f64, f64), String>,
    a_init: f64,
    label: &str,
    convergence_tol: f64,
    max_bracket_iters: usize,
    max_refine_iters: usize,
) -> Result<MonotoneRootSolution, String> {
    let config = opt::RootConfig::new(convergence_tol, max_bracket_iters, max_refine_iters);
    let oracle = |a: f64| eval(a).map(|(value, d1, d2)| opt::RootSample { value, d1, d2 });
    let solution = opt::find_root_monotone(oracle, a_init, &config, None)
        .map_err(|err| root_error_message(label, err))?;
    Ok(MonotoneRootSolution {
        root: solution.root,
        abs_deriv: solution.abs_deriv,
        residual: solution.value,
        refine_iters: solution.iters,
    })
}

/// What went wrong with the equation `label`. An error of the evaluation speaks
/// for itself.
fn root_error_message(label: &str, err: opt::RootError<String>) -> String {
    match err {
        opt::RootError::Eval(source) => source,
        opt::RootError::ExactRootDegenerate { at } => {
            format!("{label}: zero or non-finite derivative at exact root a={at:.6}")
        }
        opt::RootError::DegenerateDerivative { at, .. } => {
            format!("{label}: initial derivative is zero or non-finite at a={at:.6}")
        }
        opt::RootError::BracketInvalid { lo, hi } => {
            format!("{label}: invalid analytic bracket [{lo:.6}, {hi:.6}]")
        }
        opt::RootError::BracketNoStraddle { f_lo, f_hi } => format!(
            "{label}: analytic bracket does not straddle root (f_lo={f_lo:.3e}, f_hi={f_hi:.3e})"
        ),
        opt::RootError::BracketingExhausted { direction, seed } => {
            format!("{label}: failed to bracket root (searched {direction:+.0} from a={seed:.6})")
        }
        opt::RootError::ConvergedRootDegenerate { at } => {
            format!("{label}: zero or non-finite derivative at converged root a={at:.6}")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{MonotoneRootSolution, solve_monotone_root};
    use std::cell::RefCell;

    #[test]
    fn solve_monotone_root_converges_for_increasing_function() {
        let MonotoneRootSolution { root, abs_deriv, residual, .. } = solve_monotone_root(
            |a| {
                let ea = a.exp();
                Ok((ea - 2.0, ea, ea))
            },
            0.0,
            "increasing",
            1e-12,
            32,
            32,
        )
        .expect("root");

        assert!((root - std::f64::consts::LN_2).abs() < 1e-10);
        assert!((abs_deriv - 2.0).abs() < 1e-10);
        assert!(residual.abs() < 1e-12);
    }

    #[test]
    fn solve_monotone_root_accepts_halley_probe_for_decreasing_function() {
        let eval_points = RefCell::new(Vec::new());
        let MonotoneRootSolution { root, abs_deriv, residual, .. } = solve_monotone_root(
            |a| {
                eval_points.borrow_mut().push(a);
                let ea = (-a).exp();
                Ok((ea - 0.5, -ea, ea))
            },
            0.0,
            "decreasing",
            1e-12,
            32,
            32,
        )
        .expect("root");

        // The Halley step `a − 2FF′/(2F′² − FF″)` from a point the solver has
        // already evaluated. Which point it steps from is the solver's choice
        // (since opt#18 the best point, not the bracket midpoint); that it takes
        // the step for a decreasing `F` is what this pins.
        let halley_step_from = |a: f64| {
            let (f, f_a, f_aa) = ((-a).exp() - 0.5, -(-a).exp(), (-a).exp());
            a - (2.0 * f * f_a) / (2.0 * f_a * f_a - f * f_aa)
        };
        assert!((root - std::f64::consts::LN_2).abs() < 1e-10);
        assert!((abs_deriv - 0.5).abs() < 1e-10);
        assert!(residual.abs() < 1e-12);
        let points = eval_points.borrow();
        assert!(
            points.iter().enumerate().any(|(k, &probe)| {
                points[..k]
                    .iter()
                    .any(|&from| (probe - halley_step_from(from)).abs() < 1e-12)
            }),
            "no evaluation is a Halley step from an earlier one: {points:?}"
        );
    }

    #[test]
    fn solve_linear_function_reaches_exact_root() {
        // F(a) = 2a − 7, root at a = 3.5, F' = 2 everywhere.
        let MonotoneRootSolution { root, abs_deriv, residual, .. } = solve_monotone_root(
            |a| Ok((2.0 * a - 7.0, 2.0, 0.0)),
            0.0,
            "linear",
            1e-12,
            32,
            64,
        )
        .expect("root");
        assert!((root - 3.5).abs() < 1e-10, "root={root}");
        assert!((abs_deriv - 2.0).abs() < 1e-10, "abs_deriv={abs_deriv}");
        assert!(residual.abs() < 1e-12, "residual={residual}");
    }

    #[test]
    fn exact_root_at_init_returns_zero_iters() {
        // F(0) = 0 exactly, so the solver should return immediately with refine_iters=0.
        let result = solve_monotone_root(
            |a| Ok((a, 1.0, 0.0)),
            0.0,
            "exact_at_init",
            1e-12,
            32,
            32,
        )
        .expect("solution");
        assert!(result.root.abs() < 1e-12, "root={}", result.root);
        assert_eq!(result.refine_iters, 0);
    }

    #[test]
    fn errors_name_the_equation_and_the_point() {
        let degenerate =
            solve_monotone_root(|a| Ok((a - 5.0, 0.0, 0.0)), 0.0, "caldbg", 1e-12, 32, 32)
                .unwrap_err();
        assert_eq!(
            degenerate,
            "caldbg: initial derivative is zero or non-finite at a=0.000000"
        );

        let exhausted =
            solve_monotone_root(|a| Ok((a - 100.0, 1.0, 0.0)), 0.0, "caldbg", 1e-12, 0, 32)
                .unwrap_err();
        assert_eq!(
            exhausted,
            "caldbg: failed to bracket root (searched +1 from a=0.000000)"
        );

        let eval_failed = solve_monotone_root(
            |_| Err("inner calibration blew up".to_string()),
            0.0,
            "caldbg",
            1e-12,
            32,
            32,
        )
        .unwrap_err();
        assert_eq!(eval_failed, "inner calibration blew up");
    }
}
