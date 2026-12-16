use super::*;

/// The score of a design whose columns span twelve orders of size, against the sum it stands for.
///
/// The columns are orthogonal without rounding, a Hadamard matrix times powers of two, and the
/// penalty is the identity. So every term of the score has a closed form in the columns' lengths,
/// and the score may differ from it by its stated error only.
#[test]
fn the_score_is_within_its_stated_error_when_the_columns_span_many_orders() {
    let (n, p) = (16_usize, 14_usize);
    let entry = |i: usize, j: usize| if (i & j).count_ones() % 2 == 0 { 0.25 } else { -0.25 };
    let length = |j: usize| 0.125_f64.powi(j as i32);
    let share = |j: usize| [3.0, -2.0, 1.5, 0.8, 0.4, -0.3][j.min(5)];
    let x = Array2::from_shape_fn((n, p), |(i, j)| entry(i, j) * length(j));
    let y = Array2::from_shape_fn((n, 1), |(i, _)| (0..n).map(|j| share(j) * entry(i, j)).sum());
    let fit = gaussian_reml_multi_closed_form(
        x.view(), y.view(), Array2::<f64>::eye(p).view(), None, None,
    )
    .expect("an identified design");
    let (mut logdet, mut deviance) = (0.0, 0.0);
    for j in 0..n {
        let kept = if j < p { length(j) * length(j) } else { 0.0 };
        deviance += share(j) * share(j) * fit.lambda / (kept + fit.lambda);
        if j < p {
            logdet += (kept / fit.lambda).ln_1p();
        }
    }
    let nu = n as f64;
    let score = 0.5 * logdet
        + 0.5 * nu * (1.0 + (2.0 * std::f64::consts::PI * deviance / nu).ln());
    let stated = fit.reml_score_roundoff.expect("the closed form states its error");
    let gap = (fit.reml_score - score).abs();
    eprintln!("score off by {gap:.1e}, stated {stated:.1e}, lambda {:.1e}", fit.lambda);
    assert!(gap <= stated, "the score is off by {gap:e} and states {stated:e}");
    assert!(stated < 1e-3, "a bound of {stated:e} says nothing about this score");
}
