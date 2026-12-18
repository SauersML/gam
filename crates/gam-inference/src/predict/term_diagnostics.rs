//! Per-term diagnostics of a standard GAM's additive predictor, evaluated on a
//! design built at caller-supplied rows.

use gam_models::fit_orchestration::FitFailure;
use ndarray::{ArrayView1, ArrayView2, s};
use std::ops::Range;

/// Per-term variance share `cov(X_t β_t, X β) / var(X β)` for each named block.
///
/// This is a genuine variance decomposition: `var(η) = Σ_t cov(f_t, η)`, so the
/// shares over every term sum to exactly 1 (an intercept contributes a constant
/// with zero covariance). Each term's cross-covariance with every other term is
/// split symmetrically — half to each side — which is the Shapley allocation
/// for a sum of terms. The naive `var(f_t) / var(η)` drops all cross terms: for
/// `f_1 = x`, `f_2 = -0.9x` it reports shares 100 and 81 against a total of
/// 0.01·var(x). A share can exceed 1 or be negative only when terms genuinely
/// anticorrelate, which is honest rather than a bug.
pub fn term_variance_shares(
    design: ArrayView2<'_, f64>,
    beta: ArrayView1<'_, f64>,
    blocks: &[(String, Range<usize>)],
) -> Result<Vec<(String, f64)>, FitFailure> {
    let p = beta.len();
    if design.ncols() < p {
        return Err(FitFailure::invariant(format!(
            "term variance shares need a design with at least the {p} coefficient columns, got {}",
            design.ncols()
        )));
    }
    if let Some((name, block)) = blocks
        .iter()
        .find(|(_, block)| block.start > block.end || block.end > p)
    {
        return Err(FitFailure::invariant(format!(
            "term variance shares: block {block:?} of term {name:?} lies outside the {p} coefficients"
        )));
    }
    let n = design.nrows() as f64;
    let mut centered = design.slice(s![.., ..p]).dot(&beta);
    let mean = centered.sum() / n;
    centered -= mean;
    let total_var = centered.dot(&centered) / n;
    // A share is `cov(f_t, η) / var(η)`; with a constant predictor over the
    // supplied rows every share is 0/0, and reporting zeros would contradict
    // the decomposition's sum-to-one identity.
    if !(total_var.is_finite() && total_var > 0.0) {
        return Err(FitFailure::input(format!(
            "term variance shares are undefined: the additive predictor has variance \
             {total_var:e} over the {n} supplied rows; supply rows on which the predictor varies"
        )));
    }
    let share = |block: &Range<usize>| {
        let term = design.slice(s![.., block.clone()]).dot(&beta.slice(s![block.clone()]));
        term.dot(&centered) / n / total_var
    };
    Ok(blocks.iter().map(|(name, block)| (name.clone(), share(block))).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn variance_shares_split_the_cross_terms_and_sum_to_one() {
        let design = array![[1.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 2.0, 2.0]];
        let beta = array![5.0, 1.0, -0.75];
        let blocks = vec![("a".to_string(), 1..2), ("b".to_string(), 2..3)];
        let shares = term_variance_shares(design.view(), beta.view(), &blocks)
            .expect("the predictor varies over the rows");
        assert_eq!(shares, vec![("a".to_string(), 4.0), ("b".to_string(), -3.0)]);
    }

    #[test]
    fn variance_shares_reject_a_constant_predictor() {
        let design = array![[1.0, 3.0], [1.0, 3.0], [1.0, 3.0]];
        let beta = array![1.0, 2.0];
        let blocks = vec![("x".to_string(), 1..2)];
        let err = term_variance_shares(design.view(), beta.view(), &blocks)
            .expect_err("0/0 shares must not be reported as zero")
            .to_string();
        assert!(err.contains("undefined"), "{err}");
    }
}
