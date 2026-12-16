use super::*;
use ndarray::array;

/// Build the three zero-profile-residual designs of #2723. Every response
/// lies exactly in its design's column span with no mass on a penalized
/// direction, so the profiled deviance is EXACTLY zero at every `ρ`. They
/// differ only in how the floating-point debris of `ywy − Σc²` lands — the
/// accident the old `residual > 0.0` bar was actually reading.
fn zero_residual_designs() -> Vec<(&'static str, Array2<f64>, Array2<f64>, Array2<f64>)> {
    // A: constant response on an irrational (periodic-harmonic) basis. The
    // cancellation is INEXACT and landed POSITIVE (+1.776e-15), which is the
    // only reason the old bar accepted it.
    let n = 12usize;
    let a_x = Array2::<f64>::from_shape_fn((n, 3), |(row, col)| {
        let t = 2.0 * std::f64::consts::PI * (row as f64) / (n as f64);
        match col {
            0 => 1.0,
            1 => t.sin(),
            _ => t.cos(),
        }
    });
    let a_y = Array2::<f64>::from_elem((n, 1), 0.7);
    let a_penalty = array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    // C: constant response on an exact integer basis, all mass in `null(S)`.
    // Statistically identical to A; the old bar refused it purely because the
    // integer basis put the debris on the other side and left `Σc²·u = 0`.
    let c_x = array![[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]];
    let c_y = array![[1.0], [1.0], [1.0], [1.0], [1.0]];
    let c_penalty = array![[0.0, 0.0], [0.0, 1.0]];

    // D: identically zero response. Every term is exactly `0`; refused.
    let d_x = c_x.clone();
    let d_y = Array2::<f64>::zeros((5, 1));
    let d_penalty = c_penalty.clone();

    vec![
        ("A irrational basis, constant response", a_x, a_y, a_penalty),
        ("C integer basis, all mass in null(S)", c_x, c_y, c_penalty),
        ("D identically zero response", d_x, d_y, d_penalty),
    ]
}

/// An exactly interpolated response with mass on the penalized direction
/// (`y = X·[1, 2]`) is NOT a zero profile residual: at the domain's lower
/// edge the penalized fit shrinks the slope, and `Σ c²·u(ρ_min)` is a
/// genuine positive deviance. The bar must accept it, at every response
/// scale, and the accepted amount must be the penalized part rather than
/// cancellation debris in `ywy − Σc²`.
#[test]
fn a_penalized_residual_at_the_domain_edge_is_accepted_at_every_scale_2723() {
    let x = array![[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]];
    let base_y = array![[1.0], [3.0], [5.0], [7.0], [9.0]];
    let penalty = array![[0.0, 0.0], [0.0, 1.0]];

    for scale in [1.0e-8, 1.0, 1.0e8] {
        let y = base_y.mapv(|value| value * scale);
        let prepared =
            prepare_gaussian_reml(x.view(), y.view(), penalty.view(), None, None, None)
                .unwrap_or_else(|error| panic!("scale {scale:e}: preparation failed: {error}"));
        let rho_min = prepared.cache.resolvability_rho_domain().0;
        let DispersionResidualParts {
            unpenalized_residual,
            penalized_residual,
            ..
        } = dispersion_residual_parts(
            &prepared.cache,
            prepared.unpenalized_residual.view(),
            prepared.projected_rhs_squared.view(),
            0,
            rho_min,
        );
        let ywy = prepared.ywy[0];
        let resolution = profile_residual_resolution(&prepared.cache, ywy);
        assert!(
            unpenalized_residual <= resolution,
            "scale {scale:e}: the unpenalized residual {unpenalized_residual:.6e} must be \
             unresolvable from zero (resolution {resolution:.6e}); the response interpolates"
        );
        assert!(
            penalized_residual > resolution,
            "scale {scale:e}: the penalized residual {penalized_residual:.6e} at rho_min \
             {rho_min:.6e} must be resolvably positive (resolution {resolution:.6e})"
        );
        let verdict = validate_reml_profile_residuals(
            &prepared.cache,
            prepared.ywy.view(),
            prepared.unpenalized_residual.view(),
            prepared.projected_rhs_squared.view(),
            prepared.n_effective,
            rho_min,
        );
        assert!(
            verdict.is_ok(),
            "scale {scale:e}: a genuine penalized residual {penalized_residual:.6e} (ywy \
             {ywy:.6e}) was refused: {:?}",
            verdict.err()
        );
    }
}

/// All three zero-residual designs must reach the SAME verdict, and that
/// verdict must be refusal: a profiled Gaussian likelihood has no finite
/// scale for an exactly-interpolated response, so every candidate ties at
/// `−∞` and abstention is the only defensible outcome.
#[test]
fn every_zero_residual_design_is_refused_alike() {
    let mut failures: Vec<String> = Vec::new();
    let mut verdicts: Vec<(&'static str, bool)> = Vec::new();

    for (name, x, y, penalty) in zero_residual_designs() {
        let prepared =
            prepare_gaussian_reml(x.view(), y.view(), penalty.view(), None, None, None)
                .unwrap_or_else(|error| panic!("{name}: preparation failed: {error}"));

        // Regime clause. A pass below is meaningless unless the design is
        // actually in the perfect-fit regime, so report the decomposition
        // the validator itself reads rather than trusting the construction.
        let DispersionResidualParts {
            unpenalized_residual,
            penalized_residual,
            ..
        } = dispersion_residual_parts(
            &prepared.cache,
            prepared.unpenalized_residual.view(),
            prepared.projected_rhs_squared.view(),
            0,
            prepared.cache.resolvability_rho_domain().0,
        );
        let residual = unpenalized_residual + penalized_residual;
        let ywy = prepared.ywy[0];
        let resolution = profile_residual_resolution(&prepared.cache, ywy);
        if !(residual <= f64::EPSILON.sqrt() * ywy.max(1.0)) {
            failures.push(format!(
                "{name}: REGIME — residual {residual:.6e} against ywy {ywy:.6e} is far above \
                 the cancellation scale, so this design does NOT interpolate its response and \
                 the fixture has drifted out of the regime under test"
            ));
        }

        let verdict = validate_reml_profile_residuals(
            &prepared.cache,
            prepared.ywy.view(),
            prepared.unpenalized_residual.view(),
            prepared.projected_rhs_squared.view(),
            prepared.n_effective,
            prepared.cache.resolvability_rho_domain().0,
        );
        verdicts.push((name, verdict.is_ok()));
        if verdict.is_ok() {
            failures.push(format!(
                "{name}: ACCEPTED a residual of {residual:.6e} (ywy {ywy:.6e}, resolution \
                 {resolution:.6e}) whose true value is exactly zero; the profiled dispersion \
                 it carries is pure roundoff"
            ));
        }
    }

    let accepted: Vec<&str> = verdicts
        .iter()
        .filter(|(_, ok)| *ok)
        .map(|(name, _)| *name)
        .collect();
    assert!(
        failures.is_empty(),
        "#2723: the three exactly-zero-residual designs did not agree on refusal. \
         Accepted: {accepted:?}. Details:\n  - {}",
        failures.join("\n  - ")
    );
}

/// Non-vacuity control: the same bar must ACCEPT a design with a genuine
/// residual, at both a small and a large response scale. Without this, a
/// validator that refuses everything would pass the test above.
#[test]
fn a_genuine_residual_is_accepted_at_every_scale() {
    let x = array![[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]];
    let base_y = array![[1.1], [2.9], [5.2], [6.8], [9.1]];
    let penalty = array![[0.0, 0.0], [0.0, 1.0]];

    for scale in [1.0e-6, 1.0, 1.0e6] {
        let y = base_y.mapv(|value| value * scale);
        let prepared =
            prepare_gaussian_reml(x.view(), y.view(), penalty.view(), None, None, None)
                .expect("the control design is finite and full rank");
        let DispersionResidualParts {
            unpenalized_residual,
            penalized_residual,
            ..
        } = dispersion_residual_parts(
            &prepared.cache,
            prepared.unpenalized_residual.view(),
            prepared.projected_rhs_squared.view(),
            0,
            prepared.cache.resolvability_rho_domain().0,
        );
        let residual = unpenalized_residual + penalized_residual;
        let ywy = prepared.ywy[0];
        assert!(
            residual > f64::EPSILON.sqrt() * ywy,
            "control at scale {scale:e}: residual {residual:.6e} is at cancellation scale \
             against ywy {ywy:.6e}, so this is not a genuine-residual control"
        );
        let verdict = validate_reml_profile_residuals(
            &prepared.cache,
            prepared.ywy.view(),
            prepared.unpenalized_residual.view(),
            prepared.projected_rhs_squared.view(),
            prepared.n_effective,
            prepared.cache.resolvability_rho_domain().0,
        );
        assert!(
            verdict.is_ok(),
            "control at scale {scale:e}: a genuine residual {residual:.6e} (ywy {ywy:.6e}) was \
             refused: {:?}",
            verdict.err()
        );
    }
}

/// The bar is scale-invariant by construction (it is proportional to `ywy`),
/// so rescaling a zero-residual response must not move the verdict.
#[test]
fn the_refusal_is_invariant_to_the_response_scale() {
    for (name, x, y, penalty) in zero_residual_designs() {
        for scale in [1.0e-8, 1.0, 1.0e8] {
            let scaled = y.mapv(|value| value * scale);
            let prepared = prepare_gaussian_reml(
                x.view(),
                scaled.view(),
                penalty.view(),
                None,
                None,
                None,
            )
            .unwrap_or_else(|error| panic!("{name} at {scale:e}: {error}"));
            let verdict = validate_reml_profile_residuals(
                &prepared.cache,
                prepared.ywy.view(),
                prepared.unpenalized_residual.view(),
                prepared.projected_rhs_squared.view(),
                prepared.n_effective,
                prepared.cache.resolvability_rho_domain().0,
            );
            assert!(
                verdict.is_err(),
                "{name}: rescaling the response by {scale:e} flipped the perfect-fit verdict \
                 to ACCEPTED; the bar is not scale-invariant"
            );
        }
    }
}

/// #2627: the weighted-design QR and its `Qᵀ` apply run at gam-linalg's per-call
/// degree, so the prepared cache and the rotated residual carry the same words on
/// pools of different width. faer's high-level `Qr` read the process-global degree,
/// whose default is the calling pool's width.
#[test]
fn the_prepared_residual_words_do_not_depend_on_the_pool_width_2627() {
    let n = 400usize;
    let p = 24usize;
    let x = Array2::from_shape_fn((n, p), |(row, col)| {
        ((row as f64 + 1.0) * (col as f64 + 0.5) * 0.37).sin()
    });
    let y = Array2::from_shape_fn((n, 1), |(row, _)| ((row as f64) * 0.11).cos());
    let penalty = Array2::<f64>::eye(p);
    let words = |width: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(width).build().expect("pool");
        pool.install(|| {
            let prepared =
                prepare_gaussian_reml(x.view(), y.view(), penalty.view(), None, None, None)
                    .expect("a finite full-rank design");
            let mut words: Vec<u64> =
                prepared.unpenalized_residual.iter().map(|value| value.to_bits()).collect();
            words.extend(prepared.cache.coefficient_basis.iter().map(|value| value.to_bits()));
            words
        })
    };
    let single = words(1);
    assert!(!single.is_empty());
    assert_eq!(single, words(4));
    assert_eq!(single, words(24));
}

/// #2280: the unpenalized residual must survive a design at condition `1e12`.
///
/// The response is `X·β` plus a known component `ρ·e` outside the design's column
/// space. The semi-normal route `c = coefficient_basisᵀ·XᵀWy` rounds `XᵀWy` at
/// `eps·‖X‖·‖y‖`, and the triangular solve amplifies that by the condition number.
/// So `ywy − Σc²` misses the residual by about `2·κ·eps·ywy`, far above `ρ²`. That
/// miss is asserted first, as the positive control that the fixture reaches the regime.
///
/// The rotated residual must then agree with an independent SVD residual
/// `‖y − U·Uᵀy‖²` inside the least-squares residual perturbation band. A backward
/// error `γ` on the design moves the residual by `γ·‖X‖·‖β‖` along itself and by
/// `γ·κ·‖r‖` inside the column space. The second part is orthogonal to `r`, so it
/// enters `‖r‖²` only at second order. Both residuals carry the band, so their
/// difference is allowed it twice.
#[test]
fn the_unpenalized_residual_survives_a_condition_number_of_1e12_2280() {
    let n = 40usize;
    let p = 8usize;
    // DCT-IV columns are orthonormal: the leading `p` span the design, and column `p`
    // is the residual direction, orthogonal to all of them.
    let dct = |size: usize, row: usize, col: usize| {
        (2.0 / size as f64).sqrt()
            * (std::f64::consts::PI * (row as f64 + 0.5) * (col as f64 + 0.5) / size as f64)
                .cos()
    };
    let singular: Vec<f64> =
        (0..p).map(|k| 10.0_f64.powf(-12.0 * k as f64 / (p - 1) as f64)).collect();
    // `X = U·Σ·Vᵀ` with a dense `V`, so every column carries the smallest directions.
    let x = Array2::from_shape_fn((n, p), |(row, col)| {
        (0..p).map(|k| dct(n, row, k) * singular[k] * dct(p, col, k)).sum::<f64>()
    });
    // `y = X·β + ρ·e` with `β = V·1`, so `X·β = U·Σ·1` and `‖β‖ = √p`.
    let residual_norm = 1.0e-4;
    let y = Array2::from_shape_fn((n, 1), |(row, _)| {
        (0..p).map(|k| dct(n, row, k) * singular[k]).sum::<f64>()
            + residual_norm * dct(n, row, p)
    });
    let penalty = Array2::<f64>::eye(p);
    let prepared = prepare_gaussian_reml(x.view(), y.view(), penalty.view(), None, None, None)
        .expect("the conditioned design is finite and full rank");

    let (u, sigma, _) = x.svd(true, false).expect("design SVD");
    let u = u.expect("left singular vectors");
    let basis = u.slice(s![.., 0..p]).to_owned();
    let sigma_max = sigma.iter().copied().fold(0.0_f64, f64::max);
    let sigma_min = sigma.iter().copied().fold(f64::INFINITY, f64::min);
    let condition = sigma_max / sigma_min;
    let svd_residual = (&y - &basis.dot(&basis.t().dot(&y)))
        .iter()
        .map(|value| value * value)
        .sum::<f64>();

    let weight = Array1::<f64>::ones(n);
    let semi_normal = dense_atb(
        prepared.cache.coefficient_basis.view(),
        dense_xt_diag_y(x.view(), weight.view(), y.view()).view(),
    );
    let semi_normal_residual =
        prepared.ywy[0] - semi_normal.iter().map(|value| value * value).sum::<f64>();
    let rotated_residual = prepared.unpenalized_residual[0];

    let gamma = accumulation_growth(n * p);
    let residual_scale = svd_residual.sqrt();
    let along = gamma * sigma_max * (p as f64).sqrt();
    let first_order = 2.0 * along * residual_scale;
    let second_order = (gamma * condition * residual_scale + along).powi(2);
    let band = 2.0 * (first_order + second_order);
    println!(
        "[2280-residual] condition={condition:.3e} planted={:.9e} svd={svd_residual:.9e} \
         rotated={rotated_residual:.9e} semi_normal={semi_normal_residual:.9e} band={band:.3e}",
        residual_norm * residual_norm
    );

    assert!(
        (svd_residual - residual_norm * residual_norm).abs() <= band,
        "the SVD instrument must recover the planted residual {:.9e}: got {svd_residual:.9e} \
         (band {band:.3e})",
        residual_norm * residual_norm
    );
    assert!(
        (semi_normal_residual - svd_residual).abs() > svd_residual,
        "REGIME: at condition {condition:.3e} the semi-normal residual {semi_normal_residual:.9e} \
         must miss the SVD residual {svd_residual:.9e} by more than the residual itself, or \
         this fixture does not reach the defect"
    );
    assert!(
        (rotated_residual - svd_residual).abs() <= band,
        "the rotated residual {rotated_residual:.9e} must match the SVD residual \
         {svd_residual:.9e} within the perturbation band {band:.3e} at condition \
         {condition:.3e}"
    );
}
