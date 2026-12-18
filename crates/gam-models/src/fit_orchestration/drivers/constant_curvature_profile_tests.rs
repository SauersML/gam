// The criterion `V(κ, η)` of a constant-curvature smooth, `η` the log of its range: its derivatives,
// its profile over the range, and the curvature and the range it finds.
#[cfg(test)]
mod constant_curvature_profile_tests {
    use super::*;
    use gam_solve::gaussian_reml::{
        GaussianRemlMultiResult, gaussian_reml_multi_closed_form,
        gaussian_reml_multi_closed_form_backward,
    };
    use gam_terms::basis::{
        ConstantCurvatureBasisSpec, ConstantCurvatureIdentifiability, build_constant_curvature_basis,
        build_constant_curvature_basis_psi_derivatives, constant_curvature_realized_centers,
        realized_constant_curvature_length_scale,
    };
    use gam_test_support::rng::TestRng;

    /// A range of zero asks for the automatic one.
    fn spec_at(kappa: f64, length_scale: f64) -> ConstantCurvatureBasisSpec {
        ConstantCurvatureBasisSpec {
            center_strategy: CenterStrategy::FarthestPoint { num_centers: 6 },
            kappa,
            kappa_fixed: false,
            length_scale,
            length_scale_fixed: false,
            // The profile's own frame. A frozen one leaves out the frame's own derivative.
            identifiability: ConstantCurvatureIdentifiability::CenterSumToZero,
        }
    }

    /// Points in a disk of radius 0.6 and the noise of a response there.
    struct Cloud {
        points: Array2<f64>,
        noise: Array1<f64>,
        automatic_range: f64,
        /// The curvature is searched for in `±cap`.
        cap: f64,
    }

    impl Cloud {
        fn new(rows: usize, seed: u64) -> Self {
            let mut rng = TestRng::new(seed);
            let mut points = Array2::zeros((rows, 2));
            let mut noise = Array1::zeros(rows);
            for row in 0..rows {
                let (a, b) = loop {
                    let (a, b) = (2.0 * rng.unit() - 1.0, 2.0 * rng.unit() - 1.0);
                    if a * a + b * b <= 1.0 {
                        break (a, b);
                    }
                };
                points[(row, 0)] = 0.6 * a;
                points[(row, 1)] = 0.6 * b;
                noise[row] = rng.normal();
            }
            let centers = constant_curvature_realized_centers(points.view(), &spec_at(0.0, 0.0))
                .expect("centers");
            let automatic_range =
                realized_constant_curvature_length_scale(centers.view(), 0.0).expect("a range");
            let reach = points
                .outer_iter()
                .chain(centers.outer_iter())
                .fold(0.0_f64, |reach, point| reach.max(point.dot(&point)));
            Self { points, noise, automatic_range, cap: 0.5 / reach }
        }

        /// A member of the span at this curvature and at `range` times the automatic range, so that
        /// the truth is in the model there and at no other curvature, with 3 % noise.
        fn response(&self, kappa: f64, range: f64) -> Array1<f64> {
            let spec = spec_at(kappa, range * self.automatic_range);
            let basis = build_constant_curvature_basis(self.points.view(), &spec).expect("a chart");
            let design = basis.design.to_dense();
            let signal = design.dot(&Array1::from_shape_fn(design.ncols(), |j| 1.0 / (1.0 + j as f64)));
            let (mean, spread) = (signal.mean().expect("rows"), signal.std(0.0));
            assert!(spread > 0.0, "κ = {kappa}: no signal");
            (signal - mean) / spread + &self.noise * 0.03
        }

        fn profile<'a>(
            &'a self,
            y: &'a Array1<f64>,
            spec: ConstantCurvatureBasisSpec,
        ) -> ConstantCurvatureProfile<'a> {
            ConstantCurvatureProfile::new(self.points.view(), y.view(), spec).expect("a profile")
        }
    }

    /// #2747. With the range held at the automatic one the criterion was right only where the truth has
    /// that range. Elsewhere it ended at the box (±1.41), had the wrong sign (−0.35 for +1) or bent
    /// flat data (∓0.94). Over these nine cases the curvature is at most 0.19 off and the range 3 %.
    #[test]
    fn the_criterion_finds_the_planted_curvature_and_range_2747() {
        let cloud = Cloud::new(240, 0x5EED_2747_0000_0000);
        let cap = cloud.cap;
        for kappa in [-1.0, 0.0, 1.0] {
            for range in [0.5, 1.0, 2.0] {
                let y = cloud.response(kappa, range);
                let profile = cloud.profile(&y, spec_at(0.0, 0.0));
                let (_, found) = (0..=24)
                    .map(|i| cap * (f64::from(i) / 12.0 - 1.0))
                    .filter_map(|at| profile.evaluate(at).ok().map(|(value, _, _)| (value, at)))
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .expect("a value");
                let (eta, _, outcome) = profile.minimize_over_eta(found).expect("a range");
                let fitted = eta.exp() / cloud.automatic_range;
                let case = format!(
                    "κ = {kappa}, range {range}: found {found} in ±{cap}, range {fitted}, {outcome:?}"
                );
                assert!(found.abs() < 0.999 * cap, "{case}");
                assert!((found - kappa).abs() <= 0.45, "{case}");
                assert!(kappa == 0.0 || found * kappa > 0.0, "{case}");
                assert!((0.8..1.25).contains(&(fitted / range)), "{case}");
            }
        }
    }

    #[test]
    fn the_search_ends_inside_its_box_at_a_tight_tolerance() {
        let cloud = Cloud::new(240, 0x5EED_2747_0000_0008);
        let y = cloud.response(0.7, 1.0);
        let profile = cloud.profile(&y, spec_at(0.0, 0.0));
        let (options, cap) = (FitOptions { tol: 1e-10, ..FitOptions::default() }, cloud.cap);
        let optimum = solve_constant_curvature_kappa_profile(240, profile, &options, -cap, cap, 0)
            .expect("an optimum");
        assert!(optimum.kappa.abs() < cap, "{} in ±{cap}", optimum.kappa);
        assert!(optimum.length_scale.is_finite() && optimum.length_scale > 0.0);
    }

    /// `length_scale=` pins the range as `kappa=` pins the curvature. It is taken as given, and the
    /// derivatives are those of the slice: `dη̂/dκ` is zero by construction.
    #[test]
    fn a_pinned_range_is_taken_as_given() {
        let cloud = Cloud::new(240, 0x5EED_2747_0000_0002);
        let y = cloud.response(1.0, 1.0);
        let pinned = 0.37 * cloud.automatic_range;
        let spec = ConstantCurvatureBasisSpec { length_scale_fixed: true, ..spec_at(0.0, pinned) };
        let profile = cloud.profile(&y, spec);
        for kappa in [-1.0, 0.0, 0.7] {
            let (eta, jet, outcome) = profile.minimize_over_eta(kappa).expect("a value");
            assert_eq!(outcome, RangeSolveOutcome::Pinned);
            assert!((eta.exp() - pinned).abs() <= 1e-12 * pinned, "κ = {kappa}: {}", eta.exp());
            assert_eq!(profile.evaluate(kappa).expect("a jet"), jet.kappa_slice(), "κ = {kappa}");
        }
    }

    /// The fit writes the range it found into the spec, and its interval and its flatness test build
    /// their profile from that spec. A search that started at this range gave another function of κ
    /// than the one the fit had minimized, and the interval then refused the fit. The range found at
    /// the hyperbolic end of the box is far from the automatic one, and the profile must be the same
    /// to the last bit.
    #[test]
    fn the_profile_does_not_depend_on_the_range_in_its_spec_2747() {
        let cloud = Cloud::new(240, 0x5EED_2747_0000_0004);
        let y = cloud.response(-1.0, 2.0);
        let derived = cloud.profile(&y, spec_at(0.0, 0.0));
        let end = -0.9 * cloud.cap;
        let found = derived.minimize_over_eta(end).expect("a range").0.exp();
        assert!((found / cloud.automatic_range - 1.0).abs() > 0.1, "{found}");
        let carried = cloud.profile(&y, spec_at(end, found));
        for i in 0..=12 {
            let kappa = cloud.cap * (f64::from(i) / 6.0 - 1.0);
            let [derived, carried] = [&derived, &carried]
                .map(|profile| profile.evaluate(kappa).map_err(|refusal| refusal.to_string()));
            assert_eq!(derived, carried, "κ = {kappa}");
        }
    }

    /// gam#3426: the search over the range stops a little beside the minimum. The envelope alone,
    /// `V_p′ = V_κ`, is then off by `V_κη·V_η/V_ηη`, measured at 1.5e-2. On a quadratic `V` the
    /// reduction is exact from any η.
    #[test]
    fn the_profile_of_a_jet_beside_the_minimum_is_exact_on_a_quadratic_3426() {
        let (a, b, c, g, f) = (3.0_f64, 1.7, 2.5, -0.4, 0.9);
        let jet = |kappa: f64, eta: f64| ProfiledRemlPsiJet {
            value: 0.5 * (a * kappa * kappa + 2.0 * b * kappa * eta + c * eta * eta)
                + g * kappa
                + f * eta,
            gradient: [a * kappa + b * eta + g, b * kappa + c * eta + f],
            hessian: [[a, b], [b, c]],
        };
        for kappa in [-0.7, 0.0, 1.3] {
            let best = -(b * kappa + f) / c;
            let curvature = a - b * b / c;
            let exact = [jet(kappa, best).value, curvature * kappa + g - b * f / c, curvature];
            let scale = exact.iter().fold(1.0_f64, |scale, value| scale + value.abs());
            for beside in [-0.3, 0.0, 0.05, 0.8] {
                let found = jet(kappa, best + beside).eta_profiled_kappa_jet(0.01);
                for (found, exact) in [found.0, found.1, found.2].into_iter().zip(exact) {
                    let gap = (found - exact).abs();
                    assert!(gap <= 16.0 * f64::EPSILON * scale, "κ = {kappa}, {beside}: {found} {exact}");
                }
            }
        }
    }

    /// `V_p(κ) = min_η V(κ, η)` has the curvature `V_κκ − V_κη²/V_ηη`. Without the last term the fit is
    /// the same, but the certificate of its optimum is measured with it (#2458), and a search that
    /// stopped because it was already at the minimum left it out (#2747). So at some κ the
    /// differences must also tell the reduced from the unreduced curvature.
    #[test]
    fn the_derivatives_of_the_profile_are_those_of_its_values_2747() {
        let cloud = Cloud::new(200, 0x5EED_2747_0000_0005);
        let y = cloud.response(0.8, 1.7);
        let profile = cloud.profile(&y, spec_at(0.0, 0.0));
        let h = 1e-3 * cloud.cap;
        let gap = |found: f64, exact: f64| (found - exact).abs() / (1.0 + exact.abs());
        let (mut compared, mut told) = (0, 0);
        for i in 0..=8 {
            let kappa = cloud.cap * (0.2 * f64::from(i) - 0.8);
            let (_, jet, outcome) = profile.minimize_over_eta(kappa).expect("a range");
            // At a wall the profile is the slice, and on a flat stretch not `V_ηη` reduces it.
            let (RangeSolveOutcome::InteriorMinimum, Ok(plus), Ok(minus)) =
                (outcome, profile.evaluate(kappa + h), profile.evaluate(kappa - h))
            else {
                continue;
            };
            let (_, first, second) = profile.evaluate(kappa).expect("a jet");
            let slope = (plus.0 - minus.0) / (2.0 * h);
            let curvature = (plus.1 - minus.1) / (2.0 * h);
            assert!(gap(first, slope) <= 1e-4, "κ = {kappa}: slope {first} {slope}");
            assert!(gap(second, curvature) <= 1e-3, "κ = {kappa}: curvature {second} {curvature}");
            let unreduced = second + jet.hessian[0][1].powi(2) / jet.hessian[1][1];
            compared += 1;
            told += usize::from(gap(unreduced, curvature) > 1e-2);
        }
        assert!(compared >= 5 && told >= 1, "{compared} {told}");
    }

    /// On noise alone the penalty often switches the smooth off. The criterion then has no range, and
    /// `V_ηη` is rounding of either sign: at −2.7e-9 the profile was refused, and the fit with it.
    #[test]
    fn a_response_without_a_signal_has_a_profile() {
        let mut flat = 0;
        for seed in 0..8 {
            let cloud = Cloud::new(240, 0x5EED_0FF0 + seed);
            let profile = cloud.profile(&cloud.noise, spec_at(0.0, 0.0));
            let ceiling = profile.value_ceiling().expect("a ceiling");
            for i in -2..=2 {
                let kappa = 0.45 * cloud.cap * f64::from(i);
                let (_, _, outcome) = profile.minimize_over_eta(kappa).expect("a range");
                flat += usize::from(outcome == RangeSolveOutcome::Flat);
                let (value, slope, bend) = profile.evaluate(kappa).expect("a profile");
                let case = format!("seed {seed}, κ = {kappa}: {value} {slope} {bend}, {outcome:?}");
                assert!(value <= ceiling && slope.is_finite() && bend.is_finite(), "{case}");
            }
            let (options, cap) = (FitOptions::default(), cloud.cap);
            let optimum = solve_constant_curvature_kappa_profile(240, profile, &options, -cap, cap, 0)
                .expect("an optimum");
            assert!(optimum.kappa.abs() <= cap, "seed {seed}: {} in ±{cap}", optimum.kappa);
        }
        assert!(flat > 0, "the penalty switched no smooth off");
    }

    /// The design and the penalty of a smooth, or their derivatives, beside a free intercept.
    fn bordered(design: &Array2<f64>, penalty: &Array2<f64>, intercept: f64) -> [Array2<f64>; 2] {
        let (rows, width) = design.dim();
        let mut wide = Array2::from_elem((rows, width + 1), intercept);
        wide.slice_mut(s![.., 1..]).assign(design);
        let mut square = Array2::zeros((width + 1, width + 1));
        square.slice_mut(s![1.., 1..]).assign(penalty);
        [wide, square]
    }

    /// The model of the profile at one spec, built and fitted without it.
    fn model(cloud: &Cloud, spec: &ConstantCurvatureBasisSpec) -> [Array2<f64>; 2] {
        let basis = build_constant_curvature_basis(cloud.points.view(), spec).expect("a chart");
        bordered(&basis.design.to_dense(), &basis.active_penalties[0].matrix, 1.0)
    }

    fn fitted([design, penalty]: &[Array2<f64>; 2], y: &Array1<f64>) -> GaussianRemlMultiResult {
        let y = y.view().insert_axis(Axis(1));
        gaussian_reml_multi_closed_form(design.view(), y, penalty.view(), None, None).expect("a fit")
    }

    fn smooth_response(cloud: &Cloud) -> Array1<f64> {
        let at = |x: f64, y: f64| (3.0 * x).sin() + 0.5 * y * y + 0.05 * (17.0 * (x + y)).cos();
        cloud.points.outer_iter().map(|point| at(point[0], point[1])).collect()
    }

    /// The jet is the derivative of the criterion the fit reports: against central differences, the
    /// mixed one of the gradient in κ, and against the reverse mode of the solver, other code for the
    /// same gradient. A second difference of values has a floor of δ/h², so its bar is wider.
    #[test]
    fn the_jet_is_the_derivative_of_the_criterion_2458() {
        let cloud = Cloud::new(80, 0x5EED_2458);
        let y = smooth_response(&cloud);
        let jet = |kappa: f64, eta: f64| {
            let spec = spec_at(kappa, eta.exp());
            constant_curvature_psi_profile_jet(cloud.points.view(), y.view(), &spec).expect("a jet")
        };
        let h = 1e-4;
        for kappa in [-1.2, -0.4, 0.0, 0.6, 1.2] {
            for shift in [-0.5, 0.0, 0.5] {
                let eta = cloud.automatic_range.ln() + shift;
                let at = jet(kappa, eta);
                let [right, left] = [h, -h].map(|h| jet(kappa + h, eta));
                let [up, down] = [h, -h].map(|h| jet(kappa, eta + h));
                let slope = |plus: f64, minus: f64| (plus - minus) / (2.0 * h);
                let bend = |plus: f64, minus: f64| (plus - 2.0 * at.value + minus) / (h * h);
                let [[kk, kn], [nk, nn]] = at.hessian;
                let close = |name: &str, found: f64, exact: f64, bar: f64| {
                    let gap = (found - exact).abs() / (1.0 + exact.abs());
                    assert!(gap <= bar, "κ = {kappa}, η = {eta}: {name} {found} {exact}");
                };
                close("V_κ", at.gradient[0], slope(right.value, left.value), 1e-5);
                close("V_η", at.gradient[1], slope(up.value, down.value), 1e-5);
                close("V_κκ", kk, bend(right.value, left.value), 1e-3);
                close("V_κη", kn, slope(up.gradient[0], down.gradient[0]), 1e-4);
                close("V_ηη", nn, bend(up.value, down.value), 1e-3);
                close("V_ηκ", nk, kn, 1e-12);

                let spec = spec_at(kappa, eta.exp());
                let model = model(&cloud, &spec);
                let fit = fitted(&model, &y);
                close("V", at.value, fit.reml_score, 1e-9);
                let (design, response) = (model[0].view(), y.view().insert_axis(Axis(1)));
                let back = gaussian_reml_multi_closed_form_backward(
                    design, response, None, &fit, 0.0, None, None, 1.0, 0.0,
                )
                .expect("the reverse mode");
                let parts = build_constant_curvature_basis_psi_derivatives(cloud.points.view(), &spec)
                    .expect("the derivatives of the basis");
                let parts = [
                    bordered(&parts.design_kappa, &parts.penalty_kappa, 0.0),
                    bordered(&parts.design_eta, &parts.penalty_eta, 0.0),
                ];
                for (found, [design, penalty]) in at.gradient.into_iter().zip(parts) {
                    let reverse = (&back.grad_x * &design).sum() + (&back.grad_penalty * &penalty).sum();
                    close("the reverse mode", found, reverse, 1e-8);
                }
            }
        }
    }

    /// #2280: `yᵀy − bᵀβ` rounds against `yᵀy`, not against the deviance it stands for. The response is
    /// `1 + 1e-5·e` with a unit vector `e` outside the column space, so the deviance is 1e-10 at every
    /// λ. The fit resolves that. The difference misses it by more than the agreement the jet asks of
    /// itself, and a jet formed from it refused the fit.
    #[test]
    fn the_jet_reads_a_deviance_that_a_difference_of_squares_loses_2280() {
        use gam_linalg::faer_ndarray::{FaerCholesky, FaerSvd};
        let cloud = Cloud::new(80, 0x5EED_2280);
        let spec = spec_at(0.0, cloud.automatic_range);
        let model = model(&cloud, &spec);
        let [design, penalty] = &model;
        let span = design.svd(true, false).expect("an SVD").0.expect("left vectors");
        let wobble = smooth_response(&cloud);
        let outside = &wobble - &span.dot(&span.t().dot(&wobble));
        let outside = &outside / outside.dot(&outside).sqrt();
        let (rows, width) = design.dim();
        let rounding = gam_linalg::roundoff::accumulation_growth(rows * width * width);
        let size = design.iter().map(|value| value * value).sum::<f64>().sqrt();
        let leak = design.t().dot(&outside).iter().fold(0.0_f64, |leak, value| leak.max(value.abs()));
        assert!(leak <= rounding * size, "{leak:e}");

        let y = outside.mapv(|value| 1.0 + 1e-5 * value);
        let fit = fitted(&model, &y);
        let hessian = design.t().dot(design) + penalty * fit.lambda;
        let right = design.t().dot(&y);
        let beta = hessian.cholesky(faer::Side::Lower).expect("SPD").solvevec(&right);
        let difference = y.dot(&y) - right.dot(&beta);
        let degrees = rows as f64 - fit.pencil.nullity as f64;
        let missed = 0.5 * degrees * (difference / 1e-10).ln().abs();
        let agreement = 1e-7 * (1.0 + fit.reml_score.abs());
        let lost = difference <= 0.0 || missed > agreement;
        assert!(lost, "the difference is good enough here: {difference:e}");

        let jet = constant_curvature_psi_profile_jet(cloud.points.view(), y.view(), &spec).expect("a jet");
        let gap = (jet.value - fit.reml_score).abs();
        assert!(gap <= 1e-9 * (1.0 + fit.reml_score.abs()), "{} {}", jet.value, fit.reml_score);
        let mut derivatives = jet.gradient.iter().chain(jet.hessian.iter().flatten());
        assert!(derivatives.all(|value| value.is_finite()), "{:?} {:?}", jet.gradient, jet.hessian);
    }
}
