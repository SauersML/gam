use super::*;

/// `(d, p, s)`. `b` is an integer in some and half of an odd number in others, the last two are
/// singular at the origin (`b = 0` and `−2`), and `(16, 1, 9)` is one that a fit used.
const SHAPES: [(usize, usize, usize); 13] = [
    (6, 1, 3),
    (6, 2, 2),
    (5, 1, 3),
    (5, 2, 2),
    (3, 1, 2),
    (4, 1, 3),
    (16, 1, 9),
    (10, 2, 5),
    (9, 3, 4),
    (3, 1, 1),
    (3, 1, 9),
    (10, 1, 4),
    (16, 2, 4),
];

fn profiles() -> impl Iterator<Item = &'static DuchonRadialProfile> {
    SHAPES.iter().map(|&(d, p, s)| duchon_radial_profile(p, s, d).expect("a profile"))
}

/// The profiles that have a value at the origin, with it.
fn finite_profiles() -> impl Iterator<Item = (&'static DuchonRadialProfile, f64)> {
    profiles().filter_map(|profile| Some((profile, profile.origin_value().ok()?)))
}

fn assert_within(profile: &DuchonRadialProfile, what: &str, found: f64, expected: f64, bar: f64) {
    let ProfileShape { d, p, s, .. } = profile.shape;
    assert!(
        (found - expected).abs() <= bar,
        "{what} for d = {d}, p = {p}, s = {s}: {found:.16e}, not {expected:.16e} (bar {bar:.1e})"
    );
}

#[test]
fn every_channel_is_its_integral_within_the_stated_resolution() {
    let (low, high) = (rho_derivative_floor().ln(), rho_ceiling().ln());
    for profile in profiles() {
        for i in 0..40 {
            let rho = (low + (f64::from(i) + 0.37) / 40.0 * (high - low)).exp();
            let expected = profile.shape.reference(rho, CHANNELS).expect("the integral");
            for m in 0..CHANNELS {
                let (found, bar) = (profile.derivative(m, rho), profile.resolution(m, rho));
                assert_within(profile, &format!("G^({m})({rho:e})"), found, expected[m], bar);
            }
        }
        let floor = rho_value_floor(profile.shape.d, profile.shape.p);
        for rho in [2.0e-9, 1.0e-8, 3.0e-8, 2.0e-7].into_iter().filter(|&rho| rho > floor) {
            let expected = profile.shape.reference(rho, 1).expect("the integral")[0];
            let (found, bar) = (profile.value(rho), profile.resolution(0, rho));
            assert_within(profile, &format!("G({rho:e})"), found, expected, bar);
        }
    }
}

/// The table goes over into the closed form, and the value without it is right on both sides of
/// the place where its series ends (#2735).
#[test]
fn the_profile_starts_at_its_value_at_the_origin() {
    for (profile, at_origin) in finite_profiles() {
        let rounding = 8.0 * f64::EPSILON * at_origin;
        let floor = rho_value_floor(profile.shape.d, profile.shape.p);
        assert_eq!(profile.value(0.5 * floor), at_origin);
        let bar = profile.resolution(0, 1.5 * floor) + rounding;
        assert_within(profile, "G near 0", profile.value(1.5 * floor), at_origin, bar);
        for rho in [0.05, 0.3, 1.0, SERIES_CROSSOVER_Z, 1.5 * SERIES_CROSSOVER_Z] {
            let value = profile.shape.reference(rho, 1).expect("the integral")[0];
            let bar = profile.resolution(0, rho) + REFERENCE_RTOL * value.abs() + rounding;
            let found = profile.origin_reduced_value(rho);
            assert_within(profile, &format!("G({rho}) - G(0)"), found, value - at_origin, bar);
        }
    }
}

/// Far away the kernel is `2^{d−2p} Γ(s−b) Γ(s) ρ^{−(d−2p)}`, because
/// `∫₀^∞ t^{μ−1} K_b(t) dt = 2^{μ−2} Γ((μ−b)/2) Γ((μ+b)/2)`. For `p = 1` the rest falls
/// exponentially.
#[test]
fn the_kernel_falls_like_the_polyharmonic_one() {
    for profile in profiles().filter(|profile| profile.shape.p == 1) {
        let ProfileShape { d, p, s, b, .. } = profile.shape;
        let power = d as i32 - 2 * p as i32;
        let constant = 2.0_f64.powi(power) * gamma_lanczos(s as f64 - b) * gamma_lanczos(s as f64);
        for rho in [1.0e3_f64, 1.0e5, 1.0e9] {
            let expected = constant * rho.powi(-power);
            let what = format!("G({rho:e})");
            assert_within(profile, &what, profile.value(rho), expected, 1e-12 * expected);
        }
    }
}

/// `(d, p, s, ρ, [G, G′, G″, G‴, G⁗])` by `scipy.integrate.quad` with the terms of the derivatives
/// written separately, to a relative error of 1e-12 in each.
#[rustfmt::skip]
const QUADPACK: [(usize, usize, usize, f64, [f64; CHANNELS]); 27] = [
    (6, 1, 3, 3.0e-01, [4.6985918744347777e-01, -1.5280509899838315e-01, -1.9816847111553884e-01, 9.2561975226344528e-01, -3.9694341175201573e+00]),
    (6, 1, 3, 3.0e+00, [1.0914697710866623e-01, -6.5216440555166594e-02, 3.9215058819385841e-02, -2.1276924973236151e-02, 6.9381035837886417e-03]),
    (6, 1, 3, 3.0e+01, [3.9506172790671214e-05, -5.2674896620681878e-06, 8.7791490102848121e-07, -1.7558293827270790e-07, 4.0969311059236578e-08]),
    (6, 1, 3, 3.0e+02, [3.9506172839506188e-09, -5.2674897119341561e-11, 8.7791495198902613e-13, -1.7558299039780523e-14, 4.0969364426154538e-16]),
    (6, 2, 2, 1.0e+00, [4.0505129895177810e-01, -1.1956079034782202e-01, 4.1440616094682572e-03, 7.2017547769282639e-02, -1.6811933626324055e-01]),
    (6, 2, 2, 1.0e+01, [3.6810901080102675e-02, -6.7329643588438281e-03, 1.7756624741639996e-03, -5.9526359784749206e-04, 2.3537927072176507e-04]),
    (6, 2, 2, 3.0e+02, [4.4440493827160507e-05, -2.9624362139917695e-07, 2.9620850480109740e-09, -3.9488614540466389e-11, 6.5802652034750789e-13]),
    (6, 2, 2, 1.0e+04, [3.9999996800000020e-08, -7.9999987200000017e-12, 2.3999993600000012e-15, -9.5999961600000003e-19, 4.7999973120000002e-22]),
    (5, 1, 3, 3.0e-01, [5.7728516709470501e-01, -8.2898535984488389e-02, -2.0775229494176811e-01, 3.9871733020347994e-01, -5.3363865834983748e-01]),
    (5, 1, 3, 1.0e+01, [1.4059892518100654e-02, -4.1294515470580041e-03, 1.5713113384848453e-03, -7.1323331693790200e-04, 3.6356456589205617e-04]),
    (5, 1, 3, 1.0e+03, [1.4179630807244130e-08, -4.2538892421732390e-11, 1.7015556968692956e-13, -8.5077784843464781e-16, 5.1046670906078874e-18]),
    (5, 2, 2, 1.0e+00, [1.1021648736861631e+00, -1.2897521047617824e-01, -5.3421239984428652e-02, 1.0165169935384380e-01, -1.1354669441816742e-01]),
    (5, 2, 2, 3.0e+01, [1.1763841854900088e-01, -3.8862691842207011e-03, 2.5558346888487324e-04, -2.5091527780010377e-05, 3.2677338632772836e-06]),
    (5, 2, 2, 3.0e+02, [1.1815833834525396e-02, -3.9382611638342123e-05, 2.6251573282152214e-07, -2.6246905090939952e-09, 3.4988093135899478e-11]),
    (3, 1, 2, 3.0e-01, [1.7495188441799354e+00, -1.4177634563722352e-01, -3.6789047048678736e-01, 6.1508378604185920e-01, -7.6040920150538838e-01]),
    (3, 1, 2, 3.0e+00, [1.0345604321804829e+00, -2.2719310265493881e-01, 6.3216787382709264e-02, -4.3866000134315120e-03, -2.3566293666730211e-02]),
    (3, 1, 2, 1.0e+02, [3.5449077018110321e-02, -3.5449077018110320e-04, 7.0898154036220673e-06, -2.1269446210866188e-07, 8.5077784843464801e-09]),
    (4, 1, 3, 1.0e+00, [8.9873717526205488e-01, -1.7263545188893351e-01, -8.4000874530434450e-02, 1.5512070616520965e-01, -1.1443744630115851e-01]),
    (4, 1, 3, 3.0e+01, [8.8888888881474906e-03, -5.9259259186006819e-04, 5.9259258535687199e-05, -7.9012338533590316e-06, 1.3168717225478964e-06]),
    (8, 1, 4, 3.0e+00, [6.0953872337774703e-02, -4.1594882419161060e-02, 2.7575716872150619e-02, -1.6382052326866139e-02, 6.4381022935026989e-03]),
    (8, 1, 4, 1.0e+02, [7.6800000000000004e-10, -4.6079999999999998e-11, 3.2255999999999995e-12, -2.5804799999999990e-13, 2.3224319999999999e-14]),
    (16, 1, 9, 1.0e+00, [1.1886003289332642e-01, -3.9201561871392100e-02, -1.3883802126352989e-02, 4.1258042065121049e-02, -4.0220630582165504e-02]),
    (16, 1, 9, 1.0e+01, [3.3036650726599696e-04, -2.4741494010306798e-04, 1.8463467561634622e-04, -1.3626363127830295e-04, 9.8500625583362153e-05]),
    (16, 1, 9, 3.0e+02, [9.9443269149350568e-24, -4.6406858936363596e-25, 2.3203429468181794e-26, -1.2375162383030290e-27, 7.0125920170504993e-29]),
    (10, 2, 5, 3.0e+00, [3.6612100958410623e-02, -1.5401471911417455e-02, 4.7637380557147158e-03, 5.0292547448374211e-04, -2.8214782576543706e-03]),
    (10, 2, 5, 1.0e+03, [3.0718156800000003e-15, -1.8430525439999997e-17, 1.2901072896000000e-19, -1.0320592895999999e-21, 9.2882681855999984e-24]),
    (9, 3, 4, 1.0e+01, [2.7040056431742739e-02, -5.8916911171334472e-03, 1.5341464221588009e-03, -4.3208855617272632e-04, 1.1618407984814464e-04]),
];

#[test]
fn the_profile_agrees_with_quadpack() {
    for (d, p, s, rho, expected) in QUADPACK {
        let profile = duchon_radial_profile(p, s, d).expect("a profile");
        let found = profile.derivatives(rho);
        for m in 0..CHANNELS {
            let what = format!("G^({m})({rho})");
            assert_within(profile, &what, found[m], expected[m], 1e-11 * expected[m].abs());
        }
    }
}

/// Quadpack's rows have no kernel that is singular at the origin.
#[test]
fn each_channel_is_the_derivative_of_the_one_before() {
    for profile in profiles() {
        for rho in [0.3_f64, 1.0, 4.0, 20.0, 200.0] {
            for m in 0..2 {
                let step = rho * f64::EPSILON.cbrt();
                let ahead = profile.derivative(m, rho + step);
                let slope = (ahead - profile.derivative(m, rho - step)) / (2.0 * step);
                let truncation = step * step / 6.0 * profile.derivative(m + 3, rho).abs();
                let rounding = 2.0 * profile.resolution(m, rho) + 4.0 * f64::EPSILON * ahead.abs();
                let bar = 2.0 * (truncation + rounding / step) + profile.resolution(m + 1, rho);
                let what = format!("the slope of G^({m}) at {rho}");
                assert_within(profile, &what, slope, profile.derivative(m + 1, rho), bar);
            }
        }
    }
}

/// The series of an integer order and the closed form of a half-integer one are what the
/// recurrence of the Bessel functions gives, at points where neither loses digits.
#[test]
fn both_forms_of_the_terms_agree() {
    for (b, z, tolerance) in [
        (1.0, SERIES_CROSSOVER_Z, 1e-11),
        (2.0, SERIES_CROSSOVER_Z, 1e-11),
        (3.0, SERIES_CROSSOVER_Z, 1e-11),
        (0.5, 6.0, 1e-12),
        (1.5, 6.0, 1e-12),
        (2.5, 6.0, 1e-12),
    ] {
        let terms = TermEvaluator::new(b);
        let expected = terms.recurrence.evaluate(z, pow_b(z, b), &bessel_k_ladder(b, z));
        for (m, (found, expected)) in terms.evaluate(z).into_iter().zip(expected).enumerate() {
            let error = ((found - expected) / expected).abs();
            assert!(error <= tolerance, "T_{m} for b = {b}: {found:e}, not {expected:e}");
        }
    }
}

#[test]
fn all_threads_get_the_same_profile_of_a_shape() {
    let addresses = || profiles().map(std::ptr::from_ref).map(<*const _>::addr).collect::<Vec<_>>();
    std::thread::scope(|scope| {
        let threads = [(); 4].map(|()| scope.spawn(addresses));
        for thread in threads {
            assert_eq!(thread.join().expect("the profiles"), addresses());
        }
    });
}

/// `2p = d` is not one integral, `s = 0` is the polyharmonic kernel and `p = 0` the Matérn one.
#[test]
fn shapes_without_the_integral_are_refused() {
    for (p, s, d) in [(3, 1, 6), (1, 0, 6), (0, 1, 16)] {
        assert!(DuchonRadialProfile::build(p, s, d).is_err(), "p = {p}, s = {s}, d = {d}");
    }
    let singular = duchon_radial_profile(1, 1, 6).expect("a profile");
    assert!(singular.origin_value().is_err());
}
