//! The cone's Laplace term and its derivatives against closed forms, a high-precision fixed point
//! and finite differences.

use super::*;
use gam_math::probability::normal_logcdf;
use ndarray::array;

/// Central differences of `f` at `h` and `h/2`, Richardson-combined, with an error bar: the gap
/// between the two levels plus the noise `noise` of each evaluation, which a difference quotient
/// amplifies by `1/h`.
fn richardson(f: &dyn Fn(f64) -> (f64, f64), h: f64) -> (f64, f64) {
    let (plus, plus_noise) = f(h);
    let (minus, minus_noise) = f(-h);
    let (half_plus, half_plus_noise) = f(0.5 * h);
    let (half_minus, half_minus_noise) = f(-0.5 * h);
    let coarse = (plus - minus) / (2.0 * h);
    let fine = (half_plus - half_minus) / h;
    let noise = (plus_noise + minus_noise) / (2.0 * h) + (half_plus_noise + half_minus_noise) / h;
    ((4.0 * fine - coarse) / 3.0, (fine - coarse).abs() + 4.0 * noise)
}

/// EP reaches its fixed point on a hard pricing, and `L` lands within the band it reports
/// of that point's `L` (gam#3257, gam#4573).
///
/// The instance is a cone-Laplace pricing of the binomial `flexible(probit)` fit: eleven
/// rows `β_w ≥ 0` on a 13-coefficient mode, one at the wall, and a warp block penalized at
/// `λ ≈ 1.4·10⁷`. Its EP map has spectral radius 1.8 at the fixed point, so undamped sweeps
/// diverge and damped ones crawl.
///
/// `EXACT` is the fixed point's `L` from the same `(M, g, β̂, A, b)` in 40-digit
/// arithmetic, by Newton on the EP fixed point to a residual of 3e-33.
#[test]
fn ep_prices_the_3257_capture_within_its_band_of_the_exact_fixed_point_4573() {
    const EXACT: f64 = 78.098_189_477_853_06;
    let precision = ndarray::array![
        [
            674.5813074433105, -310.1827473636024, -3.6108125975714453, -7.142175676922976,
            -5.860997277998256, 4.1397006851389, 14.782970050149356, 12.805000800702553,
            0.13673370277701596, -9.397823998628024, -8.064379431233155, -3.481723644485358,
            -0.7650023523350322,
        ],
        [
            -310.18274736360246, 791.6987068009604, 13.824030835146214, 31.048402673992257,
            40.10004109000729, 32.06778123159466, 11.364742939872032, -9.393042405813638,
            -28.066050935001865, -36.19378789618029, -26.193858412443817, -12.035389777067873,
            -2.9075334634508736,
        ],
        [
            -3.6108125975714436, 13.824030835146214, 83782371.82609095, -62836716.113520764,
            13963702.831609407, 1.754713720629778, -3.2885123052758214, -5.5394263901767005,
            -4.941797812946503, -2.7957016339132252, -0.9915324177574697, -0.31115466311935125,
            -0.06458682961198949,
        ],
        [
            -7.142175676922973, 31.048402673992264, -62836716.11352077, 52363950.97374576,
            -17454615.333592217, 3490930.9291131618, -7.298588344416003, -13.968184855104019,
            -12.755559176212397, -7.173045832356873, -2.4633383979341876, -0.7461839069153365,
            -0.15180513930031253,
        ],
        [
            -5.860997277998253, 40.10004109000729, 13963702.831609407, -17454615.333592217,
            13963747.182602776, -9309122.118370317, 2327275.606128796, -21.103690529577843,
            -20.63173386307935, -11.664758169554965, -3.8492367079084326, -1.104937864474891,
            -0.21716439810570917,
        ],
        [
            4.139700685138897, 32.06778123159466, 1.754713720407446, 3490930.9291131618,
            -9309122.118370319, 13963745.51859758, -9309133.21316085, 2327264.9554497497,
            -23.420760684784057, -14.154969769520234, -4.551591663416387, -1.2164152072759824,
            -0.2254809206319379,
        ],
        [
            14.782970050149354, 11.364742939872032, -3.2885123053012952, -7.298588344408338,
            2327275.606128796, -9309133.21316085, 13963740.996271253, -9309133.78167376,
            2327271.0728080436, -10.431400349600231, -3.6202976645465927, -0.9211115581324422,
            -0.15790351142964087,
        ],
        [
            12.805000800702553, -9.39304240581364, -5.539426390246151, -13.968184855063173,
            -21.103690529535417, 2327264.9554497497, -9309133.78167376, 13963744.475156993,
            -9309126.13212818, 2327283.6517242333, -0.7550532531779872, -0.2144233808679621,
            -0.024501863766303315,
        ],
        [
            0.1367337027770171, -28.06605093500187, -4.941797812963871, -12.75555917635677,
            -20.631733862477216, -23.42076068514051, 2327271.0728080436, -9309126.132128181,
            13963747.516128812, -9309124.918883655, 2327286.097183382, 0.7765196641133881,
            0.15224613519172311,
        ],
        [
            -9.397823998628024, -36.1937878961803, -2.7957016341413143, -7.173045832583775,
            -11.664758169296102, -14.154969769010657, -10.431400350104541, 2327283.651724234,
            -9309124.918883657, 13963734.362895725, -9309134.823170416, 3490925.406889451,
            0.26391249138644257,
        ],
        [
            -8.064379431233151, -26.193858412443817, -0.991532416345837, -2.463338398063727,
            -3.849236708164254, -4.551591664645125, -3.620297663786411, -0.7550532535939708,
            2327286.0971833817, -9309134.823170416, 13963720.94983781, -17454634.183277622,
            13963695.941960784,
        ],
        [
            -3.481723644485361, -12.035389777067873, -0.3111546680337974, -0.746183910163516,
            -1.1049378642771197, -1.2164152072524392, -0.9211115580574509,
            -0.21442338095084007, 0.7765196637583346, 3490925.406889451, -17454634.183277622,
            52363930.98284782, -62836725.79169249,
        ],
        [
            -0.7650023523350333, -2.9075334634508727, -0.06458682639988948,
            -0.15180513753496297, -0.21716439972851267, -0.22548092007488843,
            -0.15790351149551646, -0.024501863691042087, 0.1522461350594899,
            0.2639124917167722, 13963695.941960784, -62836725.79169249, 83782364.75258636,
        ],
    ];
    let beta = ndarray::array![
        0.31873625063538497, 1.061361357803822, 0.0, 0.033198289254217604, 0.14939249795902548,
        0.24898777342402817, 0.34858290357646415, 0.44817780785432004, 0.5477721846845723,
        0.6473658666062775, 0.746958961991805, 0.5643676357176183, 0.29878252891695467,
    ];
    let gradient = ndarray::array![
        -1.5417778165272011e-09, -4.056847080491366e-09, 0.0008503931962016709,
        -9.993317284795467e-11, 6.538760644048125e-10, -1.784550285321984e-11,
        4.628781802296089e-10, 6.323260248741747e-10, -2.5134505587942613e-09,
        -8.797795825188359e-11, 1.9496240177829804e-09, 7.658542688915304e-10,
        1.2902381940627095e-10,
    ];
    let rows = Array2::from_shape_fn((11, 13), |(i, j)| if j == i + 2 { 1.0 } else { 0.0 });
    let bounds = Array1::<f64>::zeros(11);
    let term = ConeLaplace::evaluate(&rows, &bounds, &beta, &gradient, &precision)
        .unwrap_or_else(|refusal| panic!("EP converges: {refusal}"));
    let miss = (term.value() - EXACT).abs();
    assert!(
        miss <= term.value_band(),
        "L = {:.15e} misses {EXACT:.15e} by {miss:.3e}, outside its band {:.3e}",
        term.value(),
        term.value_band()
    );
}

/// One evaluation of `s(x, k = 40, shape = convex)` on 400 simulated rows. The full sweeps
/// grow once before they contract, and the Newton steps taken there end short of the fixed point.
/// EP goes on with its sweeps.
#[test]
fn ep_goes_on_where_its_newton_steps_end() {
    #[derive(serde::Deserialize)]
    struct Capture {
        precision: Vec<Vec<f64>>,
        gradient: Vec<f64>,
        rows: Vec<Vec<f64>>,
        slack: Vec<f64>,
        beta: Vec<f64>,
    }
    let capture: Capture = serde_json::from_str(include_str!("../../constrained_posterior_convex_start.json"))
        .expect("the capture parses");
    let beta = Array1::from(capture.beta);
    let matrix = |rows: &[Vec<f64>]| Array2::from_shape_fn((rows.len(), beta.len()), |(i, j)| rows[i][j]);
    let rows = matrix(&capture.rows);
    let bounds = rows.dot(&beta) - Array1::from(capture.slack);
    let gradient = Array1::from(capture.gradient);
    let precision = matrix(&capture.precision);
    let term = ConeLaplace::evaluate(&rows, &bounds, &beta, &gradient, &precision)
        .unwrap_or_else(|refusal| panic!("EP converges: {refusal}"));
    assert!(term.value().is_finite() && term.value_band().is_finite());
}

/// Correlated rows on which a Newton step and the sweeps after it undo each other: EP must end,
/// with a term or a refusal. The mode is zero, so the bounds are the slacks negated.
#[test]
fn ep_ends_where_its_sweeps_undo_its_newton_steps() {
    for (precision, gradient, rows, bounds) in [
        (
            array![[1.3415593776003112, 0.14829966000563122, 0.5350165395455658], [0.14829966000563122, 0.4149915544075056, -0.01875649684855588], [0.5350165395455658, -0.01875649684855588, -0.729467804374818]],
            array![0.19017360732093982, 0.05698728710977458, 2.5440200529074968],
            array![[0.07452660482951916, 0.022332589083032452, 0.9969689266157864], [0.05829169560302411, 0.03039349530516377, 0.9978368171534159]],
            array![0.0, -0.001296490298842633],
        ),
        (
            array![[1.8658341858224203, -6.9481133493279525, -1.461031315078989], [-6.9481133493279525, 4.2391341255789765, 2.7275347498968556], [-1.461031315078989, 2.7275347498968556, 0.8425704169925676]],
            array![-3.232371567540496, -4.670767165769497, 0.5039204125128751],
            array![[-0.5668365478659437, -0.8190771020006538, 0.08836871042190352], [-0.45022112068173825, -0.8929163613456989, 0.0011463565052229065], [-0.47124402753729916, -0.8786263326949156, 0.07710274966243888], [-0.48218215973027817, -0.8692073094967331, 0.10944870010783572], [-0.5602012283678981, -0.8265022942790221, 0.05539441566268909]],
            array![0.0, -0.2117062693709335, -2.1935135718886287, -0.012511289445922393, -2.3961397056590283],
        ),
        (
            array![[-4.856629773604722]],
            array![5.5512998484338105],
            array![[1.0], [1.0]],
            array![0.0, -0.0021246788282424708],
        ),
    ] {
        let beta = Array1::<f64>::zeros(gradient.len());
        match ConeLaplace::evaluate(&rows, &bounds, &beta, &gradient, &precision) {
            Ok(term) => assert!(term.value().is_finite() && term.value_band().is_finite()),
            Err(refusal) => assert!(
                matches!(refusal, ConeLaplaceRefusal::NotContracting { .. }),
                "{refusal}"
            ),
        }
    }
}

/// Rows with `M⁻¹`-orthogonal normals: `L = ½ln|M| + Σ_i (−½w_iμ_i² − ln Φ((d_i − w_iμ_i)/√w_i))`
/// exactly, `w_i = a_iᵀM⁻¹a_i`. The second row goes from active through its switch to
/// inactive, where `½ln|ZᵀMZ|` on the face jumps and `L` does not. The last row is far beyond
/// the horizon and does not enter, and a row enters once, however often it is given with its bound or
/// a lower one.
#[test]
fn rows_with_independent_normals_have_the_exact_term_2765() {
    let root: Array2<f64> = array![
        [1.4, 0.0, 0.0, 0.0],
        [0.3, 1.2, 0.0, 0.0],
        [-0.2, 0.4, 1.1, 0.0],
        [0.1, 0.0, 0.3, 0.9]
    ];
    let m = root.dot(&root.t());
    let scales: Array1<f64> = array![1.3, 1.0, 0.5, 2.0];
    let rows = Array2::from_shape_fn((4, 4), |(i, j)| scales[i] * root[[j, i]]);
    let beta = array![0.5, -0.2, 0.4, 0.1];
    let half_log_det = root.diag().iter().map(|pivot| pivot.ln()).sum::<f64>();
    for (multiplier, slack) in [(0.7, 0.0), (1e-7, 0.0), (0.0, 0.0), (0.0, 1e-7), (0.0, 0.4)] {
        let multipliers: Array1<f64> = array![1.3, multiplier, 0.0, 0.0];
        let slacks: Array1<f64> = array![0.0, slack, 0.35, 1.0e3];
        let bounds = rows.dot(&beta) - &slacks;
        let gradient = rows.t().dot(&multipliers);
        let term = ConeLaplace::evaluate(&rows, &bounds, &beta, &gradient, &m)
            .unwrap_or_else(|refusal| panic!("the term converges: {refusal}"));
        let (mut exact, mut magnitude) = (half_log_det, half_log_det.abs());
        for ((mu, d), scale) in multipliers.iter().zip(&slacks).zip(&scales) {
            let drop = 0.5 * (scale * mu).powi(2);
            let log_mass = normal_logcdf(d / scale - scale * mu);
            exact -= drop + log_mass;
            magnitude += drop + log_mass.abs();
        }
        let bar = 8.0 * (term.value_band() + accumulation_growth(64) * magnitude);
        assert_eq!(term.retained_rows(), 3, "the row 1e3 beyond its bound does not enter");
        let again = [1, 0, 1, 1, 2, 3];
        let (mut rows, mut bounds) = (rows.select(Axis(0), &again), bounds.select(Axis(0), &again));
        rows.row_mut(0).mapv_inplace(|value| 2.0 * value);
        bounds[0] = 2.0 * bounds[0] - 1e-9;
        let repeated = ConeLaplace::evaluate(&rows, &bounds, &beta, &gradient, &m)
        .unwrap_or_else(|refusal| panic!("the term with a repeated row converges: {refusal}"));
        assert_eq!(repeated.retained_rows(), 3, "a repeated row is one half-space");
        assert!((repeated.value() - exact).abs() <= bar, "{} against {exact}", repeated.value());
        assert!(
            (term.value() - exact).abs() <= bar,
            "μ = {multiplier}, d = {slack}: L {} against {exact}, gap {:e} above {bar:e}",
            term.value(),
            (term.value() - exact).abs()
        );
    }
}

/// More rows than one block of a sweep holds: the posterior a sweep carries across its blocks and
/// its groups is the one its new sites give.
#[test]
fn a_sweep_over_several_blocks_carries_the_posterior_of_its_sites_4567() {
    let q = 2 * SWEEP_BLOCK + 9;
    the_sweep_carries_the_posterior(1, |_, _| true);
    // Three blocks of coefficients, and five that overlap.
    the_sweep_carries_the_posterior(3, |i, j| j / 2 == 3 * i / q);
    the_sweep_carries_the_posterior(5, |i, j| j == 5 * i / q || j == 5 * i / q + 1);
    // Rows that each read what the one before does not are swept six at a time.
    the_sweep_carries_the_posterior(q.div_ceil(6), |i, j| j == i % 6 || j == (i + 1) % 6);
}

fn the_sweep_carries_the_posterior(groups: usize, reads: impl Fn(usize, usize) -> bool) {
    let (q, p) = (2 * SWEEP_BLOCK + 9, 6);
    let raw = Array2::from_shape_fn((q, p), |(i, j)| {
        if reads(i, j) { (1.7 * (i * (j + 1)) as f64 + j as f64).cos() } else { 0.0 }
    });
    let norms = raw.mapv(|value| value * value).sum_axis(Axis(1)).mapv(f64::sqrt);
    let rows = ConstraintRows::new(&raw / &norms.insert_axis(Axis(1)));
    assert_eq!(rows.groups.len(), groups);
    let m = Array2::from_shape_fn((p, p), |(i, j)| {
        if i == j { 2.0 + 0.3 * i as f64 } else { 0.4 / (1.0 + i.abs_diff(j) as f64) }
    });
    // Two active rows, one in the first block and one in the last.
    let multipliers =
        Array1::from_shape_fn(q, |i| if i == 3 { 0.7 } else if i == q - 2 { 1.1 } else { 0.0 });
    let slack =
        Array1::from_shape_fn(q, |i| if multipliers[i] > 0.0 { 0.0 } else { 0.4 + 0.02 * i as f64 });
    let gradient = rows.t().dot(&multipliers);
    let (mut tau, mut nu) = (&multipliers * &multipliers, 2.0 * &multipliers);
    let mode = ModeSites {
        precision_m: &m,
        gradient: &gradient,
        rows: &rows,
        slack: &slack,
        growth: accumulation_growth(p * p + 4 * q * q),
        sweep: 1,
    };
    let formed = |tau: &Array1<f64>, nu: &Array1<f64>| {
        gaussian_part(&m, &gradient, &rows, &slack, tau, nu, 1)
            .unwrap_or_else(|refusal| panic!("the sites have a posterior: {refusal}"))
    };
    let mut part = formed(&tau, &nu);
    let (step, moved) = sweep_sites(&mode, &mut part, &mut tau, &mut nu, 1.0)
        .unwrap_or_else(|refusal| panic!("the sweep runs: {refusal}"));
    assert!(moved && step > 1.0 && tau.iter().all(|&site| site != 0.0));
    let exact = formed(&tau, &nu);
    let gap = |a: &Array2<f64>, b: &Array2<f64>| (a - b).iter().fold(0.0_f64, |m, d| m.max(d.abs()));
    assert!(gap(&part.inverse, &exact.inverse) < 1e-12, "{:e}", gap(&part.inverse, &exact.inverse));
    let offset = (&part.mean_offset - &exact.mean_offset).iter().fold(0.0_f64, |m, d| m.max(d.abs()));
    assert!(offset < 1e-12, "{offset:e}");
}

/// One active row with multiplier `μ`, curvature `σ` along its normal given the face, and a unit
/// face curvature: `L = ½ln 2π − ln J(μ, σ')` exactly, since EP is exact for one row. `σ'` is the
/// curvature as priced: `σ` itself down to `−κμ²`, through zero (gam#2765, gam#4571), and beyond
/// that, where the multiplier alone holds the quadratic, never below `−0.09μ²` (gam#3173).
#[test]
fn one_active_row_has_the_exact_term_at_any_curvature() {
    let kappa = -0.5 / f64::EPSILON.ln();
    let through_zero = [0.4_f64, 1e-3, 1e-7, 0.0, -1e-7, -1e-3, -0.05].map(|sigma| (3.0_f64, 0.3_f64, sigma));
    let far_down = [-0.005, -0.5 * kappa, -kappa, -1.5 * kappa, -0.1, -0.16, -0.5, -1.0, -2.0, -46.0]
        .map(|ratio: f64| (2.0, 0.0, 4.0 * ratio));
    for (mu, coupling, sigma) in through_zero.into_iter().chain(far_down) {
        let m = array![[coupling * coupling + sigma, coupling], [coupling, 1.0]];
        let term =
            ConeLaplace::evaluate(&array![[1.0, 0.0]], &array![0.0], &array![0.0, 0.0], &array![mu, 0.0], &m)
                .unwrap_or_else(|refusal| panic!("μ = {mu}, σ = {sigma}: {refusal}"));
        let w = (-sigma / (mu * mu) - kappa).max(0.0);
        let priced = sigma + 2.0 * w * w * w / (w * w + 0.0625) * mu * mu;
        assert!(priced >= -0.09 * mu * mu, "σ = {sigma} is priced at {priced}");
        let jet = half_line_gaussian_log_jet(mu, priced).expect("an active row's half-line mass");
        let exact = 0.5 * (2.0 * std::f64::consts::PI).ln() - jet[0];
        let bar = term.value_band() + accumulation_growth(64) * exact.abs();
        assert!(
            (term.value() - exact).abs() <= bar,
            "μ = {mu}, σ = {sigma}: L {} against {exact}, bar {bar:e}",
            term.value()
        );
    }
}

/// A planted two-coordinate family: `M(θ)`, `g(θ)` and `β̂(θ)` bilinear in `θ`, the mode moving
/// along the active face. Where the rows move, `A(θ)` is bilinear too and the bounds follow it,
/// `b(θ) = A(θ)β̂(θ) − s`, so every row keeps its slack `s` at the caller's scale.
struct Family {
    a: [Array2<f64>; 4],
    bounds: Array1<f64>,
    slack: Array1<f64>,
    moving: bool,
    /// The linearized fixed point's route where a test fixes it, the cheaper one otherwise.
    route: Option<SiteMotionRoute>,
    m: [Array2<f64>; 4],
    g: [Array1<f64>; 4],
    /// The multipliers of a mode the rows hold at every `θ`: `g(θ) = A(θ)ᵀμ(θ)` takes the place of `g`.
    multipliers: Option<[Array1<f64>; 4]>,
    v: [Array1<f64>; 4],
}

impl Family {
    /// Two active rows with correlated normals and one inactive row; `corner` sets `M₁₁`, and
    /// below about `0.0201` the precision is indefinite along the active normals.
    fn new(corner: f64) -> Self {
        let rows = array![[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.0, 0.2, 1.0]];
        let beta = array![0.4, -0.3, 0.2];
        let slack = array![0.0, 0.0, 0.3];
        let bounds = rows.dot(&beta) - &slack;
        let m0 = array![[corner, 0.0, 0.2], [0.0, 1.0, 0.1], [0.2, 0.1, 2.0]];
        let m1 = array![[0.3, 0.05, 0.0], [0.05, -0.2, 0.1], [0.0, 0.1, 0.4]];
        let m2 = array![[-0.1, 0.0, 0.05], [0.0, 0.3, -0.05], [0.05, -0.05, 0.2]];
        let m12 = array![[0.05, 0.02, 0.0], [0.02, 0.1, 0.0], [0.0, 0.0, -0.1]];
        let g0 = rows.t().dot(&array![2.5, 1.5, 0.0]);
        let zero = Array2::<f64>::zeros((3, 3));
        Self {
            a: [rows, zero.clone(), zero.clone(), zero],
            bounds,
            slack,
            moving: false,
            route: None,
            m: [m0, m1, m2, m12],
            g: [g0, array![0.2, -0.1, 0.05], array![-0.1, 0.3, 0.0], array![0.05, 0.05, -0.02]],
            multipliers: None,
            v: [beta, array![0.0, 0.0, 0.3], array![0.0, 0.0, -0.2], array![0.0, 0.0, 0.1]],
        }
    }

    /// A third active row in the plane of the first two.
    fn dependent(corner: f64) -> Self {
        let mut family = Self::new(corner);
        family.a[0] = array![[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.8, 0.6, 0.0]];
        family.slack = Array1::zeros(3);
        family.bounds = family.a[0].dot(&family.v[0]);
        let zero_third = |g: &Array1<f64>| array![g[0], g[1], 0.0];
        family.g = [
            zero_third(&family.g[0]),
            zero_third(&family.g[1]),
            zero_third(&family.g[2]),
            zero_third(&family.g[3]),
        ];
        family
    }

    /// The same family with rows that move in every entry, held at scales `2`, `½` and `3`.
    fn moving(corner: f64) -> Self {
        let mut family = Self::new(corner);
        let scale = array![[2.0], [0.5], [3.0]];
        family.a = [
            &family.a[0] * &scale,
            array![[0.1, 0.2, -0.3], [0.05, 0.0, 0.2], [0.1, -0.2, 0.3]],
            array![[-0.2, 0.1, 0.1], [0.1, 0.1, -0.1], [0.2, 0.0, -0.1]],
            array![[0.05, -0.05, 0.1], [0.0, 0.05, 0.05], [-0.1, 0.05, 0.0]],
        ];
        family.slack = &family.slack * &scale.column(0);
        family.moving = true;
        family
    }

    fn at<T: Clone + std::ops::Add<Output = T> + std::ops::Mul<f64, Output = T>>(
        parts: &[T; 4],
        theta: [f64; 2],
    ) -> T {
        parts[0].clone() + parts[1].clone() * theta[0] + parts[2].clone() * theta[1]
            + parts[3].clone() * (theta[0] * theta[1])
    }

    /// `∂X/∂θ_k` of a bilinear `X` at `θ`.
    fn rate<T: Clone + std::ops::Add<Output = T> + std::ops::Mul<f64, Output = T>>(
        parts: &[T; 4],
        theta: [f64; 2],
        k: usize,
    ) -> T {
        parts[k + 1].clone() + parts[3].clone() * theta[1 - k]
    }

    /// `∂²X/∂θ_k∂θ_l` of a bilinear `X`.
    fn pair_rate<T: Clone + std::ops::Mul<f64, Output = T>>(parts: &[T; 4], k: usize, l: usize) -> T {
        parts[3].clone() * if k == l { 0.0 } else { 1.0 }
    }

    fn bounds_at(&self, theta: [f64; 2]) -> Array1<f64> {
        if self.moving {
            Self::at(&self.a, theta).dot(&Self::at(&self.v, theta)) - &self.slack
        } else {
            self.bounds.clone()
        }
    }

    /// The moving family with a constrained mode at every `θ`. At `θ = 0` its gradient is `g`'s.
    fn moving_at_a_mode(corner: f64) -> Self {
        let mut family = Self::moving(corner);
        family.multipliers = Some([
            array![1.25, 3.0, 0.0],
            array![0.15, -0.1, 0.0],
            array![-0.1, 0.2, 0.0],
            array![0.05, 0.03, 0.0],
        ]);
        family
    }

    fn gradient_at(&self, theta: [f64; 2]) -> Array1<f64> {
        match &self.multipliers {
            Some(mu) => Self::at(&self.a, theta).t().dot(&Self::at(mu, theta)),
            None => Self::at(&self.g, theta),
        }
    }

    fn gradient_rate(&self, theta: [f64; 2], k: usize) -> Array1<f64> {
        match &self.multipliers {
            Some(mu) => {
                Self::rate(&self.a, theta, k).t().dot(&Self::at(mu, theta))
                    + Self::at(&self.a, theta).t().dot(&Self::rate(mu, theta, k))
            }
            None => Self::rate(&self.g, theta, k),
        }
    }

    /// `∂²g/∂θ_k∂θ_l` at `θ = 0`.
    fn gradient_pair_rate(&self, k: usize, l: usize) -> Array1<f64> {
        let theta = [0.0, 0.0];
        match &self.multipliers {
            Some(mu) => {
                Self::pair_rate(&self.a, k, l).t().dot(&mu[0])
                    + Self::rate(&self.a, theta, k).t().dot(&Self::rate(mu, theta, l))
                    + Self::rate(&self.a, theta, l).t().dot(&Self::rate(mu, theta, k))
                    + self.a[0].t().dot(&Self::pair_rate(mu, k, l))
            }
            None => Self::pair_rate(&self.g, k, l),
        }
    }

    /// The same family with its linearized fixed point solved by `route`.
    fn through(mut self, route: SiteMotionRoute) -> Self {
        self.route = Some(route);
        self
    }

    fn term(&self, theta: [f64; 2]) -> ConeLaplace {
        let term = ConeLaplace::evaluate(
            &Self::at(&self.a, theta),
            &self.bounds_at(theta),
            &Self::at(&self.v, theta),
            &self.gradient_at(theta),
            &Self::at(&self.m, theta),
        )
        .unwrap_or_else(|refusal| panic!("θ = {theta:?}: {refusal}"));
        if let Some(route) = self.route {
            term.site_motion_system
                .set(term.fixed_point().form(route))
                .expect("a freshly evaluated term has not formed its site motion yet");
        }
        term
    }

    /// `(Ȧ_k, ḃ_k)` at `θ`, `ḃ_k = Ȧ_kβ̂ + Aβ̂̇_k`, where the rows move.
    fn row_motion(&self, theta: [f64; 2], k: usize) -> Option<ConeRowMotion> {
        self.moving.then(|| {
            let rows = Self::rate(&self.a, theta, k);
            let bounds = rows.dot(&Self::at(&self.v, theta))
                + Self::at(&self.a, theta).dot(&Self::rate(&self.v, theta, k));
            ConeRowMotion { rows, bounds }
        })
    }

    /// `(Ä_kl, b̈_kl)` at `θ = 0`, `b̈ = Äβ̂ + Ȧ_kβ̂̇_l + Ȧ_lβ̂̇_k + Aβ̂̈`, where the rows move.
    fn row_pair_motion(&self, k: usize, l: usize) -> Option<ConeRowMotion> {
        let theta = [0.0, 0.0];
        self.moving.then(|| {
            let rows = Self::pair_rate(&self.a, k, l);
            let bounds = rows.dot(&self.v[0])
                + Self::rate(&self.a, theta, k).dot(&Self::rate(&self.v, theta, l))
                + Self::rate(&self.a, theta, l).dot(&Self::rate(&self.v, theta, k))
                + self.a[0].dot(&Self::pair_rate(&self.v, k, l));
            ConeRowMotion { rows, bounds }
        })
    }

    fn motion(&self, term: &ConeLaplace, theta: [f64; 2], k: usize) -> (ConeLaplaceMotion, Array2<f64>) {
        let m_rate = Self::rate(&self.m, theta, k);
        let motion = ConeLaplaceMotion {
            mode_response: Self::rate(&self.v, theta, k),
            gradient_rate: self.gradient_rate(theta, k),
            precision_rate_on_mean: m_rate.dot(term.mean_offset()),
            precision_rate_on_normals: m_rate.dot(term.normal_solves()),
            constraint_rate: self.row_motion(theta, k),
        };
        (motion, m_rate)
    }

    /// `dL/dθ_k = ½tr(Λ⁻¹Ṁ_k) + dshare/dθ_k`, with its rounding band.
    fn first_derivative(&self, theta: [f64; 2], k: usize) -> (f64, f64) {
        let term = self.term(theta);
        let (motion, m_rate) = self.motion(&term, theta, k);
        let first = term.first_order(&motion).unwrap_or_else(|refusal| panic!("first order: {refusal}"));
        let trace = 0.5 * (term.laplace_precision_inverse() * &m_rate).sum();
        (trace + first.derivative, term.value_band())
    }

    /// `d²L/dθ_kdθ_l` at `θ = 0`: the fixed-site log-determinant Hessian on `Λ` plus
    /// [`ConeLaplace::second_order`].
    fn second_derivative(&self, k: usize, l: usize) -> f64 {
        let theta = [0.0, 0.0];
        let term = self.term(theta);
        let (motion_k, m_k) = self.motion(&term, theta, k);
        let (motion_l, m_l) = self.motion(&term, theta, l);
        let first_k = term.first_order(&motion_k).unwrap_or_else(|refusal| panic!("first order: {refusal}"));
        let first_l = term.first_order(&motion_l).unwrap_or_else(|refusal| panic!("first order: {refusal}"));
        let m_pair = Self::pair_rate(&self.m, k, l);
        let pair = ConeLaplacePairMotion {
            mode_response: Self::pair_rate(&self.v, k, l),
            gradient_rate: self.gradient_pair_rate(k, l),
            precision_rate_on_loads: m_pair.dot(&term.pair_loads()),
            constraint_rate: self.row_pair_motion(k, l),
        };
        let inverse = term.laplace_precision_inverse();
        let solved_l = inverse.dot(&m_l);
        let solved_k = inverse.dot(&m_k);
        let log_det_hessian = 0.5 * (inverse * &m_pair).sum() - 0.5 * (&solved_l * &solved_k.t()).sum();
        log_det_hessian
            + term.second_order(&first_k, &first_l, &pair).unwrap_or_else(|refusal| panic!("second order: {refusal}"))
    }

    /// The first derivative against Richardson differences of `L`.
    fn check_first_order(&self, label: &str) {
        for k in 0..2 {
            let (analytic, _) = self.first_derivative([0.0, 0.0], k);
            let along = |h: f64| {
                let mut theta = [0.0, 0.0];
                theta[k] = h;
                let term = self.term(theta);
                (term.value(), term.value_band())
            };
            let (estimate, bar) = richardson(&along, 1e-3);
            assert!(
                (analytic - estimate).abs() <= bar,
                "{label}, θ{k}: analytic {analytic} against FD {estimate}, gap {:e} above {bar:e}",
                (analytic - estimate).abs()
            );
        }
    }

    /// The second derivative against Richardson differences of the analytic first derivative.
    fn check_second_order(&self, label: &str) {
        for (k, l) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let analytic = self.second_derivative(k, l);
            let along = |h: f64| {
                let mut theta = [0.0, 0.0];
                theta[l] = h;
                self.first_derivative(theta, k)
            };
            let (estimate, bar) = richardson(&along, 1e-3);
            assert!(
                (analytic - estimate).abs() <= bar,
                "{label}, θ{k}θ{l}: analytic {analytic} against FD {estimate}, gap {:e} above {bar:e}",
                (analytic - estimate).abs()
            );
        }
    }
}

/// The analytic first derivative is the derivative of `L`, and the second that of the first, the
/// sites' motion included. `M` is positive definite, within `10⁻⁶` of where its smallest eigenvalue
/// crosses zero (`M₁₁ = 0.04/1.99`), and indefinite along the active normals (gam#2765). Rows and
/// bounds move with the coordinates, at scales other than one (gam#3171). The family's size takes
/// the direct route by cost, so the capacitance is fixed.
#[test]
fn both_derivatives_are_those_of_the_value() {
    Family::new(0.0201).check_first_order("rows at rest, M11 0.0201");
    let cheaper = SiteMotionRoute::cheaper(&Family::new(0.3).term([0.0, 0.0]).rows);
    assert_eq!(cheaper, SiteMotionRoute::Direct);
    for corner in [0.3, -0.02] {
        for (label, family) in [("rows at rest", Family::new(corner)), ("moving rows", Family::moving(corner))] {
            family.check_first_order(&format!("{label}, M11 {corner}"));
            family.check_second_order(&format!("{label}, M11 {corner}"));
            let family = family.through(SiteMotionRoute::Capacitance);
            family.check_second_order(&format!("{label}, capacitance, M11 {corner}"));
        }
    }
}

/// Rows over separate blocks of coefficients, as a family gives them that bounds each block on
/// its own: only the pairs inside a block carry the variance channel, and both routes solve the
/// same system.
#[test]
fn rows_over_separate_blocks_have_the_same_motion_on_both_routes() {
    let (blocks, width, per_block) = (3, 2, 8);
    let (q, p) = (blocks * per_block, blocks * width);
    let rows = Array2::from_shape_fn((q, p), |(j, a)| {
        let angle = 0.1 + 0.15 * (j % per_block) as f64;
        match (a / width == j / per_block, a % width) {
            (false, _) => 0.0,
            (true, 0) => angle.cos(),
            (true, _) => angle.sin(),
        }
    });
    assert_eq!(coupled_pairs(&rows).len(), blocks * width * (width + 1) / 2);
    let m = Array2::from_shape_fn((p, p), |(i, j)| {
        if i == j { 2.0 + 0.3 * i as f64 } else { 0.4 / (1.0 + i.abs_diff(j) as f64) }
    });
    let term = ConeLaplace::evaluate(
        &rows,
        &Array1::zeros(q),
        &Array1::from_elem(p, 0.3),
        &Array1::zeros(p),
        &m,
    )
    .unwrap_or_else(|refusal| panic!("the term converges: {refusal}"));
    assert_eq!(term.retained_rows(), q);
    let solved = |route| {
        let system = term
            .fixed_point()
            .form(route)
            .unwrap_or_else(|refusal| panic!("{route:?} factors: {refusal}"));
        let mut motion = Array1::from_shape_fn(2 * q, |i| (0.7 * i as f64).sin());
        term.fixed_point().solve(&system.solver, &mut motion);
        motion
    };
    let (direct, reduced) = (solved(SiteMotionRoute::Direct), solved(SiteMotionRoute::Capacitance));
    let largest = |x: &Array1<f64>| x.iter().fold(0.0_f64, |m, value| m.max(value.abs()));
    let gap = largest(&(&direct - &reduced));
    assert!(gap <= 1e-10 * largest(&direct), "{gap:e} on {:e}", largest(&direct));
}

/// A row about to leave the face: `μ → 0` at the curvature `−1` along its normal. `L` goes to
/// `½ln 2π − ln√(π/2) = ln 2`. A price that is a multiple of `μ²` goes to minus infinity here.
#[test]
fn a_row_that_leaves_the_face_has_a_finite_price_3173() {
    let limit = std::f64::consts::LN_2;
    for mu in [1e-2, 1e-4, 1e-6] {
        let m = array![[-1.0, 0.0], [0.0, 1.0]];
        let term =
            ConeLaplace::evaluate(&array![[1.0, 0.0]], &array![0.0], &array![0.0, 0.0], &array![mu, 0.0], &m)
                .unwrap_or_else(|refusal| panic!("multiplier {mu}: {refusal}"));
        assert!((term.value() - limit).abs() <= mu, "multiplier {mu}: L {} against {limit}", term.value());
    }
}

/// A face that is not a strict minimum has no Laplace term, whatever its binding rows hold.
/// Off the face the negative eigenvalue of `X` becomes the floor, with its eigenvector, and
/// nothing else moves (gam#4638).
#[test]
fn a_raised_precision_has_no_negative_curvature_off_the_face_4638() {
    let rows = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let (bounds, beta) = (array![0.0, 0.0, -5.0], array![0.0, 0.0, 0.3]);
    let multipliers = [2.0, 3.0];
    let gradient = array![multipliers[0], multipliers[1], 0.0];
    let precision = array![[-1.0, 2.5, 0.4], [2.5, 1.5, -0.7], [0.4, -0.7, 2.0]];
    let off_the_face = |m: &Array2<f64>| {
        Array2::from_shape_fn((2, 2), |(i, j)| {
            (m[[i, j]] - m[[i, 2]] * m[[2, j]] / m[[2, 2]]) / (multipliers[i] * multipliers[j])
        })
    };
    let raised = raised_precision(&rows, &bounds, &beta, &gradient, &precision)
        .expect("the precision is positive on the face")
        .expect("the precision is indefinite");
    assert!(raised.precision.cholesky(Side::Lower).is_ok(), "{:?}", raised.precision);
    for k in 0..3 {
        assert!((raised.precision[[2, k]] - precision[[2, k]]).abs() <= 1e-14, "the face moved");
    }
    let (own, law) = (off_the_face(&precision), off_the_face(&raised.precision));
    let determinant = |m: &Array2<f64>| m[[0, 0]] * m[[1, 1]] - m[[0, 1]] * m[[1, 0]];
    let half = 0.5 * (own[[0, 0]] + own[[1, 1]]);
    let apart = (half * half - determinant(&own)).sqrt();
    assert!((raised.lowest - (half - apart)).abs() <= 1e-12, "{} against {}", raised.lowest, half - apart);
    let floor = crate::constrained_posterior::ORTHANT_MOMENT_RELATIVE_TOLERANCE / 3.0;
    assert!((law[[0, 0]] + law[[1, 1]] - (floor + half + apart)).abs() <= 1e-12, "eigenvalues of {law:?}");
    assert!((determinant(&law) - floor * (half + apart)).abs() <= 1e-12, "eigenvalues of {law:?}");
    let turned = own.dot(&law) - law.dot(&own);
    assert!(turned.iter().all(|value| value.abs() <= 1e-12), "the eigenvectors moved: {turned:?}");

    let definite = array![[4.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 2.0]];
    let kept = raised_precision(&rows, &bounds, &beta, &gradient, &definite);
    assert!(matches!(kept, Ok(None)), "a positive definite precision stays as it is: {kept:?}");
    let on_the_face = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -2.0]];
    let refused = raised_precision(&rows, &bounds, &beta, &gradient, &on_the_face);
    assert!(refused.is_err(), "no multiplier holds the third coordinate: {refused:?}");
}

/// One row with multiplier `μ` and curvature `−aμ²`. In `e = μt` the density is `e^{−e + ae²/2}`
/// up to its turning point `1/a`. Its spread is `1 + 3a + 20.5a² + …`, so the law without that
/// curvature is short by about `3a`, which is what the fit's note says.
#[test]
fn a_law_without_its_negative_curvature_is_short_by_three_times_it_4638() {
    let multiplier = 3.0_f64;
    let floor = crate::constrained_posterior::ORTHANT_MOMENT_RELATIVE_TOLERANCE / 3.0;
    // Mean and spread of `e^{−e − xe²/2}` on `0 ≤ e ≤ end`, by Simpson's rule.
    let law = |x: f64, end: f64| {
        let steps = 400_000;
        let mut sums = [0.0_f64; 3];
        for k in 0..=steps {
            let e = end * f64::from(k) / f64::from(steps);
            let weight = if k == 0 || k == steps { 1.0 } else if k % 2 == 1 { 4.0 } else { 2.0 };
            let density = weight * (-e - 0.5 * x * e * e).exp();
            for (power, sum) in sums.iter_mut().enumerate() {
                *sum += density * e.powi(power as i32);
            }
        }
        let mean = sums[1] / sums[0];
        (mean, (sums[2] / sums[0] - mean * mean).sqrt())
    };
    for size in [0.005_f64, 0.01, 0.02] {
        let raised = raised_precision(
            &array![[1.0]],
            &array![0.0],
            &array![0.0],
            &array![multiplier],
            &array![[-size * multiplier * multiplier]],
        )
        .expect("the multiplier holds the row")
        .expect("the curvature is negative");
        let curvature = raised.precision[[0, 0]] / (multiplier * multiplier);
        assert!((curvature - floor).abs() <= 1e-13 && (raised.lowest + size).abs() <= 1e-13, "{raised:?}");
        let ((own_mean, own_spread), (mean, spread)) = (law(-size, 1.0 / size), law(curvature, 60.0));
        assert!((own_spread - spread - 3.0 * (size + floor)).abs() <= 30.0 * size * size, "at {size}: {own_spread}, {spread}");
        assert!((own_mean - mean - 2.0 * (size + floor)).abs() <= 15.0 * size * size, "at {size}: {own_mean}, {mean}");
    }
}

#[test]
fn negative_curvature_on_the_face_is_refused_by_name_2765() {
    let m = array![[1.0, 0.0], [0.0, -0.1]];
    let refusal =
        ConeLaplace::evaluate(&array![[1.0, 0.0]], &array![0.0], &array![0.0, 0.0], &array![2.0, 0.0], &m)
            .expect_err("the free direction has negative curvature");
    assert!(matches!(refusal, ConeLaplaceRefusal::NotPositiveDefinite { .. }), "{refusal}");
}

/// Both derivatives where the curvature along the normals is lifted: below `−κ` of the
/// multipliers' own, past the fold of the continuation, and past the point where `M + AᵀT̃A` at
/// the starting sites is indefinite. Rows at rest, moving, and three over two directions, whose
/// multipliers are only fixed as the shortest ones. The lift reads the multipliers of `g = Aᵀμ`, so
/// the moving rows hold the mode at every `θ`.
#[test]
fn both_derivatives_hold_where_the_normal_curvature_is_lifted_3173() {
    for corner in [-0.2, -1.5, -9.0] {
        for (label, family) in [
            ("rows at rest", Family::new(corner)),
            ("moving rows", Family::moving_at_a_mode(corner)),
            ("dependent rows", Family::dependent(corner)),
        ] {
            assert!(family.term([0.0, 0.0]).lifted.is_some(), "{label}, M11 {corner}: nothing was lifted");
            family.check_first_order(&format!("{label}, M11 {corner}"));
            family.check_second_order(&format!("{label}, M11 {corner}"));
        }
    }
}
