//! The anchor solves its equation wherever a fit can ask, its table holds the derivatives of that
//! root, and nothing that a cache has seen changes either.

use super::*;
use crate::test_support::{assert_derivatives, gauss_hermite_probabilists, skewed_grid};
use gam_math::jet_tower::Tower4;
use gam_math::probability::{normal_cdf, normal_pdf};
use ndarray::Array1;

fn gaussian_grid(nodes: usize) -> AnchorGridOwned {
    let (nodes, weights) = gauss_hermite_probabilists(nodes).expect("rule");
    AnchorGridOwned::new(nodes, weights)
}

/// The scores `((7i) mod 32)/8 − 2` of a calibration with delayed entry, ascending, one as heavy as
/// the other: every start of a fit was refused there (#2941).
fn calibration_scores() -> AnchorGridOwned {
    let nodes = (0..32).map(|k| f64::from(k) / 8.0 - 2.0).collect();
    AnchorGridOwned::new(nodes, vec![1.0 / 32.0; 32])
}

/// The scores of a law with their weights.
fn scores(grid: &AnchorGridOwned) -> impl Iterator<Item = (f64, f64)> + '_ {
    grid.nodes.iter().copied().zip(grid.weights.iter().copied())
}

/// `∂_q^i ∂_b^j α`.
fn partial<const SLOTS: usize>(table: &AnchorTable<SLOTS>, i: usize, j: usize) -> f64 {
    FACTORIAL[i] * FACTORIAL[j] * table.coefficients[i][j]
}

/// Wherever a line search can wander there is an anchor with a finite table, and the smaller tail
/// of the marginal law is the one that `q` names, to ten digits.
#[test]
fn every_trial_point_has_an_anchor_that_keeps_the_marginal_survival_2941() {
    let laws = [
        ("skewed", skewed_grid()),
        ("Gaussian", gaussian_grid(65)),
        ("calibration", calibration_scores()),
    ];
    let indices =
        [0.0, 0.2, 0.4, 1.0, 1.7, 3.2, 4.8, 5.5, 8.0, 12.0, 33.0, 36.0, 55.0, 84.0, 90.0];
    let slopes = [0.0, 0.1, 0.4, 0.9, 1.6, 3.0, 8.0, 12.0, 25.0];
    for (law, grid) in &laws {
        for q in indices.into_iter().flat_map(|q: f64| [q, -q]) {
            for b in slopes.into_iter().flat_map(|b: f64| [b, -b]) {
                let table = AnchorTaylor::solve(q, b, grid.view())
                    .unwrap_or_else(|reason| panic!("{law}, q={q}, b={b}: {reason}"));
                let alpha = table.root().alpha;
                // `Σ_k w_k Φ(∓η_k)` in logarithms, for the tail that has the digits.
                let side = if q >= 0.0 { -1.0 } else { 1.0 };
                let terms: Vec<f64> = scores(grid)
                    .map(|(u, w)| w.ln() + normal_logcdf(side * (alpha + b * u)))
                    .collect();
                let largest = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum: f64 = terms.iter().map(|term| (term - largest).exp()).sum();
                let (tail, want) = (largest + sum.ln(), normal_logcdf(side * q));
                assert!(
                    (tail - want).abs() <= 1e-10,
                    "{law}, q={q}, b={b}: the logarithm of the tail is {tail}, not {want}"
                );
            }
        }
    }
}

/// On a Gaussian law the anchor is `q·√(1 + b²)`; a steep slope needs a finer rule.
#[test]
fn a_gaussian_law_has_its_closed_form() {
    let grid = gaussian_grid(65);
    for q in [-2.5, -0.7, 0.0, 0.6, 2.2] {
        for b in [-1.1, -0.3, 0.0, 0.45, 1.6] {
            let table = AnchorTaylor::solve(q, b, grid.view()).expect("anchor");
            let c = (1.0_f64 + b * b).sqrt();
            for ((i, j), want, bar) in [
                ((0, 0), q * c, 1e-9),
                ((1, 0), c, 1e-8),
                ((0, 1), q * b / c, 1e-8),
                ((2, 0), 0.0, 1e-8),
                ((1, 1), b / c, 1e-7),
                ((0, 2), q / (c * c * c), 1e-7),
            ] {
                let found = partial(&table, i, j);
                assert!(
                    (found - want).abs() < bar,
                    "q={q}, b={b}: the derivative ({i}, {j}) is {found}, not {want}"
                );
            }
        }
    }
    let grid = gaussian_grid(128);
    for q in [-1.0, 0.5, 2.0] {
        for b in [2.0, 3.0, 4.0] {
            let alpha = solve_anchor(q, b, grid.view()).expect("anchor");
            let want = q * (1.0_f64 + b * b).sqrt();
            assert!((alpha - want).abs() < 1e-5, "q={q}, b={b}: {alpha}, not {want}");
        }
    }
}

/// Where everybody has the score `u`, the anchor is `q − b·u`, however deep in a tail.
#[test]
fn a_law_of_one_point_has_its_closed_form_2941() {
    for u in [0.0, 0.37] {
        let grid = AnchorGridOwned::new(vec![u], vec![1.0]);
        for q in [-90.0, -84.0, -70.55899843438496, -12.0, 0.0, 12.0, 80.0, 90.0] {
            for b in [-25.0, -21.12209971696722, -1.0, 0.0, 1.0, 25.0] {
                let table = AnchorTaylor::solve(q, b, grid.view())
                    .unwrap_or_else(|reason| panic!("u={u}, q={q}, b={b}: {reason}"));
                let assert_entry = |(i, j): (usize, usize), want: f64, bar: f64| {
                    let found = table.coefficients[i][j];
                    assert!(
                        (found - want).abs() <= bar,
                        "u={u}, q={q}, b={b}: c[{i}][{j}] is {found:e}, not {want}"
                    );
                };
                let operands = f64::abs(q) + f64::abs(b * u);
                assert_entry((0, 0), q - b * u, 2e-13 + 4.0 * f64::EPSILON * operands);
                assert_entry((1, 0), 1.0, 1e-11);
                assert_entry((0, 1), -u, 4.0 * f64::EPSILON);
                for place in stored_entries(TAYLOR_SLOTS).filter(|(i, j)| i + j > 1) {
                    assert_entry(place, 0.0, 1e-11);
                }
            }
        }
    }
}

/// The table, and the solve in logarithms that stands in for it deep in a tail, have the
/// coefficients `exact`, degree by degree from `α` (`c[0][d], …, c[d][0]`).
fn assert_exact(grid: &AnchorGridOwned, (q, b): (f64, f64), exact: &[f64; 28], bar: f64) {
    let table = AnchorTable::<ANCHOR_SIXTH_SLOTS>::solve(q, b, grid.view()).expect("table");
    let alpha = table.root().alpha;
    let logged = log_space_coefficients::<ANCHOR_SIXTH_SLOTS>(alpha, q, b, grid.view())
        .expect("solve in logarithms");
    let places = (0..ANCHOR_SIXTH_SLOTS).flat_map(|d| (0..=d).map(move |i| (i, d - i)));
    for ((i, j), want) in places.zip(exact) {
        for (route, found) in [("table", table.coefficients[i][j]), ("logarithms", logged[i][j])] {
            assert!(
                (found - want).abs() <= bar,
                "q={q}, b={b}: c[{i}][{j}] is {found:e} by the {route}, not {want:e}"
            );
        }
    }
}

/// Against a solution with a hundred digits, for scores that take three values, in the middle and
/// far in both tails.
#[test]
fn the_table_has_the_digits_of_an_exact_solution_3639() {
    let grid = AnchorGridOwned::new(vec![-1.0, 0.25, 2.0], vec![0.5, 0.3, 0.2]);
    let references: [(f64, f64, [f64; 28]); 7] = [
        (-1.5, 0.8, [
            -2.1488279659195815,
            -1.561333210968769, 1.4530908537321054,
            -0.6575343497959228, 0.7948919120417581, 0.13990717890609372,
            0.483171087838617, -0.39485964764053927, 0.6675922182084694, -0.006599939777813645,
            -0.07438927942828481, -0.604456132011123, 0.6209660878367592, 0.2322595857956951,
            -0.04132820885071784,
            -0.2977246920748671, 0.9065330532375642, -1.0007208805707912, 1.0626837102221953,
            -0.14120071304579482, -0.02478822389528947,
            0.3562959336969193, -0.2498734126223817, -0.6163032052358949, 0.6271647612450634,
            0.43678807995798885, -0.2472813498535204, -0.0009555628571741016,
        ]),
        (0.4, -1.1, [
            0.4854108075408396,
            -0.04785037748712133, 1.916339552084989,
            -0.05219785431280431, -1.5030844903019227, 0.41138502060986676,
            -0.10215635576062256, 0.01187033430930677, -1.1568161967350936,
            0.014151020426317691,
            0.10581758240860925, 0.9050210381520097, 0.30396054323356536, -0.7100823516555124,
            -0.23412514408130733,
            0.0939585609334356, 0.16632864638626133, 2.480273194465365, 2.592565910655281,
            0.19581849054883127, -0.3251059270089954,
            -0.09390050932118892, -0.8036103400859786, -2.5730892431258274, -1.7816021881154116,
            4.207411815833485, 1.8607767137604252, -0.19704648301467642,
        ]),
        (6.0, 0.5, [
            6.388287572311732,
            0.984577307962205, 1.0168647072968702,
            0.062327669822648216, 0.009730768205740897, -0.0023219015964972612,
            -0.1635292920557034, -0.029407539192550826, -0.003075970101715888,
            0.00028936452793769157,
            0.31430585880947093, 0.05016605991604578, 0.00616892176665511,
            0.0006507630846684614, -3.304680026250337e-05,
            -0.4817641540118387, -0.04524524710918436, -0.003651868305958262,
            -0.0006606351074658898, -0.00010433456428649182, 3.5545469599502166e-06,
            0.6575821672459005, 0.006202544302358069, -0.006516055653258612,
            -0.0007202292701928077, 1.2902831493093658e-05, 1.3788839206976828e-05,
            -3.7216657859605455e-07,
        ]),
        (-20.0, 0.5, [
            -20.919566857677847,
            -1.9999999517730238, 1.0040178335629937,
            -8.775052513570975e-07, 4.236831122728084e-08, 0.00020060970628389568,
            1.0619742618246683e-05, -7.285388844441766e-07, 1.8619197197226923e-08,
            1.0012000835141592e-05,
            -9.616773204233498e-05, 8.301843053901553e-06, -3.0155496875607375e-07,
            5.457859384808622e-09, 4.994530478232033e-07,
            0.0006950551921108103, -7.049202664967627e-05, 3.2216919154252165e-06,
            -8.294381620331312e-08, 1.200659990992649e-09, 2.490223741931099e-08,
            -0.0041764615111064265, 0.0004754606023788105, -2.550936091206245e-05,
            8.266674494056216e-07, -1.704849690569138e-08, 2.1146349668357176e-10,
            1.2406425512326575e-09,
        ]),
        (20.0, -0.7, [
            21.319566856356474,
            -1.999999999968678, 1.0040178347870534,
            5.795035209624807e-10, -3.8523589677269814e-11, -0.00020061027495364546,
            7.13180096770733e-09, -6.852272077388597e-10, 2.3698200118209442e-11,
            1.0012177544708698e-05,
            6.567870822475776e-08, -8.092754316984772e-09, 4.0460309930023455e-10,
            -9.722340605068349e-12, -4.99494380492621e-07,
            4.827856105233208e-07, -7.13815860080231e-08, 4.577023145447699e-09,
            -1.590515825547607e-10, 2.9927153925079558e-12, 2.491000246955072e-08,
            2.9506002956800456e-06, -5.014690084938441e-07, 3.8578945846783135e-08,
            -1.7197822832308234e-09, 4.682397907164154e-11, -7.373111942141798e-13,
            -1.2418635503813755e-09,
        ]),
        (-39.0, 0.5, [
            -39.95873764043241,
            -1.9999999999999971, 1.0010577394688933,
            -9.78398732245366e-14, 2.458804222794472e-15, 2.7111199805722913e-05,
            2.2720084536244805e-12, -8.324163781113316e-14, 1.076931276961609e-15,
            6.948081046545495e-07,
            -3.954494343936079e-11, 1.8758429349204178e-12, -3.5382127240090774e-14,
            3.1447778926611155e-16, 1.7804428233536072e-08,
            5.502843118837412e-10, -3.16532599442589e-11, 7.729911703695039e-13,
            -1.0017600907806818e-14, 6.887871895209779e-17, 4.5618319638146735e-10,
            -6.377151080940215e-09, 4.265865929000595e-10, -1.2631482348188656e-11,
            2.1194917409291638e-13, -2.1252485102021632e-15, 1.2069934229912082e-17,
            1.16869148713944e-11,
        ]),
        (39.0, -0.7, [
            40.35873764043241,
            -2.0, 1.0010577394688935,
            8.182090098499655e-20, -2.8536525317771398e-21, -2.711119980573926e-05,
            1.9167361786911134e-18, -9.829829833516873e-20, 1.7497882427203577e-21,
            6.948081046594684e-07,
            3.365519763052695e-17, -2.2549267058819257e-18, 5.902426042621239e-20,
            -7.153177801462856e-22, -1.7804428234647e-08,
            4.724565704556148e-16, -3.875284796832212e-17, 1.3252632400509061e-18,
            -2.3618370966164023e-20, 2.1932871369662323e-22, 4.5618319658239003e-10,
            5.5235697991262545e-15, -5.322043608755187e-16, 2.2280914647983144e-17,
            -5.187928111277336e-19, 7.085158172025631e-21, -5.380282036286552e-23,
            -1.1686914901708436e-11,
        ]),
    ];
    for (q, b, exact) in &references {
        assert_exact(&grid, (*q, *b), exact, 1e-11);
    }
}

/// The same where the density of every score underflows. The coefficients grow with their order.
#[test]
fn the_table_has_its_digits_where_every_density_underflows_2941() {
    let grid = calibration_scores();
    let references: [(f64, f64, [f64; 28]); 3] = [
        (-83.97022428333848, -0.09658543743257131, [
            -84.12748791793987,
            1.9287945535124047, 1.000345755737418,
            -0.5863944128639942, -0.0013495000994498488, 3.341894864535673e-06,
            -4.387843376241319, -0.00815942436110164, -1.7428897997554483e-05,
            3.311965521633151e-08,
            -34.2482608983578, -0.05306455297895368, -9.15647007923548e-05,
            -2.0869102510080858e-07, 3.344333080274299e-10,
            -283.38295150166107, -0.4061536193578948, -0.0006182688370840474,
            -1.0745940378833293e-06, -2.483200539290113e-09, 3.4115566268991894e-12,
            -2444.5302192846425, -3.370896402234678, -0.004854999561226839,
            -7.443256752186493e-06, -1.2817177129564104e-08, -2.956823746388458e-11,
            3.495792523566411e-14,
        ]),
        (90.0, 0.05, [
            90.07086314771395,
            1.8344263832875267, 1.0002317688055609,
            2.16452615672989, 0.002405534691936459, -1.9070536129372436e-06,
            -29.6140190371814, -0.025306256967126378, -2.7428649958827928e-05,
            1.610980342121035e-08,
            444.33247062751, 0.3292664084760329, 0.0002743463729753114, 3.048308439084304e-07,
            -1.366496585751529e-10,
            -7101.648615058016, -4.91459047782718, -0.00363014432103241,
            -3.0318348855273468e-06, -3.3826634783161636e-09, 1.1423122126263475e-12,
            117990.37732865335, 77.65085815161422, 0.053218170708886695, 3.939868856922591e-05,
            3.3241999782667076e-08, 3.745387584051183e-11, -9.222385325246134e-15,
        ]),
        (-70.55899843438496, -21.12209971696722, [
            -112.75407236425197,
            2.0, 1.0006964381929662,
            -2.471888933624879e-83, -1.4285099087009078e-83, 9.874661086910829e-06,
            -7.532717424247805e-83, -6.497165299157405e-83, -1.8871479998284845e-83,
            1.400315631221208e-07,
            -1.721291589784594e-82, -1.9696067874828293e-82, -8.538476348826795e-83,
            -1.6620370551533528e-83, 1.9860668449036672e-09,
            -3.146052340526489e-82, -4.4771582432925985e-82, -2.5748793318786964e-82,
            -7.480609947021176e-83, -1.097842542370894e-83, 2.8172542885845052e-11,
            -4.790875531460358e-82, -8.13993976705257e-82, -5.822207245243868e-82,
            -2.2439969407169227e-82, -4.915257326216277e-83, -5.801399869490285e-84,
            3.9968935469076083e-13,
        ]),
    ];
    for (q, b, exact) in &references {
        let density: f64 =
            scores(&grid).map(|(u, w)| w * normal_pdf(exact[0] + b * u)).sum();
        assert_eq!(density, 0.0, "q={q}, b={b}");
        let largest = exact[1..].iter().fold(1.0, |largest: f64, entry| largest.max(entry.abs()));
        assert_exact(&grid, (*q, *b), exact, 1e-11 * largest);
    }
}

/// From the anchor to the sixth order, which the fifth derivative of a likelihood reads, each order
/// is the derivative of the one before. A table of fewer orders has the same bits.
#[test]
fn every_order_of_the_table_is_the_derivative_of_the_one_before_2945() {
    let grid = skewed_grid();
    let table_at = |q: f64, b: f64| {
        AnchorTable::<ANCHOR_SIXTH_SLOTS>::solve(q, b, grid.view()).expect("table")
    };
    let orders = [
        ("rates", 1e-8),
        ("second derivatives", 1e-6),
        ("third derivatives", 1e-6),
        ("fourth derivatives", 1e-6),
        ("fifth derivatives", 1e-6),
        ("sixth derivatives", 1e-6),
    ];
    // The derivatives of each order below the sixth, once more along `q` or `b`.
    let all = |table: &AnchorTable<ANCHOR_SIXTH_SLOTS>, along_q: usize, along_b: usize| {
        (0..orders.len())
            .map(|d| (0..=d).map(|i| partial(table, i + along_q, d - i + along_b)).collect())
            .collect::<Vec<Array1<f64>>>()
    };
    for q in [-2.1, -0.6, 0.3, 1.6, 3.4] {
        for b in [-1.2, -0.2, 0.0, 0.7, 1.9] {
            let table = table_at(q, b);
            assert_derivatives(
                &format!("q={q}, b={b}"),
                &orders,
                2,
                |axis| all(&table, 1 - axis, axis),
                |axis, step| {
                    let [dq, db] = if axis == 0 { [step, 0.0] } else { [0.0, step] };
                    all(&table_at(q + dq, b + db), 0, 0)
                },
            );
            let fifth = AnchorTaylor::solve(q, b, grid.view()).expect("table");
            let third = AnchorTable::<DERIVATIVE_SLOTS>::solve(q, b, grid.view()).expect("table");
            for (i, j) in stored_entries(TAYLOR_SLOTS) {
                let want = table.coefficients[i][j];
                assert_eq!(fifth.coefficients[i][j], want, "q={q}, b={b}: c[{i}][{j}]");
                if i + j < DERIVATIVE_SLOTS {
                    assert_eq!(third.coefficients[i][j], want, "q={q}, b={b}: c[{i}][{j}]");
                }
            }
        }
    }
}

/// Over two parameters that `q` and `b` move with, the lifted anchor and its lifted rate have the
/// table's derivatives.
#[test]
fn a_lift_carries_every_derivative_of_the_table_2928() {
    let grid = skewed_grid();
    let table = AnchorTaylor::solve(0.3, 0.7, grid.view()).expect("table");
    let (q, delta_b) = (Tower4::<2>::variable(0.3, 0), Tower4::<2>::variable(0.0, 1));
    for (name, lifted, order) in [
        ("anchor", table.lift(&q, &delta_b), 0),
        ("rate", table.lift_q_derivative(&q, &delta_b), 1),
    ] {
        let assert_channel = |axes: &[usize], found: f64| {
            let along_b: usize = axes.iter().sum();
            let want = partial(&table, order + axes.len() - along_b, along_b);
            assert!(
                (found - want).abs() <= 1e-12 * (1.0 + want.abs()),
                "the derivative {axes:?} of the {name} is {found}, not {want}"
            );
        };
        assert_channel(&[], lifted.v);
        for i in 0..2 {
            assert_channel(&[i], lifted.g[i]);
            for j in 0..2 {
                assert_channel(&[i, j], lifted.h[i][j]);
                for k in 0..2 {
                    assert_channel(&[i, j, k], lifted.t3[i][j][k]);
                    for l in 0..2 {
                        assert_channel(&[i, j, k, l], lifted.t4[i][j][k][l]);
                    }
                }
            }
        }
    }
}

/// The two partials that a prediction reads are the table's, also where every density underflows.
#[test]
fn a_prediction_reads_the_rates_of_the_table() {
    let grid = skewed_grid();
    for q in [-60.0, -9.0, -3.5, -1.0, -0.2, 0.0, 0.3, 1.7, 4.0, 8.5, 60.0] {
        for b in [0.0, 0.05, 0.4, 1.3, 2.8] {
            let table = AnchorTaylor::solve(q, b, grid.view()).expect("table");
            let (a_q, a_b) = anchor_first_derivatives(table.root().alpha, q, b, grid.view())
                .expect("partials");
            for (name, found, want) in
                [("q", a_q, partial(&table, 1, 0)), ("b", a_b, partial(&table, 0, 1))]
            {
                assert!(
                    (found - want).abs() <= 1e-10 * want.abs().max(1e-3),
                    "q={q}, b={b}: the partial in {name} is {found}, not {want}"
                );
            }
        }
    }
}

/// The derivatives in one score of the law are those of the anchor on the moved law.
#[test]
fn the_derivatives_in_a_score_match_a_moved_law_2484() {
    let grid = skewed_grid();
    let step = 1e-4;
    let derivatives = |q: f64, b: f64, grid: &AnchorGridOwned| {
        AnchorTaylor::solve(q, b, grid.view()).expect("table").derivatives()
    };
    for (q, b) in [(-1.4, -0.8), (-0.2, 0.7), (0.5, 0.0), (1.9, 1.5)] {
        let nodes = anchor_node_derivatives(&derivatives(q, b, &grid), b, grid.view())
            .expect("derivatives in the scores");
        for k in [3, 12, 20, 33] {
            let moved = |step: f64| {
                let mut moved = grid.clone();
                moved.nodes[k] += step;
                derivatives(q, b, &moved)
            };
            let (up, down) = (moved(step), moved(-step));
            for (name, found, up, down) in [
                ("α", nodes[k].a_u, up.alpha, down.alpha),
                ("α_q", nodes[k].a_qu, up.a_q, down.a_q),
                ("α_b", nodes[k].a_bu, up.a_b, down.a_b),
                ("α_qq", nodes[k].a_qqu, up.a_qq, down.a_qq),
                ("α_qb", nodes[k].a_qbu, up.a_qb, down.a_qb),
            ] {
                let difference = (up - down) / (2.0 * step);
                assert!(
                    (found - difference).abs() < 1e-6,
                    "q={q}, b={b}, score {k}: the derivative of {name} is {found}, not {difference}"
                );
            }
        }
    }
}

/// Where a solve starts is a choice of work, not of a value, also at a start so far out that every
/// density and every tail underflows there.
#[test]
fn a_root_does_not_depend_on_where_its_solve_starts() {
    let grid = skewed_grid();
    for q in [-6.0, -1.5, 0.4, 3.0] {
        for b in [0.1, 0.9, 2.2] {
            let root = solve_anchor(q, b, grid.view()).expect("root");
            for seed in [root + 0.3, root - 0.25, root + 1.5, 0.0, -100.0, 100.0] {
                let (found, _) = solve_anchor_with(q, b, grid.view(), seed).expect("root");
                assert!(
                    (found.alpha - root).abs() <= 1e-12 * (1.0 + root.abs()),
                    "q={q}, b={b}, from {seed}: {} against {root}",
                    found.alpha
                );
            }
        }
    }
}

/// The residual of `T(α) = Φ(−α)`, whose root is `α = q`, for a tail that is wrong by the factor
/// `exp(±error)`, away from the root on both sides, and that declares the error `declared`.
fn residual_of_a_wrong_tail(alpha: f64, q: f64, error: f64, declared: f64) -> LogTailResidual {
    let log_target = smaller_tail_log_target(q);
    let tail = normal_cdf(-alpha);
    let shift = if tail.ln() > log_target { error } else { -error };
    let hazard = normal_pdf(alpha) / tail;
    LogTailResidual {
        value: tail.ln() + shift - log_target,
        derivatives: log_derivatives([-hazard, hazard * alpha, hazard * (1.0 - alpha * alpha)]),
        rounding: declared + anchor_residual_rounding(log_target, 1),
    }
}

/// A tail that is a sum of integrals is right only to an error far above rounding, and its residual
/// can jump over zero. A solve that knows the error accepts the jump; one that does not is refused.
/// The error is so large that the last term of a step is above rounding, which ends a solve too.
#[test]
fn a_root_is_found_to_the_declared_error_of_its_tail_3216() {
    let (q, error) = (5.0_f64, 1e-3_f64);
    let solve = |declared: f64| {
        let residual = |alpha| Ok(residual_of_a_wrong_tail(alpha, q, error, declared));
        solve_log_tail_root(q + 3.0, true, residual, "wrong tail", String::new)
    };
    let refused = solve(0.0).expect_err("no float has a residual of zero");
    assert!(refused.contains("adjacent floats"), "{refused}");
    let declared = error.exp_m1();
    let root = solve(declared).expect("the declared error covers the jump").root;
    let hazard = normal_pdf(q) / normal_cdf(-q);
    assert!((root - q).abs() * hazard <= 2.0 * declared, "{root} against {q}");
}

/// A start so far out that its tail underflows still says on which side the root is.
#[test]
fn a_start_whose_tail_underflows_leads_to_the_root_3216() {
    let (q, seed) = (5.0_f64, 60.0_f64);
    let residual = |alpha: f64| residual_of_a_wrong_tail(alpha, q, 0.0, 0.0);
    assert_eq!(residual(seed).value, f64::NEG_INFINITY);
    let root = solve_log_tail_root(seed, true, |alpha| Ok(residual(alpha)), "far start", String::new)
        .expect("root")
        .root;
    let at_root = residual(root);
    let resolution = 4.0 * at_root.rounding.max(ANCHOR_LOG_RESIDUAL_TOL) / at_root.derivatives[0].abs();
    assert!((root - q).abs() <= resolution, "{root} against {q}");
}

/// An anchor is a function of its equation, to the last bit: neither the equations that a row asked
/// before nor those of other rows change it, though they differ in one bit or stand in one entry of
/// the table that rows share. An equation is solved once for a row, or once for all rows of a law
/// that they share (#2928). Roots that started from the last one differed in their last bits from
/// run to run (#2983).
#[test]
fn an_anchor_does_not_depend_on_what_was_asked_before_2983() {
    let grid = skewed_grid();
    // Slopes beyond the charts of a shared law, which would answer without a solve.
    let (q, b) = (0.7_f64, 4.8_f64);
    let mut equations = vec![(q, b), (q.next_up(), b), (q, b.next_up()), (5.0, -4.5)];
    equations.extend((1..=64).map(|n| (q + 3e-4 * f64::from(n), b - 4e-4 * f64::from(n))));
    for shared in [false, true] {
        let cache = AnchorRootCache::with_shared_index(2, 2, shared, |_, _| 7);
        let context = AnchorRowContext { grid: grid.view(), roots: Some(&cache) };
        for &(q, b) in &equations {
            let empty = cache.empty_like();
            let alone = AnchorRowContext { grid: grid.view(), roots: Some(&empty) };
            let root = solve_anchor_in_slot(q, b, alone, 0, 0).expect("root");
            let table = AnchorTaylor::at(root, q, b, grid.view()).expect("table");
            if !shared {
                assert_eq!(root, solve_anchor_root(q, b, grid.view()).expect("root"));
            }
            for (row, slot) in [(0, 0), (0, 1), (1, 0)] {
                let case = format!("q={q}, b={b}, row {row}, slot {slot}, shared: {shared}");
                let found = solve_anchor_in_slot(q, b, context, row, slot).expect("root");
                assert_eq!(found, root, "{case}");
                // The first answer is formed, the second is what the slot has kept.
                for _ in 0..2 {
                    let found = anchor_derivatives_in_slot(q, b, context, row, slot);
                    assert_eq!(found.expect("derivatives"), table.derivatives(), "{case}");
                    let found = anchor_taylor_in_slot(q, b, context, row, slot);
                    assert_eq!(found.expect("table"), table, "{case}");
                }
            }
        }
        let solves = equations.len() as u64 * if shared { 2 } else { 3 };
        assert_eq!(cache.counts().cold_solves, solves, "shared: {shared}");
    }
}

/// On a global law a chart answers an equation or starts its solve: the root to its
/// own resolution and the table to the bits a solved one keeps, a lower order's the
/// leading part of a higher one's. On a Gauss–Hermite law the charts answer every
/// equation of an ordinary fit; on the two-peaked one their bound declines most of
/// them. The answer is the same bits whatever order the equations came in, and in a
/// search that starts over. A solve ends within two evaluations, inside the lattice
/// and outside (gam#2928, gam#2983).
#[test]
fn charts_answer_a_global_law_and_the_anchor_is_a_function_of_its_equation_2928() {
    let mut equations = Vec::new();
    for i in 0..60 {
        for j in 0..40 {
            equations.push((-4.0 + 0.1343 * f64::from(i), -1.5 + 0.0751 * f64::from(j)));
        }
    }
    for (grid, answers_all) in [(skewed_grid(), false), (gaussian_grid(41), true)] {
        let cache = AnchorRootCache::new(1, 1, true);
        let table = |cache: &AnchorRootCache, (q, b): (f64, f64)| {
            let context = AnchorRowContext { grid: grid.view(), roots: Some(cache) };
            anchor_taylor_in_slot(q, b, context, 0, 0).expect("table")
        };
        let forward: Vec<_> = equations.iter().map(|&at| table(&cache, at)).collect();
        let ordinary = cache.counts();
        assert!(ordinary.cold_evaluations <= 2 * ordinary.cold_solves, "{ordinary}");
        assert_eq!(ordinary == AnchorSolveCounts::default(), answers_all, "{ordinary}");
        let context = AnchorRowContext { grid: grid.view(), roots: Some(&cache) };
        for (&(q, b), charted) in equations.iter().zip(&forward) {
            let solved = AnchorTaylor::solve(q, b, grid.view()).expect("solve");
            let (root, exact) = (charted.root(), solved.root());
            let scale = 1.0 + exact.alpha.abs();
            assert!(
                (root.alpha - exact.alpha).abs() <= 1e-12 * scale
                    && (root.a_q - exact.a_q).abs() <= 1e-12 * exact.a_q.max(1.0),
                "({q}, {b}): {root:?} against {exact:?}"
            );
            for (i, j) in stored_entries(TAYLOR_SLOTS) {
                let error = (charted.coefficients[i][j] - solved.coefficients[i][j]).abs();
                assert!(
                    keeps_table_bits(&solved.coefficients, ANCHOR_TAYLOR_ORDER, 0.5 * error),
                    "({q}, {b}) c[{i}][{j}] is off by {error:e}"
                );
            }
            assert_eq!(solve_anchor_in_slot(q, b, context, 0, 0).expect("root"), root);
            assert_eq!(
                anchor_derivatives_in_slot(q, b, context, 0, 0).expect("derivatives"),
                charted.derivatives()
            );
        }
        let (again, reversed) = (cache.empty_like(), AnchorRootCache::new(1, 1, true));
        for (&at, charted) in equations.iter().zip(&forward).rev() {
            assert_eq!(table(&again, at), *charted, "a search that starts over, at {at:?}");
            assert_eq!(table(&reversed, at), *charted, "the reverse order, at {at:?}");
        }
        let far: Vec<_> = (0..400)
            .map(|n| (8.5 + 0.011 * f64::from(n), -4.2 - 0.007 * f64::from(n)))
            .collect();
        let before = cache.counts();
        for &at in &far {
            let root = table(&cache, at).root();
            let exact = solve_anchor_root(at.0, at.1, grid.view()).expect("solve");
            assert!(
                (root.alpha - exact.alpha).abs() <= 1e-12 * (1.0 + exact.alpha.abs()),
                "{at:?}: {root:?} against {exact:?}"
            );
        }
        let after = cache.counts();
        assert_eq!(after.cold_solves - before.cold_solves, 400);
        assert!(after.cold_evaluations - before.cold_evaluations <= 800, "{before}, then {after}");
        for &at in far.iter().rev() {
            assert_eq!(table(&reversed, at), table(&cache, at), "the reverse order, at {at:?}");
        }
    }
}
