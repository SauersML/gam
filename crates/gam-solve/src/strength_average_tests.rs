use super::*;
use gam_linalg::faer_ndarray::FaerCholesky;
use ndarray::array;

fn penalty(root: Array2<f64>, first: usize, total_dim: usize) -> CanonicalPenalty {
    let columns = root.ncols();
    let local = root.t().dot(&root);
    let (values, _) = local.eigh(Side::Lower).expect("a symmetric matrix");
    CanonicalPenalty {
        nullity: columns - root.nrows(),
        positive_eigenvalues: values.iter().copied().filter(|&value| value > 1e-10).collect(),
        root: root.into_shared(),
        local: local.into_shared(),
        col_range: first..first + columns,
        total_dim,
    }
}

impl QuadraticFit<'_> {
    /// `Z` with `Z·Zᵀ = H⁻¹`.
    fn root(&self) -> Array2<f64> {
        let mut hessian = self.gram.clone();
        for (penalty, &strength) in self.penalties.iter().zip(self.strengths) {
            let columns = penalty.col_range.clone();
            hessian.slice_mut(s![columns.clone(), columns]).scaled_add(strength, &penalty.local);
        }
        let upper = hessian.cholesky(Side::Lower).expect("a mode").lower_triangular().reversed_axes();
        inverse_of_upper(&upper)
    }

    fn averaged(&self, index: usize, walls: Option<&Walls>) -> Option<StrengthAverage> {
        let fit = self.whitened(&self.root(), walls).expect("a root");
        self.averaged_over(index, &fit, None, walls).expect("the line has an average")
    }

    fn smoothing_correction(
        &self,
        inverse_root: &Array2<f64>,
        rho_covariance: &Array2<f64>,
        slopes: &Array2<f64>,
        walls: Option<&Walls>,
    ) -> Result<AveragedCorrection, String> {
        let averages = self.averages(inverse_root, rho_covariance.nrows(), walls, None);
        let law = averages.and_then(|averages| self.combined(averages, rho_covariance, slopes));
        law.map_err(|error| error.to_string())?.correction(inverse_root, walls)
    }
}

fn shared_directions(
    penalties: &[CanonicalPenalty],
    strengths: &Array1<f64>,
    index: usize,
    reference: f64,
) -> Directions {
    let columns = penalties[index].total_dim;
    let fit = QuadraticFit {
        rows: 8,
        gram: &Array2::eye(columns),
        response: &Array1::zeros(columns),
        penalties,
        strengths,
        noise: NoiseVariance::Known(1.0),
    };
    fit.shared_directions(index, reference).expect("a spectrum")
}

/// `ln det` of a symmetric positive definite matrix.
fn log_determinant(matrix: &Array2<f64>) -> f64 {
    let (values, _) = matrix.eigh(Side::Lower).expect("a symmetric matrix");
    values.iter().map(|value| value.ln()).sum()
}

/// `Z` with `Z·Zᵀ` the given matrix.
fn root_of(inverse: &Array2<f64>) -> Array2<f64> {
    let (values, vectors) = inverse.eigh(Side::Lower).expect("a symmetric matrix");
    vectors * &values.mapv(f64::sqrt)
}

/// A fit with one unpenalized level, all other coefficients under one of two penalties or both.
struct Example {
    gram: Array2<f64>,
    response: Array1<f64>,
    energy: f64,
    penalties: Vec<CanonicalPenalty>,
    /// The rows without the level's.
    degrees: f64,
}

impl Example {
    fn of(design: Array2<f64>, y: Array1<f64>, penalties: Vec<CanonicalPenalty>) -> Self {
        Self {
            gram: design.t().dot(&design),
            response: design.t().dot(&y),
            energy: y.dot(&y),
            penalties,
            degrees: y.len() as f64 - 1.0,
        }
    }

    /// Eight rows and three coefficients. The first penalty restrains two directions, the second
    /// one of them and the third direction.
    fn new() -> Self {
        let design = Array2::from_shape_fn((8, 4), |(row, column)| {
            let x = row as f64 / 3.5 - 1.0;
            [1.0, x, x * x - 0.4, (3.0 * x).sin()][column]
        });
        let penalties = vec![
            penalty(array![[1.0, 0.0, 0.0], [0.0, 0.7, 0.2]], 1, 4),
            penalty(array![[0.0, 0.5, 0.0], [0.0, 0.0, 0.9]], 1, 4),
        ];
        Self::of(design, array![0.3, -0.9, 0.4, 0.1, 1.3, 0.2, 1.9, 0.8], penalties)
    }

    /// Two of five coefficients are in no row. Both penalties restrain all five.
    fn beside_two_unseen() -> Self {
        let design = Array2::from_shape_fn((8, 6), |(row, column)| {
            let x = row as f64 / 3.5 - 1.0;
            [1.0, x, x * x - 0.4, (3.0 * x).sin(), 0.0, 0.0][column]
        });
        let penalties = vec![
            penalty(Array2::eye(5), 1, 6),
            penalty(Array2::from_diag(&array![1.0, 0.5, 0.8, 1.2, 0.7]), 1, 6),
        ];
        Self::of(design, array![0.3, -0.9, 0.4, 0.1, 1.3, 0.2, 1.9, 0.8], penalties)
    }

    /// Groups of five rows beside a slope. The level takes up what the groups have in common, so
    /// neither the data nor the slope's penalty sees that direction of theirs.
    fn groups_beside_a_slope(groups: usize) -> Self {
        Self::groups_beside_a_slope_in_the_order(groups, |row| row)
    }

    /// The same rows, `order(i)` in place `i`.
    fn groups_beside_a_slope_in_the_order(groups: usize, order: impl Fn(usize) -> usize) -> Self {
        let x = |row: usize| (1.7 * (row * row) as f64).sin();
        let design = Array2::from_shape_fn((5 * groups, 2 + groups), |(place, column)| match column {
            0 => 1.0,
            1 => x(order(place)),
            _ => f64::from(u8::from(order(place) / 5 == column - 2)),
        });
        let y = Array1::from_shape_fn(5 * groups, |place| {
            let row = order(place);
            let effect = 0.4 * (2.9 * (row / 5) as f64).cos();
            1.3 * x(row) + effect + 0.5 * (2.3 * row as f64).cos()
        });
        Self::of(design, y, vec![
            penalty(array![[1.0]], 1, 2 + groups),
            penalty(Array2::eye(groups), 2, 2 + groups),
        ])
    }

    /// The coefficients, `H⁻¹`, the penalized deviance, `ln|H| − ln|S|₊` and the degrees of
    /// freedom at two strengths, each from its definition.
    fn at(&self, strengths: &Array1<f64>) -> (Array1<f64>, Array2<f64>, f64, f64, f64) {
        let size = self.gram.nrows();
        let mut penalty = Array2::<f64>::zeros((size, size));
        for (part, &strength) in self.penalties.iter().zip(strengths) {
            penalty
                .slice_mut(s![part.col_range.clone(), part.col_range.clone()])
                .scaled_add(strength, &part.local);
        }
        let hessian = &self.gram + &penalty;
        let mut inverse = Array2::<f64>::eye(size);
        hessian
            .cholesky(Side::Lower)
            .expect("a positive definite Hessian")
            .solve_mat_in_place(&mut inverse);
        let beta = inverse.dot(&self.response);
        let deviance = self.energy - beta.dot(&self.response);
        let volume = log_determinant(&hessian)
            - log_determinant(&penalty.slice(s![1.., 1..]).to_owned());
        let freedom = (&inverse * &self.gram).sum();
        (beta, inverse, deviance, volume, freedom)
    }

    fn average(&self, strengths: &Array1<f64>, index: usize, noise: NoiseVariance) -> StrengthAverage {
        QuadraticFit {
            rows: 8,
            gram: &self.gram,
            response: &self.response,
            penalties: &self.penalties,
            strengths,
            noise,
        }
        .averaged(index, None)
        .expect("the data see the penalized directions")
    }

    fn law(&self, strengths: &Array1<f64>, average: &StrengthAverage) -> (Array1<f64>, Array2<f64>) {
        let (beta, inverse, ..) = self.at(strengths);
        let spread = average.between.dot(&average.between.t()) + Array2::from_diag(&average.change());
        let change = average.directions.dot(&spread).dot(&average.directions.t());
        (beta + &average.shift, inverse * average.noise + change)
    }
}

fn assert_close(actual: &Array2<f64>, expected: &Array2<f64>, tolerance: f64) {
    let scale = expected.diag().mapv(f64::sqrt);
    for ((row, column), &want) in expected.indexed_iter() {
        let gap = (actual[[row, column]] - want).abs() / (scale[row] * scale[column]);
        assert!(gap <= tolerance, "entry {row}, {column} is off by {gap:.1e}:\n{actual}\n{expected}");
    }
}

/// The average is the ratio of integrals it stands for. Here they are sums over a fine grid of
/// `ln λ`, with every fit solved anew and the prior's median read off its degrees of freedom.
/// Along the direction that the groups have in common, pull and curvature are rounding. Three sizes
/// of groups are there because one alone can have a pull of exactly zero. Two groups have no integral
/// along that direction, so theirs is compared across it. Where no row sees a coefficient and the other
/// penalty is so weak that rounding hides it, the average is there all the same.
#[test]
fn the_average_is_the_integral_over_refits() {
    let across = Array2::eye(4) - array![[1.0], [0.0], [-1.0], [-1.0]].dot(&array![[1.0, 0.0, -1.0, -1.0]]) / 3.0;
    let examples = [
        (Example::new(), array![2.0, 0.6], Array2::eye(4)),
        (Example::beside_two_unseen(), array![2.0, 1e-16], Array2::eye(6)),
        (Example::groups_beside_a_slope(2), array![0.3, 8.0], across),
        (Example::groups_beside_a_slope(3), array![0.3, 8.0], Array2::eye(5)),
        (Example::groups_beside_a_slope(4), array![0.3, 8.0], Array2::eye(6)),
        (Example::groups_beside_a_slope(5), array![0.3, 8.0], Array2::eye(7)),
    ];
    for ((example, strengths, seen), index) in examples.iter().flat_map(|case| [(case, 0), (case, 1)]) {
        let size = example.gram.nrows();
        let degrees = example.degrees;
        let refit = |log_strength: f64| {
            let mut strengths = strengths.clone();
            strengths[index] = log_strength.exp();
            example.at(&strengths)
        };
        let freedom = |place: f64| refit(place).4;
        let half = 0.5 * (freedom(-20.0) + freedom(20.0));
        let (mut low, mut median) = (-20.0, 20.0);
        for _ in 0..50 {
            let middle = 0.5 * (low + median);
            *if freedom(middle) > half { &mut low } else { &mut median } = middle;
        }
        let step = 0.02;
        let (mut total, mut mean) = (0.0, Array1::<f64>::zeros(size));
        let mut second = Array2::<f64>::zeros((size, size));
        for node in -1000..=1000 {
            let place = node as f64 * step;
            let (beta, inverse, deviance, volume, _) = refit(place);
            let prior = (-0.5 * place).exp() / (1.0 + (median - place).exp());
            let weight = prior * (-0.5 * (degrees * deviance.ln() + volume)).exp();
            total += weight;
            mean.scaled_add(weight, &beta);
            let outer = Array2::from_shape_fn((size, size), |(row, column)| beta[row] * beta[column]);
            second.scaled_add(weight, &(inverse * (deviance / degrees) + outer));
        }
        mean /= total;
        let square = Array2::from_shape_fn((size, size), |(row, column)| mean[row] * mean[column]);
        let covariance = second / total - square;

        let deviance = example.at(strengths).2;
        let noise = NoiseVariance::Profiled {
            estimate: deviance / degrees,
            deviance,
            degrees,
            floor: example.energy,
        };
        let average = example.average(strengths, index, noise);
        let (averaged, law) = example.law(strengths, &average);
        let [law, covariance] = [law, covariance].map(|covariance| seen.dot(&covariance).dot(seen));
        let [averaged, mean] = [averaged, mean].map(|mean| seen.dot(&mean));
        assert_close(&law, &covariance, 1e-3);
        for ((actual, want), variance) in averaged.iter().zip(&mean).zip(covariance.diag()) {
            assert!((actual - want).abs() <= 1e-3 * variance.sqrt(), "{averaged} against {mean}");
        }
    }
}

/// Two groups differ in one direction alone, and its average leaves the level that they share without a
/// variance: the integral over `d` grows like `ln d`. The level has the averaged noise times its excess at
/// the average of `ln λ`, the difference has its average, and neither depends on the order of the rows or
/// on the strength of the fit.
#[test]
fn what_two_groups_share_has_the_variance_at_the_average_strength() {
    let rows = 10;
    let cases = [(1, 8.0), (3, 8.0), (7, 8.0), (9, 8.0), (1, 0.01), (3, 1e6)];
    let laws = cases.map(|(step, strength)| {
        let strengths = array![0.3, strength];
        let example = Example::groups_beside_a_slope_in_the_order(2, |row| (step * row + step / 2) % rows);
        let deviance = example.at(&strengths).2;
        let estimate = deviance / example.degrees;
        let noise = NoiseVariance::Profiled {
            estimate,
            deviance,
            degrees: example.degrees,
            floor: example.energy,
        };
        let average = example.average(&strengths, 1, noise);
        assert!(average.unbounded, "step {step}");
        assert!(!example.average(&strengths, 0, noise).unbounded, "step {step}");
        let (mean, law) = example.law(&strengths, &average);
        // The level up, the groups down: only their penalty sees it, with a curvature of `2λ`.
        let shared = array![1.0, 0.0, -1.0, -1.0];
        let whole = law.cholesky(Side::Lower).expect("a covariance");
        let along = shared.dot(&whole.solvevec(&shared)).recip();
        let expected = average.noise / (2.0 * average.log_strength[0].exp());
        assert!((along / expected - 1.0).abs() <= 1e-8, "{along} against {expected}");
        (mean, law)
    });
    let (mean, law) = &laws[0];
    for (other, covariance) in &laws[1..] {
        assert_close(covariance, law, 1e-3);
        for ((actual, want), variance) in other.iter().zip(mean).zip(law.diag()) {
            assert!((actual - want).abs() <= 1e-3 * variance.sqrt(), "{other} against {mean}");
        }
    }
}

/// A slope of a million standard deviations of the noise, under a ridge. The ridge costs nothing
/// only where its strength is about `(noise/slope)²`, thirty-four powers of `e` below the curvature
/// of the data. The reference is a sum over `ln λ` from the closed form of one coefficient.
#[test]
fn a_steep_slope_keeps_its_strength_far_below_the_data() {
    let (rows, degrees, slope, noise) = (150.0_f64, 149.0_f64, 1e5_f64, 0.06_f64);
    let residual = degrees * noise * noise;
    // The distance from `slope`, the variance factor `1/H` and the penalized deviance.
    let refit = |strength: f64| {
        let curvature = rows + strength;
        let short = slope * strength / curvature;
        (-short, curvature.recip(), residual + short * slope * rows)
    };
    let (mut total, mut mean, mut second) = (0.0, 0.0, 0.0);
    for node in -8000..=2000 {
        let strength = (node as f64 * 0.01).exp();
        let (away, factor, deviance) = refit(strength);
        let prior = strength.sqrt() / (strength + rows);
        let volume = -(factor * strength).ln();
        let weight = prior * (-0.5 * (degrees * (deviance / residual).ln() + volume)).exp();
        total += weight;
        mean += weight * away;
        second += weight * (deviance / degrees * factor + away * away);
    }
    mean /= total;
    let variance = second / total - mean * mean;

    let best = (noise / slope).powi(2);
    let (away, factor, deviance) = refit(best);
    let average = QuadraticFit {
        rows: 8,
        gram: &array![[rows]],
        response: &array![rows * slope],
        penalties: &[penalty(array![[1.0]], 0, 1)],
        strengths: &array![best],
        noise: NoiseVariance::Profiled {
            estimate: deviance / degrees,
            deviance,
            degrees,
            floor: rows * slope * slope,
        },
    }
    .averaged(0, None)
    .expect("the data see the slope");
    let direction = average.directions[[0, 0]];
    let between = average.between.row(0).dot(&average.between.row(0));
    let law = average.noise * factor + direction * direction * (between + average.change()[0]);
    assert!((law / variance - 1.0).abs() <= 1e-3, "variance {law} against {variance}");
    let gap = (away + average.shift[0] - mean).abs();
    assert!(gap <= 1e-3 * variance.sqrt(), "the mean is off by {gap}, the variance is {variance}");
}

/// The average leaves the strength, so the strength it starts from may not matter, not even one at
/// its limit.
#[test]
fn the_average_does_not_depend_on_the_strength_it_starts_from() {
    let example = Example::new();
    let laws = [1.5, 1e10].map(|strength| {
        let strengths = array![strength, 0.6];
        let average = example.average(&strengths, 0, NoiseVariance::Known(0.4));
        example.law(&strengths, &average)
    });
    assert_close(&laws[1].1, &laws[0].1, 1e-3);
    let gaps = &laws[1].0 - &laws[0].0;
    for (gap, variance) in gaps.iter().zip(laws[0].1.diag()) {
        assert!(gap.abs() <= 1e-3 * variance.sqrt(), "{} against {}", laws[1].0, laws[0].0);
    }
}

/// A penalty at its limit is 1e15 times the curvature of the data, and a sum of the two rounds the data
/// away where no entry of the penalty is exactly zero. The strength beside it keeps its average.
#[test]
fn a_strength_beside_one_at_its_limit_has_its_average() {
    let mut example = Example::new();
    example.gram *= 1e-3;
    example.response *= 1e-3;
    let axis = array![0.0, 1.0, 2.0, 3.0].insert_axis(Axis(1));
    let mirror = Array2::<f64>::eye(4) - axis.dot(&axis.t()) / 7.0;
    let within = mirror.slice(s![1.., 1..]);
    let turned = Example {
        gram: mirror.dot(&example.gram).dot(&mirror),
        response: mirror.dot(&example.response),
        energy: example.energy,
        penalties: example.penalties.iter().map(|part| penalty(part.root.dot(&within), 1, 4)).collect(),
        degrees: example.degrees,
    };
    let strengths = array![1.5e-3, 1e13];
    let [plain, seen] = [&example, &turned].map(|example| QuadraticFit {
        rows: 8,
        gram: &example.gram,
        response: &example.response,
        penalties: &example.penalties,
        strengths: &strengths,
        noise: NoiseVariance::Known(1.0),
    });
    let root = plain.root();
    let [expected, found] = [(plain, root.clone()), (seen, mirror.dot(&root))].map(|(fit, root)| {
        let averages = fit.averages(&root, 1, None, None).expect("no failure");
        let average = averages.into_iter().flatten().next().expect("an average");
        let spread = average.between.dot(&average.between.t()) + Array2::from_diag(&average.change());
        (average.shift, average.directions.dot(&spread).dot(&average.directions.t()))
    });
    let largest = |gaps: &Array2<f64>| gaps.iter().fold(0.0_f64, |largest, gap| largest.max(gap.abs()));
    let size = largest(&expected.1);
    let shift = (mirror.dot(&found.0) - &expected.0).insert_axis(Axis(1));
    assert!(largest(&shift) <= 1e-6 * size.sqrt(), "{found:?} for {expected:?}");
    let gap = mirror.dot(&found.1).dot(&mirror) - &expected.1;
    assert!(largest(&gap) <= 1e-6 * size, "{found:?} for {expected:?}");
}

/// Three curves of four coefficients, each with a bend, a level and a slope. The ranks of the penalties add
/// up to twelve, so no two of them share a direction, at any strengths, and also after a rotation that mixes
/// all twelve coefficients.
#[test]
fn the_curves_of_a_group_smooth_share_no_direction() {
    let (curves, size) = (3, 4);
    let columns = curves * size;
    let of_each_curve = |rows: Array2<f64>| {
        Array2::from_shape_fn((curves * rows.nrows(), columns), |(row, column)| {
            let (curve, row) = (row / rows.nrows(), row % rows.nrows());
            if column / size == curve { rows[[row, column % size]] } else { 0.0 }
        })
    };
    let roots = [
        array![[1.0, -2.0, 1.0, 0.0], [0.0, 1.0, -2.0, 1.0]],
        array![[0.5, 0.5, 0.5, 0.5]],
        array![[-0.6, -0.1, 0.2, 0.7]],
    ]
    .map(of_each_curve);
    let normal = Array1::from_shape_fn(columns, |column| 1.0 + (column as f64).sin());
    let normal = normal.view().insert_axis(Axis(1));
    let mirror = Array2::<f64>::eye(columns) - normal.dot(&normal.t()) * (2.0 / normal.mapv(|x| x * x).sum());
    for mix in [Array2::eye(columns), mirror] {
        let penalties = roots.each_ref().map(|root| penalty(root.dot(&mix), 1, columns + 1));
        for strengths in [[3.0, 0.2, 40.0], [1e12, 0.2, 1e-12], [3e12, 0.2, 1e-12], [3.0, 2e-6, 4e9]] {
            for index in 0..roots.len() {
                let shared = shared_directions(&penalties, &Array1::from_iter(strengths), index, 0.7);
                assert!(shared.held.is_empty(), "penalty {index} at {strengths:?}: {}", shared.free);
            }
        }
    }
}

/// The determinant of all penalties together, at `λ = 1/d²` for the first one of rank `r`, is `λ^r` times the
/// product of `a·d² + θ` over the directions that it shares, times a factor without `λ`. Three penalties of
/// rank 3, 3 and 2 on six coefficients leave one free. The first one shares three of its directions.
#[test]
fn the_shared_directions_make_up_the_determinant_of_all_penalties() {
    let roots = [
        array![[1.0, 0.0, 0.0, 0.0, 0.5, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.3], [0.0, 0.0, 1.0, 0.0, -0.4, 0.0]],
        array![[0.7, 1.0, 0.0, 0.0, 0.35, 0.3], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.2, 0.0, 0.42, 0.0]],
        array![[0.0, 0.3, 1.0, 0.0, -0.4, 0.09], [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]],
    ];
    let penalties = roots.map(|root| penalty(root, 0, 6));
    let reference = 0.7;
    for others in [[2.0, 0.3], [1e6, 0.3], [0.02, 1e6]] {
        let shared = shared_directions(&penalties, &array![1.0, others[0], others[1]], 0, reference);
        assert_eq!(shared.held.len(), 3);
        let rest = |strength: f64| {
            let mut whole = &penalties[0].local * strength;
            for (penalty, strength) in penalties[1..].iter().zip(others) {
                whole.scaled_add(strength, &penalty.local);
            }
            let (values, _) = whole.eigh(Side::Lower).expect("a symmetric matrix");
            assert!(values[0].abs() <= 1e-15 * values[5], "{values}");
            let along = shared.denominators(strength.recip()).mapv(f64::ln).sum();
            values.slice(s![1..]).mapv(f64::ln).sum() - 3.0 * strength.ln() - along
        };
        let expected = rest(reference);
        for strength in [1e-4, 0.05, 30.0, 1e4] {
            assert!((rest(strength) - expected).abs() <= 1e-7, "{others:?} at {strength}");
        }
    }
}

/// Two penalties on one coefficient: of the curvature `0.7 + λ`, the first is 0.7 and the second `λ`. Both
/// parts have all their digits, however much larger the one is than the other.
#[test]
fn both_parts_of_a_shared_direction_have_their_digits() {
    for other in [1e-18, 1e-6, 1.0, 1e6, 1e18] {
        let penalties = [penalty(array![[1.0]], 1, 2), penalty(array![[1.0]], 1, 2)];
        let shared = shared_directions(&penalties, &array![1.0, other], 0, 0.7);
        let whole = 0.7 + other;
        assert!((shared.held[0] * whole - 1.0).abs() <= 1e-12, "{} beside {other}", shared.held);
        assert!((shared.free[0] * whole / other - 1.0).abs() <= 1e-12, "{} beside {other}", shared.free);
    }
}

/// A ridge on three coefficients of different units, and a penalty of `1e12` on the difference of two of
/// them. Along that difference the ridge has `1e-6` and the other `2e12`.
#[test]
fn a_ridge_shares_the_one_direction_that_ties_two_of_its_coefficients() {
    let ridge = penalty(array![[1e-3, 0.0, 0.0], [0.0, 1e-3, 0.0], [0.0, 0.0, 1.0]], 0, 3);
    let tie = penalty(array![[1.0, -1.0, 0.0]], 0, 3);
    let reference = 3.0 / (1.0 + 2e-6);
    let shared = shared_directions(&[ridge, tie], &array![1.0, 1e12], 0, reference);
    assert_eq!(shared.held.len(), 1);
    assert!((shared.held[0] / 5e-19 - 1.0).abs() <= 1e-9, "{}", shared.held);
    assert!((shared.free[0] - 1.0).abs() <= 1e-12, "{}", shared.free);
}

/// No row sees the third coefficient, and another penalty holds the first a little. With two directions
/// that the data see and one that the penalties share, the third has no variance over the strength. The
/// units of the unpenalized fourth column move the strength that all is measured at, and nothing else.
#[test]
fn the_units_of_another_column_leave_an_unbounded_direction_unbounded() {
    let roots = [array![[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], array![[1.0, 0.0, 0.0, 0.0]]];
    let penalties = roots.map(|root| penalty(root, 0, 4));
    let variances = [1.0_f64, 100.0].map(|units| {
        let fit = QuadraticFit {
            rows: 8,
            gram: &Array2::from_diag(&array![1e4, 1e4, 0.0, 1e4 * units * units]),
            response: &array![0.0, 200.0, 0.0, 0.0],
            penalties: &penalties,
            strengths: &array![1e4, 1e-8],
            noise: NoiseVariance::Known(1.0),
        };
        let average = fit.averaged(0, None).expect("an average");
        assert!(average.unbounded, "units {units}");
        let along = &average.directions * &average.within.mapv(f64::sqrt);
        along.row(2).dot(&along.row(2))
    });
    assert!((variances[0] / variances[1] - 1.0).abs() <= 1e-3, "{variances:?}");
}

/// A year instead of a decade in the unpenalized column changes nothing for the penalized ones.
#[test]
fn the_units_of_an_unpenalized_column_do_not_matter() {
    let strengths = array![2.0, 0.6];
    let [plain, scaled] = [1.0, 1e6].map(|units| {
        let mut example = Example::new();
        example.gram.row_mut(0).mapv_inplace(|entry| entry * units);
        example.gram.column_mut(0).mapv_inplace(|entry| entry * units);
        example.response[0] *= units;
        let average = example.average(&strengths, 0, NoiseVariance::Known(0.4));
        example.law(&strengths, &average).1.slice(s![1.., 1..]).to_owned()
    });
    assert_close(&scaled, &plain, 1e-6);
}

/// One strength alone gets its average in every entry, narrowed directions and widened ones, and the
/// distance of its mean from the mode on top.
#[test]
fn one_strength_gets_its_average() {
    let mut example = Example::new();
    example.penalties.truncate(1);
    let noise = NoiseVariance::Known(0.4);
    let mut narrowed = 0;
    for strength in [1e-3, 0.3, 20.0, 1e9] {
        let strengths = array![strength];
        let mut hessian = example.gram.clone();
        hessian.slice_mut(s![1.., 1..]).scaled_add(strength, &example.penalties[0].local);
        let mut inverse = Array2::<f64>::eye(4);
        hessian
            .cholesky(Side::Lower)
            .expect("a positive definite Hessian")
            .solve_mat_in_place(&mut inverse);
        let average = example.average(&strengths, 0, noise);
        narrowed += average.change().iter().filter(|&&change| change < 0.0).count();
        let images = hessian.dot(&average.directions);
        for ((row, column), image) in images.slice(s![1.., ..]).indexed_iter() {
            let gap = (image - average.images[[row, column]]).abs();
            assert!(gap <= 1e-9 * images.column(column).mapv(f64::abs).sum(), "{images}");
        }
        let spread = average.between.dot(&average.between.t()) + Array2::from_diag(&average.change());
        let shift = average.shift.view().insert_axis(Axis(1));
        let law = &inverse * average.noise
            + average.directions.dot(&spread).dot(&average.directions.t())
            + shift.dot(&shift.t());
        let fit = QuadraticFit {
            rows: 8,
            gram: &example.gram,
            response: &example.response,
            penalties: &example.penalties,
            strengths: &strengths,
            noise,
        };
        // The small variances of `inverse` are rounded at its largest one, and a root of it has that.
        let inverse_root = fit.root();
        let correction = fit
            .smoothing_correction(&inverse_root, &array![[0.5]], &Array2::ones((4, 1)), None)
            .expect("a correction");
        assert_close(&(&inverse * 0.4 + &correction.matrix), &law, 1e-8);
        let root = correction.covariance_root(&inverse_root);
        assert_close(&root.dot(&root.t()), &law, 1e-8);
        let (root, moved) = correction.root_and_shift(&inverse_root);
        assert_close(&(root.dot(&root.t()) + shift.dot(&shift.t())), &law, 1e-8);
        for ((moved, want), variance) in moved.iter().zip(&average.shift).zip(law.diag()) {
            assert!((moved - want).abs() <= 1e-8 * variance.sqrt(), "{moved} is not {want}");
        }
    }
    assert!(narrowed > 0, "no strength narrowed a direction");
}

/// A level is the sum of two groups' indicators, so no row sees the direction in which it goes up and
/// they go down. The sums over the rows leave rounding there, negative as often as not, and the
/// groups' strength has its average all the same. At every strength the effects of the groups add up to
/// zero, so no refit moves their sum.
#[test]
fn a_direction_that_only_rounding_sees_takes_no_average_away() {
    let rows = 20_000;
    for case in 0..6 {
        let mut gram = Array2::<f64>::zeros((3, 3));
        for row in 0..rows {
            let weight = 0.03 + 0.02 * ((1.7 + f64::from(case)) * row as f64).sin();
            let group = if row % 3 == 0 { 1 } else { 2 };
            for (one, other) in [(0, 0), (0, group), (group, 0), (group, group)] {
                gram[[one, other]] += weight;
            }
        }
        let fit = QuadraticFit {
            gram: &gram,
            rows,
            response: &array![20.0, 5.0, 15.0],
            penalties: &[penalty(Array2::eye(2), 1, 3)],
            strengths: &array![1.5],
            noise: NoiseVariance::Known(1.0),
        };
        let average = fit.averaged(0, None).unwrap_or_else(|| panic!("no average in case {case}"));
        let seen = average.directions.column(0).mapv(f64::abs).sum() > 0.0;
        assert!(seen && average.within.iter().all(|variance| *variance > 0.0), "{}", average.within);
        let moves = average.directions.dot(&average.between);
        let (one, other) = (moves.row(1), moves.row(2));
        let sum = (&one + &other).mapv(f64::abs).sum();
        assert!(sum <= 1e-12 * one.mapv(f64::abs).sum(), "case {case}: the sum moves by {sum:e}");
    }
}

/// Six equal penalties on two directions, and the response pulls along the first alone. Each average
/// leaves about two thirds of the second one's variance, so the lost parts add up to twice what is
/// there.
#[test]
fn many_strengths_on_the_same_directions_leave_a_positive_variance() {
    let gram = Array2::<f64>::eye(2) * 4.0;
    let response = array![32_f64.sqrt(), 0.0];
    let penalties = vec![penalty(Array2::eye(2), 0, 2); 6];
    let strengths = Array1::from_elem(6, 4.0 / 18.0);
    let fit = QuadraticFit {
        rows: 8,
        gram: &gram,
        response: &response,
        penalties: &penalties,
        strengths: &strengths,
        noise: NoiseVariance::Known(1.0),
    };
    let inverse = Array2::<f64>::eye(2) * (3.0 / 16.0);
    let mut added = inverse.clone();
    for index in 0..6 {
        let average = fit.averaged(index, None).expect("an average");
        let spread = average.between.dot(&average.between.t()) + Array2::from_diag(&average.change());
        added += &average.directions.dot(&spread).dot(&average.directions.t());
    }
    assert!(added[[1, 1]] < 0.0, "a plain sum is positive too: {added}");
    let correction = fit
        .smoothing_correction(&root_of(&inverse), &Array2::eye(6), &Array2::ones((2, 6)), None)
        .expect("a correction");
    let root = correction.covariance_root(&root_of(&inverse));
    let covariance = inverse + correction.matrix;
    assert_close(&root.dot(&root.t()), &covariance, 1e-12);
    let (variances, _) = covariance.eigh(Side::Lower).expect("a symmetric matrix");
    assert!(variances[0] > 0.01, "{covariance}");
}

/// Two parameters that the data hardly tell apart have a huge covariance along their trade. Their
/// averages replace all of it. The part between them, kept beside the averages, made variances
/// negative.
#[test]
fn the_covariance_of_averaged_parameters_does_not_matter() {
    let example = Example::new();
    let strengths = array![1.5, 0.6];
    let inverse = example.at(&strengths).1;
    let fit = QuadraticFit {
        rows: 8,
        gram: &example.gram,
        response: &example.response,
        penalties: &example.penalties,
        strengths: &strengths,
        noise: NoiseVariance::Known(0.4),
    };
    let trade = array![[1e4, -9999.0], [-9999.0, 1e4]];
    let [without, with] = [Array2::zeros((2, 2)), trade]
        .map(|rho_covariance| {
            fit.smoothing_correction(&root_of(&inverse), &rho_covariance, &Array2::ones((4, 2)), None)
                .expect("a correction")
                .matrix
        });
    assert_eq!(without, with);
}

/// Data without noise fix the coefficients whatever the strengths are. Here each coefficient is
/// about 1e14 standard deviations from zero.
#[test]
fn data_without_noise_leave_nothing_to_average() {
    let example = Example::new();
    let precision = 1e28;
    let gram = &example.gram * precision;
    let mut hessian = gram.clone();
    for part in &example.penalties {
        let columns = part.col_range.clone();
        hessian.slice_mut(s![columns.clone(), columns]).scaled_add(1.0, &part.local);
    }
    let mut inverse = Array2::<f64>::eye(4);
    hessian
        .cholesky(Side::Lower)
        .expect("a positive definite Hessian")
        .solve_mat_in_place(&mut inverse);
    let correction = QuadraticFit {
        rows: 8,
        gram: &gram,
        response: &(&example.response * precision),
        penalties: &example.penalties,
        strengths: &array![1.0, 1.0],
        noise: NoiseVariance::Known(1.0),
    }
    .smoothing_correction(&root_of(&inverse), &Array2::zeros((2, 2)), &Array2::ones((4, 2)), None)
    .expect("the lines have an average")
    .matrix;
    assert_close(&(&inverse + &correction), &inverse, 1e-9);
}

/// A penalty that restrains nothing keeps its place among the strengths and changes nothing.
#[test]
fn a_penalty_that_restrains_nothing_changes_nothing() {
    let mut example = Example::new();
    let strengths = array![1.5, 0.6, 5.0];
    let inverse = example.at(&strengths.slice(s![..2]).to_owned()).1;
    let rho_covariance = Array2::from_diag(&array![0.5, 0.3, 0.7]);
    let corrected = |example: &Example| {
        let count = example.penalties.len();
        let averaged = QuadraticFit {
            rows: 8,
            gram: &example.gram,
            response: &example.response,
            penalties: &example.penalties,
            strengths: &strengths.slice(s![..count]).to_owned(),
            noise: NoiseVariance::Known(0.4),
        }
        .smoothing_correction(
            &root_of(&inverse),
            &rho_covariance.slice(s![..count, ..count]).to_owned(),
            &Array2::zeros((4, count)),
            None,
        )
        .expect("a correction");
        let every = SmoothingCorrectionMethod::AveragedOverStrengths { rho_dimension: count, first_order: 0, unbounded: 0 };
        assert_eq!(averaged.method, every);
        averaged.matrix + &inverse * 0.4
    };
    let without = corrected(&example);
    example.penalties.push(penalty(Array2::zeros((0, 3)), 1, 4));
    assert_close(&corrected(&example), &without, 1e-12);
}

/// Coefficients that no row touches have no best strength and no average.
#[test]
fn a_penalty_without_data_has_no_average() {
    let gram = array![[3.0, 0.0], [0.0, 0.0]];
    let averaged = QuadraticFit {
        rows: 8,
        gram: &gram,
        response: &array![1.0, 0.0],
        penalties: &[penalty(array![[1.0]], 1, 2)],
        strengths: &array![1.0],
        noise: NoiseVariance::Known(1.0),
    }
    .averaged(0, None);
    assert!(averaged.is_none());
}

/// The likelihood is curved the wrong way along the last coefficient, and only the penalty gives it
/// a mode. The strength keeps the first-order part `J·V·Jᵀ`.
#[test]
fn a_likelihood_without_a_mode_of_its_own_keeps_the_first_order_part() {
    let gram = Array2::from_diag(&array![3.0, 5.0, -0.2]);
    let response = array![1.0, 2.0, 0.5];
    let fit = QuadraticFit {
        rows: 8,
        gram: &gram,
        response: &response,
        penalties: &[penalty(Array2::eye(2), 1, 3)],
        strengths: &array![2.0],
        noise: NoiseVariance::Known(1.0),
    };
    assert!(fit.averaged(0, None).is_none());
    let inverse = Array2::from_diag(&array![1.0 / 3.0, 1.0 / 7.0, 1.0 / 1.8]);
    let slopes = array![[0.0], [-0.4], [-0.6]];
    let averaged = fit
        .smoothing_correction(&root_of(&inverse), &array![[0.7]], &slopes, None)
        .expect("a correction");
    let kept = SmoothingCorrectionMethod::AveragedOverStrengths { rho_dimension: 1, first_order: 1, unbounded: 0 };
    assert_eq!(averaged.method, kept);
    assert_close(&(&averaged.matrix + &inverse), &(slopes.dot(&slopes.t()) * 0.7 + &inverse), 1e-14);
}

/// The strength of a constrained coefficient keeps its first-order correction, here
/// `J²·V_ρ = 0.12²/2`, and the strength beside it keeps its average.
#[test]
fn a_strength_of_a_constrained_coefficient_has_no_average() {
    let gram = array![[4.0, 0.0], [0.0, 9.0]];
    let response = array![3.0, -2.0];
    let penalties = [penalty(array![[1.0]], 0, 2), penalty(array![[1.0]], 1, 2)];
    let strengths = array![1.0, 2.0];
    let fit = QuadraticFit {
        rows: 8,
        gram: &gram,
        response: &response,
        penalties: &penalties,
        strengths: &strengths,
        noise: NoiseVariance::Known(1.0),
    };
    let inverse = array![[1.0 / 5.0, 0.0], [0.0, 1.0 / 11.0]];
    let rho_covariance = array![[0.5, 0.0], [0.0, 0.5]];
    let slopes = array![[-0.12, 0.0], [0.0, 5.0]];
    let walls = |constrained: [bool; 2]| Walls {
        mode: inverse.dot(&response),
        constrained: constrained.to_vec(),
        free: Array2::eye(2),
    };
    let [free, held] = [(None, 0), (Some(&walls([true, false])), 1)].map(|(walls, first_order)| {
        let averaged = fit
            .smoothing_correction(&root_of(&inverse), &rho_covariance, &slopes, walls)
            .expect("a correction");
        let expected = SmoothingCorrectionMethod::AveragedOverStrengths { rho_dimension: 2, first_order, unbounded: 0 };
        assert_eq!(averaged.method, expected);
        averaged.matrix
    });
    assert!((held[[0, 0]] - 0.0072).abs() <= 1e-15, "{held}");
    assert!((free[[0, 0]] - 0.0072).abs() > 1e-3, "{free}");
    assert!((held[[1, 1]] - free[[1, 1]]).abs() <= 1e-15, "{held} beside {free}");
    let all = fit
        .averaged_correction(&root_of(&inverse), &rho_covariance, &slopes, Some(&walls([true, true])))
        .expect("no failure");
    assert!(all.is_none(), "no strength is left to average over");
}

/// A row that holds a coefficient makes an offset of it. The others then have the average of the fit
/// without that coefficient, and it doesn't move.
#[test]
fn a_held_coefficient_is_an_offset_of_the_others() {
    let gram = array![[8.0, 1.5, 2.0], [1.5, 6.0, 2.5], [2.0, 2.5, 7.0]];
    let response = array![3.0, -4.0, 5.0];
    let (own, strengths) = (array![0.8], array![0.8, 1.7]);
    let kept = [0, 2];
    let rest = gram.select(Axis(0), &kept).select(Axis(1), &kept);
    for wall in [0.0, 0.7] {
        let offset = response.select(Axis(0), &kept) - &(gram.column(1).select(Axis(0), &kept) * wall);
        let whole = QuadraticFit {
            rows: 8,
            gram: &gram,
            response: &response,
            penalties: &[penalty(array![[1.0]], 2, 3), penalty(array![[1.0]], 1, 3)],
            strengths: &strengths,
            noise: NoiseVariance::Known(1.0),
        };
        let without = QuadraticFit {
            rows: 8,
            gram: &rest,
            response: &offset,
            penalties: &[penalty(array![[1.0]], 1, 2)],
            strengths: &own,
            noise: NoiseVariance::Known(1.0),
        };
        // The lines read the mode only along the row.
        let walls = Walls {
            mode: array![0.0, wall, 0.0],
            constrained: vec![false, true, false],
            free: array![[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]],
        };
        let [held, expected] = [(&whole, Some(&walls)), (&without, None)].map(|(fit, walls)| {
            let average = fit.averaged(0, walls).expect("an average");
            let spread = average.between.dot(&average.between.t()) + Array2::from_diag(&average.change());
            let added = average.directions.dot(&spread).dot(&average.directions.t());
            (average.shift, added)
        });
        assert!(held.0[1].abs() + held.1.row(1).mapv(f64::abs).sum() <= 1e-15, "{} {}", held.0, held.1);
        for (row, &at) in kept.iter().enumerate() {
            assert!((held.0[at] - expected.0[row]).abs() <= 1e-10, "{} {}", held.0, expected.0);
            for (column, &beside) in kept.iter().enumerate() {
                let gap = (held.1[[at, beside]] - expected.1[[row, column]]).abs();
                assert!(gap <= 1e-10, "wall {wall}: {} against {}", held.1, expected.1);
            }
        }
    }
}

/// The same for the whole correction, where the average takes variance away: at so small a strength
/// the coefficient beside the row has almost all the variance that any strength gives it.
#[test]
fn a_held_coefficient_takes_no_part_in_what_the_others_lose() {
    let gram = array![[8.0, 1.5, 2.0], [1.5, 6.0, 2.5], [2.0, 2.5, 7.0]];
    let response = array![3.0, -4.0, 5.0];
    let kept = [0, 2];
    let part = |matrix: &Array2<f64>| matrix.select(Axis(0), &kept).select(Axis(1), &kept);
    let noise = NoiseVariance::Known(1.0);
    let lost = |fit: QuadraticFit<'_>, strengths: [f64; 3], walls: Option<&Walls>| {
        let size = fit.gram.nrows();
        let hessian = fit.gram + &Array2::from_diag(&Array1::from_iter(strengths.into_iter().take(size)));
        let mut inverse = Array2::<f64>::eye(size);
        let factor = hessian.cholesky(Side::Lower).expect("a positive definite Hessian");
        factor.solve_mat_in_place(&mut inverse);
        fit.smoothing_correction(&root_of(&inverse), &array![[0.0]], &Array2::zeros((size, 1)), walls)
            .expect("a correction")
            .matrix
    };
    let walls = Walls {
        mode: Array1::zeros(3),
        constrained: vec![false, true, false],
        free: array![[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]],
    };
    let whole = QuadraticFit {
        rows: 8,
        gram: &gram,
        response: &response,
        penalties: &[penalty(array![[1.0]], 2, 3), penalty(array![[1.0]], 1, 3)],
        strengths: &array![1e-3, 1.7],
        noise,
    };
    let held = lost(whole, [0.0, 1.7, 1e-3], Some(&walls));
    let without = QuadraticFit {
        rows: 8,
        gram: &part(&gram),
        response: &response.select(Axis(0), &kept),
        penalties: &[penalty(array![[1.0]], 1, 2)],
        strengths: &array![1e-3],
        noise,
    };
    let expected = lost(without, [0.0, 1e-3, 0.0], None);
    assert!(held.row(1).mapv(f64::abs).sum() <= 1e-15, "{held}");
    assert_close(&part(&held), &expected, 1e-10);
}

/// A fit without a dense covariance keeps `M` and `B`, and solves with `H + M·Mᵀ`. Its covariance is
/// that of the matrix, with a row that holds a coefficient and without.
#[test]
fn the_factors_give_the_same_covariance_as_the_matrix() {
    let gram = array![[8.0, 1.5, 2.0], [1.5, 6.0, 2.5], [2.0, 2.5, 7.0]];
    let strengths = array![1e-3, 1.7];
    let fit = QuadraticFit {
        rows: 8,
        gram: &gram,
        response: &array![3.0, -4.0, 5.0],
        penalties: &[penalty(array![[1.0]], 2, 3), penalty(array![[1.0]], 1, 3)],
        strengths: &strengths,
        noise: NoiseVariance::Known(1.0),
    };
    let hessian = &gram + &Array2::from_diag(&array![0.0, strengths[1], strengths[0]]);
    let inverse = |hessian: &Array2<f64>| {
        let mut inverse = Array2::<f64>::eye(3);
        let factor = hessian.cholesky(Side::Lower).expect("a positive definite Hessian");
        factor.solve_mat_in_place(&mut inverse);
        inverse
    };
    let conditional = inverse(&hessian);
    let rho_covariance = array![[0.5, 0.1], [0.1, 0.3]];
    let slopes = array![[0.1, 0.0], [0.2, -0.3], [0.0, 0.4]];
    let held = Walls {
        mode: Array1::zeros(3),
        constrained: vec![false, true, false],
        free: array![[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]],
    };
    for walls in [None, Some(&held)] {
        let averaged = fit
            .averaged_correction(&root_of(&conditional), &rho_covariance, &slopes, walls)
            .expect("no failure")
            .expect("an average");
        let law = fit.averaged_law(&root_of(&conditional), &rho_covariance, &slopes, walls);
        let factors = law.expect("no failure").expect("an average").factors(&hessian, walls);
        assert!(!factors.narrowing.is_empty(), "no direction lost variance");
        let covariance = inverse(&factors.grown(&hessian)) * factors.noise
            + factors.spread.dot(&factors.spread.t());
        assert_close(&covariance, &(&conditional + &averaged.matrix), 1e-10);
    }
}

/// The powers of `x` between 1 and 1.01 are almost the same column, and two penalties hold every
/// coefficient. The response is noise, so each penalty wants to be far stronger than it is. Their
/// narrowed directions then span the same space twice, and the sum `1 + MᵀH⁻¹M` was rounded to a
/// matrix without a factor.
#[test]
fn columns_that_are_almost_the_same_have_an_average() {
    let powers = 16;
    let x = |row: usize| 1.0 + 0.01 * (row as f64 + 0.5) / 200.0;
    let design = Array2::from_shape_fn((200, powers), |(row, power)| x(row).powi(power as i32));
    let y = Array1::from_shape_fn(200, |row| 0.3 * (2.3 * row as f64).cos());
    let by_degree = Array2::from_diag(&Array1::from_shape_fn(powers, |power| (power as f64 + 1.0).powi(2)));
    let roots = [by_degree, Array2::eye(powers)];
    let example = Example::of(design.clone(), y, roots.iter().map(|root| penalty(root.clone(), 0, powers)).collect());
    for strengths in [[1e-3_f64, 1e-3], [1e-6, 1e-9], [1e-9, 1e-6], [1e-12, 1e-12]] {
        let strengths = Array1::from_iter(strengths);
        let penalized = stacked(
            (&roots[0] * strengths[0].sqrt()).view(),
            (&roots[1] * strengths[1].sqrt()).view(),
        );
        let inverse_root = inverse_of_upper(&householder_r(stacked(design.view(), penalized.view())));
        let fit = QuadraticFit {
            rows: 8,
            gram: &example.gram,
            response: &example.response,
            penalties: &example.penalties,
            strengths: &strengths,
            noise: NoiseVariance::Known(0.05),
        };
        let (rho_covariance, slopes) = (Array2::zeros((2, 2)), Array2::zeros((powers, 2)));
        let correction = fit
            .smoothing_correction(&inverse_root, &rho_covariance, &slopes, None)
            .expect("an average");
        assert_eq!(correction.narrowing.ncols(), 2 * powers, "every direction loses variance");
        let root = correction.covariance_root(&inverse_root);
        let conditional = inverse_root.dot(&inverse_root.t()) * 0.05;
        let size = conditional.diag().iter().fold(0.0_f64, |size, &value| size.max(value));
        let averaged = root.dot(&root.t());
        let gap = &averaged - &conditional - &correction.matrix;
        let gap = gap.iter().fold(0.0_f64, |gap, value| gap.max(value.abs()));
        assert!(gap <= 1e-9 * size, "{strengths}: {gap:e} beside {size:e}");
        // The same from the assembled Hessian, for a fit without its inverse. The Hessian alone has
        // lost the weak directions to rounding here, and `M·Mᵀ` holds them.
        let hessian = &example.gram + &penalized.t().dot(&penalized);
        let law = fit.averaged_law(&inverse_root, &rho_covariance, &slopes, None).expect("no failure");
        let factors = law.expect("an average").factors(&hessian, None);
        let mut inverse = Array2::<f64>::eye(powers);
        factors
            .grown(&hessian)
            .cholesky(Side::Lower)
            .expect("a positive definite matrix")
            .solve_mat_in_place(&mut inverse);
        let gap = inverse * (0.05 * factors.noise) + factors.spread.dot(&factors.spread.t()) - &averaged;
        let gap = gap.iter().fold(0.0_f64, |gap, value| gap.max(value.abs()));
        let size = averaged.diag().iter().fold(0.0_f64, |size, &value| size.max(value));
        assert!(gap <= 1e-7 * size, "{strengths}, without the inverse: {gap:e} beside {size:e}");
    }
}
