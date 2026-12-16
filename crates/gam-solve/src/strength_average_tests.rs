use super::*;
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
        op: None,
    }
}

/// `ln det` of a symmetric positive definite matrix.
fn log_determinant(matrix: &Array2<f64>) -> f64 {
    let (values, _) = matrix.eigh(Side::Lower).expect("a symmetric matrix");
    values.iter().map(|value| value.ln()).sum()
}

/// Eight rows on an unpenalized level and three coefficients under two penalties. The first
/// restrains two directions, the second one of them and the third direction.
struct Example {
    gram: Array2<f64>,
    response: Array1<f64>,
    energy: f64,
    penalties: Vec<CanonicalPenalty>,
}

const ROWS: usize = 8;
/// All but the unpenalized level.
const DEGREES: f64 = 7.0;

impl Example {
    fn new() -> Self {
        let design = Array2::from_shape_fn((ROWS, 4), |(row, column)| {
            let x = row as f64 / 3.5 - 1.0;
            [1.0, x, x * x - 0.4, (3.0 * x).sin()][column]
        });
        let y = array![0.3, -0.9, 0.4, 0.1, 1.3, 0.2, 1.9, 0.8];
        Self {
            gram: design.t().dot(&design),
            response: design.t().dot(&y),
            energy: y.dot(&y),
            penalties: vec![
                penalty(array![[1.0, 0.0, 0.0], [0.0, 0.7, 0.2]], 1, 4),
                penalty(array![[0.0, 0.5, 0.0], [0.0, 0.0, 0.9]], 1, 4),
            ],
        }
    }

    /// The coefficients, `H⁻¹`, the penalized deviance, `ln|H| − ln|S|₊` and the degrees of
    /// freedom at two strengths, each from its definition.
    fn at(&self, strengths: &Array1<f64>) -> (Array1<f64>, Array2<f64>, f64, f64, f64) {
        let mut penalty = Array2::<f64>::zeros((4, 4));
        for (part, &strength) in self.penalties.iter().zip(strengths) {
            penalty
                .slice_mut(s![part.col_range.clone(), part.col_range.clone()])
                .scaled_add(strength, &part.local);
        }
        let hessian = &self.gram + &penalty;
        let mut inverse = Array2::<f64>::eye(4);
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
            gram: &self.gram,
            response: &self.response,
            penalties: &self.penalties,
            strengths,
            noise,
        }
        .averaged_over(index)
        .expect("the line has an average")
        .expect("the data see the penalized directions")
    }

    fn law(&self, strengths: &Array1<f64>, average: &StrengthAverage) -> (Array1<f64>, Array2<f64>) {
        let (beta, inverse, ..) = self.at(strengths);
        let change = average.directions.dot(&average.spread).dot(&average.directions.t());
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
/// `ln λ`, with every fit solved anew and the prior read as the slope of its degrees of freedom.
#[test]
fn the_average_is_the_integral_over_refits() {
    let example = Example::new();
    let strengths = array![2.0, 0.6];
    for index in [0, 1] {
        let refit = |log_strength: f64| {
            let mut strengths = strengths.clone();
            strengths[index] = log_strength.exp();
            example.at(&strengths)
        };
        let step = 0.02;
        let (mut total, mut mean, mut second) = (0.0, Array1::<f64>::zeros(4), Array2::<f64>::zeros((4, 4)));
        for node in -1000..=1000 {
            let place = node as f64 * step;
            let (beta, inverse, deviance, volume, _) = refit(place);
            let slope = refit(place - 0.5 * step).4 - refit(place + 0.5 * step).4;
            let weight = slope * (-0.5 * (DEGREES * deviance.ln() + volume)).exp();
            total += weight;
            mean.scaled_add(weight, &beta);
            let outer = Array2::from_shape_fn((4, 4), |(row, column)| beta[row] * beta[column]);
            second.scaled_add(weight, &(inverse * (deviance / DEGREES) + outer));
        }
        mean /= total;
        let covariance = second / total - Array2::from_shape_fn((4, 4), |(row, column)| mean[row] * mean[column]);

        let deviance = example.at(&strengths).2;
        let noise = NoiseVariance::Profiled {
            estimate: deviance / DEGREES,
            deviance,
            degrees: DEGREES,
            floor: example.energy,
        };
        let average = example.average(&strengths, index, noise);
        let (averaged, law) = example.law(&strengths, &average);
        assert_close(&law, &covariance, 1e-3);
        for ((actual, want), variance) in averaged.iter().zip(&mean).zip(covariance.diag()) {
            assert!((actual - want).abs() <= 1e-3 * variance.sqrt(), "{averaged} against {mean}");
        }
        let gap = 1e-5;
        let change = (refit(strengths[index].ln() + gap).0 - refit(strengths[index].ln() - gap).0) / (2.0 * gap);
        assert!(
            (&average.slope - &change).iter().all(|gap| gap.abs() <= 1e-7),
            "{} against {change}",
            average.slope
        );
    }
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

/// A penalty that restrains nothing keeps its place among the strengths and changes nothing.
#[test]
fn a_penalty_that_restrains_nothing_changes_nothing() {
    let mut example = Example::new();
    let strengths = array![1.5, 0.6, 5.0];
    let inverse = example.at(&strengths.slice(s![..2]).to_owned()).1;
    let rho_covariance = Array2::from_diag(&array![0.5, 0.3, 0.7]);
    let correction = |example: &Example| {
        let count = example.penalties.len();
        QuadraticFit {
            gram: &example.gram,
            response: &example.response,
            penalties: &example.penalties,
            strengths: &strengths.slice(s![..count]).to_owned(),
            noise: NoiseVariance::Known(0.4),
        }
        .smoothing_correction(&inverse, &rho_covariance.slice(s![..count, ..count]).to_owned())
        .expect("a correction")
    };
    let without = correction(&example);
    example.penalties.push(penalty(Array2::zeros((0, 3)), 1, 4));
    assert_close(&correction(&example), &without, 1e-12);
}

/// Coefficients that no row touches have no best strength and no average.
#[test]
fn a_penalty_without_data_has_no_average() {
    let gram = array![[3.0, 0.0], [0.0, 0.0]];
    let averaged = QuadraticFit {
        gram: &gram,
        response: &array![1.0, 0.0],
        penalties: &[penalty(array![[1.0]], 1, 2)],
        strengths: &array![1.0],
        noise: NoiseVariance::Known(1.0),
    }
    .averaged_over(0)
    .expect("no failure");
    assert!(averaged.is_none());
}

/// The likelihood is curved the wrong way along the last coefficient, and only the penalty gives it
/// a mode. The strength keeps the first-order part, which is `J·V·Jᵀ` with `J = ∂β̂/∂ln λ`.
#[test]
fn a_likelihood_without_a_mode_of_its_own_keeps_the_first_order_part() {
    let gram = Array2::from_diag(&array![3.0, 5.0, -0.2]);
    let response = array![1.0, 2.0, 0.5];
    let mode = |log_strength: f64| {
        let strength = log_strength.exp();
        array![1.0 / 3.0, 2.0 / (5.0 + strength), 0.5 / (strength - 0.2)]
    };
    let strength: f64 = 2.0;
    let fit = QuadraticFit {
        gram: &gram,
        response: &response,
        penalties: &[penalty(Array2::eye(2), 1, 3)],
        strengths: &array![strength],
        noise: NoiseVariance::Known(1.0),
    };
    assert!(fit.averaged_over(0).expect("no failure").is_none());
    let inverse = Array2::from_diag(&array![1.0 / 3.0, 1.0 / 7.0, 1.0 / 1.8]);
    let correction = fit.smoothing_correction(&inverse, &array![[0.7]]).expect("a correction");
    let gap = 1e-5;
    let slope = (mode(strength.ln() + gap) - mode(strength.ln() - gap)) / (2.0 * gap);
    for ((row, column), actual) in correction.indexed_iter() {
        let want = 0.7 * slope[row] * slope[column];
        assert!((actual - want).abs() <= 1e-8, "{correction} against the slope {slope}");
    }
}

/// Two parameters that move together and one at its limit. The covariance is the inverse of
/// `[[2, 1], [1, 3]]`, so each of the two keeps `1/H_kk` when the other is held.
#[test]
fn a_parameter_keeps_the_variance_it_has_with_the_others_held() {
    let own = own_variances(&array![[0.6, -0.2, 0.0], [-0.2, 0.4, 0.0], [0.0, 0.0, 0.0]])
        .expect("a spectrum");
    assert!((own[0] - 1.0 / 2.0).abs() < 1e-14, "{own}");
    assert!((own[1] - 1.0 / 3.0).abs() < 1e-14, "{own}");
    assert_eq!(own[2], 0.0);
}

/// Only the sum of the two is known to vary, so neither has a part of its own.
#[test]
fn a_parameter_held_in_part_has_no_variance_of_its_own() {
    let own = own_variances(&array![[1.0, 1.0], [1.0, 1.0]]).expect("a spectrum");
    assert_eq!(own, array![0.0, 0.0]);
}
