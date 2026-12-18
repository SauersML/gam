//! Duchon splines with closed axes.
//!
//! On a circle of length `L` only the frequencies `2πk/L` with `k ≥ 1` exist, and the kernel is the
//! sum of the spline's spectrum over them. Each term is positive, so the kernel matrix of any
//! centers is positive semidefinite, and only the constant is free. The open kernel at the shorter
//! distance around the circle has neither property. For `m = 2` it is a triangle wave, which has
//! no even frequencies and is singular on an even grid, and with a length scale it is indefinite
//! (#2372).
//!
//! With several axes the kernel is the sum of one kernel per axis, and the free polynomials are
//! those of degree below `m` in the open axes. The open kernel at the distance on a cylinder or a
//! torus is indefinite on the functions orthogonal to those (#1422, #1423).

use super::*;

/// A multiple of `B_n(t)/n!`, `B_n` the Bernoulli polynomial, and its first two derivatives, each
/// by its coefficients from the constant up.
struct BernoulliJet([Vec<f64>; 3]);

impl BernoulliJet {
    /// The largest degree.
    const MAX: usize = 8;

    fn new(degree: usize, scale: f64) -> Self {
        /// The Bernoulli numbers over the factorials of their indices.
        const NUMBERS: [f64; BernoulliJet::MAX + 1] = [
            1.0,
            -1.0 / 2.0,
            1.0 / 12.0,
            0.0,
            -1.0 / 720.0,
            0.0,
            1.0 / 30_240.0,
            0.0,
            -1.0 / 1_209_600.0,
        ];
        // The derivative of `B_n/n!` is the same of the degree below.
        Self([0, 1, 2].map(|order| match degree.checked_sub(order) {
            Some(n) => (0..=n).map(|k| scale * NUMBERS[n - k] / factorial_f64(k)).collect(),
            None => Vec::new(),
        }))
    }

    fn derivative(&self, order: usize, t: f64) -> f64 {
        polynomial_at(&self.0[order], t)
    }
}

/// The polynomial with these coefficients, from the constant up.
fn polynomial_at(coefficients: &[f64], t: f64) -> f64 {
    coefficients.iter().rev().fold(0.0, |sum, coefficient| sum * t + coefficient)
}

/// `(−1)^(m+1)`.
fn alternating_sign(m: usize) -> f64 {
    if m % 2 == 1 { 1.0 } else { -1.0 }
}

/// `x − c` the shorter way around a circle.
fn offset_on_circle(x: f64, c: f64, length: f64) -> f64 {
    let offset = (x - c).rem_euclid(length);
    if offset > 0.5 * length { offset - length } else { offset }
}

/// The kernel of order `m` of a spline with closed axes: the sum of one kernel per axis.
pub(crate) struct AxisSumKernel {
    axes: Vec<AxisKernel>,
    /// `k_m` and `(−1)^(m+1)·k_2m`, where `k_n = B_n/n!`.
    single: BernoulliJet,
    double: BernoulliJet,
}

enum AxisKernel {
    /// `(−1)^(m+1)·k_2m(|x − c|)` on the circle scaled to length one: the reproducing kernel of
    /// `∫(f⁽ᵐ⁾)²` without the constant.
    Closed { length: f64 },
    /// `k_m(x)·k_m(c) + (−1)^(m+1)·k_2m(|x − c|)` on the range of the centers scaled to `[0, 1]`:
    /// the reproducing kernel of the same integral without the polynomials (Wahba 1990). Beyond
    /// the centers it keeps its value at the nearer end.
    Open { start: f64, length: f64 },
}

impl AxisSumKernel {
    pub(crate) fn new(
        centers: ArrayView2<'_, f64>,
        order: usize,
        periods: &[Option<f64>],
    ) -> Result<Self, BasisError> {
        if order == 0 || 2 * order > BernoulliJet::MAX {
            crate::bail_invalid_basis!(
                "a Duchon spline with a closed axis has an order m from 1 to {}; got {order}",
                BernoulliJet::MAX / 2
            );
        }
        let axes = periods
            .iter()
            .zip(centers.columns())
            .enumerate()
            .map(|(axis, (period, centers))| {
                if let Some(length) = *period {
                    return Ok(AxisKernel::Closed { length });
                }
                let start = centers.fold(f64::INFINITY, |least, &c| least.min(c));
                let length = centers.fold(f64::NEG_INFINITY, |most, &c| most.max(c)) - start;
                if !(length.is_finite() && length > 0.0) {
                    crate::bail_invalid_basis!(
                        "the centers of a Duchon spline need two different finite values on the \
                         open axis {axis}"
                    );
                }
                Ok(AxisKernel::Open { start, length })
            })
            .collect::<Result<Vec<_>, BasisError>>()?;
        Ok(Self {
            axes,
            single: BernoulliJet::new(order, 1.0),
            double: BernoulliJet::new(2 * order, alternating_sign(order)),
        })
    }

    /// The length `L` of the circle if the one axis is closed. In the units of the circle the
    /// reproducing kernel of `∫(f⁽ᵐ⁾)²` is `L^(2m−1)` times this one.
    pub(crate) fn circle(&self) -> Option<f64> {
        match self.axes[..] {
            [AxisKernel::Closed { length }] => Some(length),
            _ => None,
        }
    }

    pub(crate) fn value(&self, x: ArrayView1<'_, f64>, center: ArrayView1<'_, f64>) -> f64 {
        (0..self.axes.len()).map(|axis| self.derivative(0, axis, x[axis], center[axis])).sum()
    }

    /// The derivative of an axis's kernel in `x`, up to the second. The kernel's derivatives in
    /// two different axes are zero.
    pub(crate) fn derivative(&self, order: usize, axis: usize, x: f64, center: f64) -> f64 {
        let turn = |offset: f64| if offset < 0.0 && order == 1 { -1.0 } else { 1.0 };
        match self.axes[axis] {
            AxisKernel::Closed { length } => {
                let offset = offset_on_circle(x, center, length);
                turn(offset) * self.double.derivative(order, offset.abs() / length)
                    / length.powi(order as i32)
            }
            AxisKernel::Open { start, length } => {
                let t = (x - start) / length;
                if order > 0 && !(0.0..=1.0).contains(&t) {
                    return 0.0;
                }
                let t = t.clamp(0.0, 1.0);
                let center = ((center - start) / length).clamp(0.0, 1.0);
                let offset = t - center;
                let value = self.single.derivative(order, t) * self.single.derivative(0, center)
                    + turn(offset) * self.double.derivative(order, offset.abs());
                value / length.powi(order as i32)
            }
        }
    }
}

/// The exponents, one per axis, of the monomials of degree below `m` in the open axes.
pub(crate) fn free_monomials(closed: &[bool], m: usize) -> Vec<Vec<usize>> {
    let open: Vec<usize> = (0..closed.len()).filter(|&axis| !closed[axis]).collect();
    monomial_exponents(open.len(), m - 1)
        .into_iter()
        .map(|exponents| {
            let mut on_all_axes = vec![0; closed.len()];
            for (&axis, exponent) in open.iter().zip(exponents) {
                on_all_axes[axis] = exponent;
            }
            on_all_axes
        })
        .collect()
}

/// The [`free_monomials`] at some points, `points × monomials`.
pub(crate) fn free_polynomials(
    points: ArrayView2<'_, f64>,
    closed: &[bool],
    m: usize,
) -> Array2<f64> {
    let monomials = free_monomials(closed, m);
    Array2::from_shape_fn((points.nrows(), monomials.len()), |(row, column)| {
        monomials[column]
            .iter()
            .zip(points.row(row))
            .map(|(&exponent, x)| x.powi(exponent as i32))
            .product()
    })
}

/// Refuses periods that aren't one positive length or `None` for each axis.
pub(crate) fn check_periods(periods: &[Option<f64>], dim: usize) -> Result<(), BasisError> {
    if periods.len() != dim {
        crate::bail_dim_basis!(
            "Duchon periods need one entry per axis: got {} for {dim} axes",
            periods.len()
        );
    }
    if let Some(period) = periods.iter().flatten().find(|p| !(p.is_finite() && **p > 0.0)) {
        crate::bail_invalid_basis!("a Duchon period must be finite and positive; got {period}");
    }
    Ok(())
}

/// The centers without those that are the place of the leftmost one again: the two ends of a
/// closed grid are one center, and two equal kernel columns would make the design singular.
pub(crate) fn distinct_on_circle(
    centers: ArrayView2<'_, f64>,
    length: f64,
) -> Result<Array2<f64>, BasisError> {
    let places = centers.column(0);
    let first = places.fold(f64::INFINITY, |least, &c| least.min(c));
    let last = places.fold(f64::NEG_INFINITY, |most, &c| most.max(c));
    if !(first.is_finite() && last.is_finite() && first < last) {
        return Err(BasisError::InvalidRange(first, last));
    }
    let span = last - first;
    if length < span - 1e-10 * span.max(1.0) {
        crate::bail_invalid_basis!(
            "the centers of a Duchon spline span {span}, more than its period {length}"
        );
    }
    let mut has_first = false;
    let kept: Vec<usize> = (0..places.len())
        .filter(|&i| {
            let gap = offset_on_circle(places[i], first, length).abs();
            let is_first = gap <= 1e-10 * length.max(1.0);
            !(is_first && std::mem::replace(&mut has_first, true))
        })
        .collect();
    Ok(centers.select(Axis(0), &kept))
}

/// The kernel on a circle with the spectrum `|w|^(−2p)·(κ² + |w|²)^(−s)`:
/// `(2/L)·Σ_k f(2πk/L)·cos(2πk·r/L)` over `k ≥ 1`.
///
/// Partial fractions split the spectrum into `Σ_m a_m·|w|^(−2m) + Σ_n b_n·(κ² + |w|²)^(−n)`. On the
/// circle the first sum is a polynomial in `r`, because `|w|^(−2m)` gives
/// `L^(2m−1)·(−1)^(m+1)·B_2m(r/L)/(2m)!`. The second is [`matern_circle_series`].
pub(crate) struct BlendedCircleKernel {
    kappa: f64,
    length: f64,
    /// The first sum in powers of `r/L`.
    polynomial: Vec<f64>,
    /// `(2/L)·(−1)^(n−1)·b_n` for `n ≥ 1`.
    matern: Vec<f64>,
}

impl BlendedCircleKernel {
    pub(crate) fn new(length: f64, kappa: f64, p: usize, s: usize) -> Result<Self, BasisError> {
        if !(kappa.is_finite() && kappa > 0.0) || p == 0 || 2 * p > BernoulliJet::MAX {
            crate::bail_invalid_basis!(
                "a blended Duchon spline on a circle needs a finite positive length_scale and an \
                 order from 1 to {}; got 1/length_scale={kappa}, order={p}",
                BernoulliJet::MAX / 2
            );
        }
        let DuchonPartialFractionCoeffs { a, b } = duchon_partial_fraction_coeffs(p, s, kappa);
        let mut polynomial = vec![0.0; 2 * p + 1];
        for (m, a) in a.iter().enumerate().skip(1) {
            let scale = a * alternating_sign(m) * length.powi(2 * m as i32 - 1);
            let [block, ..] = BernoulliJet::new(2 * m, scale).0;
            for (sum, coefficient) in polynomial.iter_mut().zip(block) {
                *sum += coefficient;
            }
        }
        let matern = (1..=s).map(|n| 2.0 / length * alternating_sign(n) * b[n]).collect();
        Ok(Self { kappa, length, polynomial, matern })
    }

    pub(crate) fn value(&self, x: f64, center: f64) -> f64 {
        let r = offset_on_circle(x, center, self.length).abs();
        let series = matern_circle_series(r, self.kappa, self.length, self.matern.len());
        polynomial_at(&self.polynomial, r / self.length)
            + self.matern.iter().zip(series).map(|(scale, term)| scale * term).sum::<f64>()
    }
}

/// The first `count` coefficients in `u − κ²` of `ψ(u) = Σ_k cos(2πk·r/L)/(u + (2πk/L)²)` over
/// `k ≥ 1`. The `n`th is `(−1)^n·Σ_k cos(2πk·r/L)/(κ² + (2πk/L)²)^(n+1)`.
///
/// In closed form `ψ = L·cosh(κ(L/2 − r))/(4κ·sinh(κL/2)) − 1/(2κ²)`, whose two terms cancel for
/// small `κ`. With `h = L/2` and `b = h − r` it is also `(C − H)/(2S)`, where the pole is gone:
///
/// ```text
/// S = Σ_i h^(2i)·u^i/(2i + 1)!,   C = Σ_i b^(2i+2)·u^i/(2i + 2)!,   H = Σ_i h^(2i+2)·u^i/(2i + 3)!
/// ```
fn matern_circle_series(r: f64, kappa: f64, length: f64, count: usize) -> Vec<f64> {
    if count == 0 {
        return Vec::new();
    }
    struct Series {
        sum: Vec<f64>,
        term: Vec<f64>,
        /// A term is the one before it times `u·square/((2i + shift − 1)(2i + shift))`.
        square: f64,
        shift: f64,
    }
    let half = 0.5 * length;
    let rest = half - r;
    let mut series = [
        (1.0, half * half, 1.0),
        (rest * rest / 2.0, rest * rest, 2.0),
        (half * half / 6.0, half * half, 3.0),
    ]
    .map(|(first, square, shift)| {
        let mut term = vec![0.0; count];
        term[0] = first;
        Series { sum: term.clone(), term, square, shift }
    });
    // The terms are positive and rise up to `i ≈ κh/2` and then fall faster than any geometric
    // series, so once a step moves none of the sums no later one does. A sum that is not finite
    // reaches the caller as it is.
    let mut step = 0.0;
    loop {
        step += 2.0;
        let (mut moved, mut finite) = (false, true);
        for Series { sum, term, square, shift } in &mut series {
            let ratio = *square / ((step + *shift - 1.0) * (step + *shift));
            for n in (0..count).rev() {
                let below = if n > 0 { term[n - 1] } else { 0.0 };
                term[n] = ratio * (kappa * kappa * term[n] + below);
                let next = sum[n] + term[n];
                moved |= next != sum[n];
                finite &= next.is_finite();
                sum[n] = next;
            }
        }
        if !moved || !finite {
            break;
        }
    }
    let [sinh, cosh, pole] = series.map(|series| series.sum);
    let mut quotient = vec![0.0; count];
    for n in 0..count {
        let known: f64 = (1..=n).map(|k| sinh[k] * quotient[n - k]).sum();
        quotient[n] = (0.5 * (cosh[n] - pole[n]) - known) / sinh[0];
    }
    quotient
}

/// A Duchon spline with closed axes: `periods[a]` is the length of the circle that axis `a` is,
/// and `None` on an open axis.
///
/// The free polynomials are those of degree below `m` in the open axes alone. With a length scale
/// there is one closed axis, the kernel has `m = 1` and the constant is free.
pub(crate) fn build_closed_duchon_basis(
    data: ArrayView2<'_, f64>,
    spec: &DuchonBasisSpec,
    centers: Array2<f64>,
    periods: &[Option<f64>],
) -> Result<BasisBuildResult, BasisError> {
    let dim = data.ncols();
    check_periods(periods, dim)?;
    let length_scale = spec.hybrid_length_scale()?;
    if length_scale.is_some() && dim > 1 {
        crate::bail_invalid_basis!(
            "a Duchon spline of several covariates with a closed axis takes no length_scale"
        );
    }
    if length_scale.is_none() && spec.power != 0.0 {
        crate::bail_invalid_basis!(
            "a Duchon spline with a closed axis takes no power without a length_scale; got \
             power={}",
            spec.power
        );
    }
    let centers = match periods {
        [Some(length)] => distinct_on_circle(centers.view(), *length)?,
        _ => centers,
    };
    let nullspace_order =
        if length_scale.is_some() { DuchonNullspaceOrder::Zero } else { spec.nullspace_order };
    let order = duchon_p_from_nullspace_order(nullspace_order);
    let power = if length_scale.is_some() { spec.hybrid_s_order()? } else { 0 };
    validate_duchon_kernel_orders(length_scale, order, power as f64, dim)?;

    let closed: Vec<bool> = periods.iter().map(Option::is_some).collect();
    let kernel: Box<dyn Fn(ArrayView1<'_, f64>, ArrayView1<'_, f64>) -> f64 + Sync> =
        match (length_scale, periods) {
            (Some(length_scale), [Some(length)]) => {
                let kappa = duchon_inverse_length_scale(length_scale, "closed Duchon spline")?;
                let amplification = DuchonKernel::new(
                    centers.view(),
                    Some(length_scale),
                    power as f64,
                    nullspace_order,
                    None,
                )?
                .chart
                .scale;
                let kernel = BlendedCircleKernel::new(*length, kappa, order, power)?;
                Box::new(move |x, center| amplification * kernel.value(x[0], center[0]))
            }
            _ => {
                let kernel = AxisSumKernel::new(centers.view(), order, periods)?;
                Box::new(move |x, center| kernel.value(x, center))
            }
        };
    let polynomials = free_polynomials(centers.view(), &closed, order);
    let z = kernel_constraint_nullspace_from_matrix(polynomials.view())?;
    let kernel_columns = z.ncols();
    let mut at_data = Array2::<f64>::zeros((data.nrows(), centers.nrows()));
    at_data
        .axis_iter_mut(Axis(0))
        .into_par_iter()
        .zip(data.axis_iter(Axis(0)).into_par_iter())
        .for_each(|(mut row, x)| {
            for (value, center) in row.iter_mut().zip(centers.rows()) {
                *value = kernel(x, center);
            }
        });
    if at_data.iter().any(|value| !value.is_finite()) {
        crate::bail_invalid_basis!(
            "the kernel of a Duchon spline with a closed axis is not finite; a length_scale can be \
             too small for the period"
        );
    }
    let columns = kernel_columns + polynomials.ncols();
    let mut design = Array2::<f64>::zeros((data.nrows(), columns));
    design.slice_mut(s![.., ..kernel_columns]).assign(&fast_ab(&at_data, &z));
    design
        .slice_mut(s![.., kernel_columns..])
        .assign(&free_polynomials(data, &closed, order));

    // The norm of the kernel's space: `Zᵀ K Z` on the kernel columns, nothing on the polynomials.
    let mut at_centers = Array2::<f64>::zeros((centers.nrows(), centers.nrows()));
    fill_symmetric_from_row_kernel(&mut at_centers, |i, j| {
        Ok(kernel(centers.row(i), centers.row(j)))
    })?;
    let mut penalty = Array2::<f64>::zeros((columns, columns));
    penalty
        .slice_mut(s![..kernel_columns, ..kernel_columns])
        .assign(&fast_ab(&fast_atb(&z, &at_centers), &z));

    let mut design = DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(design));
    let mut primary =
        ConstructiveQuadratic::try_from_dense_psd(penalty, "penalty of a closed Duchon spline")?;
    let identifiability_transform =
        spec.identifiability.transform(design.ncols(), "closed Duchon spline", || {
            frame_beside_intercept(&design)
        })?;
    if let Some(transform) = &identifiability_transform {
        design = wrap_dense_design_with_transform(design, transform, "closed Duchon spline")?;
        let gauge = gam_problem::Gauge::from_block_transforms(&[transform.clone()]);
        primary = primary.restricted(&gauge, "penalty of a closed Duchon spline")?;
    }
    let filtered = filter_penalty_candidates(vec![normalize_constructive_penalty_candidate(
        primary,
        PenaltySource::Primary,
    )?])?;
    Ok(BasisBuildResult {
        design,
        affine_offset: None,
        active_penalties: filtered.active,
        dropped_penalties: filtered.dropped,
        metadata: BasisMetadata::Duchon {
            centers,
            // With `input_scale: ONE` this is in the units of the data, as in the open builder.
            length_scale: length_scale.map(crate::OriginalUnits::new),
            periodic: Some(periods.to_vec()),
            power: spec.power,
            // A saved model takes the order of its kernel from here.
            nullspace_order,
            identifiability_transform,
            input_scale: crate::IsotropicScale::ONE,
            aniso_log_scales: None,
            radial_reparam: None,
            spectral_basis: None,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `B_n` for `n ≥ 1` is the one polynomial with `B_n' = n·B_(n−1)` and the integral 0 on
    /// `[0, 1]`.
    #[test]
    fn bernoulli_polynomials_integrate_to_zero() {
        for degree in 1..=BernoulliJet::MAX {
            let jet = BernoulliJet::new(degree, 1.0);
            let terms = jet.0[0].iter().enumerate().map(|(k, c)| c / (k + 1) as f64);
            let size: f64 = terms.clone().map(f64::abs).sum();
            assert!(terms.sum::<f64>().abs() < 1e-15 * size, "degree {degree}");
            for (k, slope) in jet.0[1].iter().enumerate() {
                let expected = (k + 1) as f64 * jet.0[0][k + 1];
                assert!((slope - expected).abs() <= 1e-15 * expected.abs(), "degree {degree}");
            }
        }
    }

    /// The kernel of a circle is positive at every frequency, so its matrix is positive
    /// semidefinite; on the cylinder `a + b·y` is free, and on the torus the constant alone
    /// (#1422, #1423).
    #[test]
    fn the_penalty_is_semidefinite_and_free_on_the_polynomials_of_the_open_axes() {
        let turn = std::f64::consts::TAU;
        let angle = [0.0, 0.6, 1.2, 1.9, 2.5, 3.1, 3.8, 4.4, 5.0, 5.6, turn];
        let height = [0.5, 0.1, 0.9, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6, 0.15, 0.5];
        let other_angle = [0.0, 1.1, 2.0, 0.4, 3.3, 4.8, 5.9, 2.7, 1.6, 5.2, turn];
        for (second, periods) in
            [(height, [Some(turn), None]), (other_angle, [Some(turn), Some(turn)])]
        {
            let centers = Array2::from_shape_fn((angle.len(), 2), |(row, axis)| {
                [angle[row], second[row]][axis]
            });
            let spec = DuchonBasisSpec {
                center_strategy: CenterStrategy::UserProvided(centers.clone()),
                periodic: Some(periods.to_vec()),
                length_scale: None,
                power: 0.0,
                nullspace_order: DuchonNullspaceOrder::Linear,
                identifiability: SpatialIdentifiability::None,
                aniso_log_scales: None,
                operator_penalties: DuchonOperatorPenaltySpec::default(),
                boundary: OneDimensionalBoundary::Open,
                radial_reparam: None,
            };
            let built = build_duchon_basis(centers.view(), &spec).expect("a closed spline");
            let penalty = &built.active_penalties[0].matrix;
            for ((i, j), value) in penalty.indexed_iter() {
                assert!((value - penalty[[j, i]]).abs() <= 1e-9, "asymmetric at ({i}, {j})");
            }
            let (spectrum, _) = symmetrize(penalty).eigh(Side::Lower).expect("the spectrum");
            let least = spectrum.iter().copied().fold(f64::INFINITY, f64::min);
            assert!(least > -1e-8, "periods {periods:?}: the least eigenvalue is {least:.3e}");

            let mut free = vec![Array1::ones(centers.nrows())];
            if periods[1].is_none() {
                free.push(centers.column(1).to_owned());
            }
            let design = built.design.to_dense();
            assert_eq!(design.ncols(), centers.nrows());
            for (offset, function) in free.iter().enumerate() {
                let column = design.ncols() - free.len() + offset;
                assert!((&design.column(column) - function).iter().all(|gap| gap.abs() < 1e-12));
                assert!(penalty.column(column).iter().all(|value| value.abs() < 1e-12));
            }
        }
    }

    /// `Σ_k 2·cos(2πk·t)/(2πk)^(2m)` is the reproducing kernel of `∫(f⁽ᵐ⁾)²` over one turn. An open
    /// axis has the one of the same integral over its range, so the one strength of a smooth on a
    /// cylinder charges the same for bending along both.
    #[test]
    fn a_closed_axis_charges_as_much_for_bending_as_an_open_one() {
        let turn = std::f64::consts::TAU;
        let centers = ndarray::array![[0.0, 0.0], [1.0, 1.0]];
        let (length, terms) = (3.0, 4000_i32);
        for order in 1..=BernoulliJet::MAX / 2 {
            let kernel = AxisSumKernel::new(centers.view(), order, &[Some(length), None])
                .expect("a cylinder");
            let power = 2 * order as i32;
            let first = 2.0 / turn.powi(power);
            let left_out = first / f64::from(power - 1) / f64::from(terms).powi(power - 1);
            for t in [0.0, 0.1, 0.35, 0.5, 0.8] {
                let series: f64 = (1..=terms)
                    .map(|k| first * (turn * f64::from(k) * t).cos() / f64::from(k).powi(power))
                    .sum();
                let gap = (kernel.derivative(0, 0, length * t, 0.0) - series).abs();
                assert!(gap <= left_out + 1e-12 * first, "order {order}, t = {t}: off by {gap:e}");
            }
        }
    }

    /// With a length scale the terms are `(2/L)·ω^(−2p)·(κ² + ω²)^(−s)·cos(ωr)` at `ω = 2πk/L`, all
    /// with a positive weight, so the matrix of any centers is positive definite. The open kernel at
    /// the shorter distance around the circle was not (#2372).
    #[test]
    fn a_circle_with_a_length_scale_has_the_sum_of_its_waves_2372() {
        let turn = std::f64::consts::TAU;
        for length_scale in [0.1, 0.25, 0.5, 2.0, 5.0] {
            let kappa: f64 = 1.0 / length_scale;
            for s in 1..=3 {
                let case = format!("length scale {length_scale}, s = {s}");
                let kernel = BlendedCircleKernel::new(1.0, kappa, 1, s).expect("a kernel");
                for r in [0.03, 0.17, 0.31, 0.5] {
                    let series: f64 = (1..=4000)
                        .map(|k| {
                            let square = (turn * f64::from(k)).powi(2);
                            let weight = 2.0 / (square * (kappa * kappa + square).powi(s as i32));
                            weight * (turn * f64::from(k) * r).cos()
                        })
                        .sum();
                    let gap = (kernel.value(r, 0.0) - series).abs();
                    assert!(gap < 1e-6 * series.abs(), "{case}, r = {r}: off by {gap:e}");
                }
                let centers = [0.0, 0.11, 0.27, 0.53, 0.68, 0.9];
                let gram = Array2::from_shape_fn((6, 6), |(i, j)| {
                    kernel.value(centers[i], centers[j])
                });
                let (spectrum, _) = symmetrize(&gram).eigh(Side::Lower).expect("the spectrum");
                assert!(spectrum.iter().all(|&value| value > 0.0), "{case}: {spectrum}");
            }
        }
    }

    /// An open axis on which the centers have one value has no range to scale (#2469).
    #[test]
    fn an_open_axis_without_a_range_is_refused() {
        for last in [1.0, f64::INFINITY, f64::NAN] {
            let centers = ndarray::array![[0.0, 1.0], [2.0, last]];
            let refused = AxisSumKernel::new(centers.view(), 2, &[Some(3.0), None]).err();
            let message = refused.expect("no range").to_string();
            assert!(message.contains("open axis 1"), "{message}");
        }
    }

    #[test]
    fn a_center_a_period_away_is_the_same_center() {
        let centers = ndarray::array![[5.0], [0.0], [2.0], [8.0]];
        let kept = distinct_on_circle(centers.view(), 8.0).expect("a circle");
        assert_eq!(kept, ndarray::array![[5.0], [0.0], [2.0]]);
        assert!(distinct_on_circle(centers.view(), 7.0).is_err());
    }
}
