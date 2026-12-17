//! A Duchon basis on given centers, for use outside a formula fit.
//!
//! A formula smooth rotates its kernel columns into a chart of the data it is fitted on and stores
//! that chart with the model (`BasisMetadata::Duchon::radial_reparam`). Here the columns are
//! `Φ(t) = [α·K(t, C)·Z, P(t − origin)]` and depend on the centers alone, so the design, its
//! derivatives and the penalty describe one function whatever rows they are asked at.

use super::*;
use rayon::prelude::*;

pub struct FixedDuchonBasis {
    centers: Array2<f64>,
    closed: Vec<bool>,
    /// The spline order `m`: the polynomials of degree below it are free.
    order: usize,
    kernel: Kernel,
    /// Spans the kernel coefficients orthogonal to the polynomials at the centers.
    pub(crate) z: Array2<f64>,
    /// The exponents of each free monomial, one per axis.
    monomials: Vec<Vec<usize>>,
    /// Where the monomials are centered, as in a formula smooth: at the mean of the centers, or at
    /// zero when an axis is closed.
    origin: Array1<f64>,
}

enum Kernel {
    /// A sum of one kernel per axis. `lengths` is read on closed axes, `bounds` on open ones.
    PerAxis {
        lengths: Vec<f64>,
        bounds: Vec<(f64, f64)>,
    },
    /// `α·r^(2(m + power) − d)`, with a logarithm where that exponent is an even whole number.
    Power {
        power: f64,
        kernel: PolyharmonicBlockCoeff,
        amplification: f64,
    },
    /// The kernel with the spectrum `|w|^(2m)·(1/length_scale² + |w|²)^power`.
    Blended {
        length_scale: f64,
        power: usize,
        coefficients: DuchonPartialFractionCoeffs,
        amplification: f64,
    },
}

impl FixedDuchonBasis {
    /// `m` is the spline order: the polynomials of degree below `m` are free. `periods[a]` closes
    /// axis `a` into a circle of that length; a closed axis adds only the constant to the free
    /// polynomials, and the kernel is then a sum of one kernel per axis. `length_scale` blends the
    /// kernel towards a Matérn one. `power` is the spectral power `s`; without it `s = (d − 1)/2`,
    /// which makes the kernel `r^(2m − 1)`. A blended kernel needs a whole `s` with
    /// `2(m + s) > d`, so there it is rounded down, and up for `m = 1`.
    pub fn new(
        centers: ArrayView2<'_, f64>,
        m: usize,
        periods: &[Option<f64>],
        length_scale: Option<f64>,
        power: Option<f64>,
    ) -> Result<Self, BasisError> {
        let dim = centers.ncols();
        if centers.is_empty() || centers.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_basis!("Duchon centers must be a non-empty array of finite values");
        }
        if periods.len() != dim {
            crate::bail_dim_basis!(
                "Duchon periods need one entry per axis: got {} for {dim} axes",
                periods.len()
            );
        }
        if m == 0 {
            crate::bail_invalid_basis!("the Duchon order m must be at least 1");
        }
        if let Some(period) = periods.iter().flatten().find(|p| !(p.is_finite() && **p > 0.0)) {
            crate::bail_invalid_basis!("a Duchon period must be finite and positive; got {period}");
        }
        let closed: Vec<bool> = periods.iter().map(Option::is_some).collect();
        if closed.contains(&true) {
            if length_scale.is_some() || power.is_some_and(|power| power != 0.0) {
                crate::bail_invalid_basis!(
                    "a Duchon basis with a closed axis takes neither length_scale nor power"
                );
            }
            // The two ends of a closed grid on one circle are one center.
            let centers = if dim == 1 {
                prepare_periodic_duchon_centers_1d_with_period(centers.to_owned(), periods[0])?.0
            } else {
                centers.to_owned()
            };
            let polynomials = mixed_periodicity_nullspace_poly_block(centers.view(), m, &closed);
            let z = kernel_constraint_nullspace_from_matrix(polynomials.view())?;
            let kernel = Kernel::PerAxis {
                lengths: periods.iter().map(|period| period.unwrap_or(1.0)).collect(),
                bounds: mixed_periodicity_axis_bounds(centers.view(), &closed),
            };
            return Ok(Self::assemble(centers, closed, m, kernel, z));
        }

        let requested = duchon_nullspace_order_from_m(m);
        let effective = duchon_effective_nullspace_order(centers, requested);
        let order = duchon_p_from_nullspace_order(effective);
        let power = power.unwrap_or_else(|| {
            let odd = duchon_cubic_default(dim).1;
            match length_scale {
                None => odd,
                Some(_) if order == 1 => odd.ceil(),
                Some(_) => odd.floor(),
            }
        });
        validate_duchon_kernel_orders(length_scale, order, power, dim)?;
        let kernel = match length_scale {
            Some(length_scale) => {
                // The blended kernel refuses a fractional power (#3541).
                let power = duchon_hybrid_s_order(power)?;
                let kappa = duchon_inverse_length_scale(length_scale, "Duchon basis")?;
                let coefficients = duchon_partial_fraction_coeffs(order, power, kappa);
                Kernel::Blended {
                    length_scale,
                    power,
                    amplification: duchon_kernel_amplification(
                        centers,
                        Some(length_scale),
                        order,
                        power,
                        dim,
                        None,
                        Some(&coefficients),
                        None,
                    ),
                    coefficients,
                }
            }
            None => {
                let kernel =
                    PolyharmonicBlockCoeff::new(pure_duchon_block_order(order, power), dim);
                Kernel::Power {
                    power,
                    amplification: duchon_kernel_amplification(
                        centers,
                        None,
                        order,
                        duchon_power_to_usize(power),
                        dim,
                        None,
                        None,
                        Some(&kernel),
                    ),
                    kernel,
                }
            }
        };
        let z = duchon_kernel_constraint_nullspace(centers, effective)?;
        Ok(Self::assemble(centers.to_owned(), closed, order, kernel, z))
    }

    fn assemble(
        centers: Array2<f64>,
        closed: Vec<bool>,
        order: usize,
        kernel: Kernel,
        z: Array2<f64>,
    ) -> Self {
        let open: Vec<usize> = (0..closed.len()).filter(|&axis| !closed[axis]).collect();
        let monomials = monomial_exponents(open.len(), order - 1)
            .into_iter()
            .map(|exponents| {
                let mut on_all_axes = vec![0; closed.len()];
                for (&axis, exponent) in open.iter().zip(exponents) {
                    on_all_axes[axis] = exponent;
                }
                on_all_axes
            })
            .collect();
        let origin = match kernel {
            Kernel::PerAxis { .. } => Array1::zeros(closed.len()),
            Kernel::Power { .. } | Kernel::Blended { .. } => {
                centers.sum_axis(Axis(0)) / centers.nrows() as f64
            }
        };
        Self {
            centers,
            closed,
            order,
            kernel,
            z,
            monomials,
            origin,
        }
    }

    /// How many coordinates a point has.
    pub fn dim(&self) -> usize {
        self.closed.len()
    }

    /// How many columns the design has.
    pub fn columns(&self) -> usize {
        self.z.ncols() + self.monomials.len()
    }

    /// Whether the kernel has a gradient at its center: near it the kernel is `r^(2(m + s) − d)`,
    /// or `r^(2m − 1)` along each axis.
    pub fn is_differentiable(&self) -> bool {
        let exponent = |power: f64| 2.0 * (self.order as f64 + power) - self.dim() as f64;
        match &self.kernel {
            Kernel::PerAxis { .. } => self.order > 1,
            Kernel::Power { power, .. } => exponent(*power) > 1.0,
            Kernel::Blended { power, .. } => exponent(*power as f64) > 1.0,
        }
    }

    /// The matrix `S` with `βᵀSβ` the squared norm of `f = Φ·β` in the kernel's native space, in
    /// which the polynomials are free. In one dimension without a `power` it is `∫ (f⁽ᵐ⁾)²`.
    pub fn penalty(&self) -> Result<Array2<f64>, BasisError> {
        let bending = match &self.kernel {
            Kernel::PerAxis { lengths, bounds } => {
                let count = self.centers.nrows();
                let mut kernel = Array2::<f64>::zeros((count, count));
                fill_symmetric_from_row_kernel(&mut kernel, |i, j| {
                    mixed_periodicity_additive_kernel(
                        self.centers.row(i),
                        self.centers.row(j),
                        self.order,
                        &self.closed,
                        lengths,
                        bounds,
                    )
                })?;
                if let [length] = lengths[..] {
                    // The Green's function of the seminorm on a circle of length `L` is
                    // `L^(2m − 1)/(2m)!` times the Bernoulli polynomial of the kernel.
                    let degree = 2 * self.order;
                    kernel *= factorial_f64(degree) / length.powi(degree as i32 - 1);
                }
                symmetrize_penalty(&fast_ab(&fast_atb(&self.z, &kernel), &self.z))
            }
            Kernel::Power { power, .. } => self.radial_penalty(None, *power)?,
            Kernel::Blended {
                length_scale,
                power,
                ..
            } => self.radial_penalty(Some(*length_scale), *power as f64)?,
        };
        let kernel_columns = self.z.ncols();
        let mut penalty = Array2::<f64>::zeros((self.columns(), self.columns()));
        penalty
            .slice_mut(s![..kernel_columns, ..kernel_columns])
            .assign(&bending);
        Ok(penalty)
    }

    fn radial_penalty(
        &self,
        length_scale: Option<f64>,
        power: f64,
    ) -> Result<Array2<f64>, BasisError> {
        duchon_constrained_bending_penalty(
            self.centers.view(),
            length_scale,
            power,
            duchon_nullspace_order_from_m(self.order),
            None,
            &self.z,
        )
    }

    /// The design at the rows of `t`, `(rows, columns)`.
    pub fn design(&self, t: ArrayView2<'_, f64>) -> Result<Array2<f64>, BasisError> {
        Ok(self.partials(t, 0)?.index_axis_move(Axis(2), 0))
    }

    /// All partial derivatives of one `order`, `(rows, columns, d^order)`: the axes of a partial
    /// are the base-`d` digits of its index.
    pub fn partials(
        &self,
        t: ArrayView2<'_, f64>,
        order: usize,
    ) -> Result<Array3<f64>, BasisError> {
        let dim = self.closed.len();
        if t.ncols() != dim {
            crate::bail_dim_basis!(
                "Duchon points have {} coordinates, the centers {dim}",
                t.ncols()
            );
        }
        if t.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_basis!("Duchon points must be finite");
        }
        let axes: Vec<Vec<usize>> = (0..dim.pow(order as u32))
            .map(|index| {
                (0..order)
                    .rev()
                    .map(|place| index / dim.pow(place as u32) % dim)
                    .collect()
            })
            .collect();
        /// How many rows share one product with `z`.
        const ROW_BLOCK: usize = 256;
        let kernel_columns = self.z.ncols();
        let mut out = Array3::<f64>::zeros((t.nrows(), self.columns(), axes.len()));
        out.axis_chunks_iter_mut(Axis(0), ROW_BLOCK)
            .into_par_iter()
            .zip(t.axis_chunks_iter(Axis(0), ROW_BLOCK).into_par_iter())
            .try_for_each(|(mut block, points)| {
                // A row for every partial of every point.
                let mut kernel =
                    Array2::<f64>::zeros((points.nrows() * axes.len(), self.centers.nrows()));
                for (point, mut partials) in points
                    .rows()
                    .into_iter()
                    .zip(kernel.axis_chunks_iter_mut(Axis(0), axes.len()))
                {
                    for (center, partials) in
                        self.centers.rows().into_iter().zip(partials.columns_mut())
                    {
                        self.kernel_partials(point, center, &axes, partials)?;
                    }
                }
                let kernel = kernel.dot(&self.z);
                for ((row, point), kernel) in block
                    .outer_iter_mut()
                    .zip(points.rows())
                    .zip(kernel.axis_chunks_iter(Axis(0), axes.len()))
                {
                    let (mut kernel_block, mut polynomials) =
                        row.split_at(Axis(0), kernel_columns);
                    kernel_block.assign(&kernel.t());
                    let centered = &point - &self.origin;
                    for (exponents, mut partials) in
                        self.monomials.iter().zip(polynomials.rows_mut())
                    {
                        for (axes, partial) in axes.iter().zip(&mut partials) {
                            *partial = monomial_partial(exponents, centered.view(), axes);
                        }
                    }
                }
                Ok::<(), BasisError>(())
            })?;
        Ok(out)
    }

    /// The partial derivatives of the kernel in `point`, one for each entry of `axes`.
    fn kernel_partials(
        &self,
        point: ArrayView1<'_, f64>,
        center: ArrayView1<'_, f64>,
        axes: &[Vec<usize>],
        mut out: ArrayViewMut1<'_, f64>,
    ) -> Result<(), BasisError> {
        let dim = self.closed.len();
        let r = point
            .iter()
            .zip(center)
            .map(|(point, center)| (point - center).powi(2))
            .sum::<f64>()
            .sqrt();
        let (amplification, (value, slope, bend)) = match &self.kernel {
            Kernel::PerAxis { lengths, bounds } => {
                let (value, slope, bend) = mixed_periodicity_additive_kernel_jet(
                    point,
                    center,
                    self.order,
                    &self.closed,
                    lengths,
                    bounds,
                )?;
                for (axes, partial) in axes.iter().zip(&mut out) {
                    *partial = match axes[..] {
                        [] => value,
                        [a] => slope[a],
                        [a, c] if a == c => bend[a],
                        _ => 0.0,
                    };
                }
                return Ok(());
            }
            Kernel::Power {
                kernel,
                amplification,
                ..
            } => {
                let [value, slope, bend] = kernel.derivatives(r)?;
                (*amplification, (value, slope, bend))
            }
            Kernel::Blended {
                length_scale,
                power,
                coefficients,
                amplification,
            } => {
                let jets =
                    duchon_radial_jets(r, *length_scale, self.order, *power, dim, coefficients)?;
                (*amplification, (jets.phi, jets.phi_r, jets.phi_rr))
            }
        };
        let direction = |axis: usize| (point[axis] - center[axis]) / r;
        let across = slope / r;
        for (axes, partial) in axes.iter().zip(&mut out) {
            *partial = amplification
                * match axes[..] {
                    [] => value,
                    // On a center the gradient is zero and the second derivative is `φ''(0)·I`.
                    [a, c] if r == 0.0 && a == c && bend.is_finite() => bend,
                    [a, c] if r == 0.0 && a == c => crate::bail_invalid_basis!(
                        "the second derivative of this Duchon basis is infinite at a center; a \
                         higher m or power has one"
                    ),
                    [_] | [_, _] if r == 0.0 => 0.0,
                    [a] => slope * direction(a),
                    [a, c] => {
                        (bend - across) * direction(a) * direction(c)
                            + if a == c { across } else { 0.0 }
                    }
                    _ => crate::bail_invalid_basis!(
                        "a Duchon basis has derivatives up to the second order"
                    ),
                };
        }
        Ok(())
    }
}

/// The derivative of `Π point[a]^exponents[a]` in `axes`.
fn monomial_partial(exponents: &[usize], point: ArrayView1<'_, f64>, axes: &[usize]) -> f64 {
    exponents
        .iter()
        .zip(point)
        .enumerate()
        .map(|(axis, (&exponent, coordinate))| {
            let order = axes.iter().filter(|&&other| other == axis).count();
            falling_factorial(exponent as f64, order)
                * coordinate.powi(exponent.saturating_sub(order) as i32)
        })
        .product()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scattered(rows: usize, dim: usize, phase: f64) -> Array2<f64> {
        Array2::from_shape_fn((rows, dim), |(i, a)| {
            0.5 + 0.45 * (((i * dim + a + 1) as f64) * 2.317 + phase).sin()
        })
    }

    /// In one dimension the native norm is `∫ f''²`, and `f''` of a cubic Duchon function is linear
    /// between centers, on a line and on a circle, so Simpson's rule is exact.
    #[test]
    fn the_penalty_is_the_integrated_squared_second_derivative() {
        let grid = Array2::from_shape_fn((7, 1), |(i, _)| i as f64 / 4.0);
        for period in [None, Some(2.0)] {
            let basis = FixedDuchonBasis::new(grid.view(), 2, &[period], None, None)
                .expect("a cubic basis");
            let penalty = basis.penalty().expect("the penalty");
            let beta = Array1::from_shape_fn(penalty.ncols(), |j| (1.7 * j as f64 + 0.4).cos());
            let end = period.unwrap_or(6.0 / 4.0);
            let steps = 1536;
            let step = end / steps as f64;
            let points = Array2::from_shape_fn((steps + 1, 1), |(i, _)| i as f64 * step);
            let second = basis
                .partials(points.view(), 2)
                .expect("the second derivatives");
            let bend = second
                .index_axis_move(Axis(2), 0)
                .dot(&beta);
            let integral = bend
                .iter()
                .enumerate()
                .map(|(i, value)| {
                    let weight = match i {
                        0 => 1.0,
                        _ if i == steps => 1.0,
                        _ if i % 2 == 1 => 4.0,
                        _ => 2.0,
                    };
                    weight * value * value * step / 3.0
                })
                .sum::<f64>();
            let norm = beta.dot(&penalty.dot(&beta));
            assert!(
                (norm - integral).abs() < 1e-10 * integral,
                "period {period:?}: penalty {norm}, integral {integral}"
            );
        }
    }

    /// Without a `power` there is a basis in every dimension (#875): its design is finite, and
    /// no function outside the polynomials is free.
    #[test]
    fn the_default_power_gives_a_basis_in_every_dimension() {
        for dim in 1..=16 {
            let centers = scattered(3 * dim + 4, dim, 0.1);
            let points = scattered(5, dim, 0.7);
            for (m, length_scale) in [(1, None), (2, None), (1, Some(0.8)), (2, Some(0.8))] {
                let case = format!("d = {dim}, m = {m}, length_scale = {length_scale:?}");
                let basis =
                    FixedDuchonBasis::new(centers.view(), m, &vec![None; dim], length_scale, None)
                        .expect(&case);
                let design = basis.design(points.view()).expect(&case);
                assert!(design.iter().all(|value| value.is_finite()), "{case}");
                let penalty = basis.penalty().expect(&case);
                for phase in 0..4 {
                    let beta = Array1::from_shape_fn(basis.columns(), |j| {
                        (1.3 * j as f64 + phase as f64).sin()
                    });
                    assert!(beta.dot(&penalty.dot(&beta)) > 0.0, "{case}");
                }
            }
        }
    }

    /// The kernel `r² ln r` has a gradient at its center and no second derivative; `r⁴ ln r` has
    /// both.
    #[test]
    fn an_infinite_second_derivative_is_refused() {
        let centers = scattered(9, 2, 0.1);
        let on_a_center = centers.slice(s![2..3, ..]);
        for (m, finite) in [(2, false), (3, true)] {
            let basis = FixedDuchonBasis::new(centers.view(), m, &[None, None], None, Some(0.0))
                .expect("a thin-plate basis");
            assert!(basis.partials(on_a_center, 1).is_ok(), "m = {m}");
            assert_eq!(basis.partials(on_a_center, 2).is_ok(), finite, "m = {m}");
        }
    }

    #[test]
    fn a_formula_smooth_is_this_basis_with_rotated_kernel_columns() {
        let data = scattered(30, 1, 0.2);
        for power in [0.0, 0.25] {
            let spec = DuchonBasisSpec {
                center_strategy: CenterStrategy::FarthestPoint { num_centers: 9 },
                periodic: None,
                length_scale: None,
                power,
                nullspace_order: DuchonNullspaceOrder::Linear,
                identifiability: SpatialIdentifiability::None,
                aniso_log_scales: None,
                operator_penalties: DuchonOperatorPenaltySpec::default(),
                boundary: OneDimensionalBoundary::Open,
                radial_reparam: None,
            };
            let built = build_duchon_basis(data.view(), &spec).expect("the formula smooth");
            let BasisMetadata::Duchon { centers, input_scale, radial_reparam: Some(chart), .. } =
                &built.metadata
            else {
                panic!("a Duchon smooth stores its chart");
            };
            let smooth = built
                .design
                .try_to_dense_by_chunks("the formula smooth")
                .expect("a dense design");
            let fixed = FixedDuchonBasis::new(centers.view(), 2, &[None], None, Some(power))
                .and_then(|basis| basis.design((&data / input_scale.get()).view()))
                .expect("the fixed basis");
            let kernel_columns = chart.nrows();
            let rotated = fixed.slice(s![.., ..kernel_columns]).dot(chart);
            let expected = ndarray::concatenate![Axis(1), rotated, fixed.slice(s![.., kernel_columns..])];
            assert_eq!(smooth.dim(), expected.dim());
            assert!(
                (&smooth - &expected).iter().all(|gap| gap.abs() < 1e-10),
                "power {power}"
            );
        }
    }

    #[test]
    fn a_closed_axis_wraps_and_a_closed_grid_has_one_center_less() {
        let grid = Array2::from_shape_fn((9, 1), |(i, _)| i as f64);
        let basis = FixedDuchonBasis::new(grid.view(), 2, &[Some(8.0)], None, None)
            .expect("a circle");
        let t = scattered(6, 1, 0.3);
        let here = basis.design(t.view()).expect("the design");
        let around = basis
            .design((&t + 8.0).view())
            .expect("the design one turn on");
        assert_eq!(here.ncols(), 8);
        assert!((&here - &around).iter().all(|gap| gap.abs() < 1e-10));
    }
}
