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
    z: Array2<f64>,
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
    Power { power: f64, amplification: f64 },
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
    /// which makes the kernel `r^(2m − 1)`, rounded down for a blended kernel.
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
        let power = power.unwrap_or_else(|| {
            let cubic = duchon_cubic_default(dim).1;
            if length_scale.is_some() { cubic.floor() } else { cubic }
        });
        let effective = duchon_effective_nullspace_order(centers, requested);
        let order = duchon_p_from_nullspace_order(effective);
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
            None => Kernel::Power {
                power,
                amplification: duchon_kernel_amplification(
                    centers,
                    None,
                    order,
                    duchon_power_to_usize(power),
                    dim,
                    None,
                    None,
                    Some(&PolyharmonicBlockCoeff::new(
                        pure_duchon_block_order(order, power),
                        dim,
                    )),
                ),
            },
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

    /// How many columns the design has.
    pub fn columns(&self) -> usize {
        self.z.ncols() + self.monomials.len()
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

    /// The derivatives of the design in the coordinates, `(rows, columns, d)`.
    pub fn jacobian(&self, t: ArrayView2<'_, f64>) -> Result<Array3<f64>, BasisError> {
        self.partials(t, 1)
    }

    /// The second derivatives of the design in the coordinates, `(rows, columns, d, d)`.
    pub fn hessian(&self, t: ArrayView2<'_, f64>) -> Result<Array4<f64>, BasisError> {
        let partials = self.partials(t, 2)?;
        let (rows, columns, _) = partials.dim();
        let dim = self.closed.len();
        partials
            .into_shape_with_order((rows, columns, dim, dim))
            .map_err(|error| BasisError::DimensionMismatch(error.to_string()))
    }

    /// All partial derivatives of one `order`, `(rows, columns, d^order)`: the axes of a partial
    /// are the base-`d` digits of its index.
    pub(crate) fn partials(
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
        let kernel_columns = self.z.ncols();
        let mut out = Array3::<f64>::zeros((t.nrows(), self.columns(), axes.len()));
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .zip(t.axis_iter(Axis(0)).into_par_iter())
            .try_for_each_init(
                || Array2::<f64>::zeros((self.centers.nrows(), axes.len())),
                |kernel, (mut row, point)| {
                    for (center, partials) in self.centers.rows().into_iter().zip(kernel.rows_mut())
                    {
                        self.kernel_partials(point, center, &axes, partials)?;
                    }
                    let (mut kernel_block, mut polynomials) =
                        row.view_mut().split_at(Axis(0), kernel_columns);
                    ndarray::linalg::general_mat_mul(
                        1.0,
                        &self.z.t(),
                        &*kernel,
                        0.0,
                        &mut kernel_block,
                    );
                    let centered = &point - &self.origin;
                    for (exponents, mut partials) in
                        self.monomials.iter().zip(polynomials.rows_mut())
                    {
                        for (axes, partial) in axes.iter().zip(&mut partials) {
                            *partial = monomial_partial(exponents, centered.view(), axes);
                        }
                    }
                    Ok::<(), BasisError>(())
                },
            )?;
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
                power,
                amplification,
            } => {
                let block_order = pure_duchon_block_order(self.order, *power);
                (*amplification, polyharmonic_kernel_triplet(r, block_order, dim)?)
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
                    [a, c] if r == 0.0 && a == c => bend,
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

    /// Every kernel the constructor can choose: `(centers, m, periods, length_scale, power)`.
    fn bases() -> Vec<FixedDuchonBasis> {
        let open = |dim: usize| vec![None; dim];
        [
            (6, 1, open(1), None, None),
            (9, 2, open(1), None, None),
            (9, 3, open(1), None, None),
            (9, 2, open(2), None, None),
            (12, 3, open(2), None, None),
            (12, 2, open(4), None, None),
            (12, 2, open(5), None, None),
            (12, 2, open(2), None, Some(0.0)),
            (12, 2, open(2), Some(0.7), None),
            (8, 2, vec![Some(1.2)], None, None),
            (9, 2, vec![Some(1.2), None], None, None),
            (9, 2, vec![Some(1.2), Some(1.5)], None, None),
        ]
        .into_iter()
        .map(|(count, m, periods, length_scale, power)| {
            let centers = scattered(count, periods.len(), 0.0);
            FixedDuchonBasis::new(centers.view(), m, &periods, length_scale, power)
                .expect("an admissible basis")
        })
        .collect()
    }

    #[test]
    fn derivatives_match_central_differences_and_rows_do_not_interact() {
        for (index, basis) in bases().iter().enumerate() {
            let dim = basis.closed.len();
            let t = scattered(5, dim, 1.0);
            let design = basis.design(t.view()).expect("the design");
            let first = basis.jacobian(t.view()).expect("the first derivatives");
            let second = basis.hessian(t.view()).expect("the second derivatives");
            assert_eq!(design.ncols(), basis.columns());
            assert_eq!(design.ncols(), basis.penalty().expect("the penalty").ncols());
            let h = 1e-6;
            for a in 0..dim {
                let shifted = |sign: f64| {
                    let mut points = t.clone();
                    points.column_mut(a).mapv_inplace(|value| value + sign * h);
                    (
                        basis.design(points.view()).expect("a shifted design"),
                        basis.jacobian(points.view()).expect("shifted derivatives"),
                    )
                };
                let ((plus, plus_first), (minus, minus_first)) = (shifted(1.0), shifted(-1.0));
                for row in 0..t.nrows() {
                    let alone = basis
                        .design(t.slice(s![row..row + 1, ..]))
                        .expect("one row");
                    for column in 0..design.ncols() {
                        let at = [row, column];
                        assert_eq!(alone[[0, column]], design[at]);
                        let check = |difference: f64, derivative: f64, name: &str| {
                            assert!(
                                (difference - derivative).abs() < 1e-5 * (1.0 + derivative.abs()),
                                "basis {index}, axis {a}, row {row}, column {column}: {name} \
                                 {derivative}, difference {difference}"
                            );
                        };
                        check(
                            (plus[at] - minus[at]) / (2.0 * h),
                            first[[row, column, a]],
                            "first",
                        );
                        for c in 0..dim {
                            let entry = [row, column, c];
                            check(
                                (plus_first[entry] - minus_first[entry]) / (2.0 * h),
                                second[[row, column, c, a]],
                                "second",
                            );
                        }
                    }
                }
            }
        }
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
                .hessian(points.view())
                .expect("the second derivatives");
            let bend = second
                .index_axis(Axis(3), 0)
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
