//! The kernel of a Duchon spline. The design, its derivatives by the length scale and the penalties
//! all read their values here.

use super::*;

/// The kernel with the transform `ρ^{−2p} (κ² + ρ²)^{−s}`, `κ` the inverse of a length scale. It
/// goes as `r^(2(p + s) − d)` within the length scale and as `r^(2p − d)` beyond it.
///
/// What the orders and the length scale alone decide is worked out when it is made, and not for
/// every pair of points.
#[derive(Clone, Debug)]
pub struct BlendedKernel {
    length_scale: f64,
    kappa: f64,
    p_order: usize,
    s_order: usize,
    dim: usize,
    pub(crate) coefficients: DuchonPartialFractionCoeffs,
    /// The kernel of the orders with `2p < d`, whose partial fractions cancel.
    integral: Option<DuchonHybridEvaluator>,
}

impl BlendedKernel {
    pub(crate) fn new(
        length_scale: f64,
        p_order: usize,
        s_order: usize,
        dim: usize,
    ) -> Result<Self, BasisError> {
        let kappa = duchon_inverse_length_scale(length_scale, "Duchon kernel")?;
        let integral = duchon_hybrid_stable_integral_applies(p_order, s_order, dim)
            .then(|| DuchonHybridEvaluator::new(kappa, p_order, s_order, dim))
            .transpose()?;
        let coefficients = duchon_partial_fraction_coeffs(p_order, s_order, kappa);
        Ok(Self { length_scale, kappa, p_order, s_order, dim, coefficients, integral })
    }

    /// Whether the kernel is `κ^δ H(κr)`. The partial fractions in an even dimension have
    /// logarithms, and there it is so up to a polynomial only.
    pub(crate) fn is_homogeneous(&self) -> bool {
        self.integral.is_some()
    }

    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    /// `δ` of `κ^δ H(κr)`: `d − 2(p + s)`.
    pub(crate) fn scaling_exponent(&self) -> f64 {
        duchon_scaling_exponent(self.p_order, self.s_order, self.dim)
    }

    fn has_value_at_center(&self) -> bool {
        2 * (self.p_order + self.s_order) > self.dim
    }

    /// `φ(r)`, and `φ(r) − φ(0)` for the orders with an integral. The side conditions of a spline
    /// take a constant out, and at a long length scale it would take the digits with it.
    pub(crate) fn value(&self, r: f64) -> Result<f64, BasisError> {
        if let Some(integral) = &self.integral {
            return integral.value(r);
        }
        require_distance(r)?;
        // The parts grow like negative powers of `r` and cancel. A kernel that is infinite at its
        // center has no expansion there and keeps the sum.
        if self.kappa * r <= 1.0 && self.has_value_at_center() {
            let mut value = [0.0];
            self.expand(r, &mut value);
            return Ok(value[0]);
        }
        let mut sum = CompensatedSum::default();
        for (m, coefficient) in self.coefficients.powers() {
            sum.add(coefficient * polyharmonic_kernel(r, m as f64, self.dim));
        }
        for (n, coefficient) in self.coefficients.materns() {
            sum.add(coefficient * duchon_matern_block(r, self.kappa, n, self.dim)?);
        }
        Ok(sum.value())
    }

    /// `φ` without the polynomials `r^{2j}`, `j < p`, of its expansion at a center
    /// ([`duchon_center_expansion`]): what the penalty `Zᵀ K Z` reads (gam#4558).
    ///
    /// `Z` is orthogonal to the polynomials of degree below `p` at the centers. Every product in
    /// `r_ij^{2j} = (|c_i|² − 2 c_i·c_j + |c_j|²)^j` has a degree of at most `j` in one of the two
    /// centers, so these powers add nothing to the penalty. `r^{2j} ln r` is no polynomial and
    /// stays.
    ///
    /// They have to be left out before anything is rounded. The kernel is `κ^{−2b} G(κr)`, and at a
    /// long length scale it is a huge constant with the content of the penalty as a tiny change of
    /// it. For `d = 1`, `p = s = 2`, a length scale of 100 and centers one unit apart `φ` is
    /// `1.25e14`, one rounding of it `1.6e−2`, and what `Z` keeps `1e4`: the penalty got a negative
    /// eigenvalue.
    ///
    /// Up to `κr = 6` the expansion is summed without them. Beyond that its terms cancel more than
    /// the polynomials and the kernel do, and the polynomials are taken off the value. For `p ≤ 4`
    /// and `s ≤ 3` the two forms agree to `2e−13` where they meet.
    pub(crate) fn reduced_value(&self, r: f64) -> Result<f64, BasisError> {
        if let Some(integral) = &self.integral {
            return integral.value(r);
        }
        require_distance(r)?;
        let Self { kappa, p_order, s_order, dim, .. } = *self;
        if !self.has_value_at_center() {
            crate::bail_invalid_basis!(
                "a Duchon kernel has a value at its center only for 2(p+s) > d; \
                 got p={p_order}, s={s_order}, d={dim}"
            );
        }
        let value = if kappa * r <= 6.0 {
            let mut value = [0.0];
            duchon_center_expansion_past(p_order, r, kappa, p_order, s_order, dim, &mut value);
            value[0]
        } else {
            self.value(r)? - duchon_center_polynomial(r, kappa, p_order, s_order, dim)
        };
        if !value.is_finite() {
            crate::bail_invalid_basis!(
                "non-finite Duchon center kernel at r={r}, p={p_order}, s={s_order}, d={dim}"
            );
        }
        Ok(value)
    }

    /// The distances of a row become its values, all with `φ(0)` or all without, whichever are
    /// smaller: the side conditions take out the constant of a row, and the digits that a large one
    /// has used up do not come back (gam#4588).
    fn evaluate_row(&self, row: &mut ArrayViewMut1<'_, f64>) -> Result<(), BasisError> {
        let Some(integral) = &self.integral else {
            for r in row {
                *r = self.value(*r)?;
            }
            return Ok(());
        };
        let (nearest, farthest) = row
            .iter()
            .fold((f64::INFINITY, 0.0_f64), |(low, high), &r| (low.min(r), high.max(r)));
        let keeps_origin = integral.row_keeps_origin(nearest, farthest)?;
        for r in row {
            *r = if keeps_origin { integral.value_with_origin(*r)? } else { integral.value(*r)? };
        }
        Ok(())
    }

    fn expand(&self, r: f64, orders: &mut [f64]) {
        duchon_center_expansion(r, self.kappa, self.p_order, self.s_order, self.dim, orders);
    }

    /// The value and the radial derivatives.
    pub(crate) fn jets(&self, r: f64) -> Result<DuchonRadialJets, BasisError> {
        let phi = self.value(r)?;
        let floor = DUCHON_DERIVATIVE_R_FLOOR_REL * self.length_scale;
        let lifted = r.max(floor);
        // Within one length scale of a center both forms below lose digits, the more the higher the
        // derivative: at a hundredth of it `t` can have none left. The derivatives of the first
        // `finite` orders have a limit at the center. The others are taken no closer than `floor`.
        let finite =
            (2 * (self.p_order + self.s_order)).saturating_sub(self.dim).div_ceil(2).min(5);
        let (core, radius) = if self.kappa * r <= 1.0 && finite > 0 {
            let mut orders = [0.0; 5];
            self.expand(lifted, &mut orders);
            if r < floor {
                self.expand(r, &mut orders[..finite]);
            }
            let [_, q, t, third, fourth] = orders;
            let (t_r, t_rr) = (r * third, third + r * r * fourth);
            (DuchonRegularizedOperatorCore { q, t, t_r, t_rr }, r)
        } else {
            let core = match &self.integral {
                Some(integral) => integral.operator_core(lifted)?,
                None => self.operator_core_of_parts(lifted)?,
            };
            (core, lifted)
        };
        let jets = DuchonRadialJets {
            phi,
            ..duchon_operator_jets_from_primary_core(core, radius, self.dim as f64)
        };
        if !jets.is_finite() {
            let Self { length_scale, p_order, s_order, dim, .. } = self;
            crate::bail_invalid_basis!(
                "the Duchon kernel with length_scale={length_scale}, p={p_order}, s={s_order}, \
                 d={dim}, or one of its derivatives, is not finite at the distance {r}: {jets:?}"
            );
        }
        Ok(jets)
    }

    fn operator_core_of_parts(&self, r: f64) -> Result<DuchonRegularizedOperatorCore, BasisError> {
        let mut sums: [CompensatedSum; 4] = Default::default();
        let mut add = |coefficient: f64, (q, t, t_r, t_rr): (f64, f64, f64, f64)| {
            for (sum, scalar) in sums.iter_mut().zip([q, t, t_r, t_rr]) {
                sum.add(coefficient * scalar);
            }
        };
        for (m, coefficient) in self.coefficients.powers() {
            add(coefficient, duchon_polyharmonic_operator_block_jets(r, m, self.dim)?);
        }
        // One ladder of Bessel functions at `κr` serves every Matérn part.
        let steps = self
            .coefficients
            .materns()
            .map(|(n, _)| duchon_matern_block_max_ladder_steps(n, self.dim))
            .max();
        if let Some(steps) = steps {
            let ladder =
                BesselKLadder::build(self.kappa * r, !self.dim.is_multiple_of(2), steps);
            for (n, coefficient) in self.coefficients.materns() {
                let part = duchon_matern_operator_block_jets_with_ladder(
                    r, self.kappa, n, self.dim, &ladder,
                )?;
                add(coefficient, part);
            }
        }
        let [q, t, t_r, t_rr] = sums.map(|sum| sum.value());
        Ok(DuchonRegularizedOperatorCore { q, t, t_r, t_rr })
    }

    /// `φ` and its first and second derivative by `ln κ`, for a kernel that is not
    /// [homogeneous](Self::is_homogeneous).
    ///
    /// The powers move by their coefficients alone. For a Matérn part `M_n` with the transform
    /// `(κ² + ρ²)^{−n}` the derivative is `−2nκ² M_{n+1}`, and the second one follows from it in the
    /// same way. The law `φ_ψ = δφ + rφ_r` of a homogeneous kernel would leave out a polynomial, and
    /// so belong to another design than the one that is built (gam#979).
    pub(crate) fn psi_triplet(&self, r: f64) -> Result<(f64, f64, f64), BasisError> {
        assert!(!self.is_homogeneous(), "a homogeneous kernel has its derivatives by its scaling");
        let Self { kappa, p_order, s_order, dim, .. } = *self;
        // `φ` is `κ^{−2b} F(κr) − ln κ · Σ a_m c_m r^{2m−d}`, a sum over the blocks
        // `c_m r^{2m−d} ln r`, so `φ_ψ = (r∂_r − 2b) φ − Σ a_m c_m r^{2m−d}`.
        if kappa * r <= 1.0 && self.has_value_at_center() {
            let mut orders = [0.0; 3];
            self.expand(r, &mut orders);
            let [value, q, t] = orders;
            let r2 = r * r;
            // `r∂_r φ` and `(r∂_r)² φ` are 0 at the center, where `q` and `t` may be infinite.
            let (once, twice) = if r2 * r2 == 0.0 {
                (0.0, 0.0)
            } else {
                (r2 * q, r2 * (2.0 * q + r2 * t))
            };
            let degree = self.scaling_exponent();
            let mut first = degree * value + once;
            let mut second = degree * (degree * value + 2.0 * once) + twice;
            for (m, coefficient) in self.coefficients.powers() {
                if let (constant, true) = polyharmonic_constant(m as f64, dim) {
                    let term = -coefficient * constant * r.powi((2 * m - dim) as i32);
                    first += term;
                    second += 2.0 * duchon_coeff_exponents(p_order, s_order, m) * term;
                }
            }
            return Ok((value, first, second));
        }

        let kappa2 = kappa * kappa;
        let mut value = CompensatedSum::default();
        let mut first = CompensatedSum::default();
        let mut second = CompensatedSum::default();
        for (m, coefficient) in self.coefficients.powers() {
            let block = polyharmonic_kernel(r, m as f64, dim);
            let exponent = duchon_coeff_exponents(p_order, s_order, m);
            value.add(coefficient * block);
            first.add(exponent * coefficient * block);
            second.add(exponent * exponent * coefficient * block);
        }
        for (n, coefficient) in self.coefficients.materns() {
            let block = duchon_matern_block(r, kappa, n, dim)?;
            let next = duchon_matern_block(r, kappa, n + 1, dim)?;
            let next_next = duchon_matern_block(r, kappa, n + 2, dim)?;
            let block_first = -2.0 * n as f64 * kappa2 * next;
            let block_second = -4.0 * n as f64 * kappa2 * next
                + 4.0 * n as f64 * (n + 1) as f64 * kappa2 * kappa2 * next_next;
            let exponent = duchon_coeff_exponents(p_order, s_order, n);
            value.add(coefficient * block);
            first.add(coefficient * (exponent * block + block_first));
            second.add(
                coefficient
                    * (exponent * exponent * block + 2.0 * exponent * block_first + block_second),
            );
        }
        let triplet = (value.value(), first.value(), second.value());
        if !(triplet.0.is_finite() && triplet.1.is_finite() && triplet.2.is_finite()) {
            crate::bail_invalid_basis!(
                "non-finite Duchon partial-fraction psi jet at r={r}, length_scale={}, \
                 p={p_order}, s={s_order}, dim={dim}",
                self.length_scale
            );
        }
        Ok(triplet)
    }
}

/// The kernel of a Duchon spline as a function of the distance.
#[derive(Clone, Debug)]
enum RadialKernel {
    /// Without a length scale: `r^(2(p + s) − d)`, times a logarithm where that exponent is an even
    /// whole number.
    Power(PolyharmonicBlockCoeff),
    Blended(BlendedKernel),
}

impl RadialKernel {
    fn value(&self, r: f64) -> Result<f64, BasisError> {
        match self {
            Self::Power(kernel) => Ok(kernel.eval(r)),
            Self::Blended(kernel) => kernel.value(r),
        }
    }
}

/// The kernel of a Duchon spline on its centers, as the design holds it: `α·φ(‖E(x − c)‖)`.
#[derive(Clone, Debug)]
pub(crate) struct DuchonKernel {
    pub(crate) centers: Arc<Array2<f64>>,
    pub(crate) order: DuchonNullspaceOrder,
    power: f64,
    radial: RadialKernel,
    /// The diagonal of `E`, for axes with scales of their own.
    axis_scales: Option<Vec<f64>>,
    /// `α`, and the centers between which `α·φ` is 1 or −1.
    ///
    /// The size of `φ` itself goes from `1e−14` in many dimensions, where the columns would pass for
    /// rounding, to `ℓ^{2(b−p)}` at a long length scale, where they would drown the polynomials. A
    /// factor changes no prediction, as λ goes with it.
    ///
    /// The pair is the farthest one when all axes have one scale. It depends on the centers alone,
    /// so `α` is smooth in every scale (gam#979, gam#2735), and a saved smooth finds it again. With
    /// `2p < d` and one scale no value between two centers is larger than 1.
    pub(crate) chart: DesignKernelChart,
}

impl DuchonKernel {
    /// `power` is the spectral power `s`. The polynomials of `order` are free.
    pub(crate) fn new(
        centers: ArrayView2<'_, f64>,
        length_scale: Option<f64>,
        power: f64,
        order: DuchonNullspaceOrder,
        aniso_log_scales: Option<&[f64]>,
    ) -> Result<Self, BasisError> {
        let dim = centers.ncols();
        let p_order = duchon_p_from_nullspace_order(order);
        validate_duchon_kernel_orders(length_scale, p_order, power, dim)?;
        if let Some(scales) = aniso_log_scales
            && scales.len() != dim
        {
            crate::bail_dim_basis!(
                "a Duchon spline of {dim} covariates has one log scale for each, got {}",
                scales.len()
            );
        }
        let radial = match length_scale {
            None => RadialKernel::Power(PolyharmonicBlockCoeff::new(
                pure_duchon_block_order(p_order, power),
                dim,
            )),
            Some(length_scale) => {
                let s_order = duchon_hybrid_s_order(power)?;
                RadialKernel::Blended(BlendedKernel::new(length_scale, p_order, s_order, dim)?)
            }
        };
        let mut kernel = Self {
            centers: Arc::new(centers.to_owned()),
            order,
            power,
            radial,
            axis_scales: aniso_log_scales.map(aniso_axis_scales),
            chart: DesignKernelChart::IDENTITY,
        };
        let mut farthest = 0.0_f64;
        let mut pair = None;
        for i in 0..centers.nrows() {
            for j in (i + 1)..centers.nrows() {
                let r = euclidean_distance_rows(centers, i, centers, j);
                if r > farthest {
                    farthest = r;
                    pair = Some((i, j));
                }
            }
        }
        if let Some((i, j)) = pair {
            // A kernel without a value there has none in the design either, which refuses it.
            let value = kernel.radial.value(kernel.distance(centers.row(i), centers.row(j)));
            if let Ok(value) = value
                && value.is_finite()
                && value != 0.0
            {
                kernel.chart =
                    DesignKernelChart { scale: 1.0 / value.abs(), reference_pair: pair };
            }
        }
        Ok(kernel)
    }

    /// The kernel of `spec`, whose length scale and axis scales are searched for.
    pub(crate) fn in_search(
        centers: ArrayView2<'_, f64>,
        spec: &DuchonBasisSpec,
    ) -> Result<(Self, BlendedKernel), BasisError> {
        let kernel = Self::new(
            centers,
            spec.hybrid_length_scale()?,
            spec.power,
            spec.nullspace_order,
            spec.aniso_log_scales.as_deref(),
        )?;
        match &kernel.radial {
            RadialKernel::Blended(blended) => {
                let blended = blended.clone();
                Ok((kernel, blended))
            }
            RadialKernel::Power(_) => crate::bail_invalid_basis!(
                "a Duchon spline has derivatives by its length scale only if it has one"
            ),
        }
    }

    /// `2(p + s) − d`, the power of the distance near a center.
    pub(crate) fn exponent(&self) -> f64 {
        let order = duchon_p_from_nullspace_order(self.order) as f64;
        2.0 * (order + self.power) - self.centers.ncols() as f64
    }

    /// `‖E(x − c)‖`.
    pub(crate) fn distance(&self, x: ArrayView1<'_, f64>, center: ArrayView1<'_, f64>) -> f64 {
        let axes = 0..self.centers.ncols();
        match &self.axis_scales {
            Some(scales) => {
                stable_euclidean_norm(axes.map(|axis| scales[axis] * (x[axis] - center[axis])))
            }
            None => stable_euclidean_norm(axes.map(|axis| x[axis] - center[axis])),
        }
    }

    /// The part of every axis in the squared distance of two centers.
    pub(crate) fn squared_steps(&self, i: usize, j: usize) -> Vec<f64> {
        (0..self.centers.ncols())
            .map(|axis| {
                let scale = self.axis_scales.as_ref().map_or(1.0, |scales| scales[axis]);
                let step = scale * (self.centers[[i, axis]] - self.centers[[j, axis]]);
                step * step
            })
            .collect()
    }

    /// `α·φ` between two points.
    pub(crate) fn value(
        &self,
        x: ArrayView1<'_, f64>,
        center: ArrayView1<'_, f64>,
    ) -> Result<f64, BasisError> {
        Ok(self.radial.value(self.distance(x, center))? * self.chart.scale)
    }

    /// `φ`, `φ'` and `φ''` at the distance `r`, without `α`.
    pub(crate) fn derivatives(&self, r: f64) -> Result<[f64; 3], BasisError> {
        match &self.radial {
            RadialKernel::Power(kernel) => kernel.derivatives(r),
            RadialKernel::Blended(kernel) => {
                let jets = kernel.jets(r)?;
                Ok([jets.phi, jets.phi_r, jets.phi_rr])
            }
        }
    }

    /// The free polynomials at `points`, around the mean of the centers.
    pub(crate) fn polynomials(&self, points: ArrayView2<'_, f64>) -> Array2<f64> {
        polynomial_block_from_order(from_mean_of(self.centers.view(), points).view(), self.order)
    }

    /// `φ` between the centers, without `α`.
    pub(crate) fn between_centers(&self) -> Result<Array2<f64>, BasisError> {
        self.fill_between_centers(|r| self.radial.value(r))
    }

    /// `φ` between the centers without the polynomials that the side conditions take out
    /// ([`BlendedKernel::reduced_value`]). A power of the distance has none.
    pub(crate) fn between_centers_reduced(&self) -> Result<Array2<f64>, BasisError> {
        self.fill_between_centers(|r| match &self.radial {
            RadialKernel::Power(kernel) => Ok(kernel.eval(r)),
            RadialKernel::Blended(kernel) => kernel.reduced_value(r),
        })
    }

    fn fill_between_centers(
        &self,
        value: impl Fn(f64) -> Result<f64, BasisError> + Sync,
    ) -> Result<Array2<f64>, BasisError> {
        let count = self.centers.nrows();
        let mut matrix = Array2::<f64>::zeros((count, count));
        fill_symmetric_from_row_kernel(&mut matrix, |i, j| {
            value(self.distance(self.centers.row(i), self.centers.row(j)))
        })?;
        Ok(matrix)
    }

    /// The columns `[α·K·Z | P]` at the rows of `data`.
    pub(crate) fn design(
        &self,
        data: ArrayView2<'_, f64>,
        z: &Array2<f64>,
    ) -> Result<Array2<f64>, BasisError> {
        /// How many rows share one product with `z`.
        const ROW_BLOCK: usize = 1024;
        let columns = z.ncols();
        let polynomials = self.polynomials(data);
        let mut design = Array2::<f64>::zeros((data.nrows(), columns + polynomials.ncols()));
        design.slice_mut(s![.., columns..]).assign(&polynomials);
        let interpolation = self.interpolation(data);
        design
            .slice_mut(s![.., ..columns])
            .axis_chunks_iter_mut(Axis(0), ROW_BLOCK)
            .into_par_iter()
            .zip(data.axis_chunks_iter(Axis(0), ROW_BLOCK).into_par_iter())
            .try_for_each(|(mut block, points)| {
                let mut kernel = Array2::<f64>::zeros((points.nrows(), self.centers.nrows()));
                for (point, mut row) in points.rows().into_iter().zip(kernel.rows_mut()) {
                    for (r, center) in row.iter_mut().zip(self.centers.rows()) {
                        *r = self.distance(point, center);
                    }
                    self.evaluate_row(row, interpolation.as_ref())?;
                }
                // The blocks keep the threads busy, so each product stays on its own.
                let mut product = Array2::<f64>::zeros(block.raw_dim());
                gam_linalg::faer_ndarray::with_nested_parallel(|| {
                    gam_linalg::faer_ndarray::fast_ab_into(&kernel, z, &mut product)
                });
                block.assign(&product);
                Ok::<(), BasisError>(())
            })?;
        Ok(design)
    }

    /// The slopes of the columns `[α·K·Z | P]` at `points`, a row for each point and axis, or `None`
    /// for a kernel that has no slope at its center.
    pub(crate) fn slopes(
        &self,
        points: ArrayView2<'_, f64>,
        z: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, BasisError> {
        if self.exponent() <= 1.0 {
            return Ok(None);
        }
        let dim = points.ncols();
        let mut kernel = Array2::<f64>::zeros((points.nrows() * dim, self.centers.nrows()));
        let gradients = kernel.axis_chunks_iter_mut(Axis(0), dim);
        for (point, mut gradients) in points.rows().into_iter().zip(gradients) {
            let columns = gradients.columns_mut().into_iter();
            for (center, mut gradient) in self.centers.rows().into_iter().zip(columns) {
                let r = self.distance(point, center);
                if r == 0.0 {
                    continue;
                }
                let [_, slope, _] = self.derivatives(r)?;
                for (axis, partial) in gradient.iter_mut().enumerate() {
                    let scale = self.axis_scales.as_ref().map_or(1.0, |scales| scales[axis]);
                    let step = scale * scale * (point[axis] - center[axis]);
                    *partial = slope / r * self.chart.scale * step;
                }
            }
        }
        let exponents = monomial_exponents(dim, duchon_p_from_nullspace_order(self.order) - 1);
        let points = from_mean_of(self.centers.view(), points);
        let mut slopes = Array2::<f64>::zeros((kernel.nrows(), z.ncols() + exponents.len()));
        slopes.slice_mut(s![.., ..z.ncols()]).assign(&fast_ab(&kernel, z));
        for ((row, column), slope) in slopes.slice_mut(s![.., z.ncols()..]).indexed_iter_mut() {
            let (point, axis) = (points.row(row / dim), row % dim);
            *slope = fixed_duchon::monomial_partial(&exponents[column], point, &[axis]);
        }
        Ok(Some(slopes))
    }

    /// The kernel interpolated in the distance, for a sum of partial fractions at so many pairs that
    /// this is the cheaper way. The integral reads a table of its own.
    fn interpolation(
        &self,
        data: ArrayView2<'_, f64>,
    ) -> Option<(RadialScalarKind, radial_profile::RadialProfile)> {
        let RadialKernel::Blended(kernel) = &self.radial else {
            return None;
        };
        if kernel.integral.is_some() {
            return None;
        }
        let kind = RadialScalarKind::Duchon(kernel.clone());
        let (rows, centers) = (data.nrows(), self.centers.nrows());
        let pairs = rows.saturating_mul(centers);
        let profile = radial_profile::RadialProfile::for_sweep(&kind, pairs, || {
            radial_profile::par_radius_range(rows, centers, |i, j| {
                self.distance(data.row(i), self.centers.row(j))
            })
        })?;
        Some((kind, profile))
    }

    /// The distances of a row from all centers become its values `α·φ`.
    fn evaluate_row(
        &self,
        mut row: ArrayViewMut1<'_, f64>,
        interpolation: Option<&(RadialScalarKind, radial_profile::RadialProfile)>,
    ) -> Result<(), BasisError> {
        match (&self.radial, interpolation) {
            (RadialKernel::Power(kernel), _) => row.mapv_inplace(|r| kernel.eval(r)),
            (RadialKernel::Blended(_), Some((kind, profile))) => {
                for r in &mut row {
                    *r = profile.eval_or_exact(kind, *r)?.0;
                }
            }
            (RadialKernel::Blended(kernel), None) => kernel.evaluate_row(&mut row)?,
        }
        row *= self.chart.scale;
        Ok(())
    }

    /// The rotation `V` of the columns `K·Z` whose Gram matrix over the rows is `gram`
    /// ([`thin_plate_radial_reparam_data_metric`], #1355), or `None` where it keeps no column.
    ///
    /// Without it the penalty's spectrum falls smoothly to zero, and REML takes too many or too few
    /// degrees of freedom: 30 of 49 for a single bump in two dimensions, or a straight line.
    pub(crate) fn rotation(
        &self,
        z: &Array2<f64>,
        gram: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, BasisError> {
        let (v, _) = thin_plate_radial_reparam_data_metric(&self.bending_penalty(z)?, gram)?;
        Ok((v.ncols() > 0).then_some(v))
    }
}

#[cfg(test)]
mod slope_tests {
    use super::*;

    /// The penalties on the slopes are of the function that the design has: the powers are around
    /// the mean of the centers, and an axis with a scale of its own is measured with it.
    #[test]
    fn slopes_are_the_derivatives_of_the_design() {
        let scattered = |rows: usize, phase: f64| {
            Array2::from_shape_fn((rows, 2), |(row, axis)| {
                5.0 + ((2 * row + axis) as f64 * 2.317 + phase).sin()
            })
        };
        let (centers, points) = (scattered(14, 0.0), scattered(9, 1.0));
        for order in [DuchonNullspaceOrder::Linear, DuchonNullspaceOrder::Degree(2)] {
            for scales in [None, Some(&[0.4, -0.4][..])] {
                let kernel =
                    DuchonKernel::new(centers.view(), None, 0.5, order, scales).expect("a kernel");
                let z = duchon_kernel_constraint_nullspace(centers.view(), order).expect("Z");
                let slopes = kernel.slopes(points.view(), &z).expect("slopes").expect("smooth");
                let step = 1e-5;
                for axis in 0..2 {
                    let beside = |step: f64| {
                        let mut points = points.clone();
                        points.column_mut(axis).mapv_inplace(|x| x + step);
                        kernel.design(points.view(), &z).expect("a design")
                    };
                    let expected = (beside(step) - beside(-step)) / (2.0 * step);
                    let slopes = slopes.slice(s![axis..; 2, ..]);
                    let largest = expected.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
                    for (slope, expected) in slopes.iter().zip(&expected) {
                        assert!(
                            (slope - expected).abs() < 1e-7 * largest,
                            "{order:?}, axis {axis}, {scales:?}: {slope:e} is not {expected:e}"
                        );
                    }
                }
            }
        }
    }

    /// `r` has none at 0, and a slope of `r³` at a center is 0 and not `0/0`.
    #[test]
    fn a_kernel_with_a_kink_has_no_slopes() {
        let grid = Array2::from_shape_fn((8, 3), |(i, axis)| (i >> axis & 1) as f64);
        for (order, power, smooth) in [
            (DuchonNullspaceOrder::Zero, 1.0, false),
            (DuchonNullspaceOrder::Linear, 1.0, true),
        ] {
            let kernel =
                DuchonKernel::new(grid.view(), None, power, order, None).expect("a kernel");
            let z = duchon_kernel_constraint_nullspace(grid.view(), order).expect("Z");
            let slopes = kernel.slopes(grid.view(), &z).expect("no error");
            assert_eq!(slopes.is_some(), smooth);
            assert!(slopes.iter().flatten().all(|slope| slope.is_finite()));
        }
    }
}
