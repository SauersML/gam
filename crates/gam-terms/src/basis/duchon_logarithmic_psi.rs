// Included in implicit_psi_derivative.rs: these jets share its coefficient and
// row projections. A logarithmic Riesz representative is not homogeneous.
// Write D = K_u - r K_r - delta K. Each logarithmic block contributes
// -a_m c_m r^(2m-d), so D is a polynomial and is itself homogeneous.
// Consequently the missing raw-axis jets are
//   K_a: D/d,
//   K_ab: (D_a + D_b)/d.
// The latter identity also accounts for the mixed global/radial derivatives;
// substituting an isotropic second derivative on every axis would be wrong.
#[derive(Debug, Clone)]
struct DuchonLogarithmicPsiCorrection {
    data: Arc<Array2<f64>>,
    centers: Arc<Array2<f64>>,
    metric: Vec<f64>,
    coefficients: Vec<(usize, f64)>,
}

impl DuchonLogarithmicPsiCorrection {
    fn new(
        data: ArrayView2<'_, f64>,
        centers: ArrayView2<'_, f64>,
        eta: &[f64],
        kind: &RadialScalarKind,
    ) -> Option<Arc<Self>> {
        let coefficients = Self::coefficients(kind)?;
        Some(Arc::new(Self {
            data: Arc::new(data.to_owned()),
            centers: Arc::new(centers.to_owned()),
            metric: centered_aniso_metric_weights(eta),
            coefficients,
        }))
    }

    fn coefficients(kind: &RadialScalarKind) -> Option<Vec<(usize, f64)>> {
        let RadialScalarKind::Duchon { dim, coeffs, .. } = kind else {
            return None;
        };
        if !dim.is_multiple_of(2) {
            return None;
        }
        let coefficients: Vec<_> = coeffs
            .a
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(m, a)| **a != 0.0 && 2 * *m >= *dim)
            .filter_map(|(m, a)| {
                let degree = m - dim / 2;
                let (_, log_coefficient) = duchon_polyharmonic_block_taylor_r2j(m, *dim, degree);
                (log_coefficient != 0.0).then_some((degree, -a * log_coefficient))
            })
            .collect();
        if coefficients.is_empty() {
            return None;
        }
        Some(coefficients)
    }

    fn radial(&self, r2: f64) -> (f64, f64) {
        Self::evaluate(&self.coefficients, r2)
    }

    fn evaluate(coefficients: &[(usize, f64)], r2: f64) -> (f64, f64) {
        let mut value = CompensatedSum::default();
        let mut radial = CompensatedSum::default();
        for &(degree, coefficient) in coefficients {
            value.add(coefficient * r2.powi(degree as i32));
            if degree > 0 {
                radial.add(2.0 * degree as f64 * coefficient * r2.powi(degree as i32 - 1));
            }
        }
        (value.value(), radial.value())
    }
}

impl ImplicitDesignPsiDerivative {
    /// Adds the missing jets, of a first derivative for the centers and of a second one for the
    /// columns.
    fn add_logarithmic_correction(
        &self,
        derivative: PsiDerivative,
        rows: std::ops::Range<usize>,
        matrix: &mut Array2<f64>,
    ) {
        let Some(correction) = self.logarithmic_correction.as_ref() else {
            return;
        };
        let mut raw = Array2::<f64>::zeros((rows.len(), self.centers));
        let mut components = vec![0.0; self.n_axes()];
        for (local, row) in rows.enumerate() {
            for center in 0..self.centers {
                for (axis, component) in components.iter_mut().enumerate() {
                    let displacement =
                        correction.data[[row, axis]] - correction.centers[[center, axis]];
                    *component = correction.metric[axis] * displacement * displacement;
                }
                let r2 = components.iter().sum::<f64>();
                // The existing marked collision carrier already emits the exact
                // first and second jets there. Correct every non-collision pair.
                if r2 == 0.0 {
                    continue;
                }
                let (value, radial) = correction.radial(r2);
                let scalar = match derivative {
                    PsiDerivative::First(_) => value,
                    PsiDerivative::Second(a, b) => {
                        radial * (components[a] + components[b])
                            + value * (self.share[a] + self.share[b])
                    }
                };
                raw[[local, center]] = self.amplitude * scalar / self.n_axes() as f64;
            }
        }
        *matrix += &match derivative {
            PsiDerivative::First(_) => raw,
            PsiDerivative::Second(..) => self.to_columns(raw),
        };
    }

    fn logarithmic_transpose(
        &self,
        derivative: PsiDerivative,
        v: &ArrayView1<f64>,
    ) -> Result<Array1<f64>, BasisError> {
        assert_eq!(v.len(), self.rows);
        let is_first = matches!(derivative, PsiDerivative::First(_));
        let mut result = Array1::zeros(if is_first { self.centers } else { self.p_out() });
        for start in (0..self.rows).step_by(PRODUCT_ROWS) {
            let end = (start + PRODUCT_ROWS).min(self.rows);
            let chunk = self.corrected_rows(derivative, start..end)?;
            result += &chunk.t().dot(&v.slice(s![start..end]));
        }
        Ok(if is_first { self.row_to_columns(result) } else { result })
    }

    fn logarithmic_forward(
        &self,
        derivative: PsiDerivative,
        u: &ArrayView1<f64>,
    ) -> Result<Array1<f64>, BasisError> {
        let u = match derivative {
            PsiDerivative::First(_) => self.to_centers(u),
            PsiDerivative::Second(..) => u.to_owned(),
        };
        let mut result = Array1::<f64>::zeros(self.rows);
        for start in (0..self.rows).step_by(PRODUCT_ROWS) {
            let end = (start + PRODUCT_ROWS).min(self.rows);
            let chunk = self.corrected_rows(derivative, start..end)?;
            result.slice_mut(s![start..end]).assign(&chunk.dot(&u));
        }
        Ok(result)
    }
}
