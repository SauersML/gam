use ndarray::{Array1, Array2, ArrayView1};

use crate::manifold::{GeometryResult, RiemannianManifold, check_len, identity, wrap_angle};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TorusManifold {
    dim: usize,
}

impl TorusManifold {
    pub const fn new(dim: usize) -> Self {
        Self { dim }
    }
}

impl RiemannianManifold for TorusManifold {
    fn dim(&self) -> usize {
        self.dim
    }

    fn tangent_basis(&self, point: ArrayView1<'_, f64>) -> GeometryResult<Array2<f64>> {
        check_len("Torus point", point.len(), self.dim)?;
        Ok(identity(self.dim))
    }

    fn exp_map(
        &self,
        point: ArrayView1<'_, f64>,
        tangent_vec: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        check_len("Torus point", point.len(), self.dim)?;
        check_len("Torus tangent", tangent_vec.len(), self.dim)?;
        let mut out = Array1::<f64>::zeros(self.dim);
        for i in 0..self.dim {
            out[i] = wrap_angle(point[i] + tangent_vec[i]);
        }
        Ok(out)
    }

    fn log_map(
        &self,
        p_from: ArrayView1<'_, f64>,
        p_to: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        check_len("Torus source", p_from.len(), self.dim)?;
        check_len("Torus target", p_to.len(), self.dim)?;
        let mut out = Array1::<f64>::zeros(self.dim);
        for i in 0..self.dim {
            out[i] = wrap_angle(p_to[i] - p_from[i]);
        }
        Ok(out)
    }

    fn metric_tensor(&self, point: ArrayView1<'_, f64>) -> GeometryResult<Array2<f64>> {
        check_len("Torus metric point", point.len(), self.dim)?;
        Ok(identity(self.dim))
    }

    /// Flat product metric: `G·v = v`.
    fn metric_product(
        &self,
        point: ArrayView1<'_, f64>,
        tangent: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        check_len("Torus metric point", point.len(), self.dim)?;
        check_len("Torus metric tangent", tangent.len(), self.dim)?;
        Ok(tangent.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::TorusManifold;
    use crate::manifold::RiemannianManifold;
    use ndarray::array;

    #[test]
    fn an_angle_past_pi_comes_back_from_the_other_side() {
        let torus = TorusManifold::new(2);
        let p = array![3.0_f64, 0.2];
        let v = array![0.5_f64, -0.1];
        let q = torus.exp_map(p.view(), v.view()).unwrap();
        let back = torus.log_map(p.view(), q.view()).unwrap();
        for (axis, expected) in [3.5 - 2.0 * std::f64::consts::PI, 0.1].into_iter().enumerate() {
            assert!((q[axis] - expected).abs() < 1e-12, "{q}");
            assert!((back[axis] - v[axis]).abs() < 1e-12, "{back}");
        }
    }
}
