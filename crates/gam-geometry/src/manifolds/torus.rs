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

    /// Flat product metric: the Riemannian gradient is the ambient gradient (the
    /// per-angle tangent lines fill the whole ambient space).
    fn riemannian_gradient(
        &self,
        point: ArrayView1<'_, f64>,
        euclidean_grad: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        self.project_tangent(point, euclidean_grad)
    }
}

#[cfg(test)]
mod tests {
    use super::TorusManifold;
    use crate::manifold::RiemannianManifold;
    use ndarray::array;

    // ── exp_map ───────────────────────────────────────────────────────────────

    #[test]
    fn exp_map_adds_tangent_to_point() {
        let m = TorusManifold::new(2);
        let p = array![0.1_f64, 0.2];
        let v = array![0.05_f64, -0.1];
        let q = m.exp_map(p.view(), v.view()).unwrap();
        assert!((q[0] - 0.15).abs() < 1e-12, "q[0]={}", q[0]);
        assert!((q[1] - 0.1).abs() < 1e-12, "q[1]={}", q[1]);
    }

    #[test]
    fn exp_map_wraps_angle_past_pi() {
        let m = TorusManifold::new(1);
        let p = array![3.0_f64];
        let v = array![0.5_f64];
        let q = m.exp_map(p.view(), v.view()).unwrap();
        // 3.5 > π, should wrap to 3.5 - 2π ≈ -2.783
        let expected = 3.5 - 2.0 * std::f64::consts::PI;
        assert!((q[0] - expected).abs() < 1e-12, "q[0]={}", q[0]);
    }

    #[test]
    fn exp_map_dimension_mismatch_is_error() {
        let m = TorusManifold::new(3);
        let p = array![0.1_f64, 0.2]; // wrong length
        let v = array![0.0_f64, 0.0, 0.0];
        assert!(m.exp_map(p.view(), v.view()).is_err());
    }

    // ── log_map ───────────────────────────────────────────────────────────────

    #[test]
    fn log_map_computes_wrapped_difference() {
        let m = TorusManifold::new(2);
        let p = array![0.1_f64, 0.5];
        let q = array![0.4_f64, 0.2];
        let v = m.log_map(p.view(), q.view()).unwrap();
        assert!((v[0] - 0.3).abs() < 1e-12, "v[0]={}", v[0]);
        assert!((v[1] - (-0.3)).abs() < 1e-12, "v[1]={}", v[1]);
    }

    #[test]
    fn exp_log_round_trip() {
        let m = TorusManifold::new(2);
        let p = array![0.2_f64, -0.5];
        let q = array![0.8_f64, 0.3];
        let v = m.log_map(p.view(), q.view()).unwrap();
        let recovered = m.exp_map(p.view(), v.view()).unwrap();
        assert!((recovered[0] - q[0]).abs() < 1e-12, "dim0={}", recovered[0]);
        assert!((recovered[1] - q[1]).abs() < 1e-12, "dim1={}", recovered[1]);
    }
}
