use ndarray::{Array1, Array2, ArrayView1};

use crate::manifold::{GeometryResult, RiemannianManifold, check_len, identity, wrap_angle};

/// A space without curvature: `ℝᵈ`, or the torus, whose coordinates are angles. The circle is the
/// torus of dimension one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlatManifold {
    dim: usize,
    angles: bool,
}

impl FlatManifold {
    pub const fn euclidean(dim: usize) -> Self {
        Self { dim, angles: false }
    }

    pub const fn torus(dim: usize) -> Self {
        Self { dim, angles: true }
    }

    fn wrapped(&self, coordinates: Array1<f64>) -> Array1<f64> {
        if self.angles { coordinates.mapv_into(wrap_angle) } else { coordinates }
    }
}

impl RiemannianManifold for FlatManifold {
    fn dim(&self) -> usize {
        self.dim
    }

    fn tangent_basis(&self, point: ArrayView1<'_, f64>) -> GeometryResult<Array2<f64>> {
        check_len("flat manifold point", point.len(), self.dim)?;
        Ok(identity(self.dim))
    }

    fn exp_map(
        &self,
        point: ArrayView1<'_, f64>,
        tangent_vec: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        check_len("flat manifold point", point.len(), self.dim)?;
        check_len("flat manifold tangent", tangent_vec.len(), self.dim)?;
        Ok(self.wrapped(&point + &tangent_vec))
    }

    fn log_map(
        &self,
        p_from: ArrayView1<'_, f64>,
        p_to: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        check_len("flat manifold source", p_from.len(), self.dim)?;
        check_len("flat manifold target", p_to.len(), self.dim)?;
        Ok(self.wrapped(&p_to - &p_from))
    }

    fn metric_tensor(&self, point: ArrayView1<'_, f64>) -> GeometryResult<Array2<f64>> {
        self.tangent_basis(point)
    }

    /// The metric is the identity: `G·v = v`.
    fn metric_product(
        &self,
        point: ArrayView1<'_, f64>,
        tangent: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        self.project_tangent(point, tangent)
    }
}

#[cfg(test)]
mod tests {
    use super::FlatManifold;
    use crate::manifold::RiemannianManifold;
    use ndarray::array;

    #[test]
    fn an_angle_past_pi_comes_back_from_the_other_side() {
        let torus = FlatManifold::torus(2);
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
