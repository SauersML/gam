//! The monotone link-wiggle basis shared by every GAMLSS family that carries
//! a `linkwiggle(...)` block: `q(q0) = q0 + B(q0)·β`, with `B` the monotone
//! wiggle basis on the family's knots.
//!
//! A family declares only where its knots and degree live; the basis and the
//! derivatives of `q` are provided here once.

use super::*;

pub(crate) trait MonotoneWiggleFamily {
    /// Knot vector of the monotone wiggle basis.
    fn wiggle_knots(&self) -> &Array1<f64>;

    /// Spline degree of the monotone wiggle basis.
    fn wiggle_degree(&self) -> usize;

    fn wiggle_basiswith_options(
        &self,
        q0: ArrayView1<'_, f64>,
        options: BasisOptions,
    ) -> Result<Array2<f64>, String> {
        monotone_wiggle_basis_with_derivative_order(
            q0,
            self.wiggle_knots(),
            self.wiggle_degree(),
            options.derivative_order,
        )
    }

    fn wiggle_design(&self, q0: ArrayView1<'_, f64>) -> Result<Array2<f64>, String> {
        self.wiggle_basiswith_options(q0, BasisOptions::value())
    }

    /// The warp's block at `q0`: its columns are the basis there, on no offset, where `spec` keeps
    /// them at the index the fit started from.
    fn warp_geometry(
        &self,
        spec: &ParameterBlockSpec,
        q0: ArrayView1<'_, f64>,
    ) -> Result<(DesignMatrix, Array1<f64>), String> {
        let design = self.wiggle_design(q0)?;
        let (got, expected) = (design.dim(), (spec.design.nrows(), spec.design.ncols()));
        if got != expected {
            return Err(GamlssError::DimensionMismatch {
                reason: format!("the warp's design is {got:?}, its block expects {expected:?}"),
            }
            .into());
        }
        Ok((DesignMatrix::from(design), Array1::zeros(got.0)))
    }

    /// The bases `B, B′, …` through derivative `channels − 1`, and at every row
    /// the derivatives of `q` in `q0` of orders one to `channels`, zero past them.
    fn wiggle_taylor(
        &self,
        q0: ArrayView1<'_, f64>,
        beta_link_wiggle: ArrayView1<'_, f64>,
        channels: usize,
    ) -> Result<(Vec<Arc<Array2<f64>>>, Vec<[f64; 4]>), String> {
        let mut basis = vec![Arc::new(self.wiggle_design(q0)?)];
        let mut warp = vec![[1.0, 0.0, 0.0, 0.0]; q0.len()];
        for order in 1..=channels {
            let options = BasisOptions {
                derivative_order: order,
                ..BasisOptions::value()
            };
            let derivative = self.wiggle_basiswith_options(q0, options)?;
            wiggle_contraction_columns_match("basis", derivative.ncols(), beta_link_wiggle.len())?;
            for (warp, along) in warp.iter_mut().zip(derivative.dot(&beta_link_wiggle)) {
                warp[order - 1] += along;
            }
            if order < channels {
                basis.push(Arc::new(derivative));
            }
        }
        Ok((basis, warp))
    }

    /// `dq/dq0 = 1 + B'(q0)·β`.
    fn wiggle_dq_dq0(
        &self,
        q0: ArrayView1<'_, f64>,
        beta_link_wiggle: ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, String> {
        let d1 = self.wiggle_basiswith_options(q0, BasisOptions::first_derivative())?;
        wiggle_contraction_columns_match("derivative", d1.ncols(), beta_link_wiggle.len())?;
        Ok(d1.dot(&beta_link_wiggle) + 1.0)
    }
}

/// The wiggle coefficient vector must have one entry per basis column.
fn wiggle_contraction_columns_match(
    which: &str,
    basis_columns: usize,
    coefficients: usize,
) -> Result<(), String> {
    if basis_columns == coefficients {
        return Ok(());
    }
    Err(GamlssError::DimensionMismatch {
        reason: format!(
            "wiggle {which}/beta mismatch: basis has {basis_columns} columns but \
             beta_link_wiggle has {coefficients} coefficients"
        ),
    }
    .into())
}
