//! The coefficients of a closed-form Gaussian REML fit in modes that make its penalty diagonal, and
//! from there the curvature of the criterion and the reverse mode of every such fit.
//!
//! With `P = Σ_k P_k`, `P_k = λ_kS_k`, and a column of `β` for each response, the coefficients are
//!
//! ```text
//!   β = β₀ + Mγ,   K = Mᵀ(XᵀWX + P)M,   γ = K⁻¹·MᵀXᵀW(Y − Xβ₀),
//! ```
//!
//! with `MᵀPM` diagonal and `MᵀPβ₀ = 0`. `β₀` is zero unless constraints hold coefficients. The modes
//! are the eigenvectors of the penalties for several blocks, the pencil `(XᵀWX, S)` for one penalty,
//! where `K` is diagonal as well, and its image in the face of the constraints that bind.
//!
//! The deviance `q_o = ‖y_o − Xβ_o‖²_W + β_oᵀPβ_o` is least at `β_o`, so an input moves it only
//! through its own place in it. All other outputs follow from two rules, with `R = MK⁻¹Mᵀ`:
//!
//! ```text
//!   dβ = R(d(XᵀWY) − d(XᵀWX + P)·β),   dR = −R·d(XᵀWX + P)·R.
//! ```

use super::*;
use std::ops::Range;

/// The coefficients a penalty acts on, and its modes.
pub(crate) struct PenaltyBlock {
    pub(crate) coefficients: Range<usize>,
    pub(crate) modes: Range<usize>,
}

pub(crate) struct ModalFit {
    pub(crate) blocks: Vec<PenaltyBlock>,
    /// `M`, a column for each mode.
    pub(crate) modes: Array2<f64>,
    /// `K⁻¹`.
    pub(crate) inverse: Array2<f64>,
    /// The diagonal of `MᵀPM`.
    pub(crate) penalty: Array1<f64>,
    /// `γ`, a column for each response.
    pub(crate) modal: Array2<f64>,
    /// `β_oᵀP_kβ_o`, a row for each penalty and a column for each response.
    pub(crate) energies: Array2<f64>,
    /// `q_o`.
    pub(crate) deviances: Array1<f64>,
    pub(crate) nu: f64,
}

/// The inputs of a fit and what it made of them.
pub(crate) struct FittedData<'a> {
    pub(crate) design: ArrayView2<'a, f64>,
    pub(crate) weights: ArrayView1<'a, f64>,
    pub(crate) coefficients: ArrayView2<'a, f64>,
    pub(crate) residual: ArrayView2<'a, f64>,
    pub(crate) strengths: ArrayView1<'a, f64>,
}

/// The derivative of a loss by each output of a fit.
pub(crate) struct OutputCotangents<'a> {
    pub(crate) coefficients: Option<ArrayView2<'a, f64>>,
    pub(crate) fitted: Option<ArrayView2<'a, f64>>,
    pub(crate) log_strengths: Array1<f64>,
    pub(crate) reml_score: f64,
    pub(crate) edf: Array1<f64>,
}

/// The derivative of the loss by each input. A row of weight zero has none by its weight: it isn't
/// in the likelihood, and bringing it in would change the likelihood's dimension.
pub(crate) struct InputCotangents {
    pub(crate) design: Array2<f64>,
    pub(crate) response: Array2<f64>,
    pub(crate) weights: Array1<f64>,
    /// By each `S_k`.
    pub(crate) penalties: Vec<Array2<f64>>,
}

impl ModalFit {
    /// The fit of one penalty, in the pencil of its design and its penalty. `projected` is `MᵀXᵀWY`
    /// for the modes the design sees.
    pub(crate) fn of_pencil(
        pencil: &GaussianRemlPencil,
        lambda: f64,
        projected: &Array2<f64>,
        deviances: Array1<f64>,
        nu: f64,
    ) -> Self {
        let (p, seen) = pencil.coefficient_basis.dim();
        let count = seen + pencil.data_null_basis.ncols();
        let mut modes = Array2::<f64>::zeros((p, count));
        modes.slice_mut(s![.., ..seen]).assign(&pencil.coefficient_basis);
        modes.slice_mut(s![.., seen..]).assign(&pencil.data_null_basis);
        // The penalty is one in the modes the design doesn't see, and holds them at zero.
        let spectrum = PenaltyRangeSpectrum::of(pencil);
        let penalty = Array1::from_shape_fn(count, |mode| {
            lambda * if mode < seen { spectrum.get(mode) } else { 1.0 }
        });
        let inverse = Array1::from_shape_fn(count, |mode| {
            (penalty[mode] + if mode < seen { 1.0 } else { 0.0 }).recip()
        });
        let mut modal = Array2::<f64>::zeros((count, projected.ncols()));
        modal
            .slice_mut(s![..seen, ..])
            .assign(&(projected * &inverse.slice(s![..seen]).insert_axis(Axis(1))));
        let blocks = vec![PenaltyBlock { coefficients: 0..p, modes: 0..count }];
        Self {
            energies: Self::energies(&blocks, &penalty, &modal),
            blocks,
            modes,
            inverse: Array2::from_diag(&inverse),
            penalty,
            modal,
            deviances,
            nu,
        }
    }

    /// `γ_oᵀ(MᵀP_kM)γ_o`.
    pub(crate) fn energies(
        blocks: &[PenaltyBlock],
        penalty: &Array1<f64>,
        modal: &Array2<f64>,
    ) -> Array2<f64> {
        let products = modal * modal * &penalty.view().insert_axis(Axis(1));
        Self::block_totals(blocks, &products)
    }

    /// The sum of the rows of each block.
    fn block_totals(blocks: &[PenaltyBlock], values: &Array2<f64>) -> Array2<f64> {
        let mut totals = Array2::<f64>::zeros((blocks.len(), values.ncols()));
        for (block, mut total) in blocks.iter().zip(totals.rows_mut()) {
            total.assign(&values.slice(s![block.modes.clone(), ..]).sum_axis(Axis(0)));
        }
        totals
    }

    /// The sum of `entry(row, column)` over the modes of one block and those of another.
    fn block_sums(&self, entry: impl Fn(usize, usize) -> f64) -> Array2<f64> {
        let count = self.blocks.len();
        Array2::from_shape_fn((count, count), |(k, j)| {
            let mut sum = 0.0;
            for row in self.blocks[k].modes.clone() {
                for column in self.blocks[j].modes.clone() {
                    sum += entry(row, column);
                }
            }
            sum
        })
    }

    /// `values`, one for each block, at every mode of the block.
    fn at_modes(&self, values: &Array1<f64>) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(self.penalty.len());
        for (block, &value) in self.blocks.iter().zip(values) {
            out.slice_mut(s![block.modes.clone()]).fill(value);
        }
        out
    }

    /// `ν/q_o`, one over the variance of each response.
    pub(crate) fn precisions(&self) -> Array1<f64> {
        self.deviances.mapv(|deviance| self.nu / deviance)
    }

    /// `R = MK⁻¹Mᵀ`.
    pub(crate) fn response_kernel(&self) -> Array2<f64> {
        self.modes.dot(&self.inverse).dot(&self.modes.t())
    }

    /// `tr(RP_k)`.
    pub(crate) fn traces(&self) -> Array1<f64> {
        let each = &self.inverse.diag() * &self.penalty;
        self.blocks.iter().map(|block| each.slice(s![block.modes.clone()]).sum()).collect()
    }

    /// `tr(RP_kRP_j)`.
    fn trace_pairs(&self) -> Array2<f64> {
        self.block_sums(|row, column| {
            self.inverse[[row, column]]
                * self.inverse[[column, row]]
                * self.penalty[row]
                * self.penalty[column]
        })
    }

    /// `∂²V/∂ρ_k∂ρ_j` of the criterion at `ρ = log λ`, and the sum of the magnitudes of its terms.
    pub(crate) fn hessian(&self) -> (Array2<f64>, Array2<f64>) {
        let responses = self.deviances.len() as f64;
        let (precisions, traces, trace_pairs) =
            (self.precisions(), self.traces(), self.trace_pairs());
        let weighted_energies = self.energies.dot(&precisions);
        let pull = &self.modal * &self.penalty.view().insert_axis(Axis(1));
        // `Σ_o τ_o·β_oᵀP_kRP_jβ_o` over the responses, and `Σ_o τ_o²/ν·b_ko·b_jo`.
        let drawn = (&pull * &precisions).dot(&pull.t());
        let couplings =
            self.block_sums(|row, column| self.inverse[[row, column]] * drawn[[row, column]]);
        let shared = (&self.energies * &precisions.mapv(|tau| tau * tau / self.nu))
            .dot(&self.energies.t());
        let mut hessian = Array2::<f64>::zeros(shared.dim());
        let mut magnitude = Array2::<f64>::zeros(shared.dim());
        for ((k, j), entry) in hessian.indexed_iter_mut() {
            let own = if k == j { responses * traces[k] + weighted_energies[k] } else { 0.0 };
            let trace_pair = responses * trace_pairs[[k, j]];
            let coupling = 2.0 * couplings[[k, j]];
            *entry = 0.5 * (own - trace_pair - coupling - shared[[k, j]]);
            magnitude[[k, j]] = 0.5 * (own + trace_pair.abs() + coupling.abs() + shared[[k, j]]);
        }
        gam_linalg::matrix::symmetrize_in_place(&mut hessian);
        (hessian, magnitude)
    }

    /// The derivative of a loss by the inputs of the fit, from its derivative by the outputs.
    ///
    /// How the strengths follow the inputs is the implicit derivative of the criterion's stationary
    /// point: with `α = ∂L/∂ρ` at fixed inputs it adds `Σ_k z_k·∂V/∂ρ_k` to the loss, where
    /// `z = −(∂²V/∂ρ²)⁻¹α`. `follow` takes `α` and returns `z`, zero for a strength that is held.
    /// `penalty_inverse(k)` is `S_k⁺`, on the face if constraints bind.
    pub(crate) fn reverse(
        &self,
        data: &FittedData<'_>,
        outputs: &OutputCotangents<'_>,
        follow: impl FnOnce(&Array1<f64>) -> Result<Array1<f64>, EstimationError>,
        penalty_inverse: impl Fn(usize) -> Result<Array2<f64>, EstimationError>,
    ) -> Result<InputCotangents, EstimationError> {
        let responses = self.deviances.len();
        let (n, p) = data.design.dim();
        if let Some(seed) = &outputs.coefficients {
            require_finite_shape("grad_coefficients", seed, &[p, responses])?;
        }
        if let Some(seed) = &outputs.fitted {
            require_finite_shape("grad_fitted", seed, &[n, responses])?;
        }
        for (name, seed) in
            [("grad_log_lambdas", &outputs.log_strengths), ("grad_edf", &outputs.edf)]
        {
            require_finite_shape(name, seed, &[self.blocks.len()])?;
        }
        if !outputs.reml_score.is_finite() {
            crate::bail_invalid_estim!(
                "grad_reml_score must be finite; got {}",
                outputs.reml_score
            );
        }
        let precisions = self.precisions();
        let of_logdets = 0.5 * outputs.reml_score * responses as f64;
        let pull = &self.modal * &self.penalty.view().insert_axis(Axis(1));

        // `K⁻¹Mᵀ·∂L/∂β` carries what the loss asks of the coefficients to the inputs.
        let mut asked = Array2::<f64>::zeros(data.coefficients.dim());
        if let Some(seed) = outputs.coefficients {
            asked += &seed;
        }
        if let Some(seed) = outputs.fitted {
            asked += &dense_atb(data.design, seed);
        }
        let mut adjoint = self.inverse.dot(&self.modes.t().dot(&asked));
        let followed = Self::block_totals(&self.blocks, &(&adjoint * &pull)).sum_axis(Axis(1));
        let alpha = &outputs.log_strengths + &outputs.edf.dot(&self.trace_pairs())
            - &outputs.edf * &self.traces()
            - followed;
        let implicit = follow(&alpha)?;
        let moved = &pull * &self.at_modes(&implicit).insert_axis(Axis(1));
        adjoint += &(&self.inverse.dot(&moved) * &precisions);

        // `∂L/∂q_o`, `−∂L/∂tr(RP_k)`, and `∂L = tr(G·d(XᵀWX + P))` for what goes through `R` and `log|K|`.
        let pulled = implicit.dot(&self.energies);
        let of_deviance = Array1::from_shape_fn(responses, |response| {
            let precision = precisions[response];
            0.5 * precision * (outputs.reml_score - precision / self.nu * pulled[response])
        });
        let of_traces = &outputs.edf - &(&implicit * (0.5 * responses as f64));
        let shrunk = &self.inverse * &(&self.penalty * &self.at_modes(&of_traces));
        let kernel = shrunk.dot(&self.inverse) + &self.inverse * of_logdets;
        let kernel = self.modes.dot(&kernel).dot(&self.modes.t());
        let adjoint = self.modes.dot(&adjoint);

        let through = dense_ab(data.design, kernel.view());
        let reached = dense_ab(data.design, adjoint.view());
        let mut response = 2.0 * (&data.residual * &of_deviance) + &reached;
        let mut design = 2.0 * &through + data.residual.dot(&adjoint.t())
            - response.dot(&data.coefficients.t());
        let mut weights = (&through * &data.design).sum_axis(Axis(1))
            + (&data.residual * &reached).sum_axis(Axis(1))
            + data.residual.mapv(|value| value * value).dot(&of_deviance);
        let row_weights = data.weights.insert_axis(Axis(1));
        response *= &row_weights;
        design *= &row_weights;
        if let Some(seed) = outputs.fitted {
            design += &seed.dot(&data.coefficients.t());
        }
        finish_gaussian_reml_weight_vjp(data.weights, responses, outputs.reml_score, &mut weights);

        let response_kernel = self.response_kernel();
        let mut penalties = Vec::with_capacity(self.blocks.len());
        for (index, block) in self.blocks.iter().enumerate() {
            let own = block.coefficients.clone();
            let square = s![own.clone(), own.clone()];
            let beta = data.coefficients.slice(s![own.clone(), ..]);
            let of_energy = &of_deviance + &(&precisions * (0.5 * implicit[index]));
            let mut penalty = &kernel.slice(square)
                - &(&response_kernel.slice(square) * of_traces[index])
                + (&beta * &of_energy).dot(&beta.t())
                - adjoint.slice(s![own, ..]).dot(&beta.t());
            penalty *= data.strengths[index];
            if of_logdets != 0.0 {
                penalty.scaled_add(-of_logdets, &penalty_inverse(index)?);
            }
            gam_linalg::matrix::symmetrize_in_place(&mut penalty);
            penalties.push(penalty);
        }
        Ok(InputCotangents { design, response, weights, penalties })
    }
}
