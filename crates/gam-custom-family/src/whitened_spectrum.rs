//! The penalized Hessian's spectrum in the trust region's metric, and the exact step on it.

use super::*;

/// `|λ|/λ_max` at and below which a direction of the penalized Hessian counts as unidentified.
const RANK_TOLERANCE: f64 = 1e-10;

/// The smallest Newton decrement that promises a correction the returned state can act on, one
/// per mode set (#2977): the weakly identified modes' small curvatures magnify their inputs'
/// rounding, and one band for both would loosen the identified modes by it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DecrementResolution {
    pub(crate) identified: f64,
    pub(crate) weakly_identified: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct JointSpectralNewtonStep {
    pub(crate) delta: Array1<f64>,
    /// The multiplier `λ` in `(H + λD)δ = rhs`: zero inside the region, positive on its
    /// boundary, `None` for the reflected step of an indefinite model without a region.
    pub(crate) trust_region_shift: Option<f64>,
}

/// The eigendecomposition of `D^{-1/2} H D^{-1/2}` for a penalized Hessian `H` and a positive
/// metric `D`, with the right-hand side in its basis.
///
/// The minimizer of `−rhsᵀδ + ½δᵀHδ` over `‖δ‖_D ≤ r` is `δ(λ) = (H + λD)⁻¹rhs` at the one
/// `λ ≥ max(0, −γ_min)` with `‖δ(λ)‖_D = r`, or at `λ = 0` where the model is convex and Newton's
/// step fits (Moré and Sorensen). In this basis that is a scalar equation, so one factorization
/// serves every radius of a cycle.
///
/// A mode whose curvature the eigensolver does not resolve is a gauge direction and carries no
/// step (gam#553), unless the right-hand side has a slope along it that rounding does not explain.
/// The model falls along such a mode in a straight line, and the region bounds the step.
pub(crate) struct WhitenedHessianSpectrum {
    pub(crate) gamma: Array1<f64>,
    /// One eigenvector per column.
    pub(crate) evecs: Array2<f64>,
    /// `Vᵀ D^{-1/2} rhs`.
    pub(crate) c: Array1<f64>,
    /// How far the rounding of the right-hand side can move each entry of `c`.
    c_band: Array1<f64>,
    /// The modes the step moves along: those with a resolved curvature or a resolved slope.
    moves: Vec<bool>,
    pub(crate) d_inv_sqrt: Array1<f64>,
    pub(crate) lambda_max_abs: f64,
    /// Curvature at and below which a mode is weakly identified. The step still resolves such a
    /// mode, and its decrement is judged on its own (gam#979, gam#1449).
    pub(crate) null_cutoff: f64,
    /// The rounding of an eigenvalue, `‖H‖₂·√p·ε` (Weyl): at and below it a mode has no
    /// resolvable curvature.
    pub(crate) numerical_floor: f64,
}

impl WhitenedHessianSpectrum {
    /// The spectrum for a right-hand side known to within `rhs_band` per coefficient.
    pub(crate) fn decompose(
        h_pen: &Array2<f64>,
        rhs: &Array1<f64>,
        rhs_band: &Array1<f64>,
        metric_diag: &Array1<f64>,
    ) -> Result<Self, CustomFamilyError> {
        let p = h_pen.nrows();
        if [h_pen.ncols(), rhs.len(), rhs_band.len(), metric_diag.len()] != [p; 4] {
            return Err(CustomFamilyError::trial_point(format!(
                "whitened trust-region decomposition dimension mismatch: H={}x{}, rhs={}, \
                 band={}, metric={}",
                h_pen.nrows(),
                h_pen.ncols(),
                rhs.len(),
                rhs_band.len(),
                metric_diag.len()
            )));
        }
        let d_inv_sqrt = metric_diag.mapv(|weight| 1.0 / weight.sqrt());
        let whitened = Array2::from_shape_fn((p, p), |(i, j)| {
            h_pen[[i, j]] * (d_inv_sqrt[i] * d_inv_sqrt[j])
        });
        let (gamma, evecs) = FaerEigh::eigh(&whitened, Side::Lower).map_err(|error| {
            CustomFamilyError::trial_point(format!(
                "whitened trust-region eigendecomposition failed: {error}"
            ))
        })?;
        let whitened_rhs = &d_inv_sqrt * rhs;
        let c = evecs.t().dot(&whitened_rhs);
        let magnitudes = evecs.mapv(f64::abs);
        let c_band = magnitudes.t().dot(&(&d_inv_sqrt * rhs_band));
        let lambda_max_abs = gamma.iter().fold(0.0_f64, |max, value| max.max(value.abs()));
        let numerical_floor = gam_linalg::curvature_resolution::CurvatureResolution::analytic_weyl(
            lambda_max_abs * (p as f64).sqrt() * f64::EPSILON,
        )
        .map_or(f64::NAN, |resolution| resolution.resolution());
        // Where `H` is known to within `f`, a gauge direction keeps a slope of up to `2f` times
        // the length of the step along the other modes, and `c` rounds by its own sum.
        let curved = |k: usize| gamma[k].abs() > numerical_floor;
        let length =
            (0..p).filter(|&k| curved(k)).map(|k| (c[k] / gamma[k]).powi(2)).sum::<f64>().sqrt();
        let sums = magnitudes.t().dot(&whitened_rhs.mapv(f64::abs));
        let growth = gam_linalg::roundoff::accumulation_growth(p + 2);
        let moves = (0..p)
            .map(|k| {
                let gauge = c_band[k] + growth * sums[k] + 2.0 * numerical_floor * length;
                curved(k) || c[k].abs() > gauge
            })
            .collect();
        Ok(Self {
            gamma,
            evecs,
            c,
            c_band,
            moves,
            d_inv_sqrt,
            lambda_max_abs,
            null_cutoff: (RANK_TOLERANCE * lambda_max_abs).max(numerical_floor),
            numerical_floor,
        })
    }

    /// Index, eigenvalue and right-hand side of every mode with resolvable curvature.
    fn resolved(&self) -> impl Iterator<Item = (usize, f64, f64)> + '_ {
        (0..self.gamma.len())
            .map(|k| (k, self.gamma[k], self.c[k]))
            .filter(|(_, gamma, _)| gamma.abs() > self.numerical_floor)
    }

    /// The same of every mode the step moves along.
    fn moving(&self) -> impl Iterator<Item = (usize, f64, f64)> + '_ {
        (0..self.gamma.len())
            .filter(|&k| self.moves[k])
            .map(|k| (k, self.gamma[k], self.c[k]))
    }

    /// Whether the objective has a resolvable direction of negative curvature here. A stationary
    /// point of a nonconvex family is no mode while it does.
    pub(crate) fn has_resolvable_negative_curvature(&self) -> bool {
        self.gamma.iter().any(|&gamma| gamma < -self.numerical_floor)
    }

    /// Whether the escape along a negative direction, within `radius` in this metric, could lower
    /// the objective by more than `resolution`: the model's decrease to the boundary is
    /// `½|γ|r² + |c|r`. An escape below the objective's resolution changes nothing the accept
    /// test can read, so waiting for one would never end (#2765).
    pub(crate) fn negative_curvature_escape_is_resolvable(
        &self,
        radius: f64,
        resolution: f64,
    ) -> bool {
        radius > 0.0
            && radius.is_finite()
            && self.resolved().any(|(_, gamma, c)| {
                gamma < 0.0
                    && 0.5 * -gamma * radius * radius + c.abs() * radius > resolution.max(0.0)
            })
    }

    /// The median `|γ|` of the resolved modes: a scale that one stiff penalty mode cannot set,
    /// unlike `λ_max`.
    pub(crate) fn median_identified_curvature(&self) -> f64 {
        let mut magnitudes: Vec<f64> = self.resolved().map(|(_, gamma, _)| gamma.abs()).collect();
        if magnitudes.is_empty() {
            return self.lambda_max_abs;
        }
        magnitudes.sort_by(f64::total_cmp);
        let mid = magnitudes.len() / 2;
        if magnitudes.len() % 2 == 1 {
            magnitudes[mid]
        } else {
            0.5 * (magnitudes[mid - 1] + magnitudes[mid])
        }
    }

    /// The negative curvature worth travelling along: the rank tolerance against the median
    /// curvature. Against `λ_max` one stiff mode would hide a genuine saddle, and against the
    /// eigensolver's floor a flat mode would fill the region at every radius (gam#2600).
    pub(crate) fn negative_curvature_fill_bar(&self) -> f64 {
        (RANK_TOLERANCE * self.median_identified_curvature()).max(self.numerical_floor)
    }

    /// `½ Σ c_k²/|γ_k|` over the identified modes: the most any step can lower the quadratic
    /// model along them (gam#1040, gam#1088).
    pub(crate) fn newton_decrement(&self) -> f64 {
        self.decrement(|curvature| curvature > self.null_cutoff)
    }

    /// The same over the weakly identified modes. They are real directions with signal of their
    /// own, so a certificate has to settle them too (gam#1449).
    pub(crate) fn weakly_identified_decrement(&self) -> f64 {
        self.decrement(|curvature| curvature <= self.null_cutoff)
    }

    fn decrement(&self, in_set: impl Fn(f64) -> bool) -> f64 {
        let twice: f64 = self
            .resolved()
            .filter(|(_, gamma, _)| in_set(gamma.abs()))
            .map(|(_, gamma, c)| c * c / gamma.abs())
            .sum();
        0.5 * twice
    }

    /// The rounding the two decrements carry from that of the right-hand side (#2977).
    ///
    /// A band `b` of the right-hand side moves `c_k` by at most `δ_k = Σ_i |v_ik| D_i^{-1/2} b_i`, hence
    /// `c_k²` by at most `δ_k(2|c_k| + δ_k)`, and the eigensolver's rounding `f` moves `1/|γ_k|`
    /// by at most `f/(|γ_k|(|γ_k| − f))`. The rounding of the eigenvectors and of `D` is not
    /// charged, so the band can only be too narrow.
    pub(crate) fn decrement_rounding_bands(&self) -> DecrementResolution {
        let band_over = |weak: bool| {
            let (mut band, mut decrement, mut terms) = (0.0, 0.0, 0_usize);
            for (k, gamma, c) in self.resolved() {
                let (gamma, c, c_band) = (gamma.abs(), c.abs(), self.c_band[k]);
                if (gamma <= self.null_cutoff) != weak {
                    continue;
                }
                terms += 1;
                decrement += 0.5 * c * c / gamma;
                band += 0.5
                    * (c_band * (2.0 * c + c_band) / gamma
                        + (c + c_band).powi(2) * self.numerical_floor
                            / (gamma * (gamma - self.numerical_floor)));
            }
            band + gam_linalg::roundoff::accumulation_growth(terms.max(1)) * decrement
        };
        DecrementResolution {
            identified: band_over(false),
            weakly_identified: band_over(true),
        }
    }

    /// `‖δ(λ)‖²_D` and its derivative in λ.
    fn squared_length(&self, lambda: f64) -> (f64, f64) {
        let (mut square, mut slope) = (0.0, 0.0);
        for (_, gamma, c) in self.moving() {
            let denominator = gamma + lambda;
            if denominator.abs() <= f64::MIN_POSITIVE {
                return (f64::INFINITY, f64::NEG_INFINITY);
            }
            let coefficient = c / denominator;
            square += coefficient * coefficient;
            slope -= 2.0 * coefficient * coefficient / denominator;
        }
        (square, slope)
    }

    /// `δ = D^{-1/2} V a` for the entries `(k, a_k)`.
    fn step_from(&self, entries: impl Iterator<Item = (usize, f64)>) -> Array1<f64> {
        let mut coefficients = Array1::<f64>::zeros(self.gamma.len());
        for (k, value) in entries {
            coefficients[k] = value;
        }
        &self.d_inv_sqrt * &self.evecs.dot(&coefficients)
    }

    /// `δ(λ)`, without the modes `λ` makes singular, plus `fill` along one mode.
    fn shifted_step(&self, lambda: f64, fill: Option<(usize, f64)>) -> JointSpectralNewtonStep {
        let delta = self.step_from(self.moving().map(|(k, gamma, c)| {
            let denominator = gamma + lambda;
            let regular = if denominator.abs() > f64::MIN_POSITIVE { c / denominator } else { 0.0 };
            let filled = fill.map_or(0.0, |(mode, length)| if mode == k { length } else { 0.0 });
            (k, regular + filled)
        }));
        JointSpectralNewtonStep {
            delta,
            trust_region_shift: Some(lambda),
        }
    }

    /// The exact minimizer of the model within `radius`; a radius that is not positive and
    /// finite stands for no region.
    pub(crate) fn trust_region_step(&self, radius: f64) -> JointSpectralNewtonStep {
        if !(radius.is_finite() && radius > 0.0) {
            // Nothing bounds the step along a flat mode, and an indefinite model has no minimum.
            // The step with every resolved curvature reflected to `|γ|` is a finite descent
            // direction, and Newton's where the model is convex.
            let convex = !self.has_resolvable_negative_curvature();
            return JointSpectralNewtonStep {
                delta: self.step_from(self.resolved().map(|(k, gamma, c)| (k, c / gamma.abs()))),
                trust_region_shift: convex.then_some(0.0),
            };
        }
        let Some(lowest) = self.moving().map(|(_, gamma, _)| gamma).reduce(f64::min) else {
            return self.shifted_step(0.0, None);
        };
        if lowest > 0.0 && self.squared_length(0.0).0.sqrt() <= radius {
            return self.shifted_step(0.0, None);
        }

        // The hard case: the right-hand side has no part along the lowest modes, and the rest of
        // the step at their pole is shorter than the radius. The lowest modes are the eigenvalues
        // equal to the minimum; a wider set would fill along the wrong direction.
        let pole = (-lowest).max(0.0);
        let mut pole_mode = None;
        let (mut total, mut along_pole, mut rest) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (k, gamma, c) in self.moving() {
            total += c * c;
            if gamma == lowest {
                along_pole += c * c;
                pole_mode.get_or_insert(k);
            } else {
                rest += (c / (gamma + pole)).powi(2);
            }
        }
        let c_rounding = total.sqrt() * (self.gamma.len() as f64).sqrt() * f64::EPSILON;
        if along_pole.sqrt() <= c_rounding && rest < radius * radius {
            // Filling to the boundary pays `½|γ|τ²` alone, so only curvature worth travelling
            // along is filled: along a flat mode it would reach every radius and buy nothing.
            let fill = pole_mode
                .filter(|_| lowest < -self.negative_curvature_fill_bar())
                .map(|k| (k, (radius * radius - rest).sqrt().copysign(self.c[k])));
            return self.shifted_step(pole, fill);
        }

        // Newton's iteration on `φ(λ) = 1/‖δ(λ)‖ − 1/r`, which is nearly linear and increasing,
        // kept inside a bracket. The length is infinite at the pole, so the root lies above it.
        let mut low = pole.next_up();
        let mut high = low.max(self.lambda_max_abs);
        while self.squared_length(high).0.sqrt() > radius && high < f64::MAX {
            high = (2.0 * high).min(f64::MAX);
        }
        // The loop ends when φ is within its own rounding or no λ is left inside the bracket. A
        // step that fails to halve the bracket is followed by a bisection, so it always ends.
        let phi_rounding =
            gam_linalg::roundoff::accumulation_growth(4 * self.gamma.len() + 3) / radius;
        let mut width = high - low;
        let mut bisect = false;
        let mut lambda = 0.5 * (low + high);
        while lambda > low && lambda < high {
            let (square, slope) = self.squared_length(lambda);
            let length = square.sqrt();
            if length > radius {
                low = lambda;
            } else {
                high = lambda;
            }
            let phi = 1.0 / length - 1.0 / radius;
            if phi.abs() <= phi_rounding {
                break;
            }
            let newton = lambda + 2.0 * phi * square * length / slope;
            lambda = if !bisect && newton > low && newton < high {
                newton
            } else {
                0.5 * (low + high)
            };
            bisect = high - low > 0.5 * width;
            width = high - low;
        }
        self.shifted_step(lambda, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    pub(crate) fn metric_norm(delta: &Array1<f64>, d: &Array1<f64>) -> f64 {
        joint_trust_region_metric_step_norm(delta, d)
    }

    /// The spectrum for a right-hand side without rounding.
    fn exact(h: &Array2<f64>, rhs: &Array1<f64>, d: &Array1<f64>) -> WhitenedHessianSpectrum {
        WhitenedHessianSpectrum::decompose(h, rhs, &Array1::zeros(rhs.len()), d).unwrap()
    }

    /// Interior case: a positive-definite model with a generous trust radius
    /// must return the exact (full) Newton step `H⁻¹ rhs`, i.e. λ = 0.
    #[test]
    pub(crate) fn interior_returns_exact_newton_step() {
        let h = array![[3.0, 1.0], [1.0, 2.0]];
        let rhs = array![1.0, -2.0];
        let d = array![1.0, 1.0];
        let spec = exact(&h, &rhs, &d);
        let step = spec.trust_region_step(1e6);
        // Exact Newton: H δ = rhs.
        let resid = h.dot(&step.delta) - &rhs;
        assert!(
            resid.iter().all(|v| v.abs() < 1e-10),
            "interior step must solve H δ = rhs exactly, residual {resid:?}"
        );
    }

    /// Boundary case: a tight radius forces `‖δ‖_D = r` and the KKT condition
    /// `(H + λD) δ = rhs` with `λ > 0`.
    #[test]
    pub(crate) fn boundary_satisfies_more_sorensen_kkt() {
        let h = array![[3.0, 1.0], [1.0, 2.0]];
        let rhs = array![1.0, -2.0];
        let d = array![1.0, 1.0];
        let spec = exact(&h, &rhs, &d);
        let r = 0.3;
        let step = spec.trust_region_step(r);
        let norm = metric_norm(&step.delta, &d);
        assert!(
            (norm - r).abs() < 1e-8,
            "boundary step must lie on the trust boundary: ‖δ‖_D={norm} vs r={r}"
        );
        // Recover λ from one coordinate of (H+λD)δ = rhs and check the whole
        // system is satisfied at that λ.
        let hd = h.dot(&step.delta);
        // Solve λ minimizing ‖(H+λD)δ − rhs‖ in least squares over the single
        // scalar λ: λ* = (Dδ)·(rhs − Hδ) / (Dδ)·(Dδ).
        let dd = &d * &step.delta;
        let lam = dd.dot(&(&rhs - &hd)) / dd.dot(&dd);
        assert!(lam > 0.0, "boundary multiplier must be positive, got {lam}");
        let resid = &hd + &(lam * &dd) - &rhs;
        assert!(
            resid.iter().all(|v| v.abs() < 1e-7),
            "(H+λD)δ = rhs must hold at the recovered λ={lam}, residual {resid:?}"
        );
    }

    /// Indefinite model: the exact subproblem still returns a finite boundary
    /// step that is a descent direction (rhsᵀδ > 0) and lies on the boundary.
    #[test]
    pub(crate) fn indefinite_model_returns_descent_step_on_boundary() {
        // Eigenvalues +4 and -1: genuinely indefinite.
        let h = array![[1.5, 2.5], [2.5, 1.5]];
        let rhs = array![1.0, 0.4];
        let d = array![1.0, 1.0];
        let spec = exact(&h, &rhs, &d);
        let r = 0.7;
        let step = spec.trust_region_step(r);
        assert!(spec.gamma.iter().any(|&gamma| gamma < 0.0));
        let norm = metric_norm(&step.delta, &d);
        assert!(
            (norm - r).abs() < 1e-7,
            "indefinite boundary step ‖δ‖_D={norm} vs r={r}"
        );
        assert!(
            rhs.dot(&step.delta) > 0.0,
            "step must be a descent direction for −rhsᵀδ + ½δᵀHδ (rhsᵀδ>0)"
        );
        // (H+λD) must be PSD at the chosen λ (most negative eigenvalue ≥ -λ).
        let dd = &d * &step.delta;
        let lam = dd.dot(&(&rhs - &h.dot(&step.delta))) / dd.dot(&dd);
        assert!(lam >= 1.0 - 1e-6, "λ must dominate -γ_min=1, got {lam}");
    }

    /// A strict saddle has zero first-order residual, so an unconstrained
    /// reflected-Newton seed is also exactly zero. The finite-radius
    /// Moré–Sorensen solve must nevertheless take its hard-case boundary step
    /// along the negative eigenspace; otherwise a first-order convergence test
    /// can mint the saddle as a fitted Laplace mode.
    #[test]
    pub(crate) fn a_negative_direction_the_objective_cannot_read_is_not_an_escape_2765() {
        // A strict saddle the eigensolver resolves cleanly (γ_min = -1e-3 against
        // λ_max = 1e8, well above the numerical floor) whose escape within the
        // trust radius is worth `½·1e-3·r²`.
        let h = array![[-1.0e-3, 0.0, 0.0], [0.0, 2.0e-3, 0.0], [0.0, 0.0, 1.0e8]];
        let rhs = array![0.0, 0.0, 0.0];
        let d = array![1.0, 1.0, 1.0];
        let spec = exact(&h, &rhs, &d);
        assert!(spec.has_resolvable_negative_curvature());
        // At radius 1e-4 the escape lowers the model by 5e-12: below an
        // objective resolution of 1e-9 it is not a decision the objective can
        // referee; at radius 1 it is worth 5e-4 and is.
        assert!(!spec.negative_curvature_escape_is_resolvable(1.0e-4, 1.0e-9));
        assert!(spec.negative_curvature_escape_is_resolvable(1.0, 1.0e-9));
        // A gradient component along the negative direction counts linearly.
        let rhs_tilted = array![1.0e-3, 0.0, 0.0];
        let tilted = exact(&h, &rhs_tilted, &d);
        assert!(tilted.negative_curvature_escape_is_resolvable(1.0e-4, 1.0e-9));
        // A collapsed or unusable radius resolves nothing.
        assert!(!spec.negative_curvature_escape_is_resolvable(0.0, 1.0e-9));
        assert!(!spec.negative_curvature_escape_is_resolvable(f64::NAN, 1.0e-9));
    }

    #[test]
    pub(crate) fn zero_gradient_strict_saddle_takes_hard_case_boundary_step() {
        let h = array![[-2.0, 0.0], [0.0, 1.0]];
        let rhs = array![0.0, 0.0];
        let d = array![1.0, 1.0];
        let spec = exact(&h, &rhs, &d);
        assert!(spec.has_resolvable_negative_curvature());

        let radius = 0.5;
        let step = spec.trust_region_step(radius);
        let norm = metric_norm(&step.delta, &d);
        assert!((norm - radius).abs() < 1e-10, "hard-case step norm {norm}");
        let predicted_reduction = rhs.dot(&step.delta) - 0.5 * step.delta.dot(&h.dot(&step.delta));
        assert!(
            predicted_reduction > 0.0,
            "strict-saddle hard-case step must lower the quadratic model"
        );
    }

    /// The convergence-rank cutoff may be many orders of magnitude wider than
    /// a resolvable negative eigenvalue when an unrelated penalty mode sets the
    /// spectrum scale. The hard-case witness must still be the true minimum
    /// eigenvector, not a nearby positive mode that happens to fall inside that
    /// broad rank band.
    #[test]
    pub(crate) fn weak_negative_hard_case_uses_true_minimum_mode() {
        let h = array![[-1.0e-3, 0.0, 0.0], [0.0, 2.0e-3, 0.0], [0.0, 0.0, 1.0e8]];
        let rhs = array![0.0, 0.0, 0.0];
        let d = array![1.0, 1.0, 1.0];
        let spec = exact(&h, &rhs, &d);
        assert!(spec.has_resolvable_negative_curvature());

        let radius = 0.5;
        let step = spec.trust_region_step(radius);
        let norm = metric_norm(&step.delta, &d);
        assert!((norm - radius).abs() < 1e-10, "hard-case step norm {norm}");
        assert!(
            step.delta[0].abs() > radius * (1.0 - 1e-10),
            "hard case must use the true negative mode, got {:?}",
            step.delta
        );
        assert!(
            step.delta[1].abs() < 1e-12 && step.delta[2].abs() < 1e-12,
            "positive modes must not receive the hard-case witness, got {:?}",
            step.delta
        );
        let predicted_reduction = rhs.dot(&step.delta) - 0.5 * step.delta.dot(&h.dot(&step.delta));
        assert!(
            predicted_reduction > 0.0,
            "true-minimum hard-case step must lower the quadratic model"
        );
    }

    /// Self-vanishing: as rhs → 0 the step → 0 regardless of the radius, so the
    /// converged β and the KKT fixed point are unchanged by the globalization.
    #[test]
    pub(crate) fn step_vanishes_as_rhs_vanishes() {
        let h = array![[3.0, 1.0], [1.0, 2.0]];
        let rhs = array![1e-13, -2e-13];
        let d = array![1.0, 1.0];
        let spec = exact(&h, &rhs, &d);
        let step = spec.trust_region_step(0.5);
        assert!(
            step.delta.iter().all(|v| v.abs() < 1e-11),
            "near-zero rhs must give near-zero step, got {:?}",
            step.delta
        );
    }

    /// A direction without curvature is a gauge only while its slope is rounding. A real slope is
    /// followed to the boundary, and nowhere if there is none.
    #[test]
    fn a_flat_direction_is_followed_where_it_has_a_slope() {
        let h = array![[2.0, 0.0], [0.0, 0.0]];
        let (rhs, d) = (array![1.0, 0.5], array![1.0, 1.0]);
        let step = |band: f64, radius: f64| {
            let spectrum =
                WhitenedHessianSpectrum::decompose(&h, &rhs, &array![0.0, band], &d).unwrap();
            assert_eq!(spectrum.resolved().count(), 1);
            spectrum.trust_region_step(radius).delta
        };
        for gauge in [step(0.6, 10.0), step(0.0, f64::INFINITY)] {
            assert!((gauge[0] - 0.5).abs() < 1e-10 && gauge[1] == 0.0, "{gauge}");
        }
        let slope = step(0.4, 10.0);
        assert!((metric_norm(&slope, &d) - 10.0).abs() < 1e-8, "{slope}");
        assert!(slope[1] > 9.9 && slope[0] > 0.48, "{slope}");
    }

    /// With a column that repeats two others, the slope along the gauge is the rounding of the
    /// sums and of the spectrum. A slope of 1e-9 beside it is found.
    #[test]
    fn rounding_along_a_gauge_is_no_slope() {
        const ROWS: usize = 200;
        let noise = |seed: usize, i: usize, j: usize| {
            (((seed * 911 + i) * 37 + j * 1009 + 1) as f64 * 12.9898).sin()
        };
        let mut gauges = 0;
        for seed in 0..200 {
            let mut design = Array2::from_shape_fn((ROWS, 5), |(i, j)| noise(seed, i, j));
            let weights = [noise(seed, ROWS, 0), 3.0 * noise(seed, ROWS, 1)];
            let repeated = &design.column(0) * weights[0] + &design.column(1) * weights[1];
            design.column_mut(4).assign(&repeated);
            let response = Array1::from_shape_fn(ROWS, |i| 10.0 * noise(seed, i, 7));
            let h = design.t().dot(&design);
            let d = h.diag().to_owned();
            let band = design.mapv(f64::abs).t().dot(&response.mapv(f64::abs))
                * gam_linalg::roundoff::accumulation_growth(ROWS);
            let gauge = array![weights[0], weights[1], 0.0, 0.0, -1.0];
            for slope in [0.0, 1.0e-9] {
                let rhs = design.t().dot(&response) + &gauge * (slope * ROWS as f64);
                let spectrum =
                    WhitenedHessianSpectrum::decompose(&h, &rhs, &band, &d).unwrap();
                let flat = 5 - spectrum.resolved().count();
                gauges += flat;
                let followed = spectrum.moving().count() + flat - 5;
                assert_eq!(followed, if slope > 0.0 { flat } else { 0 }, "case {seed}, {slope}");
            }
        }
        assert!(gauges >= 40, "only {gauges} of 400 spectra held a flat direction");
    }

    /// #2977: a Newton decrement settles within the rounding its own inputs
    /// carry, and a decrement well above that band does not.
    ///
    /// On a diagonal `H` with metric `D` the whitened eigenbasis is the
    /// coordinate basis, so each mode's band has a closed form to check against:
    /// `½ [b̃ (2|c| + b̃)/γ + (|c| + b̃)² f / (γ (γ − f))]` with `c = rᵢ/√Dᵢ`,
    /// `b̃ = bᵢ/√Dᵢ`, `γ = Hᵢᵢ/Dᵢ` and `f` the spectrum's numerical floor, plus the
    /// sum's own rounding. A right-hand side read to within `b ~ 1e-5` and lying
    /// inside that band promises a decrement of `2.0e-11`: the objective-scaled
    /// bar `64ε(1 + 2|f|)` at `f = 0` is `1.4e-14` and refuses it, while the band,
    /// `~1e-10`, settles it. The same system at a right-hand side `1e-3`, far
    /// outside its band, promises `1.75e-6` and does not settle.
    #[test]
    pub(crate) fn a_decrement_within_its_rounding_band_settles_and_one_above_it_does_not_2977() {
        let h = array![[3.0, 0.0], [0.0, 8.0]];
        let d = array![1.0, 4.0];
        let rhs_band = array![1.0e-5, 2.0e-5];
        let within = array![6.0e-6, -1.5e-5];
        let spectrum =
            WhitenedHessianSpectrum::decompose(&h, &within, &rhs_band, &d).unwrap();
        let bands = spectrum.decrement_rounding_bands();
        let floor = spectrum.numerical_floor;
        let mode = |r: f64, b: f64, h: f64, d: f64| {
            let (c, band, gamma) = (r.abs() / d.sqrt(), b / d.sqrt(), h / d);
            0.5 * (band * (2.0 * c + band) / gamma
                + (c + band).powi(2) * floor / (gamma * (gamma - floor)))
        };
        let decrement = spectrum.newton_decrement();
        let expected = mode(within[0], rhs_band[0], 3.0, 1.0)
            + mode(within[1], rhs_band[1], 8.0, 4.0)
            + gam_linalg::roundoff::accumulation_growth(2) * decrement;
        assert!(
            (bands.identified - expected).abs() <= 1e-12 * expected,
            "identified band {} against the closed form {expected}",
            bands.identified
        );
        assert_eq!(bands.weakly_identified, 0.0, "no mode is weakly identified here");
        let literal = 64.0 * f64::EPSILON;
        assert!(
            decrement > literal,
            "the fixture's decrement {decrement:.3e} must exceed the literal bar {literal:.3e}"
        );
        assert!(
            decrement <= bands.identified,
            "a decrement {decrement:.3e} of a right-hand side inside its own band must settle \
             within that band {:.3e}",
            bands.identified
        );
        // Negative control: the same system read far outside its band still
        // promises a correction.
        let descending = array![3.0e-3, -2.0e-3];
        let spectrum =
            WhitenedHessianSpectrum::decompose(&h, &descending, &rhs_band, &d).unwrap();
        let bands = spectrum.decrement_rounding_bands();
        assert!(
            spectrum.newton_decrement() > bands.identified,
            "a decrement {:.3e} far above its band {:.3e} must not settle",
            spectrum.newton_decrement(),
            bands.identified
        );
        // A band of the wrong width is refused, not read.
    }

    /// gam#979/#1449 (completes #1082): a weakly-identified mode below the
    /// penalty-inflated `null_cutoff` but ABOVE the machine-rank
    /// `numerical_floor` is now RESOLVED by the modified-Newton STEP (the
    /// regularized coefficient the Moré–Sorensen λ bounds), while the
    /// convergence CERTIFICATE (`newton_decrement`) still
    /// classifies it as gauge on `null_cutoff`. That asymmetry is exactly the
    /// fix: the step moves the mode the certificate would otherwise wait on
    /// forever, closing the step/cert deadlock. (Pre-#979 the STEP dropped it —
    /// the #1082 over-conservative half — which against the hardened #1449
    /// certificate deadlocked the coupled solve at the cycle cap.)
    #[test]
    pub(crate) fn rank_tolerance_band_mode_resolved_by_step_kept_out_of_cert_979() {
        let h = array![[1.0, 0.0], [0.0, 1e-12]];
        let rhs = array![1.0, 0.5];
        let d = array![1.0, 1.0];
        let spec = exact(&h, &rhs, &d);

        // γ=1e-12 sits in the weakly-identified band:
        // numerical_floor (≈3.1e-16) < 1e-12 ≤ null_cutoff (=1e-10).
        assert!(
            spec.null_cutoff >= RANK_TOLERANCE,
            "rank tolerance must set the null cutoff; got {}",
            spec.null_cutoff
        );
        assert!(
            spec.numerical_floor < 1e-12 && 1e-12 <= spec.null_cutoff,
            "γ=1e-12 must be in the band (numerical_floor={} null_cutoff={})",
            spec.numerical_floor,
            spec.null_cutoff
        );

        // STEP side: the band mode is RESOLVED, not dropped. `nullity` counts
        // only the (empty) machine-rank null space, nothing is excluded from
        // the step, coordinate 1 carries a real component, and the Moré–Sorensen
        // λ holds the step on the trust boundary (finite — not the ~5e11 raw
        // Newton step for a 1e-12 curvature).
        let step = spec.trust_region_step(1e6);
        assert!(
            spec.gamma.iter().all(|gamma| gamma.abs() > spec.numerical_floor),
            "no machine-rank-null direction here"
        );
        assert!(
            step.delta[1].abs() > 1e-9,
            "the band mode must be resolved (non-zero step component); got {}",
            step.delta[1]
        );
        let step_norm = (step.delta[0] * step.delta[0] + step.delta[1] * step.delta[1]).sqrt();
        assert!(
            step_norm > 0.9e6 && step_norm < 1.1e6,
            "the regularized step sits on the trust boundary, ‖δ‖={step_norm}"
        );

        // CERT side UNCHANGED (still keyed on null_cutoff): the decrement
        // excludes the band mode and the audit witness reports its residual, so
        // the decrement-only stopping decision is byte-identical to before.
        let decrement = spec.newton_decrement();
        assert!(
            (decrement - 0.5).abs() < 1e-10,
            "decrement still excludes the near-null gauge mode; got {decrement}"
        );
    }

    /// gam#1449: a mode the raw decrement excludes (`|γ| ≤ null_cutoff`) but that
    /// has GENUINE curvature (above the machine-rank `numerical_floor`) and real
    /// signal carries real achievable improvement `c²/(2|γ|)` — it must be
    /// surfaced by `weakly_identified_decrement` so the conditioning-robust gate
    /// blocks premature certification, while a mode below `numerical_floor` (true
    /// numerical null) must contribute nothing.
    #[test]
    pub(crate) fn weakly_identified_real_mode_blocks_premature_certification() {
        // λ_max = 1, p = 2 ⇒ numerical_floor = 1·√2·ε ≈ 3.1e-16,
        // null_cutoff = max(rank_tol·λ_max, floor) = RANK_TOLERANCE = 1e-10.
        // γ = 1e-12 is in the WEAK band: above numerical_floor, below null_cutoff.
        // (γ must sit STRICTLY below null_cutoff — a γ placed *at* the 1e-10
        // cutoff lands on the `|γ| <= null_cutoff` boundary, where eigh round-off
        // can return it marginally above and the raw decrement would wrongly keep
        // it, inflating the decrement to c²/(2γ) instead of excluding the mode.)
        let h = array![[1.0, 0.0], [0.0, 1e-12]];
        let rhs = array![1.0, 0.5];
        let d = array![1.0, 1.0];
        let spec = exact(&h, &rhs, &d);

        // The weak mode is excluded from the step and the raw decrement.
        let raw = spec.newton_decrement();
        assert!(
            (raw - 0.5).abs() < 1e-9,
            "raw decrement excludes the weak mode; got {raw}"
        );

        // ...but its real achievable improvement c²/(2γ) = 0.25/(2·1e-12) is huge,
        // so the conditioning-robust decrement is large and blocks the certificate.
        let weak = spec.weakly_identified_decrement();
        assert!(
            weak > 1e8,
            "weakly-identified real mode must surface its achievable improvement; got {weak}"
        );

        // A genuine numerical-null mode (below numerical_floor) contributes
        // nothing: γ = 1e-300 ≪ floor, so it is true gauge, not weakly identified.
        let h_null = array![[1.0, 0.0], [0.0, 1e-300]];
        let spec_null = exact(&h_null, &rhs, &d);
        let weak_null = spec_null.weakly_identified_decrement();
        assert!(
            weak_null < 1e-12,
            "true numerical-null mode must not register as weakly identified; got {weak_null}"
        );
    }

    /// gam#2600: the hard-case fill exists to EXPLOIT negative curvature, so it
    /// must not pad the step out to the trust boundary along a pole whose
    /// curvature this same object classifies as unidentified. Step-side
    /// counterpart of `weakly_identified_real_mode_blocks_premature_certification`
    /// above: that one pins what the weak band means to the CERTIFICATE, this one
    /// pins what it means to the DIRECTION the step travels.
    #[test]
    pub(crate) fn hard_case_fill_requires_resolvable_negative_curvature_2600() {
        // λ_max = 1, p = 2 ⇒ numerical_floor ≈ 3.1e-16, null_cutoff = 1e-10.
        // γ = [1, -1e-12]: the minimum is NEGATIVE but inside the weak band, so
        // it carries no resolvable curvature, and `c` is exactly zero there, so
        // the fill has no linear payoff either. Filling to the radius would buy
        // ½·1e-12·r² — nothing — while forcing ‖δ‖ = r and handing the radius
        // controller a boundary hit that is true at every radius.
        let h = array![[1.0, 0.0], [0.0, -1.0e-12]];
        let rhs = array![1.0, 0.0];
        let d = array![1.0, 1.0];
        let spec = exact(&h, &rhs, &d);
        let radius = 1.0e3;
        let step = spec.trust_region_step(radius);
        let norm = step.delta.dot(&step.delta).sqrt();
        // The Moore-Penrose base is the Newton step on the one identified mode,
        // `c[0]/(γ[0]+λ_lo) = 1/(1+1e-12) ≈ 1` — nowhere near the radius.
        assert!(
            (norm - 1.0).abs() < 1.0e-6,
            "a null-curvature pole must yield the minimum-norm base, not a \
             radius-filling step; norm={norm} against r={radius}"
        );

        // A resolvably negative pole still earns the fill: at γ = -1e-2, eight
        // orders above `null_cutoff`, travelling the radius reduces the model by
        // ½·1e-2·r², so the boundary solution is the right answer.
        let h_real = array![[1.0, 0.0], [0.0, -1.0e-2]];
        let spec_real = exact(&h_real, &rhs, &d);
        let step_real = spec_real.trust_region_step(radius);
        let norm_real = step_real.delta.dot(&step_real.delta).sqrt();
        assert!(
            (norm_real - radius).abs() <= 1.0e-6 * radius,
            "a resolvably negative pole must still fill to the boundary; \
             norm={norm_real} against r={radius}"
        );
    }

    /// gam#979 (3-D CTN κ gate): when the hard case declines the fill, the step is
    /// the minimum-norm base at `λ_lo = −γ_min`, inside the ball with a positive
    /// shift. That shift is a within-resolution convexification, not a boundary
    /// multiplier, and the step publishes the resolution it declined at so a
    /// constrained caller can judge complementarity there. A resolvably negative
    /// pole's shift stays above that resolution.
    #[test]
    pub(crate) fn declined_hard_case_fill_publishes_its_curvature_resolution_979() {
        let rhs = array![1.0, 0.0];
        let d = array![1.0, 1.0];
        let radius = 1.0e3;
        let h = array![[1.0, 0.0], [0.0, -1.0e-12]];
        let spec = exact(&h, &rhs, &d);
        let step = spec.trust_region_step(radius);
        let shift = step.trust_region_shift.expect("trust-region solution");
        let norm = step.delta.dot(&step.delta).sqrt();
        assert!(
            shift > 0.0 && norm < radius,
            "the declined fill is an interior step with a positive shift: shift={shift:e}, \
             norm={norm}"
        );
        assert!(
            shift <= spec.negative_curvature_fill_bar(),
            "the declined fill's shift {shift:e} exceeds the curvature resolution it declined at \
             {:e}",
            spec.negative_curvature_fill_bar()
        );

        let h_real = array![[1.0, 0.0], [0.0, -1.0e-2]];
        let spec_real = exact(&h_real, &rhs, &d);
        let step_real = spec_real.trust_region_step(radius);
        let shift_real = step_real.trust_region_shift.expect("trust-region solution");
        assert!(
            shift_real > spec_real.negative_curvature_fill_bar(),
            "a resolvably negative pole's shift {shift_real:e} must stay above the resolution {:e}",
            spec_real.negative_curvature_fill_bar()
        );
    }

    /// Non-identity metric: the boundary is measured in the `D` norm, so a step
    /// with a large lightly-weighted coordinate is admissible.
    #[test]
    pub(crate) fn respects_non_identity_metric() {
        let h = array![[2.0, 0.0], [0.0, 8.0]];
        let rhs = array![1.0, 1.0];
        let d = array![1.0, 16.0];
        let spec = exact(&h, &rhs, &d);
        let r = 0.2;
        let step = spec.trust_region_step(r);
        let norm = metric_norm(&step.delta, &d);
        assert!(
            (norm - r).abs() < 1e-8,
            "step must lie on the D-metric boundary, ‖δ‖_D={norm} vs r={r}"
        );
    }

    /// Shrinking the radius re-solves the subproblem (the direction bends toward
    /// the gradient) rather than rescaling a fixed direction — the property the
    /// dogleg/truncation lacked. A halved radius must not merely halve the step.
    #[test]
    pub(crate) fn radius_shrink_bends_direction_not_just_scale() {
        let h = array![[50.0, 0.0], [0.0, 0.5]];
        let rhs = array![1.0, 1.0];
        let d = array![1.0, 1.0];
        let spec = exact(&h, &rhs, &d);
        let big = spec.trust_region_step(1.0).delta;
        let small = spec.trust_region_step(0.25).delta;
        // Direction (unit vectors) must differ: a pure truncation keeps the
        // direction fixed; the exact subproblem rotates toward the steep mode.
        let big_u = &big / metric_norm(&big, &d);
        let small_u = &small / metric_norm(&small, &d);
        let cos = big_u.dot(&small_u);
        assert!(
            cos < 0.9999,
            "exact TR step must bend the direction under radius shrink (cos={cos})"
        );
    }

    /// gam#979/#1449 (completes #1082) — end-to-end in the BADLY-SCALED regime:
    /// `null_cutoff = max(rank_tol·λ_max, numerical_floor)` scales with `λ_max`,
    /// so on an ill-conditioned penalized Hessian `rank_tol·λ_max` grows large
    /// enough to swallow a mode with small-but-REAL curvature AND real signal.
    /// The CERTIFICATE keeps that (conservative) `null_cutoff` classification —
    /// but the STEP now resolves the mode at the machine-rank `numerical_floor`,
    /// taking its exact Newton component. That is the fix: the step moves the
    /// mode, so `weakly_identified_decrement` → 0 and the certificate clears,
    /// instead of the pre-#979 deadlock (step dropped it — #1082 — while the
    /// hardened #1449 gate refused to certify it).
    ///
    /// Concrete regime: `H = diag(1e12, 1.0)`, `D = I` (whitened spectrum == H),
    /// `rhs = (1, 0.5)`. Then `λ_max = 1e12`, `numerical_floor = 1e12·√2·ε ≈
    /// 3.1e-4`, `null_cutoff = max(1e-10·1e12, 3.1e-4) = 100`. The `γ = 1.0` mode
    /// is a quadrillion times above the machine-rank floor and carries real
    /// signal `c = 0.5`, so the STEP resolves it to `c/γ = 0.5`; the CERT still
    /// excludes it (`1.0 ≤ 100`) and the conditioning-robust decrement recovers
    /// its `c²/(2γ) = 0.125` improvement.
    #[test]
    pub(crate) fn badly_scaled_band_mode_now_resolved_by_step_cert_stays_robust_979() {
        // Badly-scaled: λ_max = 1e12 inflates rank_tol·λ_max to 100.
        let h = array![[1.0e12, 0.0], [0.0, 1.0]];
        let rhs = array![1.0, 0.5];
        let d = array![1.0, 1.0]; // identity metric ⇒ whitened spectrum == H
        let spec = exact(&h, &rhs, &d);

        // 1. The cutoff is driven by rank_tol·λ_max (NOT the machine floor), and
        //    it is large enough to swallow the γ = 1.0 mode for the CERTIFICATE.
        let numerical_floor = 1.0e12 * (2.0_f64).sqrt() * f64::EPSILON;
        assert!(
            spec.null_cutoff >= 1.0,
            "badly-scaled cutoff must exceed the real mode's curvature; \
             null_cutoff={} (numerical_floor={})",
            spec.null_cutoff,
            numerical_floor,
        );
        assert!(
            spec.null_cutoff > numerical_floor * 1.0e3,
            "cutoff must be set by rank_tol·λ_max, not the machine-rank floor; \
             null_cutoff={} numerical_floor={}",
            spec.null_cutoff,
            numerical_floor,
        );

        // 2. STEP side (gam#979 fix): the γ=1 mode is RESOLVED, not discarded.
        //    Unconstrained, the modified-Newton step takes its exact component
        //    δ[1] = c/γ = 0.5/1 = 0.5, and nullity counts only the (empty)
        //    machine-rank null space — γ=1 ≫ numerical_floor.
        let untruncated_delta1 = rhs[1] / h[[1, 1]]; // diagonal ⇒ exact = 0.5
        let step = spec.trust_region_step(f64::INFINITY);
        assert!(
            spec.gamma.iter().all(|gamma| gamma.abs() > spec.numerical_floor),
            "γ=1 ≫ numerical_floor is resolved, not classified null"
        );
        assert!(
            (step.delta[1] - untruncated_delta1).abs() < 1e-10,
            "the step now resolves the real mode to its exact value \
             {untruncated_delta1}; got δ[1]={}",
            step.delta[1],
        );

        // 4. The raw Newton decrement IGNORES the discarded mode entirely, so on
        //    a residual-stall window it would falsely certify convergence: it
        //    only sees the γ=1e12 mode's tiny improvement c²/(2γ) ≈ 4.2e-25.
        // c²/(2γ) for the surviving γ=1e12 mode is 1/(2e12) ≈ 5e-13.
        let raw = spec.newton_decrement();
        assert!(
            raw < 1e-10,
            "raw decrement is below any realistic objective_tol and would \
             certify; raw={raw}"
        );


        // 6. THE FIX (gam#1449): the conditioning-robust decrement re-includes
        //    the genuinely-curved (above numerical_floor) excluded band, so it
        //    recovers the real achievable improvement c²/(2γ) = 0.25/2 = 0.125.
        //    The certificate gate requires THIS to be ≤ objective_tol too, so a
        //    weakly-identified real mode now BLOCKS premature certification.
        let weak = spec.weakly_identified_decrement();
        assert!(
            (weak - 0.125).abs() < 1e-9,
            "conditioning-robust decrement must recover the real mode's \
             achievable improvement c²/(2γ)=0.125; got {weak}"
        );

        // Contract for the certificate gate (inner_blockwise_fit.rs): with a
        // realistic objective_tol the raw decrement passes (would certify) but
        // the conditioning-robust decrement does NOT, so the combined gate
        // refuses to certify — the real mode is no longer silently discarded
        // from the convergence decision.
        let objective_tol = 1e-8;
        assert!(
            raw <= objective_tol,
            "raw decrement alone would have certified (raw={raw} ≤ {objective_tol})"
        );
        assert!(
            weak > objective_tol,
            "hardened gate must block certification on the real weak mode \
             (weak={weak} > {objective_tol})"
        );
    }
}
