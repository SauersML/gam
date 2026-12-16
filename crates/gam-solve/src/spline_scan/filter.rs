//! The diffuse Kalman filter of the `M`-fold integrated Wiener process, with
//! the exact first and second `ρ = log λ` derivatives of its restricted
//! likelihood, over `L` smoothing parameters at once.
//!
//! # What is carried, and why it does not cancel
//!
//! The filtered covariance is `P = E + N`. `E` is the part driven by the
//! observation noise and `N = −∂P/∂ρ` the part driven by the process noise
//! `q = e^{−ρ}`. Both are positive semidefinite, and both obey the filter's own
//! recursion with one of the two noises switched off:
//!
//! ```text
//! predict   E ← T E Tᵀ                      N ← T N Tᵀ + q Q̄(δ)
//! update    E ← A E Aᵀ + r K Kᵀ             N ← A N Aᵀ
//!           K = P e₀ / F,   F = P₀₀ + r,   A = I − K e₀ᵀ,   A₀₀ = r / F
//! ```
//!
//! So the innovation's sensitivity `−∂ ln F/∂ρ = N₀₀/F` and its complement
//! `(E₀₀ + r)/F` are each formed from positive terms, and whichever is small is
//! known to full relative precision.
//!
//! The first `M` abscissae absorb the diffuse polynomial null space. When two of
//! them nearly coincide, `E` holds variances of order `r/δ²` beside variances of
//! order `r`, and a dense recursion loses the small ones. `E` is therefore kept
//! as `U D Uᵀ` with `U` unit upper triangular. `T` is unit upper triangular too,
//! so prediction only multiplies `U`; the update is Bierman's observation step
//! followed by a positive rank-one term. Neither subtracts.
//!
//! The diffuse gains need no diffuse covariance. After `t` observations the
//! unresolved directions are the polynomials that vanish at `x₀ … x_{t−1}`, and
//! `π_t(x) = Π_{s<t}(x − x_s)` is the one the next observation resolves, so
//! `K_t = (π_t, π_t′, …)(x_t) / π_t(x_t)`.

use std::array::from_fn;
use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

use super::PooledNode;

/// `L` independent values that every operation treats alike.
#[derive(Clone, Copy, Debug)]
pub(super) struct Lanes<const L: usize>(pub(super) [f64; L]);

impl<const L: usize> Lanes<L> {
    pub(super) const ZERO: Self = Self([0.0; L]);

    #[inline(always)]
    pub(super) fn splat(value: f64) -> Self {
        Self([value; L])
    }

    #[inline(always)]
    fn recip(self) -> Self {
        Self(from_fn(|l| self.0[l].recip()))
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Self(from_fn(|l| self.0[l].abs()))
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        Self(from_fn(|l| self.0[l].min(other.0[l])))
    }
}

macro_rules! lanewise {
    ($trait:ident, $method:ident, $op:tt) => {
        impl<const L: usize> $trait for Lanes<L> {
            type Output = Self;
            #[inline(always)]
            fn $method(self, other: Self) -> Self {
                Self(from_fn(|l| self.0[l] $op other.0[l]))
            }
        }
    };
}
lanewise!(Add, add, +);
lanewise!(Sub, sub, -);
lanewise!(Mul, mul, *);

impl<const L: usize> Mul<f64> for Lanes<L> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, other: f64) -> Self {
        Self(from_fn(|l| self.0[l] * other))
    }
}

impl<const L: usize> Neg for Lanes<L> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self(from_fn(|l| -self.0[l]))
    }
}

impl<const L: usize> AddAssign for Lanes<L> {
    #[inline(always)]
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl<const L: usize> SubAssign for Lanes<L> {
    #[inline(always)]
    fn sub_assign(&mut self, other: Self) {
        *self = *self - other;
    }
}

pub(super) type Matrix<const M: usize> = [[f64; M]; M];
type LaneMatrix<const M: usize, const L: usize> = [[Lanes<L>; M]; M];

/// Coefficients `1/k!` of the transition `T(δ) = exp(δ·shift)`.
pub(super) const TRANSITION: [f64; 3] = [1.0, 1.0, 0.5];
/// `Q̄(δ) = U(δ) diag(D(δ)) U(δ)ᵀ`: the off-diagonal coefficients of `U`.
/// `T(δ)⁻¹ U(δ) = U(−δ)`.
pub(super) const NOISE_FACTOR: [f64; 3] = [1.0, 0.5, 1.0 / 6.0];
/// The coefficients of `U(δ)⁻¹` at `−δ`. They are also those of `U(δ)⁻¹ T(δ)`
/// at `+δ`: an increment decorrelates about the midpoint of its interval.
const NOISE_WHITENER: [f64; 3] = [1.0, 0.5, 1.0 / 12.0];
/// `D(δ)ᵢ = NOISE_PIVOT[M−1−i] · δ^{2(M−1−i)+1}`.
pub(super) const NOISE_PIVOT: [f64; 3] = [1.0, 1.0 / 12.0, 1.0 / 720.0];

/// The upper-triangular matrix with entries `coefficients[j−i] · step^{j−i}`.
#[inline(always)]
pub(super) fn shift_matrix<const M: usize>(coefficients: &[f64; 3], step: f64) -> Matrix<M> {
    let mut powers = [1.0; M];
    for k in 1..M {
        powers[k] = powers[k - 1] * step;
    }
    from_fn(|i| {
        from_fn(|j| {
            if j >= i {
                coefficients[j - i] * powers[j - i]
            } else {
                0.0
            }
        })
    })
}

/// The diagonal of `Q̄(δ)`'s factor.
#[inline(always)]
pub(super) fn noise_pivots<const M: usize>(delta: f64) -> [f64; M] {
    from_fn(|i| {
        let k = M - 1 - i;
        NOISE_PIVOT[k] * delta.powi(2 * k as i32 + 1)
    })
}

/// `Q̄(1)₀₀`: the level variance a unit gap adds at unit `q`.
pub(super) fn unit_level_variance(order: usize) -> f64 {
    let factorial = (1..order).product::<usize>() as f64;
    ((2 * order - 1) as f64 * factorial * factorial).recip()
}

/// The process noise `Q̄(δ)` at unit `q`.
#[inline(always)]
pub(super) fn process_noise<const M: usize>(delta: f64) -> Matrix<M> {
    let mut powers = [delta; 5];
    for k in 1..5 {
        powers[k] = powers[k - 1] * delta;
    }
    let factorial = [1.0, 1.0, 2.0];
    from_fn(|i| {
        from_fn(|j| {
            let power = 2 * M - 2 - i - j;
            powers[power] / ((power + 1) as f64 * factorial[M - 1 - i] * factorial[M - 1 - j])
        })
    })
}

/// A positive semidefinite matrix as `U D Uᵀ`, `U` unit upper triangular.
#[derive(Clone, Copy)]
pub(super) struct Factor<const M: usize, const L: usize> {
    pub(super) unit: LaneMatrix<M, L>,
    pub(super) pivots: [Lanes<L>; M],
}

impl<const M: usize, const L: usize> Factor<M, L> {
    fn zero() -> Self {
        Self {
            unit: from_fn(|i| from_fn(|j| Lanes::splat(f64::from(u8::from(i == j))))),
            pivots: [Lanes::ZERO; M],
        }
    }

    /// `P ← T P Tᵀ` for unit upper-triangular `T`.
    #[inline(always)]
    fn transport(&mut self, transition: &Matrix<M>) {
        for i in 0..M {
            for j in i + 1..M {
                let mut entry = self.unit[i][j];
                for k in i + 1..=j {
                    entry += self.unit[k][j] * transition[i][k];
                }
                self.unit[i][j] = entry;
            }
        }
    }

    /// Condition on an observation of `hᵀα` with noise variance `noise > 0`,
    /// given `image = Uᵀh` (Bierman). Returns `P h` of the unconditioned
    /// matrix, `hᵀP h + noise`, and that variance's reciprocal.
    #[inline(always)]
    pub(super) fn observe(
        &mut self,
        image: [Lanes<L>; M],
        noise: Lanes<L>,
        noise_recip: Lanes<L>,
    ) -> ([Lanes<L>; M], Lanes<L>, Lanes<L>) {
        let mut covariance = [Lanes::ZERO; M];
        let mut variance = noise;
        let mut variance_recip = noise_recip;
        for j in 0..M {
            let scaled = self.pivots[j] * image[j];
            let next = variance + image[j] * scaled;
            let next_recip = next.recip();
            self.pivots[j] = self.pivots[j] * variance * next_recip;
            let carry = image[j] * variance_recip;
            for i in 0..j {
                let entry = self.unit[i][j];
                self.unit[i][j] = entry - carry * covariance[i];
                covariance[i] += entry * scaled;
            }
            covariance[j] = scaled;
            variance = next;
            variance_recip = next_recip;
        }
        (covariance, variance, variance_recip)
    }

    /// `P ← P + scale · v vᵀ` for `scale ≥ 0` (Agee and Turner).
    #[inline(always)]
    fn add_outer(&mut self, mut scale: Lanes<L>, mut vector: [Lanes<L>; M]) {
        for j in (0..M).rev() {
            let entry = vector[j];
            let weighted = scale * entry;
            let pivot = self.pivots[j] + weighted * entry;
            // A zero pivot means a zero direction before and after.
            let recip = Lanes(from_fn(|l| {
                if pivot.0[l] > 0.0 {
                    pivot.0[l].recip()
                } else {
                    0.0
                }
            }));
            let carry = weighted * recip;
            let kept = self.pivots[j] * recip;
            scale = Lanes(from_fn(|l| {
                if pivot.0[l] > 0.0 {
                    scale.0[l] * kept.0[l]
                } else {
                    scale.0[l]
                }
            }));
            for i in 0..j {
                vector[i] -= entry * self.unit[i][j];
                self.unit[i][j] += carry * vector[i];
            }
            self.pivots[j] = pivot;
        }
    }

    /// `P ← P + S` for a dense positive semidefinite `S`.
    fn add_dense(&mut self, mut dense: LaneMatrix<M, L>) {
        for j in (0..M).rev() {
            let pivot = Lanes(from_fn(|l| dense[j][j].0[l].max(0.0)));
            let column: [Lanes<L>; M] = from_fn(|i| {
                Lanes(from_fn(|l| {
                    if i <= j && pivot.0[l] > 0.0 {
                        dense[i][j].0[l] / pivot.0[l]
                    } else {
                        0.0
                    }
                }))
            });
            for i in 0..j {
                for k in 0..j {
                    dense[i][k] -= column[i] * column[k] * pivot;
                }
            }
            self.add_outer(pivot, column);
        }
    }

    pub(super) fn dense(&self) -> LaneMatrix<M, L> {
        from_fn(|i| {
            from_fn(|j| {
                let mut entry = Lanes::ZERO;
                for k in i.max(j)..M {
                    entry += self.unit[i][k] * self.unit[j][k] * self.pivots[k];
                }
                entry
            })
        })
    }
}

/// `A S Aᵀ` for symmetric `S` and `A = I − gain·e₀ᵀ`, whose leading entry is
/// passed separately because it is known without a subtraction.
#[inline(always)]
fn reduce<const M: usize, const L: usize>(
    symmetric: &LaneMatrix<M, L>,
    leading: Lanes<L>,
    gain: &[Lanes<L>; M],
) -> LaneMatrix<M, L> {
    let mut out = [[Lanes::ZERO; M]; M];
    for i in 0..M {
        let row: [Lanes<L>; M] = from_fn(|j| {
            if i == 0 {
                leading * symmetric[0][j]
            } else {
                symmetric[i][j] - gain[i] * symmetric[0][j]
            }
        });
        out[i][0] = row[0] * leading;
        for j in 1..=i {
            out[i][j] = row[j] - row[0] * gain[j];
        }
        for j in 0..i {
            out[j][i] = out[i][j];
        }
    }
    out
}

/// `T S Tᵀ + noise · scale` for symmetric `S` and upper-triangular `T`.
#[inline(always)]
fn propagate<const M: usize, const L: usize>(
    symmetric: &LaneMatrix<M, L>,
    transition: &Matrix<M>,
    noise: &Matrix<M>,
    scale: Lanes<L>,
) -> LaneMatrix<M, L> {
    let half: LaneMatrix<M, L> = from_fn(|i| {
        from_fn(|j| {
            let mut entry = symmetric[i][j];
            for k in i + 1..M {
                entry += symmetric[k][j] * transition[i][k];
            }
            entry
        })
    });
    let mut out = [[Lanes::ZERO; M]; M];
    for i in 0..M {
        for j in 0..=i {
            let mut entry = half[i][j] + scale * noise[i][j];
            for k in j + 1..M {
                entry += half[i][k] * transition[j][k];
            }
            out[i][j] = entry;
            out[j][i] = entry;
        }
    }
    out
}

/// `Σ ln F` as one running product whose exponent is split off at every step:
/// one logarithm per pass, and no rounding from adding logarithms.
#[derive(Clone, Copy)]
struct LogProduct<const L: usize> {
    significand: Lanes<L>,
    exponent: [i64; L],
}

impl<const L: usize> LogProduct<L> {
    const EXPONENT_BITS: u64 = 0x7ff << 52;
    const EXPONENT_BIAS: i64 = 1023;

    #[inline(always)]
    fn push(&mut self, factor: Lanes<L>) {
        let bits: [u64; L] = from_fn(|l| (self.significand.0[l] * factor.0[l]).to_bits());
        for l in 0..L {
            self.exponent[l] +=
                ((bits[l] & Self::EXPONENT_BITS) >> 52) as i64 - Self::EXPONENT_BIAS;
        }
        self.significand = Lanes(from_fn(|l| {
            f64::from_bits((bits[l] & !Self::EXPONENT_BITS) | ((Self::EXPONENT_BIAS as u64) << 52))
        }));
    }

    fn ln(self) -> [f64; L] {
        from_fn(|l| self.significand.0[l].ln() + self.exponent[l] as f64 * std::f64::consts::LN_2)
    }
}

/// The sums over the proper innovations `v_t ~ N(0, σ²F_t)` that the restricted
/// likelihood and its derivatives are made of. A dot is `∂/∂ρ`.
pub(super) struct InnovationSums<const L: usize> {
    /// `Σ ln F`.
    pub(super) log_variance: [f64; L],
    /// `Σ N₀₀/F = −Σ ∂ ln F/∂ρ`.
    pub(super) process_share: Lanes<L>,
    /// `Σ (E₀₀ + r)/F`, the complement of `process_share` in the mode count.
    pub(super) observation_share: Lanes<L>,
    /// `Σ ∂² ln F/∂ρ²`.
    pub(super) log_variance_curvature: Lanes<L>,
    /// `Σ v²/F`.
    pub(super) energy: Lanes<L>,
    /// `Σ ∂(v²/F)/∂ρ`.
    pub(super) energy_slope: Lanes<L>,
    /// `Σ v²/F − ∂(v²/F)/∂ρ`, summed without the subtraction.
    pub(super) energy_complement: Lanes<L>,
    /// `Σ ∂²(v²/F)/∂ρ²`.
    pub(super) energy_curvature: Lanes<L>,
    /// `Σ |2 v v̇/F|`: the size of the terms of either sign in `energy_slope`.
    pub(super) energy_slope_size: Lanes<L>,
    /// `Σ y²/F`: what the innovations would be if the fit explained nothing.
    pub(super) response_energy: Lanes<L>,
    /// The smallest innovation variance met.
    pub(super) least_variance: Lanes<L>,
}

/// Filtered moments of every node, packed for the smoother.
///
/// `mean` holds `M` values per node and `factor` the upper triangle of the
/// covariance's `U D Uᵀ` factor, row by row with the pivots on the diagonal.
/// The smoother overwrites both with smoothed moments.
pub(super) struct Moments<const M: usize> {
    pub(super) mean: Vec<f64>,
    pub(super) factor: Vec<f64>,
    /// The largest rounding error that cancellation leaves in a filtered mean
    /// component, estimated in units of that component's filtered standard
    /// deviation at `σ² = 1`.
    pub(super) mean_rounding: f64,
}

impl<const M: usize> Moments<M> {
    pub(super) const PACKED: usize = M * (M + 1) / 2;

    pub(super) fn with_capacity(nodes: usize) -> Self {
        Self {
            mean: Vec::with_capacity(M * nodes),
            factor: Vec::with_capacity(Self::PACKED * nodes),
            mean_rounding: 0.0,
        }
    }

    fn push<const L: usize>(
        &mut self,
        mean: &[Lanes<L>; M],
        correction: &[Lanes<L>; M],
        observation_part: &Factor<M, L>,
        process_part: &LaneMatrix<M, L>,
    ) {
        let mut factor = *observation_part;
        factor.add_dense(*process_part);
        let covariance = factor.dense();
        for i in 0..M {
            self.mean.push(mean[i].0[0]);
            let variance = covariance[i][i].0[0];
            if variance > 0.0 {
                // What a correction larger than the mean it leaves has cancelled.
                // The last digit of the mean itself is no loss, however small
                // the noise.
                let cancelled = correction[i].0[0].abs() - mean[i].0[0].abs();
                self.mean_rounding = self
                    .mean_rounding
                    .max(0.5 * f64::EPSILON * cancelled / variance.sqrt());
            }
            self.factor.push(factor.pivots[i].0[0]);
            for j in i + 1..M {
                self.factor.push(factor.unit[i][j].0[0]);
            }
        }
    }

    pub(super) fn factor_at(&self, node: usize) -> Factor<M, 1> {
        let mut factor = Factor::zero();
        let mut at = node * Self::PACKED;
        for i in 0..M {
            factor.pivots[i] = Lanes::splat(self.factor[at]);
            for j in i + 1..M {
                factor.unit[i][j] = Lanes::splat(self.factor[at + j - i]);
            }
            at += M - i;
        }
        factor
    }
}

/// One pass over the nodes at process-to-observation variance ratios
/// `q = 1/λ`. `moments` receives the filtered moments of the first lane.
pub(super) fn run<const M: usize, const L: usize>(
    nodes: &[PooledNode],
    q: [f64; L],
    mut moments: Option<&mut Moments<M>>,
) -> InnovationSums<L> {
    let q = Lanes(q);
    // The filtered mean and its first two derivatives.
    let mut mean = [[Lanes::<L>::ZERO; M]; 3];
    let mut observation_part = Factor::<M, L>::zero();
    let mut process_part = [[Lanes::<L>::ZERO; M]; M];
    // ∂²P/∂ρ².
    let mut curvature_part = [[Lanes::<L>::ZERO; M]; M];

    let mut log_variance = LogProduct {
        significand: Lanes::splat(1.0),
        exponent: [0; L],
    };
    let mut sums = InnovationSums {
        log_variance: [0.0; L],
        process_share: Lanes::ZERO,
        observation_share: Lanes::ZERO,
        log_variance_curvature: Lanes::ZERO,
        energy: Lanes::ZERO,
        energy_slope: Lanes::ZERO,
        energy_complement: Lanes::ZERO,
        energy_curvature: Lanes::ZERO,
        energy_slope_size: Lanes::ZERO,
        response_energy: Lanes::ZERO,
        least_variance: Lanes::splat(f64::INFINITY),
    };

    for (t, node) in nodes.iter().enumerate() {
        let noise = node.w.recip();
        let innovation = Lanes::splat(node.y) - mean[0][0];
        let innovation_slope = -mean[1][0];
        let innovation_curvature = -mean[2][0];

        let level_image = observation_part.unit[0];
        let (covariance, observed, observed_recip) =
            observation_part.observe(level_image, Lanes::splat(noise), Lanes::splat(node.w));
        let process_level = process_part[0][0];

        let gain: [Lanes<L>; M];
        let leading: Lanes<L>;
        // `gain − covariance/observed`, the direction in which the applied gain
        // departs from the one that is optimal for `E` alone.
        let excess: [Lanes<L>; M];
        if t < M {
            let mut slopes = [0.0; 2];
            for (slope, earlier) in slopes.iter_mut().zip(&nodes[..t]) {
                *slope = (node.x - earlier.x).recip();
            }
            let diffuse = [1.0, slopes[0] + slopes[1], 2.0 * slopes[0] * slopes[1]];
            gain = from_fn(|i| Lanes::splat(diffuse[i]));
            leading = Lanes::ZERO;
            excess = from_fn(|i| {
                if i == 0 {
                    observed_recip * noise
                } else {
                    gain[i] - covariance[i] * observed_recip
                }
            });
            for i in 0..M {
                mean[0][i] += gain[i] * innovation;
            }
            curvature_part = reduce(&curvature_part, leading, &gain);
        } else {
            let variance = observed + process_level;
            let recip = variance.recip();
            gain = from_fn(|i| (covariance[i] + process_part[i][0]) * recip);
            leading = recip * noise;
            excess = from_fn(|i| {
                if i == 0 {
                    process_level * noise * observed_recip * recip
                } else {
                    (process_part[i][0] - covariance[i] * observed_recip * process_level) * recip
                }
            });

            let process_ratio = process_level * recip;
            let curvature_ratio = curvature_part[0][0] * recip;
            // ∂(P e₀) and ∂²(P e₀) carried through A, and the gain's
            // derivatives K̇ = slope/F, K̈.
            let slope: [Lanes<L>; M] = from_fn(|i| {
                if i == 0 {
                    -(leading * process_level)
                } else {
                    gain[i] * process_level - process_part[i][0]
                }
            });
            let gain_slope: [Lanes<L>; M] = from_fn(|i| slope[i] * recip);
            let gain_curvature: [Lanes<L>; M] = from_fn(|i| {
                let bent = if i == 0 {
                    leading * curvature_part[0][0]
                } else {
                    curvature_part[i][0] - gain[i] * curvature_part[0][0]
                };
                bent * recip + gain_slope[i] * process_ratio * 2.0
            });
            for i in 0..M {
                mean[2][i] += gain[i] * innovation_curvature
                    + gain_slope[i] * innovation_slope * 2.0
                    + gain_curvature[i] * innovation;
                mean[1][i] += gain[i] * innovation_slope + gain_slope[i] * innovation;
                mean[0][i] += gain[i] * innovation;
            }
            curvature_part = reduce(&curvature_part, leading, &gain);
            for i in 0..M {
                for j in 0..M {
                    curvature_part[i][j] -= slope[i] * gain_slope[j] * 2.0;
                }
            }

            log_variance.push(variance);
            sums.least_variance = sums.least_variance.min(variance);
            let observed_ratio = observed * recip;
            sums.process_share += process_ratio;
            sums.observation_share += observed_ratio;
            sums.log_variance_curvature += curvature_ratio - process_ratio * process_ratio;
            let scaled = innovation * recip;
            let energy = innovation * scaled;
            let cross = scaled * innovation_slope * 2.0;
            sums.energy += energy;
            sums.energy_slope += cross + energy * process_ratio;
            sums.energy_complement += energy * observed_ratio - cross;
            sums.energy_slope_size += cross.abs();
            sums.energy_curvature += (innovation_slope * innovation_slope * recip
                + scaled * innovation_curvature
                + cross * process_ratio
                + energy * process_ratio * process_ratio)
                * 2.0
                - energy * curvature_ratio;
            sums.response_energy += recip * (node.y * node.y);
        }
        observation_part.add_outer(observed, excess);
        process_part = reduce(&process_part, leading, &gain);

        if let Some(moments) = moments.as_deref_mut() {
            let correction = gain.map(|entry| entry * innovation);
            moments.push(&mean[0], &correction, &observation_part, &process_part);
        }

        if let Some(next) = nodes.get(t + 1) {
            let delta = next.x - node.x;
            let transition = shift_matrix::<M>(&TRANSITION, delta);
            let noise = process_noise::<M>(delta);
            for order in &mut mean {
                for i in 0..M {
                    for k in i + 1..M {
                        let carried = order[k] * transition[i][k];
                        order[i] += carried;
                    }
                }
            }
            observation_part.transport(&transition);
            process_part = propagate(&process_part, &transition, &noise, q);
            curvature_part = propagate(&curvature_part, &transition, &noise, q);
        }
    }
    sums.log_variance = log_variance.ln();
    sums
}

/// The Gaussian law of a state given everything on one side of it and the
/// state at the next node: covariance `factor`, and mean
/// `known · a + next · α_next` for whatever `a` the caller's `C` columns of
/// `known` multiply.
pub(super) struct Conditional<const M: usize, const C: usize> {
    pub(super) factor: Factor<M, 1>,
    pub(super) known: [[f64; C]; M],
    pub(super) next: Matrix<M>,
}

impl<const M: usize, const C: usize> Conditional<M, C> {
    /// The law of a state given only the next one, `delta` ahead: the reversed
    /// increment `α = T⁻¹(α_next − η)`.
    pub(super) fn from_next(delta: f64, q: f64) -> Self {
        Self {
            factor: noise_factor(-delta, noise_pivots(delta), q),
            known: [[0.0; C]; M],
            next: shift_matrix(&TRANSITION, -delta),
        }
    }

    /// Condition on `known·a + next·α_next = rowᵀα + noise`.
    pub(super) fn observe(
        &mut self,
        row: &[f64; M],
        noise: f64,
        known: &[f64; C],
        next: &[f64; M],
    ) {
        let image = from_fn(|j| {
            let mut entry = Lanes::ZERO;
            for i in 0..=j {
                entry += self.factor.unit[i][j] * row[i];
            }
            entry
        });
        let (covariance, _, recip) =
            self.factor
                .observe(image, Lanes::splat(noise), Lanes::splat(noise.recip()));
        let gain: [f64; M] = from_fn(|i| (covariance[i] * recip).0[0]);
        correct(&mut self.known, row, &gain, known);
        correct(&mut self.next, row, &gain, next);
    }

    /// Condition on the state `delta` ahead through the increment between them,
    /// one independent component of the increment at a time.
    pub(super) fn observe_next(&mut self, delta: f64, q: f64) {
        let here = shift_matrix::<M>(&NOISE_WHITENER, delta);
        let ahead = shift_matrix::<M>(&NOISE_WHITENER, -delta);
        let pivots = noise_pivots::<M>(delta);
        for i in 0..M {
            self.observe(&here[i], q * pivots[i], &[0.0; C], &ahead[i]);
        }
    }
}

/// `U(step) · q·pivots · U(step)ᵀ`.
pub(super) fn noise_factor<const M: usize>(step: f64, pivots: [f64; M], q: f64) -> Factor<M, 1> {
    let unit = shift_matrix::<M>(&NOISE_FACTOR, step);
    Factor {
        unit: unit.map(|row| row.map(Lanes::splat)),
        pivots: pivots.map(|pivot| Lanes::splat(q * pivot)),
    }
}

/// `map ← map + gain · (target − rowᵀ map)`.
fn correct<const M: usize, const C: usize>(
    map: &mut [[f64; C]; M],
    row: &[f64; M],
    gain: &[f64; M],
    target: &[f64; C],
) {
    let residual: [f64; C] =
        from_fn(|j| target[j] - (0..M).map(|i| row[i] * map[i][j]).sum::<f64>());
    for i in 0..M {
        for j in 0..C {
            map[i][j] += gain[i] * residual[j];
        }
    }
}
