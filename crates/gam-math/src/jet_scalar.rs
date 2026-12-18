//! Order-specific Taylor-jet SCALAR algebras (#932 cutover, doc §A).
//!
//! [`crate::jet_tower::Tower4`] carries the full value/gradient/Hessian/`t3`/`t4`
//! tensor stack: it answers EVERY channel a `gam_models::row_kernel::RowKernel`
//! consumer can ask for, but at `K = 9` that is a ~50 KiB per-row object whose
//! by-value copies overflowed the stack and timed out the location-scale fit.
//! The cutover therefore does NOT instantiate the dense `Tower4<9>` per row; it
//! carries, per consumer, only the one channel that consumer serves:
//!
//! | consumer | channel | scalar here | K=9 size |
//! |---|---|---|---|
//! | inner Newton / `row_kernel` | `(v, g, H)` | [`Order2`] | 728 B |
//! | `row_third_contracted(dir)` | `Σ_c ℓ_{abc} dir_c` | [`OneSeed`] | 1.46 KiB |
//! | `row_fourth_contracted(u, v)` | `Σ_{cd} ℓ_{abcd} u_c v_d` | [`TwoSeed`] | 2.8 KiB |
//!
//! Each is built on [`Order2`] (value/grad/Hessian), which is the production
//! [`crate::jet_tower::Tower2`] re-expressed behind a generic interface: a row
//! loss written ONCE against [`JetScalar`] re-instantiates at whatever order /
//! representation a consumer needs, with the contraction folded INTO the
//! differentiation (the nilpotent ε / δ directions), so `t3` / `t4` are never
//! materialised. The single source of truth is the same one expression — the
//! genus of #736 cross-block drift cannot reappear because there is no separate
//! channel to forget.
//!
//! # Why each scalar is exact (doc §A.1–A.3)
//!
//! * [`Order2`] is the order-≤2 truncation of the Leibniz / Faà di Bruno rules.
//!   Those order-2 terms read ONLY the order-≤2 channels of their inputs (see
//!   [`crate::jet_tower::Tower4::mul`]: `out.h[i][j]` never touches `t3`/`t4`),
//!   so its `(v, g, H)` is BIT-IDENTICAL to a full `Tower4<K>` — and identical
//!   to [`crate::jet_tower::Tower2`], over which it is a thin newtype.
//! * [`OneSeed`] carries an [`Order2`] base plus one nilpotent ε (`ε² = 0`)
//!   holding another [`Order2`]. Seeding ε with the fixed direction `u` makes the
//!   ε-component of the Hessian channel the contracted third `Σ_c ℓ_{abc} u_c`
//!   (the nilpotent implements `d/dτ|₀` of `ℓ_{ab}(p + τu)` exactly).
//! * [`TwoSeed`] carries an [`Order2`] base plus ε, δ (`ε² = δ² = 0`, `εδ`
//!   retained) — four [`Order2`] parts. Seeding ε, δ with `u, v` makes the
//!   εδ-component of the Hessian channel the contracted fourth
//!   `Σ_{cd} ℓ_{abcd} u_c v_d` (the single mixed `∂_σ∂_ρ|₀` term, no `σ²`/`ρ²`
//!   contamination).
//!
//! # Stability discipline
//!
//! As in [`crate::jet_tower`], humans own primitive stability and the algebra
//! owns combinatorics: tail-critical special functions enter ONLY as
//! hand-certified `[f64; 5]` derivative stacks through [`crate::nested_dual::JetField::compose_unary`]
//! (each scalar consumes the leading entries its order needs), never by
//! differentiating an unstable primal.
//!
//! # Production scalars and the test-only all-channels oracle
//!
//! The `JetScalar` trait below is production: it is the bound on the canonical
//! [`crate::jet_tower::RowProgram::eval`] seam a family row loss is written
//! against. The order-specific scalars that *consume* it —
//! [`Order2`] (value/grad/Hessian), [`OneSeed`] (contracted third) and
//! [`TwoSeed`] (contracted fourth) — are production: the survival location-scale
//! `RowKernel<9>` builds its joint Hessian / directional derivatives through them
//! (`survival::location_scale::row_kernel`), paying only the small packed scalar
//! per row instead of the ~50 KiB dense [`crate::jet_tower::Tower4`].
//!
//! The [`crate::jet_tower::Tower4`] all-channels `JetScalar` impl is test-only: it
//! is the oracle that pins the contracted scalars against the dense
//! value/grad/Hessian/`t3`/`t4` truth, so it lives in the `#[cfg(test)]` module.

/// Symmetric coefficient operator used by the universal quadratic-form jet
/// primitive.
///
/// Implementations own representation-specific matrix access (diagonal,
/// dense, low rank, structured, or matrix free). Jet scalars own the one
/// derivative rule for `x' A x`; callers never spell its chain rule.
pub trait SymmetricQuadraticCoefficients {
    /// Input-space dimension of the symmetric operator.
    fn dimension(&self) -> usize;

    /// Compute `output = A * input` without materializing `A`.
    fn multiply(&self, input: &[f64], output: &mut [f64]);

    /// One symmetric coefficient `A[row, column]`.
    fn coefficient(&self, row: usize, column: usize) -> f64;

    /// Evaluate the primal quadratic form without materializing the input as a
    /// separate `f64` vector. Structured operators should override this to
    /// preserve their representation's natural complexity (for example O(KR)
    /// for a K-by-R low-rank factor).
    fn quadratic_value<T, F>(&self, inputs: &[T], value: F) -> f64
    where
        F: Fn(&T) -> f64,
    {
        assert_eq!(
            inputs.len(),
            self.dimension(),
            "symmetric quadratic-form dimension mismatch"
        );
        let mut out = 0.0;
        for row in 0..inputs.len() {
            let row_value = value(&inputs[row]);
            out += self.coefficient(row, row) * row_value * row_value;
            for column in row + 1..inputs.len() {
                out += 2.0 * self.coefficient(row, column) * row_value * value(&inputs[column]);
            }
        }
        out
    }
}

/// A truncated-Taylor scalar carrying derivatives in `K` primaries.
///
/// All concrete scalars here ([`Order2`], [`OneSeed`], [`TwoSeed`]) and the full
/// [`crate::jet_tower::Tower4`] implement the SAME algebra; only the carried
/// channel set differs. A row loss written once against this interface yields a
/// different channel set per instantiation, all exact for the channel they serve
/// (doc §A.0).
pub trait JetScalar<const K: usize>: crate::nested_dual::JetField + Copy {
    /// A constant: value `c`, every derivative channel zero.
    fn constant(c: f64) -> Self;

    /// The seeded variable `p_axis` at value `x`: unit first derivative in slot
    /// `axis`, all higher channels zero. (The nilpotent / cross channels of the
    /// directional scalars are seeded zero — callers set ε/δ directions through
    /// the scalar-specific [`OneSeed::seed_direction`] / [`TwoSeed::seed`].)
    fn variable(x: f64, axis: usize) -> Self;

    /// `inputsᵀ A inputs`, from `mul`, `add` and `scale`.
    fn symmetric_quadratic_form<C: SymmetricQuadraticCoefficients>(
        inputs: &[Self],
        coefficients: &C,
    ) -> Self {
        assert_eq!(
            inputs.len(),
            coefficients.dimension(),
            "symmetric quadratic-form dimension mismatch"
        );
        let mut out = Self::constant(0.0);
        for row in 0..inputs.len() {
            let diagonal = inputs[row].mul(&inputs[row]);
            out = out.add(&diagonal.scale(coefficients.coefficient(row, row)));
            for column in row + 1..inputs.len() {
                let cross = inputs[row].mul(&inputs[column]);
                out = out.add(&cross.scale(2.0 * coefficients.coefficient(row, column)));
            }
        }
        out
    }

    /// Evaluate `sum_i weights[i] * inputs[i]` in one semantic primitive.
    fn linear_combination(inputs: &[Self], weights: &[f64]) -> Self {
        assert_eq!(
            inputs.len(),
            weights.len(),
            "linear-combination dimension mismatch"
        );
        inputs
            .iter()
            .zip(weights)
            .fold(Self::constant(0.0), |sum, (input, &weight)| sum.add(&input.scale(weight)))
    }

    /// Add a primal constant without changing derivative channels.
    fn add_constant(&self, constant: f64) -> Self {
        self.add(&Self::constant(constant))
    }

    /// Evaluate `self * right + addend` in one semantic primitive.
    fn multiply_add(&self, right: &Self, addend: &Self) -> Self {
        self.mul(right).add(addend)
    }

    // The scalar-field algebra — `value`, `add`, `sub`, `mul`, `neg`, `scale`,
    // and the single Faà di Bruno `compose_unary([f64; 5])` — is declared ONCE on
    // the shared [`crate::nested_dual::JetField`] supertrait, so it is not
    // re-declared here. The value/composition convention is identical
    // (`u = self.value()`, the `[f64; 5]` stack shape
    // [`crate::jet_tower::Tower4`] consumes). The helpers below build on it.

    /// `e^self`. Convenience for tame arguments (see module stability note).
    fn exp(&self) -> Self {
        let e = self.value().exp();
        self.compose_unary([e, e, e, e, e])
    }

    /// `√self`. Caller guarantees positivity.
    fn sqrt(&self) -> Self {
        self.compose_unary(crate::jet_tower::sqrt_derivative_stack(self.value()))
    }

    /// `ln(self)`. Caller guarantees positivity. Same derivative stack
    /// [`crate::jet_tower::Tower4::ln`] uses, so any program written over both
    /// matches term-for-term.
    fn ln(&self) -> Self {
        let u = self.value();
        let r = 1.0 / u;
        self.compose_unary([u.ln(), r, -r * r, 2.0 * r * r * r, -6.0 * r * r * r * r])
    }

    /// `1/self`.
    fn recip(&self) -> Self {
        let r = 1.0 / self.value();
        let r2 = r * r;
        self.compose_unary([r, -r2, 2.0 * r2 * r, -6.0 * r2 * r2, 24.0 * r2 * r2 * r])
    }

    /// `self^a` for real exponent `a`. Caller guarantees a positive base.
    /// Mirrors [`crate::jet_tower::Tower4::powf`] (falling-factorial stack).
    fn powf(&self, a: f64) -> Self {
        self.compose_unary(crate::jet_tower::power_derivative_stack(self.value(), a))
    }

    /// `ln Γ(self)`. Caller guarantees a positive argument. Uses the SAME
    /// hand-certified derivative stack [`crate::jet_tower::Tower4::ln_gamma`]
    /// consumes (`crate::polygamma::ln_gamma_derivative_stack`), so any
    /// program written over both matches term-for-term.
    fn ln_gamma(&self) -> Self {
        self.compose_unary(crate::polygamma::ln_gamma_derivative_stack(self.value()))
    }

    /// `ψ(self) = d/dx ln Γ(x)` (digamma). Caller guarantees a positive
    /// argument. Same hand-certified stack
    /// `crate::polygamma::polygamma_stack`.
    fn digamma(&self) -> Self {
        self.compose_unary(crate::polygamma::polygamma_stack(self.value(), 5))
    }
}

/// Lift a fixed-width primary jet through an independent second-order
/// direction. Primary variables live in the inner scalar; constructing one
/// must not seed the outer direction, which is reserved for a family or
/// hyperparameter derivative selected by the caller.
impl<S, const K: usize> JetScalar<K> for crate::nested_dual::Dual2<S>
where
    S: JetScalar<K>,
{
    #[inline]
    fn constant(c: f64) -> Self {
        Self {
            v: S::constant(c),
            g: S::constant(0.0),
            h: S::constant(0.0),
        }
    }

    #[inline]
    fn variable(x: f64, axis: usize) -> Self {
        Self {
            v: S::variable(x, axis),
            g: S::constant(0.0),
            h: S::constant(0.0),
        }
    }
}

// ── Order2<K> ergonomic operator overloads (doc §A.1) ───────────────────
//
// The dispersion-family row NLLs are written with `+`/`-`/`*` operators over
// the primaries (mirroring how they read as `Tower4` expressions). These
// delegate channel-for-channel to the inner `Tower2` arithmetic (which has
// `Add`/`Mul`; `Sub`/`Neg` are expressed as `+ (-1)·rhs` exactly as the
// `crate::nested_dual::JetField::sub` / `crate::nested_dual::JetField::neg` impls do), so an `Order2` expression is
// bit-identical to the same `Tower4` expression's order-≤2 channels.

impl<const K: usize> std::ops::Add for Order2<K> {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Order2(self.0 + o.0)
    }
}

impl<const K: usize> std::ops::Add<f64> for Order2<K> {
    type Output = Self;
    #[inline]
    fn add(self, c: f64) -> Self {
        Order2(self.0 + c)
    }
}

impl<const K: usize> std::ops::Sub for Order2<K> {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Order2(self.0 + o.0.scale(-1.0))
    }
}

impl<const K: usize> std::ops::Sub<f64> for Order2<K> {
    type Output = Self;
    #[inline]
    fn sub(self, c: f64) -> Self {
        Order2(self.0 + (-c))
    }
}

impl<const K: usize> std::ops::Mul for Order2<K> {
    type Output = Self;
    #[inline]
    fn mul(self, o: Self) -> Self {
        Order2(crate::jet_tower::Tower2::mul(&self.0, &o.0))
    }
}

impl<const K: usize> std::ops::Mul<f64> for Order2<K> {
    type Output = Self;
    #[inline]
    fn mul(self, c: f64) -> Self {
        Order2(self.0.scale(c))
    }
}

impl<const K: usize> std::ops::Neg for Order2<K> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Order2(self.0.scale(-1.0))
    }
}

// ── Order2<K>: value / gradient / Hessian (doc §A.1) ────────────────────

/// Truncated SECOND-order scalar: value `v`, gradient `g_a`, Hessian `H_{ab}`.
///
/// This is a thin newtype over the production [`crate::jet_tower::Tower2`], so
/// its `(v, g, H)` channels are obtained by the SAME formulas — and are
/// therefore bit-identical to both [`crate::jet_tower::Tower2`] and the order-≤2
/// channels of a full [`crate::jet_tower::Tower4`] (doc §A.1, "Bit-identity with
/// the full tower"). The wrapper exists only to satisfy the generic
/// [`JetScalar`] interface (the `compose_unary` / `add` / `sub` / `neg` /
/// `recip` the trait demands, which `Tower2` does not expose by that shape) —
/// every channel is delegated to `Tower2` arithmetic unchanged.
#[derive(Clone, Copy, Debug)]
pub struct Order2<const K: usize>(pub crate::jet_tower::Tower2<K>);

impl<const K: usize> Order2<K> {
    /// Read the gradient channel `g_a = ∂ℓ/∂p_a`.
    #[inline]
    #[must_use]
    pub fn g(&self) -> &[f64; K] {
        &self.0.g
    }

    /// Read the Hessian channel.
    #[inline]
    #[must_use]
    pub fn h(&self) -> &[[f64; K]; K] {
        &self.0.h
    }

    /// Consume the jet and move out its value, gradient, and Hessian channels.
    #[inline]
    #[must_use]
    pub fn into_channels(self) -> (f64, [f64; K], [[f64; K]; K]) {
        let crate::jet_tower::Tower2 { v, g, h } = self.0;
        (v, g, h)
    }
}

impl<const K: usize> JetScalar<K> for Order2<K> {
    fn constant(c: f64) -> Self {
        Order2(crate::jet_tower::Tower2::constant(c))
    }
    fn variable(x: f64, axis: usize) -> Self {
        Order2(crate::jet_tower::Tower2::variable(x, axis))
    }

    #[inline(always)]
    fn linear_combination(inputs: &[Self], weights: &[f64]) -> Self {
        assert_eq!(inputs.len(), weights.len());
        let mut out = crate::jet_tower::Tower2::zero();
        for (input, &weight) in inputs.iter().zip(weights) {
            out.v += input.0.v * weight;
        }
        for primary in 0..K {
            for (input, &weight) in inputs.iter().zip(weights) {
                out.g[primary] += input.0.g[primary] * weight;
            }
            for other in primary..K {
                for (input, &weight) in inputs.iter().zip(weights) {
                    out.h[primary][other] += input.0.h[primary][other] * weight;
                }
                out.h[other][primary] = out.h[primary][other];
            }
        }
        Order2(out)
    }

    #[inline(always)]
    fn add_constant(&self, constant: f64) -> Self {
        let mut out = *self;
        out.0.v += constant;
        out
    }

    #[inline(always)]
    fn multiply_add(&self, right: &Self, addend: &Self) -> Self {
        let mut out = crate::jet_tower::Tower2::zero();
        out.v = self.0.v * right.0.v + addend.0.v;
        for primary in 0..K {
            out.g[primary] =
                self.0.v * right.0.g[primary] + self.0.g[primary] * right.0.v + addend.0.g[primary];
            for other in primary..K {
                let channel = self.0.v * right.0.h[primary][other]
                    + self.0.g[primary] * right.0.g[other]
                    + self.0.g[other] * right.0.g[primary]
                    + self.0.h[primary][other] * right.0.v
                    + addend.0.h[primary][other];
                out.h[primary][other] = channel;
                out.h[other][primary] = channel;
            }
        }
        Order2(out)
    }
}

impl<const K: usize> crate::nested_dual::JetField for Order2<K> {
    fn value(&self) -> f64 {
        self.0.v
    }
    fn add(&self, o: &Self) -> Self {
        Order2(self.0 + o.0)
    }
    fn sub(&self, o: &Self) -> Self {
        // Tower2 has no Sub op; subtract by adding the negation, matching
        // Tower4::sub (self + o.scale(-1.0)).
        Order2(self.0 + o.0.scale(-1.0))
    }
    fn mul(&self, o: &Self) -> Self {
        Order2(crate::jet_tower::Tower2::mul(&self.0, &o.0))
    }
    fn neg(&self) -> Self {
        Order2(self.0.scale(-1.0))
    }
    fn scale(&self, s: f64) -> Self {
        Order2(self.0.scale(s))
    }
    fn compose_unary(&self, d: [f64; 5]) -> Self {
        // Order-≤2 reads only [f, f', f''] of the stack.
        Order2(self.0.compose_unary([d[0], d[1], d[2]]))
    }
    fn constant_like(&self, v: f64) -> Self {
        // `Tower2::compose_unary([v, 0, 0])` writes `v` and then multiplies
        // every gradient/Hessian channel by an exact zero; skip the K + K²
        // multiply-adds and construct the constant. (#932)
        <Self as JetScalar<K>>::constant(v)
    }
    fn with_value(&self, v: f64) -> Self {
        let mut out = *self;
        out.0.v = v;
        out
    }
}

/// Compile-time-symbolic value/gradient/Hessian of one local row atom.
///
/// The Hessian stores only its upper triangle, in row-major triangular order.
/// Instances are emitted by `gam-row-macros`; unlike a runtime forward jet,
/// they contain only final live channels and therefore introduce no seeded
/// identity arrays, dependency masks, or zero arithmetic.
#[derive(Clone, Copy, Debug)]
pub struct StaticOrder2Atom<const N: usize, const H: usize> {
    value: f64,
    gradient: [f64; N],
    hessian: [f64; H],
}

impl<const N: usize, const H: usize> StaticOrder2Atom<N, H> {
    /// Construct a generated atom. `H` must equal `N(N+1)/2`.
    #[inline(always)]
    #[must_use]
    pub fn new(value: f64, gradient: [f64; N], hessian: [f64; H]) -> Self {
        assert!(H == N * (N + 1) / 2, "invalid packed order-two shape");
        Self {
            value,
            gradient,
            hessian,
        }
    }

    /// Scalar value of the generated atom.
    #[inline(always)]
    #[must_use]
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Generated local gradient.
    #[inline(always)]
    #[must_use]
    pub fn gradient(&self) -> [f64; N] {
        self.gradient
    }

    /// Generated local Hessian entry. The matrix is symmetric.
    #[inline(always)]
    #[must_use]
    pub fn hessian_at(&self, row: usize, column: usize) -> f64 {
        assert!(
            row < N && column < N,
            "static atom Hessian axis out of range"
        );
        let (row, column) = if row <= column {
            (row, column)
        } else {
            (column, row)
        };
        let index = row * (2 * N - row + 1) / 2 + column - row;
        self.hessian[index]
    }
}

// ── OneSeed<K>: one-seed directional, contracted third (doc §A.2) ───────

/// One-seed directional scalar: an [`Order2`] base plus ONE nilpotent ε
/// (`ε² = 0`) whose coefficient is itself an [`Order2`].
///
/// A scalar is `s = base + ε·eps`. Arithmetic is the `ε² = 0` truncation of the
/// product (doc §A.2): the base parts multiply as ordinary [`Order2`] products,
/// and the ε-coefficient picks up `a.base·b.eps + a.eps·b.base`. Composition
/// pushes ε through one extra outer derivative.
///
/// Seed each primary with [`seed_direction`](Self::seed_direction): the base is
/// the usual seeded variable (carrying `e_a` for the Hessian channel) and the
/// ε-coefficient is the FIXED contraction direction `u_a` (a constant). Then the
/// ε-component of the evaluated Hessian channel is the contracted third
/// `[eps.h][a][b] = Σ_c ℓ_{abc} u_c` — exactly `row_third_contracted(dir = u)`,
/// without materialising `t3`.
#[derive(Clone, Copy, Debug)]
pub struct OneSeed<const K: usize> {
    /// The `ε⁰` part: value / gradient / Hessian of `ℓ`.
    pub base: Order2<K>,
    /// The `ε¹` part: value / gradient / Hessian of the ε-coefficient. After a
    /// `seed_direction(u)` evaluation, `eps.h[a][b] = Σ_c ℓ_{abc} u_c`.
    pub eps: Order2<K>,
}

impl<const K: usize> OneSeed<K> {
    /// Seed primary `axis` at value `x` with ε-direction component `u_axis`:
    /// `p_axis = p_axis⁰ + x-seed + ε·u_axis`, i.e. base = `variable(x, axis)`
    /// and eps = `constant(u_axis)` (doc §A.2 "Seeding").
    pub fn seed_direction(x: f64, axis: usize, u_axis: f64) -> Self {
        OneSeed {
            base: Order2::variable(x, axis),
            eps: Order2::constant(u_axis),
        }
    }

    /// The contracted-third channel after a `seed_direction(u)` evaluation:
    /// `out[a][b] = Σ_c ℓ_{abc} u_c`, i.e. the ε-coefficient's Hessian (doc §A.2).
    pub fn contracted_third(&self) -> [[f64; K]; K] {
        *self.eps.h()
    }
}

impl<const K: usize> JetScalar<K> for OneSeed<K> {
    fn constant(c: f64) -> Self {
        OneSeed {
            base: Order2::constant(c),
            eps: Order2::constant(0.0),
        }
    }
    fn variable(x: f64, axis: usize) -> Self {
        // No ε-direction unless seeded via `seed_direction`.
        OneSeed {
            base: Order2::variable(x, axis),
            eps: Order2::constant(0.0),
        }
    }

    // Fused lowerings (#932). Each override writes the ε⁰ and ε¹ blocks once.
    // The trait defaults stream the same algebra through chains of complete
    // `2·(1 + K + K²)`-channel temporaries.

    #[inline(always)]
    fn linear_combination(inputs: &[Self], weights: &[f64]) -> Self {
        assert_eq!(inputs.len(), weights.len());
        let mut base = crate::jet_tower::Tower2::<K>::zero();
        let mut eps = crate::jet_tower::Tower2::<K>::zero();
        for (input, &weight) in inputs.iter().zip(weights) {
            base.v += input.base.0.v * weight;
            eps.v += input.eps.0.v * weight;
            for i in 0..K {
                base.g[i] += input.base.0.g[i] * weight;
                eps.g[i] += input.eps.0.g[i] * weight;
                for j in i..K {
                    base.h[i][j] += input.base.0.h[i][j] * weight;
                    eps.h[i][j] += input.eps.0.h[i][j] * weight;
                }
            }
        }
        mirror_upper_hessian(&mut base);
        mirror_upper_hessian(&mut eps);
        OneSeed {
            base: Order2(base),
            eps: Order2(eps),
        }
    }

    #[inline(always)]
    fn multiply_add(&self, right: &Self, addend: &Self) -> Self {
        // (l + ε l′)(r + ε r′) + (a + ε a′) with ε² = 0: the ε part is
        // l·r′ + l′·r + a′.
        let lb = &self.base.0;
        let le = &self.eps.0;
        let rb = &right.base.0;
        let re = &right.eps.0;
        let ae = &addend.eps.0;
        let mut eps = crate::jet_tower::Tower2::<K>::zero();
        eps.v = lb.v * re.v + le.v * rb.v + ae.v;
        for i in 0..K {
            eps.g[i] =
                lb.v * re.g[i] + lb.g[i] * re.v + le.v * rb.g[i] + le.g[i] * rb.v + ae.g[i];
            for j in i..K {
                let channel = lb.v * re.h[i][j]
                    + lb.g[i] * re.g[j]
                    + lb.g[j] * re.g[i]
                    + lb.h[i][j] * re.v
                    + le.v * rb.h[i][j]
                    + le.g[i] * rb.g[j]
                    + le.g[j] * rb.g[i]
                    + le.h[i][j] * rb.v
                    + ae.h[i][j];
                eps.h[i][j] = channel;
                eps.h[j][i] = channel;
            }
        }
        OneSeed {
            base: self.base.multiply_add(&right.base, &addend.base),
            eps: Order2(eps),
        }
    }
}

/// Copy the upper Hessian triangle an accumulating lowering wrote into the
/// lower triangle.
#[inline(always)]
fn mirror_upper_hessian<const K: usize>(tower: &mut crate::jet_tower::Tower2<K>) {
    for i in 0..K {
        for j in i + 1..K {
            tower.h[j][i] = tower.h[i][j];
        }
    }
}

impl<const K: usize> crate::nested_dual::JetField for OneSeed<K> {
    fn value(&self) -> f64 {
        self.base.value()
    }
    fn add(&self, o: &Self) -> Self {
        OneSeed {
            base: self.base.add(&o.base),
            eps: self.eps.add(&o.eps),
        }
    }
    fn sub(&self, o: &Self) -> Self {
        OneSeed {
            base: self.base.sub(&o.base),
            eps: self.eps.sub(&o.eps),
        }
    }
    fn mul(&self, o: &Self) -> Self {
        // (a.base + ε a.eps)(b.base + ε b.eps), dropping ε².  Build
        // the epsilon channels directly instead of materialising two complete
        // Order2 products and adding them.  The upper triangle is sufficient:
        // every input Hessian is symmetric and this polynomial preserves that
        // invariant exactly.
        let ab = &self.base.0;
        let ae = &self.eps.0;
        let bb = &o.base.0;
        let be = &o.eps.0;
        let mut eps = crate::jet_tower::Tower2::<K>::zero();
        eps.v = ab.v * be.v + ae.v * bb.v;
        for i in 0..K {
            eps.g[i] = ab.v * be.g[i] + ab.g[i] * be.v + ae.v * bb.g[i] + ae.g[i] * bb.v;
        }
        for i in 0..K {
            for j in i..K {
                let channel = ab.v * be.h[i][j]
                    + ab.g[i] * be.g[j]
                    + ab.g[j] * be.g[i]
                    + ab.h[i][j] * be.v
                    + ae.v * bb.h[i][j]
                    + ae.g[i] * bb.g[j]
                    + ae.g[j] * bb.g[i]
                    + ae.h[i][j] * bb.v;
                eps.h[i][j] = channel;
                eps.h[j][i] = channel;
            }
        }
        OneSeed {
            base: self.base.mul(&o.base),
            eps: Order2(eps),
        }
    }
    fn neg(&self) -> Self {
        OneSeed {
            base: self.base.neg(),
            eps: self.eps.neg(),
        }
    }
    fn scale(&self, s: f64) -> Self {
        OneSeed {
            base: self.base.scale(s),
            eps: self.eps.scale(s),
        }
    }
    fn compose_unary(&self, d: [f64; 5]) -> Self {
        // f(base + ε eps) = f(base) + ε · f'(base)·eps (ε² = 0).
        // Fuse the shifted composition and product into their final channels;
        // this removes one temporary Order2 composition and one Order2 product
        // from every unary primitive in a directional row program.
        let base = self.base.compose_unary([d[0], d[1], d[2], d[3], d[4]]);
        let b = &self.base.0;
        let e = &self.eps.0;
        let mut eps = crate::jet_tower::Tower2::<K>::zero();
        eps.v = d[1] * e.v;
        for i in 0..K {
            eps.g[i] = d[2] * b.g[i] * e.v + d[1] * e.g[i];
        }
        for i in 0..K {
            for j in i..K {
                let channel = d[1] * e.h[i][j]
                    + d[2] * (b.g[i] * e.g[j] + b.g[j] * e.g[i] + b.h[i][j] * e.v)
                    + d[3] * b.g[i] * b.g[j] * e.v;
                eps.h[i][j] = channel;
                eps.h[j][i] = channel;
            }
        }
        OneSeed {
            base,
            eps: Order2(eps),
        }
    }
    fn constant_like(&self, v: f64) -> Self {
        OneSeed {
            base: self.base.constant_like(v),
            eps: self.eps.constant_like(0.0),
        }
    }
    fn with_value(&self, v: f64) -> Self {
        // The real value channel is the base part's; the ε part carries no
        // value of its own.
        OneSeed {
            base: self.base.with_value(v),
            eps: self.eps,
        }
    }
}

// ── TwoSeed<K>: two-seed, contracted fourth (doc §A.3) ──────────────────

/// Two-seed scalar: an [`Order2`] base plus TWO nilpotents ε, δ
/// (`ε² = δ² = 0`, `εδ` retained) — four [`Order2`] parts
/// `s = base + ε·eps + δ·del + εδ·eps_del`.
///
/// Product truncates `ε² = δ² = 0` (doc §A.3): each part is built from
/// [`Order2`] products of the four input parts. Composition picks up
/// successively higher outer derivatives, the cross part carrying the second
/// Faà di Bruno term `f''·eps·del + f'·eps_del`.
///
/// Seed each primary with [`seed`](Self::seed): base = `variable(x, axis)`,
/// eps = `constant(u_axis)`, del = `constant(v_axis)`, eps_del = `constant(0)`.
/// Then the εδ-component of the evaluated Hessian channel is the contracted
/// fourth `[eps_del.h][a][b] = Σ_{cd} ℓ_{abcd} u_c v_d` — exactly
/// `row_fourth_contracted(u, v)`, without materialising `t4`.
#[derive(Clone, Copy, Debug)]
pub struct TwoSeed<const K: usize> {
    /// The `ε⁰δ⁰` part: value / grad / Hessian of `ℓ`.
    pub base: Order2<K>,
    /// The `ε¹δ⁰` part.
    pub eps: Order2<K>,
    /// The `ε⁰δ¹` part.
    pub del: Order2<K>,
    /// The `ε¹δ¹` part. After a `seed(u, v)` evaluation,
    /// `eps_del.h[a][b] = Σ_{cd} ℓ_{abcd} u_c v_d`.
    pub eps_del: Order2<K>,
}

impl<const K: usize> TwoSeed<K> {
    /// Seed primary `axis` at value `x` with ε-direction `u_axis` and
    /// δ-direction `v_axis`:
    /// `p_axis = p_axis⁰ + x-seed + ε·u_axis + δ·v_axis` (doc §A.3 "Seeding").
    pub fn seed(x: f64, axis: usize, u_axis: f64, v_axis: f64) -> Self {
        TwoSeed {
            base: Order2::variable(x, axis),
            eps: Order2::constant(u_axis),
            del: Order2::constant(v_axis),
            eps_del: Order2::constant(0.0),
        }
    }

    /// The contracted-fourth channel after a `seed(u, v)` evaluation:
    /// `out[a][b] = Σ_{cd} ℓ_{abcd} u_c v_d`, i.e. the εδ-coefficient's Hessian.
    pub fn contracted_fourth(&self) -> [[f64; K]; K] {
        *self.eps_del.h()
    }
}

impl<const K: usize> JetScalar<K> for TwoSeed<K> {
    fn constant(c: f64) -> Self {
        TwoSeed {
            base: Order2::constant(c),
            eps: Order2::constant(0.0),
            del: Order2::constant(0.0),
            eps_del: Order2::constant(0.0),
        }
    }
    fn variable(x: f64, axis: usize) -> Self {
        TwoSeed {
            base: Order2::variable(x, axis),
            eps: Order2::constant(0.0),
            del: Order2::constant(0.0),
            eps_del: Order2::constant(0.0),
        }
    }

    // Fused lowerings (#3473). Each override writes the four order-two parts
    // once, upper Hessian triangles only, and mirrors at the end. The trait
    // defaults stream the same algebra through chains of complete four-part
    // temporaries.

    #[inline(always)]
    fn linear_combination(inputs: &[Self], weights: &[f64]) -> Self {
        assert_eq!(inputs.len(), weights.len());
        let mut parts = [crate::jet_tower::Tower2::<K>::zero(); 4];
        for (input, &weight) in inputs.iter().zip(weights) {
            for (part, source) in parts.iter_mut().zip(two_seed_parts(input)) {
                tower2_add_scaled_upper(part, source, weight);
            }
        }
        two_seed_from_upper_parts(parts)
    }

    #[inline(always)]
    fn add_constant(&self, constant: f64) -> Self {
        let mut out = *self;
        out.base.0.v += constant;
        out
    }

    #[inline(always)]
    fn multiply_add(&self, right: &Self, addend: &Self) -> Self {
        // (L + εLe + δLd + εδLx)(R + εRe + δRd + εδRx) + A with ε² = δ² = 0.
        let mut parts = two_seed_parts(addend).map(|part| *part);
        two_seed_add_product_upper(&mut parts, self, right);
        two_seed_from_upper_parts(parts)
    }
}

/// The four order-two parts `[base, ε, δ, εδ]` of a two-seed scalar.
#[inline(always)]
fn two_seed_parts<const K: usize>(x: &TwoSeed<K>) -> [&crate::jet_tower::Tower2<K>; 4] {
    [&x.base.0, &x.eps.0, &x.del.0, &x.eps_del.0]
}

/// Mirror the upper Hessian triangles an accumulating two-seed lowering wrote
/// and assemble the scalar.
#[inline(always)]
fn two_seed_from_upper_parts<const K: usize>(
    mut parts: [crate::jet_tower::Tower2<K>; 4],
) -> TwoSeed<K> {
    for part in parts.iter_mut() {
        mirror_upper_hessian(part);
    }
    let [base, eps, del, eps_del] = parts;
    TwoSeed {
        base: Order2(base),
        eps: Order2(eps),
        del: Order2(del),
        eps_del: Order2(eps_del),
    }
}

/// `out += weight · source`, upper Hessian triangle only.
#[inline(always)]
fn tower2_add_scaled_upper<const K: usize>(
    out: &mut crate::jet_tower::Tower2<K>,
    source: &crate::jet_tower::Tower2<K>,
    weight: f64,
) {
    out.v += source.v * weight;
    for i in 0..K {
        out.g[i] += source.g[i] * weight;
        for j in i..K {
            out.h[i][j] += source.h[i][j] * weight;
        }
    }
}

/// `out += left · right` through the order-two Leibniz rule. Reads and writes
/// upper Hessian triangles only: the product's `h[i][j]` depends on the
/// operands' `h[i][j]` and gradients alone.
#[inline(always)]
fn tower2_add_product_upper<const K: usize>(
    out: &mut crate::jet_tower::Tower2<K>,
    left: &crate::jet_tower::Tower2<K>,
    right: &crate::jet_tower::Tower2<K>,
) {
    out.v += left.v * right.v;
    for i in 0..K {
        out.g[i] += left.v * right.g[i] + left.g[i] * right.v;
        for j in i..K {
            out.h[i][j] += left.v * right.h[i][j]
                + left.g[i] * right.g[j]
                + left.g[j] * right.g[i]
                + left.h[i][j] * right.v;
        }
    }
}

/// `parts += left · right` for two-seed operands, truncating `ε² = δ² = 0`:
/// the ε part is `L·Re + Le·R`, the δ part `L·Rd + Ld·R`, and the εδ part
/// `L·Rx + Le·Rd + Ld·Re + Lx·R`. Upper Hessian triangles only.
#[inline(always)]
fn two_seed_add_product_upper<const K: usize>(
    parts: &mut [crate::jet_tower::Tower2<K>; 4],
    left: &TwoSeed<K>,
    right: &TwoSeed<K>,
) {
    let [lb, le, ld, lx] = two_seed_parts(left);
    let [rb, re, rd, rx] = two_seed_parts(right);
    let [base, eps, del, eps_del] = parts;
    tower2_add_product_upper(base, lb, rb);
    tower2_add_product_upper(eps, lb, re);
    tower2_add_product_upper(eps, le, rb);
    tower2_add_product_upper(del, lb, rd);
    tower2_add_product_upper(del, ld, rb);
    tower2_add_product_upper(eps_del, lb, rx);
    tower2_add_product_upper(eps_del, le, rd);
    tower2_add_product_upper(eps_del, ld, re);
    tower2_add_product_upper(eps_del, lx, rb);
}

impl<const K: usize> crate::nested_dual::JetField for TwoSeed<K> {
    fn value(&self) -> f64 {
        self.base.value()
    }
    fn add(&self, o: &Self) -> Self {
        TwoSeed {
            base: self.base.add(&o.base),
            eps: self.eps.add(&o.eps),
            del: self.del.add(&o.del),
            eps_del: self.eps_del.add(&o.eps_del),
        }
    }
    fn sub(&self, o: &Self) -> Self {
        TwoSeed {
            base: self.base.sub(&o.base),
            eps: self.eps.sub(&o.eps),
            del: self.del.sub(&o.del),
            eps_del: self.eps_del.sub(&o.eps_del),
        }
    }
    fn mul(&self, o: &Self) -> Self {
        let a = self;
        let b = o;
        // Truncate ε² = δ² = 0 (doc §A.3 product table).
        let base = a.base.mul(&b.base);
        let eps = a.base.mul(&b.eps).add(&a.eps.mul(&b.base));
        let del = a.base.mul(&b.del).add(&a.del.mul(&b.base));
        let eps_del = a
            .base
            .mul(&b.eps_del)
            .add(&a.eps.mul(&b.del))
            .add(&a.del.mul(&b.eps))
            .add(&a.eps_del.mul(&b.base));
        TwoSeed {
            base,
            eps,
            del,
            eps_del,
        }
    }
    fn neg(&self) -> Self {
        TwoSeed {
            base: self.base.neg(),
            eps: self.eps.neg(),
            del: self.del.neg(),
            eps_del: self.eps_del.neg(),
        }
    }
    fn scale(&self, s: f64) -> Self {
        TwoSeed {
            base: self.base.scale(s),
            eps: self.eps.scale(s),
            del: self.del.scale(s),
            eps_del: self.eps_del.scale(s),
        }
    }
    fn compose_unary(&self, d: [f64; 5]) -> Self {
        // f(s) with s = base + ε eps + δ del + εδ eps_del, ε²=δ²=0:
        //   f(s) = f(base)
        //        + ε · f'(base)·eps
        //        + δ · f'(base)·del
        //        + εδ · ( f''(base)·eps·del + f'(base)·eps_del ).
        // Each f^{(r)}(base) is the Order2 composition of base with the stack
        // shifted r entries (doc §A.3 composition). Order2 reads only the
        // leading three entries of whatever stack it is handed, so the trailing
        // padding slots are unused (the fixed-length array makes this total).
        let base = self.base.compose_unary([d[0], d[1], d[2], d[3], d[4]]);
        let fprime = self.base.compose_unary([d[1], d[2], d[3], d[4], d[4]]); // f'(base) as Order2
        let fsecond = self.base.compose_unary([d[2], d[3], d[4], d[4], d[4]]); // f''(base) as Order2
        let eps = fprime.mul(&self.eps);
        let del = fprime.mul(&self.del);
        let eps_del = fsecond
            .mul(&self.eps)
            .mul(&self.del)
            .add(&fprime.mul(&self.eps_del));
        TwoSeed {
            base,
            eps,
            del,
            eps_del,
        }
    }
}

// ── Tower3<K>: value / gradient / Hessian / third tensor ────────────────

/// The order-≤3 [`crate::jet_tower::Tower3`] is also a [`JetScalar`]. It serves
/// consumers that read `.t3` but never `.t4`, avoiding the fourth-tensor
/// product/composition work while preserving the lower channels
/// bit-for-bit against [`crate::jet_tower::Tower4`].
impl<const K: usize> JetScalar<K> for crate::jet_tower::Tower3<K> {
    fn constant(c: f64) -> Self {
        crate::jet_tower::Tower3::constant(c)
    }
    fn variable(x: f64, axis: usize) -> Self {
        crate::jet_tower::Tower3::variable(x, axis)
    }
}

impl<const K: usize> crate::nested_dual::JetField for crate::jet_tower::Tower3<K> {
    fn value(&self) -> f64 {
        self.v
    }
    fn add(&self, o: &Self) -> Self {
        *self + *o
    }
    fn sub(&self, o: &Self) -> Self {
        *self + o.scale(-1.0)
    }
    fn mul(&self, o: &Self) -> Self {
        crate::jet_tower::Tower3::mul(self, o)
    }
    fn neg(&self) -> Self {
        self.scale(-1.0)
    }
    fn scale(&self, s: f64) -> Self {
        crate::jet_tower::Tower3::scale(self, s)
    }
    fn compose_unary(&self, d: [f64; 5]) -> Self {
        crate::jet_tower::Tower3::compose_unary(self, [d[0], d[1], d[2], d[3]])
    }
}

// ── Tower4<K>: full dense tower as a JetScalar (the all-channels scalar) ─

/// The full dense [`crate::jet_tower::Tower4`] is itself a [`JetScalar`]: it
/// carries EVERY channel, so a row expression written ONCE against [`JetScalar`]
/// can be evaluated at `Tower4` to obtain the full `(v, g, H, t3, t4)` in one
/// pass. This is BOTH the #932 oracle ground truth the packed [`Order2`] /
/// [`OneSeed`] / [`TwoSeed`] scalars are pinned against, AND a production scalar:
/// a family whose uncontracted third / fourth derivative tensors are needed
/// (the BMS rigid `third_full` / `fourth_full` caches) evaluates the SAME
/// generic row-NLL expression at `Tower4` and reads `.t3` / `.t4` off the
/// result — so the dense tensors come from the single source of truth, not a
/// separately hand-written jet. The packed scalars serve the consumers that
/// need only `(v, g, H)` (`Order2`) or one / two contractions
/// (`OneSeed` / `TwoSeed`) without paying for the dense tensors.
impl<const K: usize> JetScalar<K> for crate::jet_tower::Tower4<K> {
    fn constant(c: f64) -> Self {
        crate::jet_tower::Tower4::constant(c)
    }
    fn variable(x: f64, axis: usize) -> Self {
        crate::jet_tower::Tower4::variable(x, axis)
    }
}

impl<const K: usize> crate::nested_dual::JetField for crate::jet_tower::Tower4<K> {
    fn value(&self) -> f64 {
        self.v
    }
    fn add(&self, o: &Self) -> Self {
        *self + *o
    }
    fn sub(&self, o: &Self) -> Self {
        *self - *o
    }
    fn mul(&self, o: &Self) -> Self {
        crate::jet_tower::Tower4::mul(self, o)
    }
    fn neg(&self) -> Self {
        self.scale(-1.0)
    }
    fn scale(&self, s: f64) -> Self {
        crate::jet_tower::Tower4::scale(self, s)
    }
    fn compose_unary(&self, d: [f64; 5]) -> Self {
        crate::jet_tower::Tower4::compose_unary(self, d)
    }
}

#[cfg(test)]
mod extreme_unary_tests {
    use super::*;
    use crate::jet_tower::{Tower2, Tower4};

    fn assert_channels(got: &[f64], expected: &[f64]) {
        for (&actual, &want) in got.iter().zip(expected) {
            let tolerance = (8.0 * f64::EPSILON * want.abs()).max(f64::from_bits(1));
            assert!((actual - want).abs() <= tolerance,
                "got {actual:e}, expected {want:e}");
        }
    }

    #[test]
    fn polynomial_powers_keep_exact_zero_derivatives_on_small_positive_bases() {
        let values = [1e-300, 1e-200, 1e-100, 0.7];
        for degree in 0..=3 {
            let a = degree as f64;
            for u in values {
                let expected = match degree {
                    0 => [1.0, 0.0, 0.0, 0.0, 0.0],
                    1 => [u, 1.0, 0.0, 0.0, 0.0],
                    2 => [u * u, 2.0 * u, 2.0, 0.0, 0.0],
                    3 => [u * u * u, 3.0 * u * u, 6.0 * u, 6.0, 0.0],
                    _ => unreachable!(),
                };
                let input = Tower4::<1>::variable(u, 0);
                for output in [input.powf(a), JetScalar::powf(&input, a)] {
                    assert_channels(&[output.v, output.g[0], output.h[0][0],
                        output.t3[0][0][0], output.t4[0][0][0][0]], &expected);
                }
                for output in [Order2::<1>::variable(u, 0).powf(a)] {
                    assert_channels(&[output.0.v, output.0.g[0], output.0.h[0][0]], &expected);
                }
                for output in [OneSeed::<1>::seed_direction(u, 0, 1.0).powf(a)] {
                    assert_channels(&[output.base.0.v, output.base.0.g[0], output.base.0.h[0][0],
                        output.contracted_third()[0][0]], &expected);
                }
                let output = TwoSeed::<1>::seed(u, 0, 1.0, 1.0).powf(a);
                assert_channels(&[output.base.0.v, output.base.0.g[0], output.base.0.h[0][0],
                    output.eps.0.h[0][0], output.contracted_fourth()[0][0]], &expected);
            }
        }
    }

    #[test]
    fn square_root_derivatives_retain_representable_subnormal_curvature() {
        // Even binary exponents make every derivative an exactly representable
        // dyadic number. Each case overflows the old product denominator.
        for exponent in [300, 420, 700] {
            let u = libm::scalbn(1.0, exponent);
            let expected = [
                libm::scalbn(1.0, exponent / 2),
                libm::scalbn(0.5, -exponent / 2),
                libm::scalbn(-0.25, -3 * exponent / 2),
                libm::scalbn(0.375, -5 * exponent / 2),
                libm::scalbn(-0.9375, -7 * exponent / 2),
            ];
            let input = Tower4::<1>::variable(u, 0);
            for output in [input.sqrt(), JetScalar::sqrt(&input)] {
                assert_eq!([output.v, output.g[0], output.h[0][0],
                    output.t3[0][0][0], output.t4[0][0][0][0]], expected);
            }
            let output = Tower2::<1>::variable(u, 0).sqrt();
            assert_eq!([output.v, output.g[0], output.h[0][0]], expected[..3]);
            let output = Order2::<1>::variable(u, 0).sqrt();
            assert_eq!([output.0.v, output.0.g[0], output.0.h[0][0]], expected[..3]);
            let output = OneSeed::<1>::seed_direction(u, 0, 1.0).sqrt();
            assert_eq!(output.contracted_third()[0][0], expected[3]);
            let output = JetScalar::sqrt(&TwoSeed::<1>::seed(u, 0, 1.0, 1.0));
            assert_eq!(output.contracted_fourth()[0][0], expected[4]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jet_tower::{RowProgram, Tower4, program_full_tower};
    use crate::nested_dual::JetField;

    /// A small polynomial-plus-unary row expression written ONCE, generically
    /// over `S: JetScalar<2>`, so it can be evaluated against every scalar:
    /// `ℓ = (e^{p0·p1} + 2) · √(p0·p0 + 1) − p1·p1·0.5`.
    /// Exercises mul, add/sub, scale, exp, sqrt — every algebra op.
    fn row_expr<S: JetScalar<2>>(p: &[S; 2]) -> S {
        let g = p[0].mul(&p[1]).exp();
        let inner = g.add(&S::constant(2.0));
        let radic = p[0].mul(&p[0]).add(&S::constant(1.0)).sqrt();
        inner.mul(&radic).sub(&p[1].mul(&p[1]).scale(0.5))
    }

    /// The same expression exposed through the canonical generic row-program seam.
    struct ExprProgram {
        p: [f64; 2],
    }
    impl RowProgram<2> for ExprProgram {
        fn n_rows(&self) -> usize {
            1
        }
        fn primaries(&self, row: usize) -> Result<[f64; 2], String> {
            if row >= self.n_rows() {
                return Err(format!("ExprProgram: row {row} out of range"));
            }
            Ok(self.p)
        }
        fn eval<S: JetScalar<2>>(&self, row: usize, p: &[S; 2]) -> Result<S, String> {
            if row >= self.n_rows() {
                return Err(format!("ExprProgram: row {row} out of range"));
            }
            Ok(row_expr(p))
        }
    }

    const SEED: [f64; 2] = [0.37, -0.81];
    const TOL: f64 = 1e-10;

    fn close(a: f64, b: f64, label: &str) {
        let band = TOL + TOL * a.abs().max(b.abs());
        assert!(
            (a - b).abs() <= band,
            "{label}: {a:+.15e} vs {b:+.15e} (band {band:.3e})"
        );
    }

    fn tower() -> Tower4<2> {
        *program_full_tower(&ExprProgram { p: SEED }, 0).expect("tower")
    }

    /// Order2 reproduces Tower4's value/grad/Hessian channels exactly.
    #[test]
    fn order2_matches_tower_value_grad_hessian() {
        let t = tower();
        let vars: [Order2<2>; 2] = std::array::from_fn(|a| Order2::variable(SEED[a], a));
        let s = row_expr(&vars);
        close(s.value(), t.v, "value");
        for a in 0..2 {
            close(s.0.g[a], t.g[a], &format!("grad[{a}]"));
            for b in 0..2 {
                close(s.h()[a][b], t.h[a][b], &format!("hess[{a}][{b}]"));
            }
        }
    }

    /// The fused fixed-width OneSeed product/composition preserves every
    /// channel of the defining unfused nilpotent algebra. Random symmetric
    /// Order2 inputs exercise dense non-seed intermediates, while exact
    /// mirrored symmetry is checked as an independent production invariant.
    #[test]
    fn fused_one_seed_channels_match_unfused_definition_932() {
        const K: usize = 8;

        fn random_scalar(state: &mut u64) -> f64 {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            ((*state >> 11) as f64 / ((1_u64 << 53) as f64)) * 2.0 - 1.0
        }

        fn random_order2<const N: usize>(state: &mut u64) -> Order2<N> {
            let mut tower = crate::jet_tower::Tower2::<N>::zero();
            tower.v = random_scalar(state);
            for axis in 0..N {
                tower.g[axis] = random_scalar(state);
            }
            for row in 0..N {
                for column in row..N {
                    let channel = random_scalar(state);
                    tower.h[row][column] = channel;
                    tower.h[column][row] = channel;
                }
            }
            Order2(tower)
        }

        fn assert_channels_close<const N: usize>(
            label: &str,
            actual: &OneSeed<N>,
            expected: &OneSeed<N>,
        ) {
            for (part_label, actual_part, expected_part, require_exact_symmetry) in [
                ("base", &actual.base.0, &expected.base.0, false),
                ("eps", &actual.eps.0, &expected.eps.0, true),
            ] {
                let check = |channel: &str, got: f64, want: f64| {
                    let tolerance = 2.0e-14 * got.abs().max(want.abs()).max(1.0);
                    assert!(
                        (got - want).abs() <= tolerance,
                        "{label} {part_label} {channel}: got={got:+.17e} want={want:+.17e}"
                    );
                };
                check("value", actual_part.v, expected_part.v);
                for row in 0..N {
                    check(
                        &format!("gradient[{row}]"),
                        actual_part.g[row],
                        expected_part.g[row],
                    );
                    for column in 0..N {
                        check(
                            &format!("hessian[{row},{column}]"),
                            actual_part.h[row][column],
                            expected_part.h[row][column],
                        );
                        if require_exact_symmetry {
                            assert_eq!(
                                actual_part.h[row][column].to_bits(),
                                actual_part.h[column][row].to_bits(),
                                "{label} {part_label} Hessian symmetry at [{row},{column}]"
                            );
                        }
                    }
                }
            }
        }

        let mut state = 0x9320_1eed_5eed_cafe_u64;
        for sample in 0..256 {
            let left = OneSeed {
                base: random_order2::<K>(&mut state),
                eps: random_order2::<K>(&mut state),
            };
            let right = OneSeed {
                base: random_order2::<K>(&mut state),
                eps: random_order2::<K>(&mut state),
            };

            let fused_product = left.mul(&right);
            let unfused_product = OneSeed {
                base: left.base.mul(&right.base),
                eps: left.base.mul(&right.eps).add(&left.eps.mul(&right.base)),
            };
            assert_channels_close(
                &format!("sample {sample} product"),
                &fused_product,
                &unfused_product,
            );

            let derivatives: [f64; 5] = std::array::from_fn(|_| random_scalar(&mut state));
            let fused_composition = left.compose_unary(derivatives);
            let unfused_composition = OneSeed {
                base: left.base.compose_unary(derivatives),
                eps: left
                    .base
                    .compose_unary([
                        derivatives[1],
                        derivatives[2],
                        derivatives[3],
                        derivatives[4],
                        derivatives[4],
                    ])
                    .mul(&left.eps),
            };
            assert_channels_close(
                &format!("sample {sample} composition"),
                &fused_composition,
                &unfused_composition,
            );
        }
    }

    /// The (test-only) `Tower4: JetScalar` impl is the all-channels oracle scalar:
    /// evaluating the SAME generic `row_expr` at `S = Tower4` (through the
    /// `JetScalar` trait ops) must reproduce, channel-for-channel, the `Tower4`
    /// obtained through the canonical `RowProgram` path (`program_full_tower`).
    /// This pins that the full-tower scalar and the contracted scalar oracles above
    /// all execute the same generic algebra surface.
    #[test]
    fn tower4_as_jetscalar_matches_program_tower_all_channels() {
        let t = tower();
        let vars: [Tower4<2>; 2] = std::array::from_fn(|a| Tower4::variable(SEED[a], a));
        let s = row_expr(&vars);
        close(s.v, t.v, "tower-jetscalar value");
        for a in 0..2 {
            close(s.g[a], t.g[a], &format!("tower-jetscalar grad[{a}]"));
            for b in 0..2 {
                close(
                    s.h[a][b],
                    t.h[a][b],
                    &format!("tower-jetscalar hess[{a}][{b}]"),
                );
                for c in 0..2 {
                    close(
                        s.t3[a][b][c],
                        t.t3[a][b][c],
                        &format!("tower-jetscalar t3[{a}][{b}][{c}]"),
                    );
                    for d in 0..2 {
                        close(
                            s.t4[a][b][c][d],
                            t.t4[a][b][c][d],
                            &format!("tower-jetscalar t4[{a}][{b}][{c}][{d}]"),
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod unit_tests {
    use super::{JetScalar, OneSeed, Order2};
    use crate::nested_dual::{Dual2, JetField};

    // A deliberately mixed beta/family program. Its family derivatives below
    // are analytic scalar programs, so these checks have no finite-difference
    // truncation or step-size oracle.
    fn family_program<const K: usize, S: JetScalar<K>>(x: &S, y: &S, theta: &S) -> S {
        let xy = x.mul(y);
        let exponential = theta.mul(&xy).exp();
        let theta_squared_x_squared = theta.mul(theta).mul(&x.mul(x)).scale(0.375);
        let theta_y_cubed = theta.mul(&y.mul(y).mul(y)).scale(-0.2);
        exponential
            .add(&theta_squared_x_squared)
            .add(&theta_y_cubed)
    }

    fn analytic_family_first<const K: usize, S: JetScalar<K>>(x: &S, y: &S, theta: &S) -> S {
        let xy = x.mul(y);
        let exponential = theta.mul(&xy).exp();
        xy.mul(&exponential)
            .add(&theta.mul(&x.mul(x)).scale(0.75))
            .add(&y.mul(y).mul(y).scale(-0.2))
    }

    fn analytic_family_second<const K: usize, S: JetScalar<K>>(x: &S, y: &S, theta: &S) -> S {
        let xy = x.mul(y);
        let exponential = theta.mul(&xy).exp();
        xy.mul(&xy).mul(&exponential).add(&x.mul(x).scale(0.75))
    }

    fn assert_channel_close(actual: f64, expected: f64, channel: &str) {
        let tolerance = 256.0 * f64::EPSILON * (1.0 + actual.abs().max(expected.abs()));
        assert!(
            (actual - expected).abs() <= tolerance,
            "{channel}: actual={actual:.17e}, expected={expected:.17e}, tolerance={tolerance:.3e}"
        );
    }

    fn assert_order2_channels<const K: usize>(
        actual: &Order2<K>,
        expected: &Order2<K>,
        prefix: &str,
    ) {
        assert_channel_close(actual.value(), expected.value(), &format!("{prefix}.value"));
        for a in 0..K {
            assert_channel_close(actual.g()[a], expected.g()[a], &format!("{prefix}.g[{a}]"));
            for b in 0..K {
                assert_channel_close(
                    actual.h()[a][b],
                    expected.h()[a][b],
                    &format!("{prefix}.h[{a}][{b}]"),
                );
            }
        }
    }

    /// The outer first/second channels carry the family derivative while each
    /// inner `Order2` independently carries beta value/gradient/Hessian.
    #[test]
    fn dual2_order2_extracts_exact_family_value_gradient_hessian_channels() {
        const K: usize = 2;
        let x0 = 0.7;
        let y0 = -0.45;
        let theta0 = 0.6;
        let x = <Dual2<Order2<K>> as JetScalar<K>>::variable(x0, 0);
        let y = <Dual2<Order2<K>> as JetScalar<K>>::variable(y0, 1);
        let theta = Dual2 {
            v: Order2::constant(theta0),
            g: Order2::constant(1.0),
            h: Order2::constant(0.0),
        };

        let actual = family_program(&x, &y, &theta);
        let reference_x = Order2::variable(x0, 0);
        let reference_y = Order2::variable(y0, 1);
        let reference_theta = Order2::constant(theta0);
        let expected_first = analytic_family_first(&reference_x, &reference_y, &reference_theta);
        let expected_second = analytic_family_second(&reference_x, &reference_y, &reference_theta);

        assert_order2_channels(&actual.g, &expected_first, "family_first");
        assert_order2_channels(&actual.h, &expected_second, "family_second");
    }

    /// `g.eps.h[a][b]` is the directional beta drift of the family-Hessian
    /// channel, obtained by exact nested AD rather than differencing Hessians.
    #[test]
    fn dual2_oneseed_extracts_exact_family_hessian_drift() {
        const K: usize = 2;
        let x0 = 0.7;
        let y0 = -0.45;
        let theta0 = 0.6;
        let direction = [0.3, -0.8];

        let mut x = <Dual2<OneSeed<K>> as JetScalar<K>>::variable(x0, 0);
        let mut y = <Dual2<OneSeed<K>> as JetScalar<K>>::variable(y0, 1);
        x.v.eps = Order2::constant(direction[0]);
        y.v.eps = Order2::constant(direction[1]);
        let theta = Dual2 {
            v: OneSeed::constant(theta0),
            g: OneSeed::constant(1.0),
            h: OneSeed::constant(0.0),
        };

        let actual = family_program(&x, &y, &theta);
        let reference_x = OneSeed::seed_direction(x0, 0, direction[0]);
        let reference_y = OneSeed::seed_direction(y0, 1, direction[1]);
        let reference_theta = OneSeed::constant(theta0);
        let expected = analytic_family_first(&reference_x, &reference_y, &reference_theta);

        assert_order2_channels(&actual.g.eps, &expected.eps, "family_first_drift");
    }

    // ── Order2 direct property tests ─────────────────────────────────────────

    /// `Order2::constant(c)` carries value `c` and zero everywhere else.
    #[test]
    fn order2_constant_has_zero_derivatives() {
        let s = Order2::<3>::constant(7.5);
        assert_eq!(s.value(), 7.5);
        for a in 0..3 {
            assert_eq!(s.g()[a], 0.0, "grad[{a}] should be zero");
            for b in 0..3 {
                assert_eq!(s.h()[a][b], 0.0, "hess[{a}][{b}] should be zero");
            }
        }
    }

    /// `Order2::variable(x, axis)` has unit gradient in slot `axis` and zero Hessian.
    #[test]
    fn order2_variable_has_unit_gradient_in_seeded_slot() {
        let x = -2.5_f64;
        let s = Order2::<4>::variable(x, 2);
        assert_eq!(s.value(), x);
        for a in 0..4 {
            let expected_g = if a == 2 { 1.0 } else { 0.0 };
            assert_eq!(s.g()[a], expected_g, "grad[{a}]");
            for b in 0..4 {
                assert_eq!(s.h()[a][b], 0.0, "hess[{a}][{b}] should be zero");
            }
        }
    }

    /// `Order2::add` sums gradient channels; `sub` is the inverse on gradients.
    /// Uses integer-valued primaries so the value roundtrip is also exact.
    #[test]
    fn order2_add_sub_roundtrip() {
        let p = Order2::<2>::variable(3.0, 0);
        let q = Order2::<2>::variable(2.0, 1);
        let pq = crate::nested_dual::JetField::add(&p, &q);
        // value = 3 + 2 = 5
        assert_eq!(pq.value(), 5.0, "add value");
        let back = crate::nested_dual::JetField::sub(&pq, &q);
        // (p + q) - q gradient should equal p's gradient exactly
        for a in 0..2 {
            assert_eq!(back.g()[a], p.g()[a], "grad[{a}] roundtrip");
        }
    }

    /// `Order2::mul` of two variables satisfies the Leibniz product rule:
    ///   ∂(p·q)/∂p = q,  ∂(p·q)/∂q = p,  ∂²(p·q)/∂p∂q = 1.
    #[test]
    fn order2_mul_satisfies_leibniz_rule() {
        let pv = 3.0_f64;
        let qv = -2.0_f64;
        let p = Order2::<2>::variable(pv, 0);
        let q = Order2::<2>::variable(qv, 1);
        let pq = crate::nested_dual::JetField::mul(&p, &q);
        assert_eq!(pq.value(), pv * qv, "value = p·q");
        assert_eq!(pq.g()[0], qv, "∂(p·q)/∂p = q");
        assert_eq!(pq.g()[1], pv, "∂(p·q)/∂q = p");
        assert_eq!(pq.h()[0][1], 1.0, "∂²(p·q)/∂p∂q = 1");
        assert_eq!(pq.h()[1][0], 1.0, "∂²(p·q)/∂q∂p = 1 (symmetric)");
        assert_eq!(pq.h()[0][0], 0.0, "∂²(p·q)/∂p² = 0");
        assert_eq!(pq.h()[1][1], 0.0, "∂²(p·q)/∂q² = 0");
    }

    /// `Order2::scale(s)` multiplies every channel by `s`.
    #[test]
    fn order2_scale_multiplies_all_channels() {
        let p = Order2::<2>::variable(4.0, 0);
        let s = 2.5_f64;
        let ps = crate::nested_dual::JetField::scale(&p, s);
        assert_eq!(ps.value(), 4.0 * s);
        assert_eq!(ps.g()[0], 1.0 * s);
        assert_eq!(ps.g()[1], 0.0);
    }

    /// `Order2::exp` at a constant has value `e^c`, gradient `e^c * g`, Hessian `e^c * (g⊗g + H)`.
    /// At a seeded variable `p₀`, the first derivative is `e^{p₀}` and second is `e^{p₀}`.
    #[test]
    fn order2_exp_derivative_stack_correct() {
        let p0 = 1.0_f64;
        let p = Order2::<1>::variable(p0, 0);
        let ep = JetScalar::exp(&p);
        let e = p0.exp();
        assert!((ep.value() - e).abs() < 1e-15, "exp value");
        assert!((ep.g()[0] - e).abs() < 1e-15, "d/dp exp(p) = exp(p)");
        assert!((ep.h()[0][0] - e).abs() < 1e-15, "d²/dp² exp(p) = exp(p)");
    }

    /// `Order2::ln` at a seeded variable: d/dp ln(p) = 1/p, d²/dp² ln(p) = -1/p².
    #[test]
    fn order2_ln_derivative_stack_correct() {
        let p0 = 2.0_f64;
        let p = Order2::<1>::variable(p0, 0);
        let lnp = JetScalar::ln(&p);
        assert!((lnp.value() - p0.ln()).abs() < 1e-15, "ln value");
        assert!((lnp.g()[0] - 1.0 / p0).abs() < 1e-15, "d/dp ln(p) = 1/p");
        assert!(
            (lnp.h()[0][0] - (-1.0 / (p0 * p0))).abs() < 1e-15,
            "d²/dp² ln(p) = -1/p²"
        );
    }

    /// `exp` and `ln` are mutual inverses: `ln(exp(p)).value() == p` at the scalar.
    #[test]
    fn order2_exp_ln_roundtrip_at_value() {
        let p0 = 0.8_f64;
        let p = Order2::<1>::variable(p0, 0);
        let roundtrip = JetScalar::ln(&JetScalar::exp(&p));
        assert!((roundtrip.value() - p0).abs() < 1e-14, "ln(exp(p)) ≈ p");
    }
}

#[cfg(test)]
mod one_seed_fused_932_tests {
    //! The fused `OneSeed` lowerings against the field programs they replace (#932).
    //!
    //! Every reference is written with the unfused field operations (`mul`,
    //! `add`, `scale`, `compose_unary`), so it shares no lowering with the
    //! override under test. The two sum the same terms in a different order and
    //! agree to rounding. The operands are compositions of dense mixtures, so
    //! every ε Hessian channel is live and an override that drops a chain-rule
    //! term fails here instead of passing on a zero channel.
    use super::{JetScalar, OneSeed, Order2};
    use crate::nested_dual::JetField;

    const K: usize = 5;
    const TERMS: usize = 4;

    /// A mixture of every seeded primary, so its gradient is dense.
    fn mixture(vars: &[OneSeed<K>; K], salt: usize) -> OneSeed<K> {
        vars.iter()
            .enumerate()
            .fold(OneSeed::constant(0.1 * salt as f64), |sum, (axis, var)| {
                let weight = 0.3 + 0.17 * ((axis + salt) % K) as f64 - 0.05 * salt as f64;
                sum.add(&var.scale(weight))
            })
    }

    fn operands() -> (Vec<OneSeed<K>>, OneSeed<K>, OneSeed<K>) {
        let vars: [OneSeed<K>; K] = std::array::from_fn(|axis| {
            OneSeed::seed_direction(0.35 - 0.11 * axis as f64, axis, 0.6 - 0.17 * axis as f64)
        });
        let right = mixture(&vars, 0)
            .compose_unary([0.9, -0.5, 0.27, -0.14, 0.06])
            .mul(&mixture(&vars, 1))
            .add(&mixture(&vars, 2).compose_unary([0.4, 0.3, -0.21, 0.12, -0.04]));
        let lefts = (0..TERMS)
            .map(|term| {
                mixture(&vars, term)
                    .compose_unary([0.2, 0.8, -0.3, 0.15, -0.07])
                    .mul(&mixture(&vars, term + 1))
                    .scale(0.4 + 0.23 * term as f64)
            })
            .collect();
        let addend = mixture(&vars, 3)
            .mul(&mixture(&vars, 4))
            .compose_unary([-0.6, 0.35, 0.44, -0.18, 0.05]);
        (lefts, right, addend)
    }

    fn order2_channels(x: &Order2<K>) -> Vec<f64> {
        let mut out = vec![x.0.v];
        out.extend_from_slice(&x.0.g);
        for row in &x.0.h {
            out.extend_from_slice(row);
        }
        out
    }

    /// Channel-by-channel agreement to rounding, and the live channels of the
    /// ε Hessian, which a dropped term would zero.
    fn assert_one_seed_agrees(label: &str, fused: &OneSeed<K>, reference: &OneSeed<K>) {
        let channels = |x: &OneSeed<K>| {
            let mut out = order2_channels(&x.base);
            out.extend(order2_channels(&x.eps));
            out
        };
        let (fused, reference) = (channels(fused), channels(reference));
        for (index, (&got, &want)) in fused.iter().zip(&reference).enumerate() {
            let tolerance = 1.0e-13 * got.abs().max(want.abs()).max(1.0);
            assert!(
                (got - want).abs() <= tolerance,
                "{label}: channel {index} fused {got:+.17e} vs field program {want:+.17e}"
            );
        }
        let hessian = &fused[2 * (1 + K) + K * K..];
        let live = hessian.iter().filter(|channel| channel.abs() > 1.0e-9).count();
        assert_eq!(
            live,
            K * K,
            "{label}: every Hessian channel under test must be live: {hessian:?}"
        );
    }

    #[test]
    fn fused_linear_combination_and_multiply_add_match_the_field_programs_932() {
        let (lefts, right, addend) = operands();
        let weights = [0.7, -1.3, 0.25, 2.1];
        let reference = lefts
            .iter()
            .zip(weights)
            .fold(OneSeed::constant(0.0), |sum, (input, weight)| {
                sum.add(&input.scale(weight))
            });
        assert_one_seed_agrees(
            "linear_combination",
            &OneSeed::linear_combination(&lefts, &weights),
            &reference,
        );
        for (term, left) in lefts.iter().enumerate() {
            assert_one_seed_agrees(
                &format!("multiply_add[{term}]"),
                &left.multiply_add(&right, &addend),
                &left.mul(&right).add(&addend),
            );
        }
    }
}

#[cfg(test)]
mod two_seed_fused_932_tests {
    //! The fused `TwoSeed` lowerings against the field programs they replace (#932).
    //!
    //! The references are written with the unfused field operations (`mul`,
    //! `add`, `scale`), so they share no lowering with the override under test.
    //! The two sum the same terms in a different order and agree to rounding.
    //! Every operand is a composition of dense mixtures of primaries seeded
    //! along two directions, so all four parts carry live Hessian channels, and
    //! an override that drops a term fails here instead of passing on a zero
    //! channel.
    use super::{JetScalar, Order2, TwoSeed};
    use crate::nested_dual::JetField;

    const K: usize = 5;
    const TERMS: usize = 4;

    /// A mixture of every seeded primary, so every part's gradient is dense.
    fn mixture(vars: &[TwoSeed<K>; K], salt: usize) -> TwoSeed<K> {
        vars.iter()
            .enumerate()
            .fold(TwoSeed::constant(0.1 * salt as f64), |sum, (axis, var)| {
                let weight = 0.3 + 0.17 * ((axis + salt) % K) as f64 - 0.05 * salt as f64;
                sum.add(&var.scale(weight))
            })
    }

    fn operands() -> (Vec<TwoSeed<K>>, TwoSeed<K>, TwoSeed<K>) {
        let vars: [TwoSeed<K>; K] = std::array::from_fn(|axis| {
            TwoSeed::seed(
                0.35 - 0.11 * axis as f64,
                axis,
                0.6 - 0.17 * axis as f64,
                -0.4 + 0.13 * axis as f64,
            )
        });
        let right = mixture(&vars, 0)
            .compose_unary([0.9, -0.5, 0.27, -0.14, 0.06])
            .mul(&mixture(&vars, 1))
            .add(&mixture(&vars, 2).compose_unary([0.4, 0.3, -0.21, 0.12, -0.04]));
        let lefts = (0..TERMS)
            .map(|term| {
                mixture(&vars, term)
                    .compose_unary([0.2, 0.8, -0.3, 0.15, -0.07])
                    .mul(&mixture(&vars, term + 1))
                    .scale(0.4 + 0.23 * term as f64)
            })
            .collect();
        let addend = mixture(&vars, 3)
            .mul(&mixture(&vars, 4))
            .compose_unary([-0.6, 0.35, 0.44, -0.18, 0.05]);
        (lefts, right, addend)
    }

    fn order2_channels(x: &Order2<K>) -> Vec<f64> {
        let mut out = vec![x.0.v];
        out.extend_from_slice(&x.0.g);
        for row in &x.0.h {
            out.extend_from_slice(row);
        }
        out
    }

    /// Part-by-part, channel-by-channel agreement to rounding, and every
    /// Hessian channel of every part live.
    fn assert_two_seed_agrees(label: &str, fused: &TwoSeed<K>, reference: &TwoSeed<K>) {
        let parts = |x: &TwoSeed<K>| [x.base, x.eps, x.del, x.eps_del];
        for (part, (got, want)) in ["base", "eps", "del", "eps_del"]
            .iter()
            .zip(parts(fused).iter().zip(parts(reference).iter()))
        {
            let (got, want) = (order2_channels(got), order2_channels(want));
            for (index, (&got, &want)) in got.iter().zip(&want).enumerate() {
                let tolerance = 1.0e-13 * got.abs().max(want.abs()).max(1.0);
                assert!(
                    (got - want).abs() <= tolerance,
                    "{label} {part}: channel {index} fused {got:+.17e} vs field program {want:+.17e}"
                );
            }
            let live = got[1 + K..]
                .iter()
                .filter(|channel| channel.abs() > 1.0e-9)
                .count();
            assert_eq!(
                live,
                K * K,
                "{label} {part}: every Hessian channel under test must be live: {got:?}"
            );
        }
    }

    /// The fused two-seed linear combination and multiply-add against the field
    /// program each one names (#3473).
    #[test]
    fn fused_two_seed_semantic_primitives_match_the_field_program_3473() {
        let (lefts, right, addend) = operands();
        let weights = [0.7, -1.3, 0.45, 2.1];

        let combined = lefts
            .iter()
            .zip(weights)
            .fold(TwoSeed::constant(0.0), |sum, (input, weight)| {
                sum.add(&input.scale(weight))
            });
        assert_two_seed_agrees(
            "linear_combination",
            &TwoSeed::linear_combination(&lefts, &weights),
            &combined,
        );

        assert_two_seed_agrees(
            "multiply_add",
            &lefts[0].multiply_add(&right, &addend),
            &lefts[0].mul(&right).add(&addend),
        );

        let shift = 0.27;
        assert_eq!(
            right.add_constant(shift).base.0.v,
            right.base.0.v + shift,
            "add_constant shifts only the primal value"
        );
    }
}
