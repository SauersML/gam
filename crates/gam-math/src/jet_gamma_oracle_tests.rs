//! The `ln Γ` / `ψ` composition path of the Taylor jets (#932), against finite differences of a plain `f64` row loss
//! and against the closed tower of an affine argument.
//!
//! The row is the Gamma with mean `μ = e^{p₀}`, scale `σ = e^{p₁}` and shape `a = 1/σ² = e^{−2 p₁}`:
//!
//! ```text
//!   ℓ(p) = −(a − 1) log y + y e^{−(p₀ + 2 p₁)} + a (p₀ + 2 p₁) + log Γ(a).
//! ```
//!
//! `a` is nonlinear in `p₁`, so every order of the chain rule through `log Γ` is exercised, cross blocks included.
//! The finite differences call `statrs`' `ln_gamma` and share no code with the jets or their polygamma stacks.

use crate::jet_scalar::JetScalar;
use crate::jet_tower::{RowProgram, Tower4, program_full_tower};
use crate::polygamma::{ln_gamma_derivative_stack, polygamma_stack};

/// A response `y > 0` and the base primaries `(p₀, p₁) = (log μ, log σ)`.
#[derive(Clone, Copy, Debug)]
struct GammaRow {
    y: f64,
    p0: f64,
    p1: f64,
}

struct GammaLocScaleRow {
    rows: Vec<GammaRow>,
}

impl RowProgram<2> for GammaLocScaleRow {
    fn n_rows(&self) -> usize {
        self.rows.len()
    }

    fn primaries(&self, row: usize) -> Result<[f64; 2], String> {
        Ok([self.rows[row].p0, self.rows[row].p1])
    }

    fn eval<S: JetScalar<2>>(&self, row: usize, p: &[S; 2]) -> Result<S, String> {
        let y = self.rows[row].y;
        let log_y = y.ln();
        let a = p[1].scale(-2.0).exp();
        // q = log(σ² μ).
        let q = p[0].add(&p[1].scale(2.0));
        Ok(a.scale(-log_y)
            .add(&S::constant(log_y))
            .add(&S::constant(y).mul(&q.neg().exp()))
            .add(&a.mul(&q))
            .add(&a.ln_gamma()))
    }
}

/// The same row loss in plain `f64`.
fn gamma_nll_f64(row: &GammaRow, p0: f64, p1: f64) -> f64 {
    let a = (-2.0 * p1).exp();
    let q = p0 + 2.0 * p1;
    let log_y = row.y.ln();
    -a * log_y + log_y + row.y * (-q).exp() + a * q + statrs::function::gamma::ln_gamma(a)
}

/// Central differences on the nodes `{−2,−1,0,1,2}·h`, by derivative order: `f⁽ⁿ⁾ ≈ Σ coeff·f(node)/(norm·hⁿ)`, with
/// a truncation error `O(h^trunc)`.
const STENCIL_COEFF: [[f64; 5]; 5] = [
    [0.0, 0.0, 1.0, 0.0, 0.0],
    [1.0, -8.0, 0.0, 8.0, -1.0],
    [-1.0, 16.0, -30.0, 16.0, -1.0],
    [-1.0, 2.0, 0.0, -2.0, 1.0],
    [1.0, -4.0, 6.0, -4.0, 1.0],
];
const STENCIL_NORM: [f64; 5] = [1.0, 12.0, 12.0, 2.0, 1.0];
const STENCIL_TRUNC: [i32; 5] = [64, 4, 4, 2, 2];

/// `∂^a_{p₀} ∂^b_{p₁} ℓ` at one step size, by the tensor product of two stencils, `a + b ≤ 4`.
fn fd_partial_at(row: &GammaRow, a: usize, b: usize, h: f64) -> f64 {
    let mut acc = 0.0;
    for (i, &cai) in STENCIL_COEFF[a].iter().enumerate() {
        for (j, &cbj) in STENCIL_COEFF[b].iter().enumerate() {
            if cai != 0.0 && cbj != 0.0 {
                let x0 = row.p0 + (i as f64 - 2.0) * h;
                let x1 = row.p1 + (j as f64 - 2.0) * h;
                acc += cai * cbj * gamma_nll_f64(row, x0, x1);
            }
        }
    }
    acc / (STENCIL_NORM[a] * STENCIL_NORM[b] * h.powi((a + b) as i32))
}

/// The same partial with the leading truncation term cancelled between two step sizes (Richardson). At `h = 2⁻⁵` the
/// fourth-order quotients are still governed by truncation, not by the cancellation in their numerators.
fn fd_partial(row: &GammaRow, a: usize, b: usize) -> f64 {
    if a == 0 && b == 0 {
        return gamma_nll_f64(row, row.p0, row.p1);
    }
    let h = 1.0 / 32.0;
    let coarse = fd_partial_at(row, a, b, h);
    let fine = fd_partial_at(row, a, b, h * 0.5);
    let two_p = 2f64.powi(STENCIL_TRUNC[a].min(STENCIL_TRUNC[b]));
    (two_p * fine - coarse) / (two_p - 1.0)
}

/// A fixed pseudo-random sequence.
struct Lcg(u64);
impl Lcg {
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        lo + (hi - lo) * ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

/// Every channel of a tower, with the axes it differentiates.
fn channels(tower: &Tower4<2>) -> Vec<(Vec<usize>, f64)> {
    let mut all = vec![(vec![], tower.v)];
    for i in 0..2 {
        all.push((vec![i], tower.g[i]));
        for j in 0..2 {
            all.push((vec![i, j], tower.h[i][j]));
            for k in 0..2 {
                all.push((vec![i, j, k], tower.t3[i][j][k]));
                for l in 0..2 {
                    all.push((vec![i, j, k, l], tower.t4[i][j][k][l]));
                }
            }
        }
    }
    all
}

#[test]
fn gamma_dispersion_jet_tower_matches_independent_fd_oracle() {
    let mut rng = Lcg(0x9322_0203_6a6d_6d61);
    let rows: Vec<GammaRow> = (0..20)
        .map(|_| GammaRow {
            y: rng.uniform(0.5, 3.0),
            p0: rng.uniform(-0.5, 0.5),
            p1: rng.uniform(-0.3, 0.3),
        })
        .collect();
    let program = GammaLocScaleRow { rows: rows.clone() };
    for (row, fixture) in rows.iter().enumerate() {
        let tower: Box<Tower4<2>> = program_full_tower(&program, row).expect("gamma jet tower");
        for (axes, jet) in channels(&tower) {
            let second = axes.iter().sum::<usize>();
            let fd = fd_partial(fixture, axes.len() - second, second);
            let band = 1e-7 + 5e-6 * jet.abs().max(fd.abs());
            assert!((jet - fd).abs() <= band, "row {row} ∂{axes:?}: jet {jet:+.12e} vs FD {fd:+.12e}");
        }
    }
}

/// `f(c₀ p₀ + c₁ p₁ + c₂)` with `f` the log-gamma or the digamma function.
struct AffineComposeRow {
    c: [f64; 3],
    p: [f64; 2],
    digamma: bool,
}

impl RowProgram<2> for AffineComposeRow {
    fn n_rows(&self) -> usize {
        1
    }
    fn primaries(&self, row: usize) -> Result<[f64; 2], String> {
        if row >= self.n_rows() {
            return Err(format!("AffineComposeRow: row {row} out of range"));
        }
        Ok(self.p)
    }
    fn eval<S: JetScalar<2>>(&self, row: usize, p: &[S; 2]) -> Result<S, String> {
        if row >= self.n_rows() {
            return Err(format!("AffineComposeRow: row {row} out of range"));
        }
        let x = p[0].scale(self.c[0]).add(&p[1].scale(self.c[1])).add(&S::constant(self.c[2]));
        Ok(if self.digamma { x.digamma() } else { x.ln_gamma() })
    }
}

/// With an affine argument every channel is `∂^α = c^α · f^{(|α|)}(x₀)`, so each entry of the derivative stacks must
/// land at its own order.
#[test]
fn affine_special_function_composition_places_certified_stack_by_order() {
    for (digamma, c, p) in [
        (false, [0.7, -1.3, 4.0], [0.5, -0.25]),
        (false, [1.1, 0.4, 3.0], [-0.3, 0.6]),
        (true, [0.6, -0.9, 5.0], [0.2, 0.4]),
        (true, [-0.8, 1.2, 6.0], [-0.4, 0.1]),
    ] {
        let x0 = c[0] * p[0] + c[1] * p[1] + c[2];
        let stack = if digamma { polygamma_stack(x0, 5) } else { ln_gamma_derivative_stack(x0) };
        let program = AffineComposeRow { c, p, digamma };
        let tower: Box<Tower4<2>> = program_full_tower(&program, 0).expect("affine tower");
        for (axes, jet) in channels(&tower) {
            let closed = stack[axes.len()] * axes.iter().map(|&axis| c[axis]).product::<f64>();
            let band = 1e-11 + 1e-11 * jet.abs().max(closed.abs());
            assert!(
                (jet - closed).abs() <= band,
                "digamma={digamma} ∂{axes:?}: jet {jet:+.15e} vs closed {closed:+.15e}"
            );
        }
    }
}
