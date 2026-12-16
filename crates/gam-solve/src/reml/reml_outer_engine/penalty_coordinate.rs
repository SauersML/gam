use super::*;
pub use gam_problem::PenaltyCoordinate;

/// Exact pseudo-logdeterminant log|S|₊ and its derivatives with respect to ρ.
///
/// # Exact pseudo-logdet on the positive eigenspace
///
/// For S(ρ) = Σ exp(ρ_k) S_k with S_k ⪰ 0, the nullspace
/// N(S) = ∩_k N(S_k) is structurally fixed (independent of ρ).
/// No eigenvalue of S crosses zero during optimization, so the
/// pseudo-logdet L = Σ_{σ_i > 0} log σ_i is C∞ in ρ.
///
/// ## Computation
///
/// Eigendecompose S, identify positive eigenvalues σ_i > ε (where ε is a
/// relative threshold for numerical zero detection), then:
///
///   L(S)     = Σ_{positive} log σ_i
///   ∂_k L    = tr(S⁺ A_k)            where A_k = λ_k S_k
///   ∂²_kl L  = δ_{kl} ∂_k L − tr(S⁺ A_l S⁺ A_k)
///
/// S⁺ is the Moore-Penrose pseudoinverse restricted to the positive
/// eigenspace. These are the exact derivatives of L — no δ-regularization,
/// no nullity metadata, no chain-rule inconsistencies.
#[derive(Clone, Debug)]
pub struct PenaltyLogdetDerivs {
    /// L(S) = log|S|₊ — the exact pseudo-logdeterminant on the positive eigenspace.
    ///
    /// L(S) = Σ_{σ_i > ε} log σ_i, where ε is a relative threshold that
    /// identifies the structural nullspace directly from the eigenspectrum.
    pub value: f64,
    /// ∂/∂ρₖ L(S) — first derivatives (one per smoothing parameter).
    ///
    /// ∂_k L = tr(S⁺ Aₖ) where Aₖ = λₖ Sₖ and S⁺ is the pseudoinverse
    /// restricted to the positive eigenspace.
    pub first: Array1<f64>,
    /// ∂²/(∂ρₖ∂ρₗ) L(S) — second derivatives (for outer Hessian).
    ///
    /// ∂²_kl L = δ_{kl} ∂_k L − λₖ λₗ tr(S⁺ Sₖ S⁺ Sₗ).
    pub second: Option<Array2<f64>>,
}

/// Unified representation of a single smoothing-parameter penalty coordinate.
///

// PenaltyLogdetEigenspace, build_penalty_logdet_eigenspace,
// scaled_penalty_logdet_nullspace_leakage, and frobenius_inner_same_shape
// have been replaced by the canonical PenaltyPseudologdet in
// super::super::penalty_logdet. All callers now use that module directly.

/// Reduced trace kernel `K = U · M · Uᵀ` for pseudo-logdet REML/LAML
/// criteria: an orthonormal column basis `u_s` (p × r) plus the r × r
/// symmetric reduced kernel `h_proj_inverse`, with `tr(K · A)` evaluated as
/// `tr(M · Uᵀ A U)` so contractions run on the r-dimensional subspace.
///
/// Two producers install it, with different (documented) exactness domains:
///
/// 1. **Intrinsic spectral form (#901,
///    `intrinsic_hessian_pseudo_logdet_parts_from_eigensystem`, read by post-fit
///    inference on H's identified subspace):** `u_s = U_H`, the kept
///    eigenvectors of the penalized Hessian `H_pen`, and `h_proj_inverse =
///    diag(1/σ_a)`. Then `K = H_pen⁺` exactly, and `tr(K · Ḣ)` is the exact
///    first derivative of the cost's `log|H_pen|₊` along **every** drift
///    direction — penalty-supported or not, moving-subspace ψ drifts
///    included — because on a constant-rank stratum first-order eigenvector
///    motion cancels out of the pseudo-logdet derivative. This object can be
///    traced against the GLM IFT correction `D_β H[v] = X' diag(c ⊙ X v) X`
///    (which leaks onto `null(S)` via the intercept column) without error.
///
/// 2. **Range(Sλ) Schur block (#752, `joint_penalty_subspace_trace_parts`
///    in custom_family.rs):** `u_s` spans `range(Sλ)` and `h_proj_inverse =
///    U_Sᵀ (H+Sλ)⁺ U_S`. For penalty-supported `A` (`A = ∂Sλ/∂ρ`), the
///    identity `U_S U_Sᵀ A U_S U_Sᵀ = A` gives `tr(K · A) = tr((H+Sλ)⁺ A) =
///    d log|H+Sλ|₊/dρ` — exact for the ρ family. It is **not** exact for
///    drifts with `null(Sλ)` support (GLM cubic corrections, ψ basis
///    drifts); paths that carry such drifts must install form 1.
///
/// Historically this struct carried a third reading — `(U_Sᵀ H U_S)⁻¹`, the
/// plain projected inverse paired with the projected cost `log|U_Sᵀ H U_S|₊`.
/// That object is WRONG as a REML determinant term: splitting `H` over
/// `range(S) ⊕ ker(S)` as `[[A,B],[Bᵀ,C]]`, the projected logdet is
/// `log det A`, dropping the θ-dependent Schur curvature
/// `log det(C − BᵀA⁻¹B)` of the likelihood-identified, penalty-null block
/// (sign-flipped ρ-gradients, ~1e5 ψ blow-ups vs FD — #901). No producer
/// builds it anymore.
#[derive(Clone, Debug)]
pub struct PenaltySubspaceTrace {
    pub u_s: Array2<f64>,
    pub h_proj_inverse: Array2<f64>,
    /// The eigenpairs of the priced precision this kernel drops, from the same
    /// eigendecomposition as `u_s`: an orthonormal `p × d` basis and its `d`
    /// eigenvalues. `K = M⁺` is a spectral function of `M`, so its derivative
    /// couples every kept eigenpair to every dropped one (see
    /// [`Self::pseudo_inverse_rotation`]); a kernel that keeps every eigenpair
    /// carries `d = 0`.
    pub dropped_basis: Array2<f64>,
    pub dropped_eigenvalues: Array1<f64>,
    /// The additive scalar that turns the operator's own `logdet()` into the
    /// pseudo-log-determinant THIS kernel is the derivative kernel of (#2765).
    ///
    /// Both producers compute the corrected value and the kernel from one
    /// eigendecomposition of one matrix, and both used to hand them back as two
    /// unrelated things: the scalar into `InnerSolution::hessian_logdet_
    /// correction` (whose documented meaning is a UNIFORM RESCALE `−p·log s`,
    /// nothing else) and the kernel into `penalty_subspace_trace`. Two fields
    /// travelling separately can be separated, and the tangent-projection entry
    /// separated them: it drops the kernel (correctly — a p-space subspace
    /// kernel does not act on an m-dimensional face) while KEEPING the scalar,
    /// rescaled by the rank ratio `m/p` as though it were the uniform rescale it
    /// is not. The criterion's value then carried a θ-varying term with no
    /// kernel anywhere to differentiate it, and the outer gradient was short by
    /// exactly that term's derivative — measured on the #2765 fixture as the
    /// DOMINANT half of the `logdet_h` disagreement on every θ coordinate.
    ///
    /// Carrying the scalar HERE makes the pairing structural: a lane that drops
    /// the kernel drops the correction with it, because they are one object.
    pub logdet_correction: f64,
}

impl PenaltySubspaceTrace {
    /// The forward error of the `log|H|` a criterion built on `operator_bound`'s
    /// factor and this kernel carries (#2954). Where the kernel replaces the
    /// operator's determinant (`logdet_correction ≠ 0`) the criterion's `log|H|`
    /// is the kernel's pseudo-determinant, which carries no derived bound, so
    /// there is none and a certificate takes no Newton-decrement verdict: the
    /// operator's bound prices a determinant the criterion does not read.
    /// Otherwise the operator's bound stands.
    pub fn determinant_forward_error(&self, operator_bound: Option<f64>) -> Option<f64> {
        if self.logdet_correction != 0.0 {
            None
        } else {
            operator_bound
        }
    }
}

/// The kept–dropped part of the Fréchet derivative of a kept-spectrum
/// pseudo-inverse along one precision drift, `L·U_Dᵀ + U_D·Lᵀ` (see
/// [`PenaltySubspaceTrace::pseudo_inverse_rotation`]).
#[derive(Clone, Debug)]
pub struct PseudoInverseRotation<'a> {
    left: Array2<f64>,
    dropped_basis: &'a Array2<f64>,
}

impl PseudoInverseRotation<'_> {
    /// The rotation applied to `v`.
    pub fn apply(&self, v: &Array1<f64>) -> Array1<f64> {
        self.left.dot(&self.dropped_basis.t().dot(v)) + self.dropped_basis.dot(&self.left.t().dot(v))
    }

    /// The rotation applied to every column of `v`.
    pub fn apply_columns(&self, v: &Array2<f64>) -> Array2<f64> {
        self.left.dot(&self.dropped_basis.t().dot(v)) + self.dropped_basis.dot(&self.left.t().dot(v))
    }
}

impl PenaltySubspaceTrace {
    /// The part of `D(M⁺)[Ṁ]` that `−K·Ṁ·K` omits, given `Ṁ·U_D`.
    ///
    /// `K = U_K Σ_K⁻¹ U_Kᵀ` is the spectral function `f(M)` with `f(σ) = 1/σ` on the kept
    /// eigenpairs and `0` on the dropped ones. On a stratum where the kept set is fixed its
    /// derivative is the Daleckii–Krein form `U (F ∘ UᵀṀU) Uᵀ` with the divided differences
    /// `F_ij = (f(σ_i) − f(σ_j))/(σ_i − σ_j)`: `−1/(σ_iσ_j)` between two kept eigenpairs, which is
    /// `−K·Ṁ·K`, `1/(σ_i(σ_i − σ_j))` between kept `i` and dropped `j`, and `0` between two dropped
    /// ones. The kept–dropped block is this rotation, `L·U_Dᵀ + U_D·Lᵀ` with
    /// `L = U_K (F ∘ U_KᵀṀU_D)`. It vanishes when the kernel drops nothing, and is not small
    /// when a dropped eigenvalue is: an indefinite precision's negative eigenvalue enters
    /// through `σ_i − σ_j` (gam#2952).
    pub fn pseudo_inverse_rotation(
        &self,
        rate_on_dropped: &Array2<f64>,
    ) -> Result<PseudoInverseRotation<'_>, String> {
        let (p, _) = self.u_s.dim();
        if rate_on_dropped.dim() != (p, self.dropped_eigenvalues.len()) {
            return Err(format!(
                "pseudo-inverse rotation: the drift on the dropped basis is {:?}, expected ({p}, {})",
                rate_on_dropped.dim(),
                self.dropped_eigenvalues.len()
            ));
        }
        let coupling = self.u_s.t().dot(rate_on_dropped) * &self.kept_dropped_divided_differences()?;
        Ok(PseudoInverseRotation {
            left: self.u_s.dot(&coupling),
            dropped_basis: &self.dropped_basis,
        })
    }

    /// The part of the second derivative of `K = M⁺` along two drifts `Ė`, `Ġ` and their pair
    /// drift `M̈` that the inverse identities omit, applied to every column of `vectors`:
    /// `(D²K[Ė, Ġ] − K Ė K Ġ K − K Ġ K Ė K) v + (D K[M̈] + K M̈ K) v`.
    ///
    /// The second Daleckii–Krein form is `D²K[Ė, Ġ]_ab = Σ_c f[a,c,b] (Ė_ac Ġ_cb + Ġ_ac Ė_cb)` in
    /// `M`'s eigenbasis, with the second divided differences of `f(σ) = 1/σ` kept and `0` dropped:
    /// `1/(σ_aσ_cσ_b)` when all three are kept (the inverse's `K Ė K Ġ K + K Ġ K Ė K`),
    /// `−(σ_a + σ_c − σ_j)/(σ_aσ_c(σ_a − σ_j)(σ_c − σ_j))` for two kept `a, c` and one dropped `j`,
    /// `1/(σ_a(σ_a − σ_j)(σ_a − σ_l))` for one kept `a` and two dropped `j, l`, and `0` when all
    /// three are dropped. Every term with a dropped index reads a kept–dropped or dropped–dropped
    /// block of a drift, from `Ė·U_D` and `Ġ·U_D`, or a kept–kept block against one of `2d`
    /// vectors per drift that do not depend on `vectors`. `D K[M̈] + K M̈ K` is the first-order
    /// rotation of the pair drift, from `M̈·U_D` (gam#2952).
    pub fn pseudo_inverse_second_rotation(
        &self,
        apply_e: &dyn Fn(&Array1<f64>) -> Array1<f64>,
        apply_g: &dyn Fn(&Array1<f64>) -> Array1<f64>,
        e_on_dropped: &Array2<f64>,
        g_on_dropped: &Array2<f64>,
        second_on_dropped: &Array2<f64>,
        vectors: &Array2<f64>,
    ) -> Result<Array2<f64>, String> {
        let phi = self.kept_dropped_divided_differences()?;
        let (p, r) = self.u_s.dim();
        let d = self.dropped_eigenvalues.len();
        let m = vectors.ncols();
        for (what, block) in [("E", e_on_dropped), ("G", g_on_dropped), ("pair", second_on_dropped)] {
            if block.dim() != (p, d) {
                return Err(format!(
                    "pseudo-inverse second rotation: the {what} drift on the dropped basis is {:?}, \
                     expected ({p}, {d})",
                    block.dim()
                ));
            }
        }
        if vectors.nrows() != p {
            return Err(format!(
                "pseudo-inverse second rotation: {} rows of vectors against p = {p}",
                vectors.nrows()
            ));
        }
        let mut out = self.pseudo_inverse_rotation(second_on_dropped)?.apply_columns(vectors);
        if d == 0 {
            return Ok(out);
        }
        let kept: Array1<f64> = (0..r).map(|i| 1.0 / self.h_proj_inverse[[i, i]]).collect();
        let psi = Array2::from_shape_fn((r, d), |(i, j)| 1.0 / (kept[i] - self.dropped_eigenvalues[j]));
        let v_kept = self.u_s.t().dot(vectors);
        let v_dropped = self.dropped_basis.t().dot(vectors);
        let mut alpha = Array2::<f64>::zeros((r, m));
        let mut delta = Array2::<f64>::zeros((d, m));
        // `(x, y)` runs over `(Ė, Ġ)` and `(Ġ, Ė)`: the two orderings of `Ė_ac Ġ_cb + Ġ_ac Ė_cb`.
        let orderings: [(&dyn Fn(&Array1<f64>) -> Array1<f64>, &Array2<f64>, &dyn Fn(&Array1<f64>) -> Array1<f64>, &Array2<f64>); 2] = [
            (apply_e, e_on_dropped, apply_g, g_on_dropped),
            (apply_g, g_on_dropped, apply_e, e_on_dropped),
        ];
        // `U_Kᵀ X U_K w`, the kept–kept block of a drift against `w`.
        let kept_block = |apply: &dyn Fn(&Array1<f64>) -> Array1<f64>, w: &Array1<f64>| {
            self.u_s.t().dot(&apply(&self.u_s.dot(w)))
        };
        for (apply_x, x_on_dropped, apply_y, y_on_dropped) in orderings {
            let x_kd = self.u_s.t().dot(x_on_dropped);
            let x_dd = self.dropped_basis.t().dot(x_on_dropped);
            let y_kd = self.u_s.t().dot(y_on_dropped);
            let y_dd = self.dropped_basis.t().dot(y_on_dropped);
            for j in 0..d {
                let (phi_j, psi_j) = (phi.column(j).to_owned(), psi.column(j).to_owned());
                // a, c kept, b = j dropped: Σ_c f[a,c,j] X_ac Y_cj v̂_j, with
                // f[a,c,j] = −(1/σ_a)φ_cj − φ_aj ψ_cj.
                let x_phi = kept_block(apply_x, &(&y_kd.column(j) * &phi_j));
                let x_psi = kept_block(apply_x, &(&y_kd.column(j) * &psi_j));
                let first = (&x_phi / &kept).mapv(|value| -value) - &(&x_psi * &phi_j);
                for column in 0..m {
                    alpha.column_mut(column).scaled_add(v_dropped[[j, column]], &first);
                }
                // a = j dropped, c, b kept: Σ_{c,b} f[c,b,j] X_jc Y_cb v̂_b, with
                // f[c,b,j] = −(1/σ_c)φ_bj − φ_cj ψ_bj; Y is symmetric, so it is applied to the
                // X-side vectors, which do not depend on the columns.
                let y_over = kept_block(apply_y, &(&x_kd.column(j) / &kept));
                let y_phi = kept_block(apply_y, &(&x_kd.column(j) * &phi_j));
                for column in 0..m {
                    let v = v_kept.column(column);
                    let value: f64 = (0..r)
                        .map(|c| -y_over[c] * phi_j[c] * v[c] - y_phi[c] * psi_j[c] * v[c])
                        .sum();
                    delta[[j, column]] += value;
                }
            }
            let phi_x = &phi * &x_kd;
            let psi_y = &psi * &y_kd;
            // a, b kept, c dropped: f[a,b,c] = −(1/σ_a)φ_bc − φ_ac ψ_bc.
            let s1 = (&phi * &y_kd).t().dot(&v_kept);
            let s2 = psi_y.t().dot(&v_kept);
            let mut middle = x_kd.dot(&s1);
            for (a, mut row) in middle.rows_mut().into_iter().enumerate() {
                row.mapv_inplace(|value| -value / kept[a]);
            }
            alpha += &(middle - phi_x.dot(&s2));
            // a kept, c and b dropped: f[a,c,b] = φ_ac ψ_ab.
            alpha += &((phi_x.dot(&y_dd) * &psi).dot(&v_dropped));
            // a dropped, c kept, b dropped: f[a,c,b] = φ_ca ψ_cb.
            delta += &phi_x.t().dot(&psi_y).dot(&v_dropped);
            // a dropped, c dropped, b kept: f[a,c,b] = φ_ba ψ_bc.
            for a in 0..d {
                for c in 0..d {
                    let weights = &phi.column(a) * &psi_y.column(c);
                    let moved = weights.dot(&v_kept);
                    delta.row_mut(a).scaled_add(x_dd[[a, c]], &moved);
                }
            }
        }
        out += &self.u_s.dot(&alpha);
        out += &self.dropped_basis.dot(&delta);
        Ok(out)
    }

    /// `F_ij = 1/(σ_i(σ_i − σ_j))` for kept `i` and dropped `j`: the divided difference of
    /// `f(σ) = 1/σ` on the kept side and `0` on the dropped side, `r × d`.
    fn kept_dropped_divided_differences(&self) -> Result<Array2<f64>, String> {
        let (p, r) = self.u_s.dim();
        let d = self.dropped_eigenvalues.len();
        if self.dropped_basis.dim() != (p, d) || self.h_proj_inverse.dim() != (r, r) {
            return Err(format!(
                "kept-dropped divided differences: dropped basis {:?} and reduced kernel {:?} \
                 against p = {p}, r = {r}, d = {d}",
                self.dropped_basis.dim(),
                self.h_proj_inverse.dim()
            ));
        }
        if d > 0
            && (0..r).any(|i| (0..r).any(|j| i != j && self.h_proj_inverse[[i, j]] != 0.0))
        {
            return Err("kept-dropped divided differences need the spectral kernel diag(1/σ)".to_string());
        }
        Ok(Array2::from_shape_fn((r, d), |(i, j)| {
            let kept = 1.0 / self.h_proj_inverse[[i, i]];
            1.0 / (kept * (kept - self.dropped_eigenvalues[j]))
        }))
    }

    /// The cross term of the exact second derivative of `log|M|₊` along two drifts, from their
    /// kept blocks `R = U_KᵀḢU_K` and kept–dropped blocks `B = U_KᵀḢU_D`:
    /// `−tr(K Ḣ_i K Ḣ_j) + 2 Σ F_ab B_i,ab B_j,ab`.
    ///
    /// `∂_j log|M|₊ = tr(K Ḣ_j)` is exact on a stratum, and its derivative along `i` reads
    /// `D(M⁺)[Ḣ_i] = −K Ḣ_i K + L U_Dᵀ + U_D Lᵀ` ([`Self::pseudo_inverse_rotation`]). The rotation
    /// contributes `tr((L U_Dᵀ + U_D Lᵀ) Ḣ_j) = 2 Σ F ∘ B_i ∘ B_j`, which a kernel that drops a
    /// nonzero eigenvalue cannot leave out (gam#2952).
    pub(crate) fn pseudo_logdet_cross(
        &self,
        reduced_i: &Array2<f64>,
        reduced_j: &Array2<f64>,
        coupled_i: &Array2<f64>,
        coupled_j: &Array2<f64>,
    ) -> Result<f64, String> {
        let divided = self.kept_dropped_divided_differences()?;
        if coupled_i.dim() != divided.dim() || coupled_j.dim() != divided.dim() {
            return Err(format!(
                "pseudo-logdet cross: kept-dropped blocks {:?} and {:?} against {:?}",
                coupled_i.dim(),
                coupled_j.dim(),
                divided.dim()
            ));
        }
        let kept = -self.trace_projected_logdet_cross_reduced(reduced_i, reduced_j);
        if divided.is_empty() {
            return Ok(kept);
        }
        let rotation: f64 = divided
            .iter()
            .zip(coupled_i.iter().zip(coupled_j.iter()))
            .map(|(f, (bi, bj))| f * bi * bj)
            .sum();
        Ok(kept + 2.0 * rotation)
    }

    /// `U_Kᵀ · A · U_D` for a dense `A`: the kept–dropped block `Self::pseudo_logdet_cross` reads.
    pub fn couple_dropped(&self, a: &Array2<f64>) -> Array2<f64> {
        gam_linalg::faer_ndarray::fast_atb(&self.u_s, &gam_linalg::faer_ndarray::fast_ab(a, &self.dropped_basis))
    }

    /// `U_Kᵀ · A · U_D` for `A` exposed only as a `HyperOperator`.
    pub(crate) fn couple_dropped_operator<O>(&self, a: &O) -> Array2<f64>
    where
        O: HyperOperator + ?Sized,
    {
        gam_linalg::faer_ndarray::fast_atb(&self.u_s, &a.mul_mat(&self.dropped_basis))
    }
}

impl PenaltySubspaceTrace {
    /// Compute `tr(K · A)` where `K = U_S · h_proj_inverse · U_Sᵀ` — the
    /// pseudo-logdet trace kernel (see the struct doc for the two producer
    /// forms and their exactness domains).
    ///
    /// Uses the identity `tr(K · A) = tr(h_proj_inverse · U_Sᵀ A U_S)` so the
    /// reduction runs on the r × r subspace rather than materializing K.
    pub fn trace_projected_logdet(&self, a: &Array2<f64>) -> f64 {
        gam_terms::construction::trace_penalty_covariance_in_orthogonal_basis(
            a,
            &self.u_s,
            &self.h_proj_inverse,
        )
    }

    /// Reduce a p × p matrix `A` to its r × r projection `U_Sᵀ · A · U_S`.
    ///
    /// Exposed so callers that need the same reduced matrix for both the
    /// single-trace `tr(K · A)` and the cross-trace `tr(K · A · K · B)`
    /// can avoid repeating the p × p · p × r matmuls.  Routes through
    /// faer's parallel SIMD GEMM (`fast_atb` / `fast_ab`) so the p-large
    /// contraction axis amortizes across all cores.
    pub fn reduce(&self, a: &Array2<f64>) -> Array2<f64> {
        let u_s_t_a = gam_linalg::faer_ndarray::fast_atb(&self.u_s, a);
        gam_linalg::faer_ndarray::fast_ab(&u_s_t_a, &self.u_s)
    }

    /// Compute `tr(H_proj⁻¹ · R)` given an already-reduced `R = U_Sᵀ A U_S`.
    pub(crate) fn trace_projected_logdet_reduced(&self, r_mat: &Array2<f64>) -> f64 {
        gam_terms::construction::trace_reduced_penalty_covariance(r_mat, &self.h_proj_inverse)
    }

    /// Cross-trace given pre-reduced blocks `R_A = U_Sᵀ A U_S`, `R_B = U_Sᵀ B U_S`.
    pub(crate) fn trace_projected_logdet_cross_reduced(&self, ra: &Array2<f64>, rb: &Array2<f64>) -> f64 {
        // left = H_proj⁻¹ · R_A ;  right = H_proj⁻¹ · R_B ;  tr(left · right).
        let left = self.h_proj_inverse.dot(ra);
        let right = self.h_proj_inverse.dot(rb);
        dense::trace_product(&left, &right)
    }

    /// Reduce a `HyperOperator` `A` to its `r × r` projection
    /// `U_Sᵀ · A · U_S` without materializing the dense `p × p` block.
    /// Uses `A.mul_mat(U_S)` so an Hv-only operator is probed in `r` matvecs
    /// (each `O(work_of_A)`), then a single `r × p × r` reduction routed
    /// through faer's parallel SIMD GEMM (`fast_atb`).
    pub(crate) fn reduce_operator<O>(&self, a: &O) -> Array2<f64>
    where
        O: HyperOperator + ?Sized,
    {
        a.projected_matrix(&self.u_s)
    }

    /// `tr(K · A)` for `A` exposed only as a `HyperOperator`.  Mirrors
    /// [`Self::trace_projected_logdet`] without forcing dense materialization
    /// of `A`.
    pub(crate) fn trace_operator<O>(&self, a: &O) -> f64
    where
        O: HyperOperator + ?Sized,
    {
        self.trace_projected_logdet_reduced(&self.reduce_operator(a))
    }

    /// Projected leverage `h^{G,proj}_i = Xᵢᵀ · K · Xᵢ` for every row of `x`.
    ///
    /// Computed in bulk as `Z = X · U_S` (`n × r`) then
    /// `h^{G,proj}_i = (Z H_proj⁻¹ Zᵀ)_{ii} = Σ_{a,b} Z_{ia} (H_proj⁻¹)_{ab} Z_{ib}`,
    /// total cost `O(n · p · r + n · r²)` — strictly cheaper than `n` calls
    /// to `Self::apply` because the `n × p · p × r` GEMM streams the
    /// `p`-axis once.  Streams `X` through `try_row_chunk` so operator-backed
    /// (Lazy) designs at large scale never densify the full `(n × p)` block.
    pub(crate) fn xt_projected_kernel_x_diagonal(&self, x: &DesignMatrix) -> Array1<f64> {
        let n = x.nrows();
        let p = x.ncols();
        let r = self.u_s.ncols();
        assert_eq!(self.u_s.nrows(), p);
        assert_eq!(self.h_proj_inverse.nrows(), r);
        assert_eq!(self.h_proj_inverse.ncols(), r);

        let block = gam_runtime::resource::byte_balanced_row_chunk(p, n);

        let mut h = Array1::<f64>::zeros(n);
        let mut start = 0usize;
        while start < n {
            let end = (start + block).min(n);
            let rows = x.try_row_chunk(start..end).unwrap_or_else(|err| {
                // SAFETY: `start..end` is constructed from
                // `0..n = 0..x.nrows()` with `end = (start+block).min(n)`,
                // so it is always a valid sub-range of `x`. Failure means
                // the operator broke its row-chunk contract.
                // SAFETY: row range built from 0..x.nrows(); failure means operator broke its contract.
                reml_contract_panic(format!(
                    "xt_projected_kernel_x_diagonal: row chunk failed: {err}"
                ))
            });
            // Z_chunk = rows · U_S  ((end-start) × r).
            let z_chunk = gam_linalg::faer_ndarray::fast_ab(&rows, &self.u_s);
            // h_i = Σ_{a,b} Z_{ia} (H_proj⁻¹)_{ab} Z_{ib}.
            for (i, row_z) in z_chunk.outer_iter().enumerate() {
                let mut acc = 0.0;
                for (z_a, h_row) in row_z
                    .iter()
                    .copied()
                    .zip(self.h_proj_inverse.rows().into_iter())
                {
                    let mut inner = 0.0;
                    for (h_value, z_b) in h_row.iter().copied().zip(row_z.iter().copied()) {
                        inner += h_value * z_b;
                    }
                    acc += z_a * inner;
                }
                h[start + i] = acc;
            }
            start = end;
        }
        h
    }

    /// Euclidean projection onto the retained penalty/Hessian range used by
    /// this projected kernel: `P_S a = U_S U_Sᵀ a`.
    pub(crate) fn project_onto_subspace(&self, a: &Array1<f64>) -> Array1<f64> {
        let proj_a = gam_linalg::faer_ndarray::fast_atv(&self.u_s, a);
        gam_linalg::faer_ndarray::fast_av(&self.u_s, &proj_a)
    }

    /// Apply the projected pseudo-inverse `K = U_S · H_proj⁻¹ · U_Sᵀ` to a
    /// vector `a`, returning the minimum-norm solution `v = K · a` of the
    /// system `H v = a` restricted to `range(S₊)`.
    ///
    /// This is the correct stand-in for `H⁻¹ · a` in all per-coordinate
    /// outer-gradient/Hessian formulas when the rank-deficient LAML fix is
    /// active (`penalty_subspace_trace = Some`). The full `H⁻¹ · a` solve
    /// amplifies any component of `a` outside `range(H_free)` by
    /// `1/σ_min(H_active_normal)` — which on large-scale survival
    /// marginal-slope is ~10¹² and propagates into outer gradients of
    /// magnitude 10¹⁴, suppressed by the envelope tripwire downstream and
    /// killing every seed before the fit can take a step. Dropping the
    /// `ker(M)` component of `a` is exactly what the cost `½ log|M|₊` demands —
    /// that subspace is the cost's gauge, so the drop is bit-invariant for the
    /// correction regardless of the residual's gauge-direction magnitude;
    /// `ProjectedKktResidual::projected_into_reduced_range` certifies only that
    /// the dropped component is genuinely invisible to this kernel (no retained-
    /// range leakage / orthonormal `U_S`) before the IFT correction uses it. The
    /// returned gradient lives on the identifiable manifold, matching the
    /// projected `½ log|M|₊` term.
    ///
    /// Costs `O(p·r + r²)` for the two `U_S`-contractions plus the `r × r`
    /// solve — strictly cheaper than the `O(p²)` full `hop.solve_multi`
    /// when `r ≪ p`, and bounded regardless of `σ_min(H)`.
    pub fn apply_pseudo_inverse(&self, a: &Array1<f64>) -> Array1<f64> {
        // The one sensitivity operator (#935): the projected inverse action
        // `U_S · H_proj⁻¹ · U_Sᵀ · a` has a single spelling, shared with every
        // other consumer of `FittedInverse::Projected`.
        self.sensitivity().apply(a)
    }

    /// View this projected trace kernel as the unified `FitSensitivity`
    /// (#935) over the rank-deficient LAML convention `K = U_S · H_proj⁻¹ ·
    /// U_Sᵀ`. The trace machinery stays here; the *inverse action* is the
    /// shared operator, so no site can disagree about what `H⁻¹` means.
    pub fn sensitivity(&self) -> crate::sensitivity::FitSensitivity<'_> {
        crate::sensitivity::FitSensitivity::from_projected(&self.u_s, &self.h_proj_inverse)
    }

}

/// An orthonormal `p × r` basis `B` and the eigenvalues `σ` a mode-response kernel divides by on
/// it, `K = B · diag(1/σ) · Bᵀ` (gam#2765).
#[derive(Clone)]
pub struct InvertedSpan {
    pub(crate) basis: Array2<f64>,
    pub(crate) eigenvalues: Vec<f64>,
    /// An eigenvalue at or below this is not resolved from zero by the
    /// decomposition it came from.
    pub(crate) rounding_band: f64,
}

impl InvertedSpan {
    /// A span whose eigenvalues an eigensolver read off a formed matrix.
    pub(crate) fn from_eigenpairs(basis: Array2<f64>, eigenvalues: Vec<f64>) -> Self {
        let rounding_band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(&eigenvalues);
        Self {
            basis,
            eigenvalues,
            rounding_band,
        }
    }

    /// The active eigenpairs of an exact dense spectral operator, with the regularized eigenvalues
    /// its `solve` divides by. An operator priced from a root resolves `σ` wherever the root
    /// resolves `√σ`, so its band is the square of the root's. Where an LLT proved a floor under
    /// `H`'s smallest eigenvalue, the computed one is at most its distance to that floor too high.
    /// A computed one below the floor is off by its own size, and the kernels were built from it:
    /// it keeps the eigensolver's band.
    pub(crate) fn from_dense_spectral(op: &DenseSpectralOperator) -> Option<Self> {
        let active: Vec<usize> = (0..op.n_dim).filter(|&j| op.active_mask[j]).collect();
        if active.is_empty() {
            return None;
        }
        let mut span = Self::from_eigenpairs(
            op.eigenvectors.select(ndarray::Axis(1), &active),
            active.iter().map(|&j| op.reg_eigenvalues[j]).collect(),
        );
        if let Some(root) = &op.root {
            span.rounding_band = root.band * root.band;
        }
        let softest = active
            .iter()
            .map(|&j| op.raw_eigenvalues[j])
            .fold(f64::INFINITY, f64::min);
        if let Some(floor) = op.softest_floor.filter(|floor| softest > *floor) {
            span.rounding_band = span.rounding_band.min(softest - floor);
        }
        Some(span)
    }
}

/// `t₃ = vᵀ D_β M[v] v` along a unit `v`, at the provider's curvature scale, where `M` is the complete
/// operator the mode response inverts (gam#2765). A provider that declares no corrections has a
/// curvature that does not move with `β`, so its drift is zero and is not requested. Otherwise
/// `hessian_derivative_correction(v) = −D_β M_logdet[v]` is applied along `v` without materializing
/// it, and `mode_response_rhs_correction` adds the motion `D_β C[−v]·v` of the stationarity
/// operator's difference `C` from the log-determinant operator, with the same sign and scale; with
/// no outer coordinate named it carries no explicit partial. When that difference moves but the
/// provider declares its motion not supplied, `t₃` is the log-determinant operator's share alone
/// and says so ([`CompletionShare::NotSupplied`]).
pub fn inner_mode_third_derivative(
    provider: &dyn HessianDerivativeProvider,
    direction: &Array1<f64>,
) -> Result<(f64, CompletionShare), String> {
    let mut image = Array1::<f64>::zeros(direction.len());
    if provider.has_corrections()
        && let Some(correction) = provider.hessian_derivative_correction_result(direction)?
    {
        image += &correction.apply(direction);
    }
    let completion = match provider.mode_response_rhs_correction() {
        None => CompletionShare::Priced,
        Some(_) if !provider.mode_response_rhs_correction_supplied() => CompletionShare::NotSupplied,
        Some(correction) => {
            image += &correction(None, None, direction, direction)?;
            CompletionShare::Priced
        }
    };
    Ok((-direction.dot(&image), completion))
}

/// The inner mode's Laplace validity along its softest direction ([`InnerModeFold`], gam#2765,
/// gam#979). `span` is what the mode response inverts; `curvature_scale` is the uniform scale that
/// operator and `third_along` both carry (`InnerSolution::rho_curvature_scale`); `third_along(v)`
/// returns `vᵀ D_β M[v] v` at that scale for a unit `v`. The softest eigenpair is the smallest
/// signed eigenvalue, so a span that is not positive definite is refused by the rounding band
/// before any derivative is priced.
///
/// The verdict reads `σ` against the band alone. `t₃` and its cubic share are priced only when
/// `third_along` is given, and only above the band: below it the trial is refused before any
/// derivative is spent. The unified evaluator supplies it since gam#3173, because an evaluation's
/// record now has a consumer — the start past the saddle that
/// [`InnerModeFold::saddle_crossing_displacement`] names — and `t₃` is what places that saddle.
/// The softest eigenVECTOR is carried on every record, priced or not: the grading holds it
/// already, and it is what the record is measured along.
pub(crate) fn grade_inner_mode_fold(
    span: &InvertedSpan,
    curvature_scale: f64,
    third_along: Option<&dyn Fn(&Array1<f64>) -> Result<(f64, CompletionShare), String>>,
) -> Result<InnerModeFold, String> {
    let softest = span
        .eigenvalues
        .iter()
        .enumerate()
        .min_by(|(_, left), (_, right)| left.total_cmp(right))
        .map(|(index, _)| index)
        .ok_or_else(|| "the span the mode response inverts is empty".to_string())?;
    let sigma = span.eigenvalues[softest] / curvature_scale;
    let rounding_band = span.rounding_band / curvature_scale;
    let softest_direction = span.basis.column(softest).to_owned();
    let third_along = match third_along {
        Some(third_along) if sigma > rounding_band => third_along,
        _ => {
            return Ok(InnerModeFold {
                sigma,
                rounding_band,
                softest_direction,
                third_derivative: None,
                cubic_correction: None,
                quartic_correction: QuarticShare::NotPriced,
                completion: None,
            });
        }
    };
    let (third, completion) = third_along(&softest_direction)?;
    let third = third / curvature_scale;
    Ok(InnerModeFold {
        sigma,
        rounding_band,
        softest_direction,
        third_derivative: Some(third),
        cubic_correction: Some(5.0 * third * third / (24.0 * sigma.powi(3))),
        quartic_correction: QuarticShare::NotPriced,
        completion: Some(completion),
    })
}

impl ProjectedKktResidual {
    pub(crate) fn projected_into_reduced_range(
        &self,
        kernel: &PenaltySubspaceTrace,
    ) -> Result<Self, String> {
        match self.subspace {
            KktResidualSubspace::ReducedRange => Ok(self.clone()),
            KktResidualSubspace::ActiveProjected => {
                let reduced_residual = kernel.project_onto_subspace(&self.residual);
                let dropped = &self.residual - &reduced_residual;
                // Validity invariant for reducing `r_A → r_R = U_S U_Sᵀ r_A`
                // before the projected IFT correction `−½ rᵀ K r`, `K = U_S
                // H_proj⁻¹ U_Sᵀ`.
                //
                // Since #901 the kernel's `U_S` is the ORTHONORMAL eigenbasis of
                // the full LAML Hessian `M = H + Sλ (+ H_Φ)` over its identifiable
                // range (`|σ| > positive_eigenvalue_threshold`), the SAME kept-set
                // that defines the cost's pseudo-logdet `½ log|M|₊`
                // (`joint_penalty_subspace_trace_parts`). The dropped component
                // `r_A − r_R = (I − U_S U_Sᵀ) r_A` therefore lives in `ker(M)` —
                // the genuine gauge of the cost surface — and is ANNIHILATED by the
                // kernel: `K (r_A − r_R) = U_S H_proj⁻¹ (U_Sᵀ(I − U_S U_Sᵀ) r_A) = 0`
                // because `U_Sᵀ(I − U_S U_Sᵀ) = 0` for orthonormal `U_S`. Dropping
                // it leaves the correction `−½ rᵀ K r` (and every `tr(K·)` trace)
                // bit-identical, so a gauge-direction residual of ANY magnitude is
                // valid to reduce.
                //
                // The magnitude the inner solver leaves in `ker(M)` is NOT bounded
                // by the KKT stationarity tolerance: those are the weakly-/un-
                // identified directions where `M`'s curvature is below threshold, so
                // a Newton step to resolve their residual is `r/σ` — far outside the
                // trust region — and the inner correctly leaves them unmoved
                // (gam#1040 gauge/plateau exit), the outer projected pseudo-inverse
                // correctly discards them, and the cost `½ log|M|₊` never included
                // them. Comparing that gauge mass to `residual_tol` (the previous
                // gate) is a category error inherited from the pre-#901 `range(Sλ)`
                // kernel, whose dropped subspace `null(Sλ)` DID contain likelihood-
                // identified curvature; it rejected every oversmoothed marginal-slope
                // fit as a false "unresolved mass" contract violation.
                //
                // The one property that IS required — and that this reduction must
                // certify — is that the dropped component is genuinely invisible to
                // the kernel, i.e. carries no RETAINED-range mass. For an orthonormal
                // `U_S` the leakage `U_Sᵀ(r_A − r_R)` is identically zero; a nonzero
                // value can only mean `U_S` is not orthonormal / the kernel and
                // residual desynced (the actual failure class the guard exists to
                // catch), in which case reducing WOULD alter the correction.
                let retained_leak = gam_linalg::faer_ndarray::fast_atv(&kernel.u_s, &dropped);
                let leak_inf = retained_leak
                    .iter()
                    .map(|value| value.abs())
                    .fold(0.0_f64, f64::max);
                let residual_inf = self
                    .residual
                    .iter()
                    .map(|value| value.abs())
                    .fold(0.0_f64, f64::max);
                // Orthonormal-projection round-off floor: `U_Sᵀ(I − U_S U_Sᵀ) r`
                // accumulates only `O(r_cols · ε · ‖r‖)` numerical noise, so a
                // relative floor of `1e-8·(1 + ‖r‖∞)` clears every well-formed
                // kernel by orders of magnitude while a genuinely non-orthonormal
                // `U_S` leaks `O(‖r‖)` and trips it.
                let leak_floor = 1e-8 * (1.0 + residual_inf);
                if leak_inf > leak_floor {
                    return Err(format!(
                        "projected KKT residual reduction leaks retained-range mass: \
                         |U_Sᵀ(r_A − r_R)|∞={leak_inf:.3e} > floor={leak_floor:.3e}; the \
                         reduced-range kernel U_S is not orthonormal or is desynced from the \
                         residual, so projecting r_A onto range(U_S) would change the IFT \
                         correction −½ rᵀ U_S H_proj⁻¹ U_Sᵀ r instead of leaving it invariant"
                    ));
                }
                let mut reduced = Self::from_reduced_range(reduced_residual);
                reduced.residual_tol = self.residual_tol;
                reduced.free_rank = self.free_rank;
                Ok(reduced)
            }
        }
    }

    /// The KKT-stationarity tolerance the inner solver applied at the
    /// producing iterate. Returns `None` when the residual was built
    /// from a legacy site that hasn't been threaded yet; downstream
    /// consumers should substitute `f64::NAN` in that case.
    pub fn residual_tol(&self) -> Option<f64> {
        self.residual_tol
    }

}

/// The fixed-β penalty terms of the ρ coordinates, each measured from the
/// coordinate's root-space anchor `c_k` (zero for an ordinary penalty, the
/// off-face component for one projected onto an active face, gam#4170).
pub(crate) struct PenaltyEnergies {
    /// `½ λ_k ‖R_k β − c_k‖²`, which is also its own derivative by `ρ_k = ln λ_k`.
    pub(crate) rho_rates: Vec<f64>,
    /// `λ_k R_kᵀ (R_k β − c_k)`, the β-score of each energy.
    pub(crate) scores: Vec<Array1<f64>>,
}

impl PenaltyEnergies {
    pub(crate) fn new(
        lambdas: &[f64],
        coords: &[PenaltyCoordinate],
        beta: &Array1<f64>,
    ) -> Result<Self, String> {
        if lambdas.len() != coords.len() {
            return Err(format!(
                "{} smoothing weights for {} penalty coordinates",
                lambdas.len(),
                coords.len()
            ));
        }
        let mut rho_rates = Vec::with_capacity(coords.len());
        let mut scores = Vec::with_capacity(coords.len());
        for (idx, (coord, &lambda)) in coords.iter().zip(lambdas).enumerate() {
            let rate = 0.5 * lambda * coord.shifted_quadratic(beta, 1.0);
            let score = coord.apply_shifted_penalty(beta, lambda);
            if !rate.is_finite() || score.iter().any(|value| !value.is_finite()) {
                return Err(format!(
                    "penalty coordinate {idx} at lambda {lambda} has a non-finite energy or score"
                ));
            }
            rho_rates.push(rate);
            scores.push(score);
        }
        Ok(Self { rho_rates, scores })
    }
}
