use super::exact_eval_cache::*;
use super::family::*;
use super::gradient_paths::*;
use super::joint_rows::fold_rows;
use super::*;
use crate::fnv1a::Fnv1a;
use crate::gamlss::SharedDesign;
use crate::gamlss::channel_rows::{Channels, RowLoss, SecondOrderRow};
use crate::gamlss::likelihood_rows::{PointRows, RowWorkspace};
use std::sync::{Mutex, OnceLock};

/// Rows summed between two looks at the early-exit threshold.
const LINE_SEARCH_EARLY_EXIT_ROWS: usize = 10_000;

// The rigid rows' third and fourth tensors at the last two coefficient points. Every
// outer evaluation builds fresh [`RigidRows`], and a value and a gradient at one point,
// or a line search that returns to one, would each build the tensors of every row again.
// The key is a fingerprint of all that a tensor reads. A table is looked up under the
// store lock, so all rows at one point share it, and each row of it is built once, by its
// first reader (gam#3022).
pub(super) type RigidThirdRows = RowTensors<[[[f64; 2]; 2]; 2]>;
pub(super) type RigidFourthRows = RowTensors<[[[[f64; 2]; 2]; 2]; 2]>;

pub(super) struct SharedRigidTensorStore {
    third: Vec<(u64, Arc<RigidThirdRows>)>,
    fourth: Vec<(u64, Arc<RigidFourthRows>)>,
}

impl SharedRigidTensorStore {
    const CAPACITY: usize = 2;

    pub(super) fn empty() -> Self {
        Self {
            third: Vec::with_capacity(Self::CAPACITY),
            fourth: Vec::with_capacity(Self::CAPACITY),
        }
    }

    /// The table stored under `fp`, or a fresh unbuilt `n_rows` table stored
    /// under it (evicting the oldest entry at capacity).
    fn table<T>(
        slots: &mut Vec<(u64, Arc<RowTensors<T>>)>,
        fp: u64,
        n_rows: usize,
    ) -> Arc<RowTensors<T>> {
        if let Some((_, table)) = slots.iter().find(|(key, _)| *key == fp) {
            return Arc::clone(table);
        }
        if slots.len() >= Self::CAPACITY {
            slots.remove(0);
        }
        let table = Arc::new(RowTensors::new(n_rows));
        slots.push((fp, Arc::clone(&table)));
        table
    }

    fn third_table(&mut self, fp: u64, n_rows: usize) -> Arc<RigidThirdRows> {
        Self::table(&mut self.third, fp, n_rows)
    }

    fn fourth_table(&mut self, fp: u64, n_rows: usize) -> Arc<RigidFourthRows> {
        Self::table(&mut self.fourth, fp, n_rows)
    }
}

fn shared_rigid_tensor_store() -> &'static Mutex<SharedRigidTensorStore> {
    static STORE: OnceLock<Mutex<SharedRigidTensorStore>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(SharedRigidTensorStore::empty()))
}

/// The rigid-tensor store `family` reuses from: its own search's in a parallel
/// multistart (gnomon#2359), else the process-wide one.
fn rigid_tensor_store(family: &BernoulliMarginalSlopeFamily) -> &Mutex<SharedRigidTensorStore> {
    match family.search.as_deref() {
        Some(member) => &member.rigid_tensors,
        None => shared_rigid_tensor_store(),
    }
}

/// The third derivatives of an ordinary row's negative log-likelihood in its two primaries, the
/// marginal index and the slope, and, for two directions, the fourth.
pub(super) struct RigidRowTensors {
    third: [[[f64; 2]; 2]; 2],
    fourth: Option<[[[[f64; 2]; 2]; 2]; 2]>,
}

impl RowLoss<2> for RigidRowTensors {
    fn gradient(&self) -> Result<[f64; 2], String> {
        Err("the tensors of a rigid row do not hold its gradient".to_string())
    }

    fn curvature(&self, along: &[&[f64; 2]]) -> Result<[[f64; 2]; 2], String> {
        match (along, &self.fourth) {
            ([u], _) => Ok(contract_third_full(&self.third, u[0], u[1])),
            ([u, v], Some(fourth)) => Ok(contract_fourth_full(fourth, u[0], u[1], v[0], v[1])),
            _ => Err(format!(
                "the tensors of a rigid row were not built for {} directions",
                along.len()
            )),
        }
    }
}

/// The rows of a model without deviations and without a residual block, at fixed block states.
pub(super) struct RigidRows {
    family: BernoulliMarginalSlopeFamily,
    block_states: Vec<ParameterBlockState>,
    /// The marginal design and the slope's.
    designs: [SharedDesign; 2],
}

impl RigidRows {
    pub(super) fn new(
        family: &BernoulliMarginalSlopeFamily,
        block_states: &[ParameterBlockState],
    ) -> Self {
        Self {
            family: family.clone(),
            block_states: block_states.to_vec(),
            designs: [&family.marginal_design, &family.slope_design].map(SharedDesign::new),
        }
    }

    fn reading<R: RowLoss<2>>(&self, rows: Vec<R>) -> PointRows<2, R> {
        PointRows { channels: Channels::new(&self.designs, &[]), rows }
    }

    /// The log-likelihood, and the rows of the loss to second order.
    pub(super) fn to_second_order(&self) -> Result<(f64, PointRows<2, SecondOrderRow<2>>), String> {
        let rows = (0..self.family.y.len()).into_par_iter().map(|row| {
            let marginal = self.family.marginal_link_map(self.block_states[0].eta[row])?;
            let slope = self.block_states[1].eta[row];
            let (value, gradient, hessian) =
                self.family.rigid_row_kernel_eval(row, marginal, slope)?;
            Ok((value, SecondOrderRow { gradient, hessian }))
        });
        let rows = rows.collect::<Result<Vec<_>, String>>()?;
        let (values, rows): (Vec<f64>, Vec<SecondOrderRow<2>>) = rows.into_iter().unzip();
        let log_likelihood = sum_row_log_likelihoods(values.len(), None, |row| Ok(-values[row]))?;
        Ok((log_likelihood, self.reading(rows)))
    }

    /// The rows for derivatives of the Hessian along `directions` directions. Rows that no
    /// earlier evaluation left in the store are built in one parallel pass.
    pub(super) fn derivatives(
        &self,
        directions: usize,
    ) -> Result<PointRows<2, RigidRowTensors>, String> {
        let table = self.third_table();
        let mut rows: Vec<RigidRowTensors> = table
            .all_rows(|row| self.third(row))?
            .into_iter()
            .map(|&third| RigidRowTensors { third, fourth: None })
            .collect();
        if directions > 1 {
            let table = self.fourth_table();
            for (row, &fourth) in rows.iter_mut().zip(table.all_rows(|row| self.fourth(row))?) {
                row.fourth = Some(fourth);
            }
        }
        Ok(self.reading(rows))
    }

    pub(super) fn workspace(self) -> Result<RowWorkspace, String> {
        let (log_likelihood, rows) = self.to_second_order()?;
        Ok(RowWorkspace::new(
            Box::new(rows),
            Some(0),
            move || Ok(log_likelihood),
            move |directions| Ok(Box::new(self.derivatives(directions)?)),
        ))
    }

    pub(super) fn third(&self, row: usize) -> Result<[[[f64; 2]; 2]; 2], String> {
        let marginal = self.family.marginal_link_map(self.block_states[0].eta[row])?;
        self.family.rigid_row_third_full(row, marginal, self.block_states[1].eta[row])
    }

    pub(super) fn fourth(&self, row: usize) -> Result<[[[[f64; 2]; 2]; 2]; 2], String> {
        let marginal = self.family.marginal_link_map(self.block_states[0].eta[row])?;
        self.family.rigid_row_fourth_full(row, marginal, self.block_states[1].eta[row])
    }

    /// A fingerprint of everything that a row's tensors read: the data and the latent
    /// law, the deviations' presence, and every block's coefficients and predictor.
    /// `domain` separates the thirds from the fourths.
    fn fingerprint(&self, domain: u8) -> u64 {
        let mut hash = Fnv1a::new();
        hash.mix_byte(domain);
        self.family.mix_data_and_law(&mut hash);
        hash.mix_byte(0xf2);
        hash.mix_byte(u8::from(self.family.score_warp.is_some()));
        hash.mix_byte(u8::from(self.family.link_dev.is_some()));
        hash.mix_byte(0xf3);
        for b in (self.block_states.len() as u64).to_le_bytes() {
            hash.mix_byte(b);
        }
        for state in &self.block_states {
            for b in (state.beta.len() as u64).to_le_bytes() {
                hash.mix_byte(b);
            }
            for &v in state.beta.iter() {
                hash.mix_f64(v);
            }
            for b in (state.eta.len() as u64).to_le_bytes() {
                hash.mix_byte(b);
            }
            for &v in state.eta.iter() {
                hash.mix_f64(v);
            }
        }
        hash.finish_nonzero()
    }

    /// The rows' third tensors at these states. Everybody at one point gets the same table, so
    /// no row is built twice.
    pub(super) fn third_table(&self) -> Arc<RigidThirdRows> {
        let fingerprint = self.fingerprint(0xa3);
        rigid_tensor_store(&self.family)
            .lock()
            .expect("BMS rigid tensor store mutex poisoned on third read")
            .third_table(fingerprint, self.family.y.len())
    }

    /// The rows' fourth tensors, as [`Self::third_table`].
    pub(super) fn fourth_table(&self) -> Arc<RigidFourthRows> {
        let fingerprint = self.fingerprint(0xa4);
        rigid_tensor_store(&self.family)
            .lock()
            .expect("BMS rigid tensor store mutex poisoned on fourth read")
            .fourth_table(fingerprint, self.family.y.len())
    }
}

pub(super) struct BernoulliMarginalSlopeExactNewtonJointHessianWorkspace {
    pub(super) family: BernoulliMarginalSlopeFamily,
    pub(super) block_states: Vec<ParameterBlockState>,
    pub(super) cache: Arc<BernoulliMarginalSlopeExactEvalCache>,
    pub(super) fused_gradient_dense:
        OnceLock<Result<Arc<ExactNewtonJointFusedDenseEvaluation>, String>>,
}

pub(super) struct ExactNewtonJointFusedDenseEvaluation {
    pub(super) gradient: ExactNewtonJointGradientEvaluation,
    pub(super) hessian: Array2<f64>,
}

pub(super) struct BernoulliMarginalSlopeExactNewtonJointPsiWorkspace {
    pub(super) family: BernoulliMarginalSlopeFamily,
    pub(super) block_states: Vec<ParameterBlockState>,
    pub(super) hyper_layout: crate::custom_family::CustomFamilyHyperLayout,
    pub(super) cache: Arc<BernoulliMarginalSlopeExactEvalCache>,
}

/// The sum of the log-likelihoods of `rows` rows, or, with a `threshold`, an error as soon
/// as the negated sum of the first rows shows that the whole exceeds it.
///
/// A row's log-likelihood is a nonnegative weight times `log Φ ≤ 0`, so the negated partial
/// sum only grows, and a partial sum above the threshold proves the whole above it. The
/// threshold comes from a sum of the same terms in another order. Each of the two orders
/// stays within `γ_{n+1}` of the absolute sum of its terms (Wilkinson), so a partial sum is
/// refused only past both bands together. A trial worse by less than that gets its exact
/// sum, and the caller decides: a flat trial of 3·10⁵ rows was once refused for one unit in
/// the last place.
pub(super) fn sum_row_log_likelihoods(
    rows: usize,
    threshold: Option<f64>,
    row_log_likelihood: impl Fn(usize) -> Result<f64, String> + Sync,
) -> Result<f64, String> {
    let sum = |block: std::ops::Range<usize>| {
        fold_rows(
            block.len(),
            1,
            || 0.0,
            |rows, sum| {
                for row in rows {
                    *sum += row_log_likelihood(block.start + row)?;
                }
                Ok(())
            },
            |left, right| *left += right,
        )
    };
    let Some(threshold) = threshold else {
        return sum(0..rows);
    };
    if !threshold.is_finite() {
        return Err(format!(
            "bernoulli marginal-slope early-exit threshold must be finite, got {threshold}"
        ));
    }
    let growth = gam_linalg::roundoff::accumulation_growth(rows + 1);
    let mut total = 0.0;
    for start in (0..rows).step_by(LINE_SEARCH_EARLY_EXIT_ROWS) {
        total += sum(start..rows.min(start + LINE_SEARCH_EARLY_EXIT_ROWS))?;
        let band = growth * (threshold.abs() + f64::abs(total));
        if -total > threshold + band {
            return Err(format!(
                "bernoulli marginal-slope line-search rejected early: partial_nll={} threshold={threshold} (reject band={band})",
                -total
            ));
        }
    }
    Ok(total)
}

#[cfg(test)]
mod early_exit_soundness_tests {
    use super::*;

    /// The negated partial sum is a monotone lower bound on the whole NLL, so the early
    /// exit is a valid reject certificate: it rejects iff the full NLL exceeds
    /// the threshold and otherwise returns the exact LL.
    #[test]
    pub(crate) fn full_data_early_exit_is_a_valid_reject_certificate() {
        // Each row contributes log Φ = -1.0, i.e. NLL contribution 1.0; full
        // NLL over 100 rows is exactly 100.
        let row_ll = |_: usize| -> Result<f64, String> { Ok(-1.0) };

        // Threshold below the full NLL → must reject.
        assert!(
            sum_row_log_likelihoods(100, Some(50.0), row_ll).is_err(),
            "full-data NLL 100 > threshold 50 must reject"
        );

        // Threshold above the full NLL → must accept with the exact LL.
        let ll = sum_row_log_likelihoods(100, Some(150.0), row_ll)
            .expect("full-data NLL 100 < threshold 150 must accept");
        assert!(
            (ll - (-100.0)).abs() < 1e-9,
            "accepted LL must be exact, got {ll}"
        );
    }

    /// A numerically-flat trial whose full-data NLL exceeds the threshold by
    /// only cross-path accumulation round-off (≈1 ULP) must NOT be early-
    /// rejected: the early exit defers the borderline decision to the exact
    /// full LL return value and the caller's objective/ρ accept test. This is
    /// the biobank gauge-flat marginal/slope hang — the line search rejected
    /// every trial by ~3e-11 at NLL≈1.5e5 (1 ULP) so the trust radius collapsed
    /// and the inner solve spun to its cap. A trial that is genuinely worse by
    /// more than the round-off band must still reject.
    #[test]
    pub(crate) fn flat_trial_within_rounding_band_is_not_early_rejected() {
        // Threshold at the biobank magnitude where the false reject was seen.
        let threshold = 155_598.382_868_126_53_f64;
        let n = 1000usize;

        // Per-row NLL chosen so the full-data NLL sits exactly 1 ULP ABOVE the
        // threshold — a flat trial separated from the threshold only by
        // accumulation round-off.
        let one_ulp_above = threshold + (threshold * f64::EPSILON);
        let per_row_ll = -(one_ulp_above / n as f64);
        let row_ll = move |_: usize| -> Result<f64, String> { Ok(per_row_ll) };
        let ll = sum_row_log_likelihoods(n, Some(threshold), row_ll)
            .expect(
                "a trial whose full NLL exceeds the threshold by ~1 ULP must not be \
                 early-rejected — the round-off band defers it to the exact LL return",
            );
        assert!(
            ll.is_finite() && (-ll) >= threshold - 1.0,
            "the returned LL must be the exact full-data sum, got {ll}"
        );

        // A trial whose NLL is clearly above the threshold (well beyond the
        // round-off band: +1.0 NLL units at this scale is ~3.4e10 ULP) must
        // still early-reject.
        let high_per_row_ll = -((threshold + 1.0) / n as f64);
        let high_row_ll = move |_: usize| -> Result<f64, String> { Ok(high_per_row_ll) };
        assert!(
            sum_row_log_likelihoods(n, Some(threshold), high_row_ll)
                .is_err(),
            "a trial worse than the threshold by far more than the round-off band \
             must still early-reject"
        );
    }
}

#[cfg(test)]
mod rigid_walk_tests {
    use super::*;
    use crate::gamlss::likelihood_rows::PointDerivatives;
    use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix};
    use gam_problem::{InverseLink, ParameterBlockState, StandardLink};
    use ndarray::{Array1, Array2};

    /// A skewed, heavy-tailed 65-node latent law, the production grid size.
    fn skewed_grid() -> EmpiricalZGrid {
        let k = 65usize;
        let nodes: Vec<f64> = (0..k)
            .map(|i| {
                let t = -3.0 + 6.0 * i as f64 / (k - 1) as f64;
                t + 0.18 * (t * t - 1.0) + 0.02 * t * t * t
            })
            .collect();
        let raw: Vec<f64> = (0..k)
            .map(|i| {
                let t = -3.0 + 6.0 * i as f64 / (k - 1) as f64;
                (-0.5 * t * t).exp() * (1.0 + 0.3 * (1.7 * t).sin().abs())
            })
            .collect();
        let total: f64 = raw.iter().sum();
        let weights = raw.iter().map(|w| w / total).collect();
        EmpiricalZGrid::new(nodes, weights, "rigid row-kernel closed form").expect("valid grid")
    }

    fn fixture(frailty_sd: Option<f64>) -> (BernoulliMarginalSlopeFamily, Vec<ParameterBlockState>) {
        let n = 48usize;
        let marginal_x = Array2::from_shape_fn((n, 3), |(i, j)| {
            if j == 0 { 1.0 } else { ((i * (j + 2)) as f64 * 0.31).sin() }
        });
        let slope_x = Array2::from_shape_fn((n, 2), |(i, j)| {
            if j == 0 { 1.0 } else { ((i + 3 * j) as f64 * 0.23).cos() }
        });
        let latent_measure = LatentMeasureKind::GlobalEmpirical { grid: skewed_grid() };
        let intercept_warm_starts = new_intercept_warm_start_cache_on_law(&latent_measure, n)
            .expect("an intercept cache on the empirical law");
        let family = BernoulliMarginalSlopeFamily {
            jeffreys_armed: true,
            residual: None,
            search: None,
            y: Arc::new(Array1::from_shape_fn(n, |i| if (i * 7) % 5 < 2 { 1.0 } else { 0.0 })),
            weights: Arc::new(Array1::from_shape_fn(n, |i| 0.6 + 0.02 * i as f64)),
            z: Arc::new(Array1::from_shape_fn(n, |i| 1.9 * (i as f64 * 0.57).sin())),
            latent_measure,
            gaussian_frailty_sd: frailty_sd,
            base_link: InverseLink::Standard(StandardLink::Probit),
            marginal_design: DesignMatrix::Dense(DenseDesignMatrix::from(marginal_x.clone())),
            slope_design: DesignMatrix::Dense(DenseDesignMatrix::from(slope_x.clone())),
            score_warp: None,
            link_dev: None,
            intercept_warm_starts: Some(intercept_warm_starts),
            outer_start_levels: None,
        };
        // Marginal η spans roughly ±1.6 and the slope ±0.9 across the rows.
        let marginal_beta = Array1::from_vec(vec![-0.4, 0.9, -0.7]);
        let slope_beta = Array1::from_vec(vec![0.35, -0.55]);
        let states = vec![
            ParameterBlockState { eta: marginal_x.dot(&marginal_beta), beta: marginal_beta },
            ParameterBlockState { eta: slope_x.dot(&slope_beta), beta: slope_beta },
        ];
        (family, states)
    }

    /// Every walk over the rows is the sum of the rows' own derivatives, pulled back through
    /// their Jacobians one row at a time (gam#3035).
    #[test]
    fn the_walks_over_rigid_rows_are_the_sums_of_their_pullbacks_3035() {
        for frailty_sd in [None, Some(0.6)] {
            let (family, states) = fixture(frailty_sd);
            let rows = RigidRows::new(&family, &states);
            let (_, loss) = rows.to_second_order().expect("rows of second order");
            let derivatives = rows.derivatives(2).expect("tensors of the rows");
            let [marginal, slope] = [&family.marginal_design, &family.slope_design]
                .map(|design| design.as_dense_ref().expect("a dense fixture"));
            let jacobian = |row: usize| {
                let mut jacobian = Array2::<f64>::zeros((2, 5));
                jacobian.slice_mut(s![0, ..3]).assign(&marginal.row(row));
                jacobian.slice_mut(s![1, 3..]).assign(&slope.row(row));
                jacobian
            };
            let step = |row: usize, u: &Array1<f64>| jacobian(row).dot(u);
            let pulled = |matrix: &dyn Fn(usize) -> [[f64; 2]; 2]| {
                (0..family.y.len()).fold(Array2::<f64>::zeros((5, 5)), |sum, row| {
                    let jacobian = jacobian(row);
                    sum + jacobian.t().dot(&ndarray::arr2(&matrix(row)).dot(&jacobian))
                })
            };
            let same = |what: &str, walked: &Array2<f64>, reference: &Array2<f64>| {
                let size = reference.iter().fold(0.0_f64, |size, entry| size.max(entry.abs()));
                let gap = (walked - reference).iter().fold(0.0_f64, |gap, x| gap.max(x.abs()));
                assert!(size > 0.0, "frailty {frailty_sd:?}: {what} of the fixture vanishes");
                assert!(
                    gap <= 1e-13 * size,
                    "frailty {frailty_sd:?}: {what} is {gap:e} from the sum of its rows, of size {size:e}"
                );
            };
            let third = |row: usize, u: &Array1<f64>| {
                let u = step(row, u);
                contract_third_full(&rows.third(row).expect("third tensor"), u[0], u[1])
            };
            let fourth = |row: usize, u: &Array1<f64>, v: &Array1<f64>| {
                let (u, v) = (step(row, u), step(row, v));
                let tensor = rows.fourth(row).expect("fourth tensor");
                contract_fourth_full(&tensor, u[0], u[1], v[0], v[1])
            };
            let u = Array1::from_vec(vec![0.4, -0.3, 0.8, -0.6, 0.5]);
            let v = Array1::from_vec(vec![-0.7, 0.2, 0.5, 0.9, -0.35]);

            same("H", &loss.hessian().expect("H"), &pulled(&|row| loss.rows[row].hessian));
            let along = derivatives.hessian_along(&u).expect("D_u H");
            same("D_u H", &along, &pulled(&|row| third(row, &u)));
            let along_both = derivatives.hessian_along_both(&u, &v).expect("D_v D_u H");
            same("D_v D_u H", &along_both, &pulled(&|row| fourth(row, &u, &v)));
            let first = derivatives.along_each(&[]).expect("D_a H");
            let second = derivatives.along_each(&[&u]).expect("D_a D_u H");
            for axis in 0..5 {
                let unit = Array1::from_shape_fn(5, |j| if j == axis { 1.0 } else { 0.0 });
                same("D_a H", &first[axis], &pulled(&|row| third(row, &unit)));
                same("D_a D_u H", &second[axis], &pulled(&|row| fourth(row, &u, &unit)));
            }
        }
    }

    /// A drift read by one column goes through the rows and one read by several through its
    /// matrix, and both are the derivative of the Hessian.
    #[test]
    fn a_drift_is_the_same_through_its_rows_and_through_its_matrix() {
        let (family, states) = fixture(Some(0.6));
        let u = Array1::from_vec(vec![0.4, -0.3, 0.8, -0.6, 0.5]);
        let derivatives = RigidRows::new(&family, &states).derivatives(1).expect("third tensors");
        let expected = derivatives.hessian_along(&u).expect("D_u H");
        let size = expected.iter().fold(0.0_f64, |size, entry| size.max(entry.abs()));
        assert!(size > 0.0, "the drift of the fixture vanishes");
        let workspace = RigidRows::new(&family, &states).workspace().expect("a workspace");
        for width in [1, 5] {
            let drift = workspace.directional_derivative_operator(&u).expect("a drift");
            let drift = drift.expect("a rigid row has third derivatives");
            for start in (0..5).step_by(width) {
                let columns = expected.slice(s![.., start..start + width]);
                let unit = Array2::from_shape_fn((5, width), |(i, j)| f64::from(i == start + j));
                let mut written = Array2::<f64>::zeros((5, width));
                drift.mul_basis_columns_into(start, written.view_mut());
                for (what, read) in [("its columns", written), ("a product", drift.mul_mat(&unit))] {
                    let gap = (&read - &columns).iter().fold(0.0_f64, |gap, x| gap.max(x.abs()));
                    assert!(gap <= 1e-13 * size, "{what} at width {width}: {gap:e} of {size:e}");
                }
            }
        }
    }
}
