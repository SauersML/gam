//! The computed log-likelihood at any jet of the coefficients, and what a
//! reference population's normaliser adds to its derivatives.
use super::*;
use crate::scalar::TANGENT_WIDTH;
use std::ops::Range;

impl EventHistoryFamily {
    /// The reference population's normalisers at a coefficient vector, with the
    /// family's own typed-refusal relay around them.
    ///
    /// The evaluation itself is `super::reference_normalisers`, which reads the
    /// population's tables and the coefficients and nothing of the training
    /// cohort, so a saved predictor evaluates the same law (gam#2966). What
    /// stays here is the relay: a `ReferenceStep` refusal is kept typed on the
    /// family, because the custom-family engine sees it only as text.
    fn reference_values<S: Jet>(
        &self, tables: &ReferenceTables, beta: &[S],
    ) -> Result<crate::preserve::Normalisers<S>, EventHistoryError> {
        let offsets = self.block_offsets();
        let shape = crate::family::ReferenceLawShape {
            block_offsets: &offsets,
            marks: self.marks(),
            atoms: self.atoms,
            time_scale: self.time_scale,
            gh: &self.gh,
        };
        let latent = &beta[offsets[self.marks()]..];
        let loadings = &latent[..self.marks() * self.atoms];
        match crate::family::reference_normalisers(tables, &shape, beta, loadings, &self.atom_rates(latent)) {
            Err(refusal @ EventHistoryError::ReferenceStep { .. }) => {
                if let Ok(mut slot) = self.reference_refusal.lock() {
                    *slot = Some(refusal.clone());
                }
                Err(refusal)
            }
            other => other,
        }
    }

    /// The reference law at a coefficient state.
    pub(crate) fn refresh_normaliser(&self, states: &[ParameterBlockState]) -> Result<RiskSetCentring, EventHistoryError> {
        self.validate_states(states).map_err(|reason| EventHistoryError::InvalidInput { reason })?;
        let tables = self.reference.as_ref().ok_or_else(|| EventHistoryError::InvalidInput {
            reason: "reference centring requires reference tables".to_string(),
        })?;
        let beta: Vec<f64> = states.iter().flat_map(|s| s.beta.iter().copied()).collect();
        let values = self.reference_values(tables, &beta)?;
        Ok(crate::family::reference_law(tables, &beta, values))
    }

    /// The reference population whose normaliser centres the factors, if any.
    fn centring(&self) -> Option<&ReferenceTables> {
        self.reference.as_deref().filter(|_| self.atoms > 0)
    }

    /// `log M` on the reference grid at a coefficient vector, checked against
    /// the training nodes it is carried to.
    fn log_normaliser<S: Jet>(&self, tables: &ReferenceTables, beta: &[S]) -> Result<Vec<S>, EventHistoryError> {
        let held = self.reference_values(tables, beta)?.log_normaliser;
        tables.check_carry(held.len(), self.marks(), self.nodes.total_nodes)?;
        Ok(held)
    }

    /// The population log-intensities of the node rows `rows`, with the
    /// derivatives `beta` carries around the predictors the states hold.
    fn node_predictors<S: JetField>(
        &self, states: &[ParameterBlockState], beta: &[S], rows: Range<usize>,
    ) -> Vec<S> {
        let offsets = self.block_offsets();
        let mut eta0 = Vec::with_capacity(rows.len() * self.marks());
        for row in rows {
            for d in 0..self.marks() {
                // Every channel of the running sum is nonzero or +0 (a sum
                // is −0 only when both addends are), so the signed zero a
                // zero design entry adds is the identity: skipping it is exact.
                let mut eta = beta[0].constant_like(0.0);
                for (j, x) in self.designs[d].row(row).iter().enumerate() {
                    if *x != 0.0 {
                        eta = eta.add(&beta[offsets[d] + j].scale(*x));
                    }
                }
                eta0.push(eta.with_value(states[d].eta[row]));
            }
        }
        eta0
    }

    /// The computed log-likelihood at a coefficient vector. The reference law is
    /// evaluated with the same jet as the subject likelihood, before
    /// interpolation, and grid adaptation is differentiated too.
    pub(super) fn path_value<S: Jet + Send + Sync>(
        &self, states: &[ParameterBlockState], beta: &[S],
    ) -> Result<S, EventHistoryError> {
        let marks = self.marks();
        let latent = &beta[self.block_offsets()[marks]..];
        let rates = self.atom_rates(latent);
        let log_noise = self.log_noise(beta);
        let normaliser = match self.centring() {
            Some(tables) => Some((tables, self.log_normaliser(tables, beta)?)),
            None => None,
        };
        let results: Result<Vec<S>, EventHistoryError> = self.nodes.subjects.par_iter().map(|subject| {
            let rows = subject.first_row..subject.first_row + subject.len();
            let held = normaliser.as_ref().map(|(tables, held)| tables.carry_rows(held, marks, rows.clone()));
            let inputs = SubjectInputs {
                nodes: subject, eta0: &self.node_predictors(states, beta, rows),
                loadings: &latent[..marks * self.atoms], rates: &rates,
                time_scale: self.time_scale, gh: &self.gh, continuation_gap: 0.0,
                log_normaliser: held.as_deref(), log_noise: &log_noise,
            };
            subject_marginal(&inputs, Evaluation::Value).map(|result| result.loglik)
        }).collect();
        Ok(pairwise_sum(&results?, &beta[0].constant_like(0.0)))
    }

    /// The log-likelihood and its Louis Hessian over the coefficients
    /// (row-major), every entry carrying the directions `beta` is seeded with.
    ///
    /// One sweep per subject gives both. A reference population's `log M` is a
    /// function of every coefficient, so its slopes at the subject's nodes are
    /// part of the slopes of the node log-intensities, and its second
    /// derivatives enter once for the whole cohort, against the posterior mean
    /// scores gathered on the reference grid.
    pub(super) fn louis_joint<S: Jet + Send + Sync>(
        &self, states: &[ParameterBlockState], beta: &[S],
    ) -> Result<(S, Vec<S>), EventHistoryError> {
        let marks = self.marks();
        let total = beta.len();
        let latent = &beta[self.block_offsets()[marks]..];
        let rates = self.atom_rates(latent);
        let log_noise = self.log_noise(beta);
        let charts: Vec<Option<[S; 2]>> = self.free_rate_slots().iter()
            .map(|slot| slot.map(|slot| rate_chart_derivatives(self.rate_band, &latent[slot])))
            .collect();
        let slopes = match self.centring() {
            Some(tables) => Some((tables, self.log_normaliser_slopes(tables, beta)?)),
            None => None,
        };
        let subjects: Vec<_> = self.nodes.subjects.par_iter().map(|subject| {
            let rows = subject.first_row..subject.first_row + subject.len();
            let designs: Vec<ArrayView2<'_, f64>> =
                self.designs.iter().map(|design| design.slice(s![rows.clone(), ..])).collect();
            // `log M` at the subject's nodes, and its slope in every coefficient.
            let held: Option<(Vec<S>, Vec<S>)> = slopes.as_ref().map(|(tables, sweeps)| {
                let sweeps: Vec<Vec<Rows<S, TANGENT_WIDTH>>> =
                    sweeps.iter().map(|held| tables.carry_rows(held, marks, rows.clone())).collect();
                (
                    sweeps[0].iter().map(|value| value.base.clone()).collect(),
                    (0..rows.len() * marks)
                        .flat_map(|at| (0..total).map(move |q| (at, q)))
                        .map(|(at, q)| sweeps[q / TANGENT_WIDTH][at].rows[q % TANGENT_WIDTH].clone())
                        .collect(),
                )
            });
            let inputs = SubjectInputs {
                nodes: subject, eta0: &self.node_predictors(states, beta, rows),
                loadings: &latent[..marks * self.atoms], rates: &rates,
                time_scale: self.time_scale, gh: &self.gh, continuation_gap: 0.0,
                log_normaliser: held.as_ref().map(|(values, _)| values.as_slice()), log_noise: &log_noise,
            };
            let coefficients = Coefficients {
                designs: &designs, charts: &charts,
                normaliser_slopes: held.as_ref().map(|(_, slopes)| slopes.as_slice()),
            };
            subject_marginal(&inputs, Evaluation::Derivatives { tolerance: self.quadrature_tolerance, coefficients })
        }).collect::<Result<_, EventHistoryError>>()?;
        let zero = beta[0].constant_like(0.0);
        let mut hessian = match slopes.as_ref() {
            Some((tables, sweeps)) => {
                let mut weights = vec![zero.clone(); sweeps[0].len()];
                for (subject, output) in self.nodes.subjects.iter().zip(&subjects) {
                    tables.gather_rows(&output.scores, marks, subject.first_row, &mut weights);
                }
                self.normaliser_curvature(tables, beta, &weights)?
            }
            None => vec![zero.clone(); total * total],
        };
        for output in &subjects {
            hessian.iter_mut().zip(&output.hessian).for_each(|(sum, entry)| *sum = sum.add(entry));
        }
        let values: Vec<S> = subjects.into_iter().map(|output| output.loglik).collect();
        Ok((pairwise_sum(&values, &zero), hessian))
    }

    /// `log M` on the reference grid with its slopes in the coefficients,
    /// `TANGENT_WIDTH` consecutive ones to a sweep.
    fn log_normaliser_slopes<S: Jet + Send + Sync>(
        &self, tables: &ReferenceTables, beta: &[S],
    ) -> Result<Vec<Vec<Rows<S, TANGENT_WIDTH>>>, EventHistoryError> {
        let starts: Vec<usize> = (0..beta.len()).step_by(TANGENT_WIDTH).collect();
        starts.par_iter().map(|&start| {
            let seeded: Vec<_> = beta.iter().enumerate()
                .map(|(q, coefficient)| Rows::seed(coefficient.clone(), unit_tangents(start, q)))
                .collect();
            self.log_normaliser(tables, &seeded)
        }).collect()
    }

    /// The Hessian of `−Σ_g w_g log M_g` in the coefficients, row-major, for
    /// weights `w` held on the reference grid.
    ///
    /// One evaluation of the reference law over `Rows<Rows<S, W>, W>` returns
    /// the block of second derivatives between two blocks of coefficients, so
    /// the lower triangle takes `b(b + 1)/2` of them over
    /// `b = ⌈p / TANGENT_WIDTH⌉` blocks. A last block shorter than
    /// `TANGENT_WIDTH` runs against itself on the narrowest jet that holds it.
    fn normaliser_curvature<S: Jet + Send + Sync>(
        &self, tables: &ReferenceTables, beta: &[S], weights: &[S],
    ) -> Result<Vec<S>, EventHistoryError> {
        let total = beta.len();
        let pairs: Vec<(usize, usize)> = (0..total).step_by(TANGENT_WIDTH)
            .flat_map(|row| (0..=row).step_by(TANGENT_WIDTH).map(move |column| (row, column)))
            .collect();
        let blocks: Vec<Result<Vec<(usize, usize, S)>, EventHistoryError>> = pairs.par_iter()
            .map(|&(row, column)| match total - column {
                1 => self.normaliser_block::<S, 1>(tables, beta, weights, row, column),
                2 => self.normaliser_block::<S, 2>(tables, beta, weights, row, column),
                3 | 4 => self.normaliser_block::<S, 4>(tables, beta, weights, row, column),
                _ => self.normaliser_block::<S, TANGENT_WIDTH>(tables, beta, weights, row, column),
            })
            .collect();
        let mut hessian = vec![beta[0].constant_like(0.0); total * total];
        for block in blocks {
            for (q, r, entry) in block? {
                hessian[r * total + q] = entry.clone();
                hessian[q * total + r] = entry;
            }
        }
        Ok(hessian)
    }

    /// The entries `(q, r ≤ q)` of [`Self::normaliser_curvature`] in the block of
    /// `W` coefficients from `row` against the `W` from `column`.
    fn normaliser_block<S: Jet + Send + Sync, const W: usize>(
        &self, tables: &ReferenceTables, beta: &[S], weights: &[S], row: usize, column: usize,
    ) -> Result<Vec<(usize, usize, S)>, EventHistoryError> {
        let seeded: Vec<Rows<Rows<S, W>, W>> = beta.iter().enumerate()
            .map(|(q, coefficient)| {
                Rows::seed(Rows::seed(coefficient.clone(), unit_tangents(column, q)), unit_tangents(row, q))
            })
            .collect();
        let held = self.log_normaliser(tables, &seeded)?;
        Ok((row..(row + W).min(beta.len()))
            .flat_map(|q| (column..(column + W).min(q + 1)).map(move |r| (q, r)))
            .map(|(q, r)| {
                let entry = weights.iter().zip(&held).fold(beta[0].constant_like(0.0), |sum, (weight, log_m)| {
                    sum.sub(&weight.mul(&log_m.rows[q - row].rows[r - column]))
                });
                (q, r, entry)
            })
            .collect())
    }
}

/// The tangents of coefficient `q` in a sweep over the `W` coefficients from
/// `start`.
pub(super) fn unit_tangents<const W: usize>(start: usize, q: usize) -> [f64; W] {
    std::array::from_fn(|k| f64::from(q == start + k))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cohort::{CovariateSegment, Event, SubjectHistory};
    use ndarray::array;

    /// Louis' Hessian and the computed gradient's slope are two readings of one
    /// integral. Order 15 leaves them 2.4e-5 apart, more than the tests below allow.
    fn single_event() -> (EventHistoryFamily, Vec<ParameterBlockState>) {
        single_event_on(144, 21, 1e-8, [-1.2, 0.9])
    }

    /// One subject with one event at six time units, on a reference grid of
    /// `intervals` equal steps, at Gauss-Hermite `order`, a held atom `rate`,
    /// and the log baseline and loading in `coefficients`.
    fn single_event_on(
        intervals: usize, order: usize, rate: f64, coefficients: [f64; 2],
    ) -> (EventHistoryFamily, Vec<ParameterBlockState>) {
        let mut cohort = EventHistoryCohort {
            mark_names: vec!["disease".to_string()], mark_kinds: vec![MarkKind::Once],
            covariate_names: Vec::new(), covariate_levels: Vec::new(),
            covariates: Array2::zeros((1, 0)),
            subjects: vec![SubjectHistory {
                readings: Vec::new(),
                id: "one".to_string(), entry: 0.0, exit: 6.0,
                events: vec![Event { time: 6.0, mark: 0 }],
                segments: vec![CovariateSegment { start: 0.0, row: 0 }],
            }],
        };
        cohort.validate().unwrap();
        let nodes = Arc::new(expand_nodes(&cohort, 9, 3).unwrap());
        let times: Vec<f64> = (0..=intervals).map(|n| 6.0 * n as f64 / intervals as f64).collect();
        let grid = ReferenceGrid { gaps: times.windows(2).map(|w| w[1] - w[0]).collect(), times };
        let locations: Vec<(usize, f64)> = nodes.subjects[0].times.iter().map(|&t| grid.locate(t).unwrap()).collect();
        let tables = ReferenceTables {
            designs: vec![Arc::new(Array2::ones((grid.len(), 1)))],
            offsets: vec![Array1::zeros(grid.len())], kinds: vec![MarkKind::Once],
            profiles: Array2::zeros((1, 0)), strata: 1,
            node_stratum: vec![0; nodes.total_nodes],
            node_lower: locations.iter().map(|x| x.0).collect(),
            node_weight: locations.iter().map(|x| x.1).collect(), grid,
        };
        let [baseline, loading] = coefficients;
        let states = vec![
            ParameterBlockState { beta: array![baseline], eta: Array1::from_elem(nodes.total_nodes, baseline) },
            ParameterBlockState { beta: array![loading], eta: Array1::zeros(nodes.total_nodes) },
        ];
        let family = EventHistoryFamily::new(nodes.clone(), vec![Arc::new(Array2::ones((nodes.total_nodes, 1)))],
            1, order, 1.0, vec![Some(rate)], EventHistorySpec::new(Vec::new()).quadrature_tolerance).unwrap().with_reference(Some(Arc::new(tables)));
        (family, states)
    }

    fn moved(states: &[ParameterBlockState], slot: usize, change: f64) -> Vec<ParameterBlockState> {
        let mut out = states.to_vec();
        out[slot].beta[0] += change;
        if slot == 0 { out[0].eta += change; }
        out
    }

    #[test]
    fn normalised_objective_differentiates_the_reference_law() {
        let (family, states) = single_event();
        let joint = family.joint_evaluation(&states).unwrap();
        let exact = -1.2 - 6.0 * (-1.2_f64).exp();
        assert!((joint.log_likelihood - exact).abs() < 2e-4, "{} vs {exact}", joint.log_likelihood);
        assert!(joint.gradient[1].abs() < 5e-4, "unidentified frailty score: {}", joint.gradient[1]);
        for slot in 0..2 {
            let h = 1e-4;
            let plus = moved(&states, slot, h);
            let minus = moved(&states, slot, -h);
            let fd = (family.log_likelihood(&plus).unwrap() - family.log_likelihood(&minus).unwrap()) / (2.0 * h);
            assert!((fd - joint.gradient[slot]).abs() < 1e-6, "gradient {slot}: {fd} vs {}", joint.gradient[slot]);
            let gp = family.exact_gradient(&plus).unwrap();
            let gm = family.exact_gradient(&minus).unwrap();
            for j in 0..2 {
                let fd = -(gp[j] - gm[j]) / (2.0 * h);
                assert!((fd - joint.hessian[[j, slot]]).abs() < 2e-5,
                    "Hessian {j},{slot}: {fd} vs {}", joint.hessian[[j, slot]]);
            }
        }
        let reference = family.refresh_normaliser(&states).unwrap();
        let encoded = serde_json::to_string(&reference).unwrap();
        let restored: RiskSetCentring = serde_json::from_str(&encoded).unwrap();
        assert_eq!(reference.coefficients, restored.coefficients);
        assert_eq!(reference.log_normaliser, restored.log_normaliser);
        assert_eq!(reference.log_risk_mass, restored.log_risk_mass);
        assert_eq!(reference.grid.times, restored.grid.times);
        assert_eq!(reference.profiles, restored.profiles);
        assert_eq!(reference.mask_of_mark, restored.mask_of_mark);
        // A reference law describes the reference population and nothing
        // else: a snapshot that travels to a serving artifact carries no
        // per-training-node field to lose in the round trip (#2966).
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&encoded)
                .unwrap()
                .as_object()
                .map(|fields| fields.contains_key("node_stratum")),
            Some(false),
            "the saved reference law must name no training node"
        );
        assert!(reference.log_normaliser.last().unwrap() < &reference.log_normaliser[0]);
        assert!((reference.log_risk_mass.last().unwrap() + 6.0 * (-1.2_f64).exp()).abs() < 2e-4);
    }

    /// The reference refusal the engine's text cannot carry is read back typed,
    /// and never outlives the evaluation that raised it (#2627): evaluation k
    /// refuses, evaluation k + 1 succeeds, and an unrelated engine failure after
    /// them surfaces as a fit failure. At step 3 and log baseline 0 a loading of
    /// 2 does not contract (ratio 1.302), a loading of 1 does.
    #[test]
    fn reference_refusal_is_typed_and_never_outlives_its_evaluation_2627() {
        let (family, refusing) = single_event_on(2, 9, 1e-6, [0.0, 2.0]);
        let contracting = moved(&refusing, 1, -1.0);
        let refused = family.evaluate(&refusing).err().expect("evaluation k refuses");
        assert!(refused.contains("does not contract"), "evaluation k must refuse the reference step: {refused}");
        family.evaluate(&contracting).expect("evaluation k + 1 contracts");
        match typed_failure(&family, "an unrelated engine failure".to_string()) {
            EventHistoryError::Fit { reason } => assert_eq!(reason, "an unrelated engine failure"),
            other => panic!("a refusal outlived its evaluation: {other}"),
        }
        // Positive control: straight after a refusal the failure is read back
        // typed, and only once.
        assert!(family.evaluate(&refusing).is_err());
        assert!(matches!(typed_failure(&family, "engine".to_string()), EventHistoryError::ReferenceStep { .. }));
        assert!(matches!(typed_failure(&family, "engine".to_string()), EventHistoryError::Fit { .. }));
    }

    #[test]
    fn normalised_hessian_directional_derivatives_follow_the_same_objective() {
        let (family, states) = single_event();
        let direction = array![0.0, 1.0];
        let first = family.directional_hessian(&states, &direction).unwrap();
        let second = family.second_directional_hessian(&states, &direction, &direction).unwrap();
        let h = 1e-3;
        let plus = moved(&states, 1, h);
        let minus = moved(&states, 1, -h);
        let hp = family.joint_evaluation(&plus).unwrap();
        let hm = family.joint_evaluation(&minus).unwrap();
        let dp = family.directional_hessian(&plus, &direction).unwrap();
        let dm = family.directional_hessian(&minus, &direction).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!((first[[i, j]] - (hp.hessian[[i, j]] - hm.hessian[[i, j]]) / (2.0 * h)).abs() < 2e-4);
                assert!((second[[i, j]] - (dp[[i, j]] - dm[[i, j]]) / (2.0 * h)).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn reference_refinement_detects_latent_error_at_fixed_parameters() {
        let (mut family, mut states) = single_event();
        family.held_rates = vec![Some(0.0)];
        family.gh = Arc::new(GaussHermite::new(9).unwrap());
        states[1].beta[0] = 2.0;
        let coarse = family.refresh_normaliser(&states).unwrap();
        family.gh = Arc::new(GaussHermite::new(33).unwrap());
        let fine = family.refresh_normaliser(&states).unwrap();
        let gap = coarse.discrepancy(&fine, 1).unwrap();
        assert!(gap > 1e-4, "unresolved latent reference integral: {gap}");
        assert_eq!(fine.discrepancy(&fine, 1).unwrap(), 0.0);
        let mut different = fine.clone();
        different.coefficients[0] += 0.1;
        assert!(coarse.discrepancy(&different, 1).is_err());
        different = fine.clone();
        different.log_normaliser[0] = f64::NAN;
        assert!(coarse.discrepancy(&different, 1).is_err());
    }

    fn recurrent_family(event_time: f64, rates: Vec<Option<f64>>, order: usize) -> (EventHistoryFamily, Vec<ParameterBlockState>) {
        recurrent_family_on(event_time, rates, order, 9)
    }

    /// One subject on `[0, 1]` with one recurrent event at `event_time`, each
    /// of its two cells integrated by `legendre` Gauss-Legendre points.
    fn recurrent_family_on(
        event_time: f64, rates: Vec<Option<f64>>, order: usize, legendre: usize,
    ) -> (EventHistoryFamily, Vec<ParameterBlockState>) {
        let mut cohort = EventHistoryCohort {
            mark_names: vec!["event".to_string()], mark_kinds: vec![MarkKind::Recurrent],
            covariate_names: Vec::new(), covariate_levels: Vec::new(), covariates: Array2::zeros((1, 0)),
            subjects: vec![SubjectHistory { readings: Vec::new(), id: "one".to_string(), entry: 0.0, exit: 1.0,
                events: vec![Event { time: event_time, mark: 0 }],
                segments: vec![CovariateSegment { start: 0.0, row: 0 }] }],
        };
        cohort.validate().unwrap();
        let nodes = Arc::new(expand_nodes(&cohort, legendre, 0).unwrap());
        let states = vec![
            ParameterBlockState { beta: array![0.0], eta: Array1::zeros(nodes.total_nodes) },
            ParameterBlockState { beta: array![2.0, 0.0], eta: Array1::zeros(nodes.total_nodes) },
        ];
        let family = EventHistoryFamily::new(nodes.clone(), vec![Arc::new(Array2::ones((nodes.total_nodes, 1)))],
            2, order, 1.0, rates, EventHistorySpec::new(Vec::new()).quadrature_tolerance).unwrap();
        (family, states)
    }

    #[test]
    fn static_factor_curvature_matches_the_time_invariant_integral() {
        let points = 4001;
        let mut mass = 0.0;
        let mut second = 0.0;
        for i in 0..points {
            let z = -10.0 + 20.0 * i as f64 / (points - 1) as f64;
            let r = (2.0 * z - 2.0).exp();
            let w = (-0.5 * z * z).exp() * r * (-r).exp();
            mass += w;
            second += w * (r * r - 2.0 * r);
        }
        let expected = second / mass;
        assert!(expected < -0.3);
        let mut curvatures = Vec::new();
        for event_time in [0.1, 0.5, 0.9] {
            let (family, states) = recurrent_family(event_time, vec![Some(0.0), Some(0.0)], 33);
            let beta = vec![
                Rows::seed(Rows::seed(0.0, [0.0]), [0.0]),
                Rows::seed(Rows::seed(2.0, [0.0]), [0.0]),
                Rows::seed(Rows::seed(0.0, [1.0]), [1.0]),
            ];
            let curvature = family.path_value(&states, &beta).unwrap().rows[0].rows[0];
            let h = 1e-3;
            let eval = |a: f64| family.path_value(&states, &[0.0, 2.0, a]).unwrap();
            let finite = (eval(h) + eval(-h) - 2.0 * eval(0.0)) / (h * h);
            eprintln!("event {event_time}: AD={curvature}, finite={finite}, target={expected}");
            assert!((curvature - finite).abs() < 2e-5);
            assert!((curvature - expected).abs() < 1e-4, "{curvature} vs {expected}");
            let louis = loading_curvature(&family, &states).unwrap()[[0, 0]];
            assert!((louis - expected).abs() < 1e-4, "{louis} vs {expected}");
            curvatures.push(curvature);
        }
        assert!(curvatures.iter().all(|c| (c - curvatures[0]).abs() < 1e-12));
    }

    /// The start shift is the one-unit bar's numerator: each term against its
    /// closed form, sign-aligned eigenvectors moving nothing, a refused
    /// proposal moving nothing, and a spread that cannot price anything
    /// refusing rather than passing.
    #[test]
    fn proposal_start_shift_prices_the_rung_in_posterior_sd() {
        let values = array![3.0, 1.0];
        let identity = array![[1.0, 0.0], [0.0, 1.0]];
        let spreads = [0.1, 0.5];
        let mode_scale = 2.0;
        let flipped = array![[-1.0, 0.0], [0.0, 1.0]];
        assert_eq!(proposal_start_shift((&values, &identity), (&values, &flipped), mode_scale, &spreads), 0.0);

        let raised = array![3.5, 1.0];
        let shift = proposal_start_shift((&values, &identity), (&raised, &identity), mode_scale, &spreads);
        assert!((shift - 0.5 * mode_scale * spreads[0]).abs() < 1e-15, "{shift}");

        let theta = 0.01_f64;
        let rotated = array![[theta.cos(), -theta.sin()], [theta.sin(), theta.cos()]];
        let shift = proposal_start_shift((&values, &identity), (&values, &rotated), mode_scale, &spreads);
        let along_second = mode_scale * theta.sin() / spreads[1];
        let along_top = mode_scale * (1.0 - theta.cos()) / spreads[0];
        assert!(along_top < along_second);
        assert!((shift - along_second).abs() < 1e-15, "{shift} vs {along_second}");

        assert_eq!(proposal_start_shift((&values, &identity), (&raised, &rotated), 0.0, &spreads), 0.0);
        assert_eq!(
            proposal_start_shift((&values, &identity), (&values, &identity), mode_scale, &[0.1, f64::NAN]),
            f64::INFINITY
        );
        assert_eq!(
            proposal_start_shift((&values, &identity), (&values, &identity), mode_scale, &[0.1]),
            f64::INFINITY
        );
    }

    /// The correction a profile takes from one reading of its error: exact there
    /// for an even quartic, whose value and slope it carries, and constant beyond.
    #[test]
    fn a_profile_is_corrected_by_its_error_at_one_loading() {
        let points: Vec<f64> = (0..=12).map(|i| 0.25 * i as f64).collect();
        let error = |t: f64| 0.3 * t * t - 0.05 * t.powi(4);
        let error_slope = |t: f64| 0.6 * t - 0.2 * t.powi(3);
        let profile = DirectionProfile { values: vec![1.0; 13], slopes: vec![-0.5; 13], points };
        let at = 2.0;
        let corrected = profile.corrected(at, error(at), error_slope(at));
        for (i, &t) in profile.points.iter().enumerate() {
            let expected = if t > at { (error(at), 0.0) } else { (error(t), error_slope(t)) };
            assert!((corrected.values[i] - 1.0 - expected.0).abs() < 1e-14, "value at {t}");
            assert!((corrected.slopes[i] + 0.5 - expected.1).abs() < 1e-14, "slope at {t}");
        }
    }

    /// `mode_spread` against the Gaussian it must reproduce: `1/√(a + λ)` about
    /// a maximiser at zero, and the same about a maximiser six sd out, where
    /// the reflection's location is not spread.
    #[test]
    fn mode_spread_is_the_posterior_sd_about_the_mode() {
        let profile = |slope0: f64, curvature: f64| {
            let points: Vec<f64> = (0..=400).map(|i| 0.025 * i as f64).collect();
            DirectionProfile {
                values: points.iter().map(|t| slope0 * t - 0.5 * curvature * t * t).collect(),
                slopes: points.iter().map(|t| slope0 - curvature * t).collect(),
                points,
            }
        };
        let (curvature, lambda) = (3.0_f64, 1.0_f64);
        let sd = 1.0 / (curvature + lambda).sqrt();
        let centred = profile(0.0, curvature).mode_spread(lambda);
        assert!((centred - sd).abs() < 1e-6 * sd, "{centred} vs {sd}");
        let shifted = profile(12.0, curvature).mode_spread(lambda);
        assert!((shifted - sd).abs() < 1e-4 * sd, "{shifted} vs {sd}");
    }

    #[test]
    fn mixed_static_and_dynamic_factors_have_finite_total_derivatives() {
        let (family, mut states) = recurrent_family(0.5, vec![Some(0.0), Some(0.7)], 9);
        states[1].beta = array![0.3, 0.2];
        let joint = family.joint_evaluation(&states).unwrap();
        for slot in 0..2 {
            let h = 1e-4;
            let mut plus = states.clone();
            let mut minus = states.clone();
            plus[1].beta[slot] += h;
            minus[1].beta[slot] -= h;
            let gp = family.exact_gradient(&plus).unwrap();
            let gm = family.exact_gradient(&minus).unwrap();
            for j in 0..3 {
                let fd = -(gp[j] - gm[j]) / (2.0 * h);
                assert!((fd - joint.hessian[[j, slot + 1]]).abs() < 1e-5);
            }
        }
    }

    /// A rounding bound carries a value, never a direction, so it seeds only
    /// the undirected evaluation.
    impl Directional for crate::test_support::Bound {
        fn seeded(value: f64, u: f64, v: f64) -> Self {
            assert!(u == 0.0 && v == 0.0, "a rounding bound carries no direction");
            Self::exact(value)
        }
        fn eps(&self) -> f64 {
            0.0
        }
        fn eps_del(&self) -> f64 {
            0.0
        }
    }

    /// The Louis Hessian against the nested jet of the computed value for one
    /// fixture at Gauss-Hermite orders 9, 17 and 33, entry by entry (#2965). The
    /// Louis Hessian approximates the exact marginal's curvature, and the jet
    /// differentiates the computed value, grid placement included. Both tend to
    /// the exact marginal's curvature as the Gauss-Hermite order resolves, so at
    /// order 17 they differ by at most the two routes' quadrature errors there
    /// plus their rounding.
    ///
    /// Both routes run at `Bound`: a computed value `v_n` at order `n` is within
    /// `r_n = ε μ_n` of its exact-arithmetic result, with test_support's `exp`
    /// and `ln` charges cited from the runtime libm. The design entries, the
    /// held rates and the rule's nodes and weights are the same data in all six
    /// evaluations, so they enter exactly: both routes place each order's grids
    /// through the one `marginal::filter_nodes` (static atoms through
    /// `static_state::filter`, whose `posterior_grid` calls `Grid::new`), so
    /// both read identical positions such as `σ · fl(√2 x)`, and those positions
    /// are the rule both evaluate. A static placement's mode is searched on
    /// values and enters as a rounded constant, so only the Newton steps that
    /// carry its channels are charged. Per route and entry the exact
    /// refinement steps satisfy `d1 ≥ |v9 − v17| − r9 − r17` and
    /// `d2 ≤ |v17 − v33| + r17 + r33`. With `d1` resolved above zero, and under
    /// geometric convergence past order 33 at a ratio below
    /// `q = max d2 / min d1 < 1`, the order-17 error is at most
    /// `max d2 / (1 − q)`. The bar is the two routes' errors plus each route's
    /// own `r17`. The order-9 comparison is printed with its bar, which adds each
    /// route's first step, but not asserted: the first steps are the order-9
    /// gap itself. An unresolved or growing step gives no estimate, and every
    /// compared entry must be material against its bar. Every order's signed
    /// values are printed before anything is asserted.
    fn louis_matches_the_computed_curvature_2965(
        label: &str, fixture: impl Fn(usize) -> (EventHistoryFamily, Vec<ParameterBlockState>),
    ) {
        use crate::test_support::Bound;
        struct Refinement {
            first: f64,
            second: f64,
            resolved: f64,
            ratio: f64,
            error: f64,
        }
        let refinement = |values: &[Vec<Bound>], k: usize| -> Refinement {
            let (v9, v17, v33) = (&values[0][k], &values[1][k], &values[2][k]);
            let first = (v9.value - v17.value).abs();
            let second = (v17.value - v33.value).abs();
            let resolved = first - v9.rounding() - v17.rounding();
            let second_upper = second + v17.rounding() + v33.rounding();
            let ratio = second_upper / resolved;
            Refinement { first, second, resolved, ratio, error: second_upper / (1.0 - ratio) }
        };
        let orders = [9, 17, 33];
        let mut louis = Vec::new();
        let mut computed = Vec::new();
        for order in orders {
            let (family, states) = fixture(order);
            louis.push(family.evaluate_generic::<Bound>(&states, None, None).unwrap().1);
            computed.push(pair_replay::<Bound>(&family, &states, None, None).2);
        }
        let entries: Vec<_> = (0..louis[0].len()).map(|k| {
            let routes = [("Louis", refinement(&louis, k)), ("jet", refinement(&computed, k))];
            let rounding = louis[1][k].rounding() + computed[1][k].rounding();
            let bar = routes[0].1.error + routes[1].1.error + rounding;
            let gap = (louis[1][k].value - computed[1][k].value).abs();
            (routes, rounding, bar, gap)
        }).collect();
        for (k, (routes, rounding, bar, gap)) in entries.iter().enumerate() {
            for (n, order) in orders.iter().enumerate() {
                eprintln!(
                    "{label} entry {k} order {order}: louis {:e} jet {:e} louis - jet {:e} rounding [{:e}, {:e}]",
                    louis[n][k].value, computed[n][k].value, louis[n][k].value - computed[n][k].value,
                    louis[n][k].rounding(), computed[n][k].rounding()
                );
            }
            let coarse_bar = bar + routes.iter().map(|(_, step)| step.first).sum::<f64>()
                + louis[0][k].rounding() + computed[0][k].rounding();
            let coarse_gap = (louis[0][k].value - computed[0][k].value).abs();
            eprintln!("{label} entry {k}: order 17 gap {gap:e} bar {bar:e} rounding {rounding:e}; order 9 gap {coarse_gap:e} bar {coarse_bar:e}");
            for (route, step) in routes {
                eprintln!(
                    "{label} entry {k} {route}: steps [{:e}, {:e}] resolved {:e} ratio {:e} error {:e}",
                    step.first, step.second, step.resolved, step.ratio, step.error
                );
            }
        }
        for (k, (routes, _, bar, gap)) in entries.iter().enumerate() {
            for (route, step) in routes {
                assert!(step.resolved > 0.0, "{label} entry {k}: the {route} step {:e} from order 9 is not resolved above rounding", step.first);
                assert!(step.ratio < 1.0, "{label} entry {k}: the {route} refinement step did not shrink ({:e} then {:e})", step.first, step.second);
            }
            assert!(computed[1][k].value.abs() > *bar, "{label} entry {k} is not material against its bar {bar:e}");
            assert!(gap <= bar, "{label} entry {k}: Louis {} against the computed curvature {} at order 17 differs by {gap:e}, above its refinement bar {bar:e}",
                louis[1][k].value, computed[1][k].value);
        }
    }

    /// The Louis sweep over all-static atoms (#2965): every node shares one
    /// whole-history grid, so the carried score is never moved.
    ///
    /// The fixture's size is set by `Bound`'s growth, fixed before any run at
    /// it. Conditioning a node, `α_n = α_{n−1} L_n / Σ α_{n−1} L_n`, charges the
    /// numerator and the normalising sum apart where the error they share
    /// cancels, so the first-order bound doubles at every node while the
    /// quotient's actual error grows about linearly: a node normaliser's
    /// bound was measured at 4.5e-13, 1.1e-12, 2.25e-12,
    /// 4.8e-12 and 9.8e-12 over five nodes. That is the tracker's looseness,
    /// not either route's error. At the nineteen nodes of nine Legendre points a
    /// cell, the jet route's bound (1.7e-5 at entry 0) exceeded
    /// its first refinement step (3.4e-6). The subject here has seven nodes,
    /// three points in each of its two cells and the event, which puts the
    /// bound about `2^12` lower. The node count is printed. The hazards are
    /// constant in time, so either rule integrates them exactly and the node
    /// count moves only the rounding chain, not the compared entries: at order
    /// 9 the Louis entry 0 is −0.30562673725264494 at seven nodes and
    /// −0.3056267372526445 at nineteen.
    #[test]
    fn the_louis_sweep_of_static_atoms_is_within_the_quadrature_refinement_2965() {
        let fixture = |order| {
            let (family, mut states) = recurrent_family_on(0.5, vec![Some(0.0), Some(0.0)], order, 3);
            states[1].beta = array![1.2, 0.6];
            (family, states)
        };
        eprintln!("all static: {} nodes", fixture(9).0.nodes.total_nodes);
        louis_matches_the_computed_curvature_2965("all static", fixture);
    }

    /// Four subjects on one once-only mark, a reference law on 24 equal steps,
    /// `columns` cosine time columns in the mark block, and a near-static held
    /// atom: a reference-centred fixture of any width at Gauss-Hermite `order`.
    fn wide_reference_family(columns: usize, order: usize) -> (EventHistoryFamily, Vec<ParameterBlockState>) {
        let subjects: Vec<SubjectHistory> = (0..4).map(|i| {
            let exit = 6.0 - 0.75 * i as f64;
            SubjectHistory {
                readings: Vec::new(),
                id: format!("s{i}"), entry: 0.0, exit,
                events: if i % 2 == 0 { vec![Event { time: exit, mark: 0 }] } else { Vec::new() },
                segments: vec![CovariateSegment { start: 0.0, row: 0 }],
            }
        }).collect();
        let mut cohort = EventHistoryCohort {
            mark_names: vec!["disease".to_string()], mark_kinds: vec![MarkKind::Once],
            covariate_names: Vec::new(), covariate_levels: Vec::new(),
            covariates: Array2::zeros((1, 0)), subjects,
        };
        cohort.validate().unwrap();
        let nodes = Arc::new(expand_nodes(&cohort, 3, 1).unwrap());
        let intervals = 24;
        let times: Vec<f64> = (0..=intervals).map(|n| 6.0 * n as f64 / intervals as f64).collect();
        let grid = ReferenceGrid { gaps: times.windows(2).map(|w| w[1] - w[0]).collect(), times };
        let basis = |t: f64| -> Vec<f64> {
            (0..columns).map(|j| (j as f64 * std::f64::consts::PI * t / 6.0).cos()).collect()
        };
        let node_times: Vec<f64> = nodes.subjects.iter().flat_map(|s| s.times.iter().copied()).collect();
        let mut design = Array2::<f64>::zeros((nodes.total_nodes, columns));
        for (row, &t) in node_times.iter().enumerate() {
            for (j, x) in basis(t).into_iter().enumerate() {
                design[[row, j]] = x;
            }
        }
        let mut reference_design = Array2::<f64>::zeros((grid.len(), columns));
        for (row, &t) in grid.times.iter().enumerate() {
            for (j, x) in basis(t).into_iter().enumerate() {
                reference_design[[row, j]] = x;
            }
        }
        let locations: Vec<(usize, f64)> = node_times.iter().map(|&t| grid.locate(t).unwrap()).collect();
        let tables = ReferenceTables {
            designs: vec![Arc::new(reference_design)],
            offsets: vec![Array1::zeros(grid.len())], kinds: vec![MarkKind::Once],
            profiles: Array2::zeros((1, 0)), strata: 1,
            node_stratum: vec![0; nodes.total_nodes],
            node_lower: locations.iter().map(|x| x.0).collect(),
            node_weight: locations.iter().map(|x| x.1).collect(), grid,
        };
        let beta = Array1::from_iter((0..columns).map(|j| {
            if j == 0 { -1.2 } else { 0.3 * (-1.0_f64).powi(j as i32) / (j * j) as f64 }
        }));
        let eta = design.dot(&beta);
        let states = vec![
            ParameterBlockState { beta, eta },
            ParameterBlockState { beta: array![0.9], eta: Array1::zeros(nodes.total_nodes) },
        ];
        let family = EventHistoryFamily::new(nodes.clone(), vec![Arc::new(design)], 1, order, 1.0, vec![Some(1e-8)],
            EventHistorySpec::new(Vec::new()).quadrature_tolerance)
            .unwrap().with_reference(Some(Arc::new(tables)));
        (family, states)
    }

    /// One path evaluation seeded with one coefficient direction per level:
    /// `outer` on the outer level, `inner` on the inner, over the directions `u`
    /// and `v` carries. Every channel of `Rows` is formed from the same operands
    /// in the same order at any width, so a gradient sweep of any width returns
    /// its first derivatives bit for bit.
    fn pair_channel<S: Directional>(
        family: &EventHistoryFamily, states: &[ParameterBlockState],
        u: Option<&Array1<f64>>, v: Option<&Array1<f64>>, outer: usize, inner: usize,
    ) -> Rows<Rows<S, 1>, 1> {
        let values: Vec<f64> = states.iter().flat_map(|s| s.beta.iter().copied()).collect();
        let seeded: Vec<Rows<Rows<S, 1>, 1>> = values.iter().enumerate().map(|(q, value)| Rows::seed(
            Rows::seed(S::seeded(*value, u.map_or(0.0, |x| x[q]), v.map_or(0.0, |x| x[q])), [f64::from(q == inner)]),
            [f64::from(q == outer)],
        )).collect();
        family.path_value(states, &seeded).unwrap()
    }

    /// Value, gradient and Hessian of the computed log-likelihood, one path
    /// evaluation per coefficient pair `j ≤ i`, `i` outer and `j` inner (#2965).
    fn pair_replay<S: Directional>(
        family: &EventHistoryFamily, states: &[ParameterBlockState],
        u: Option<&Array1<f64>>, v: Option<&Array1<f64>>,
    ) -> (S, Vec<S>, Vec<S>) {
        let total = family.total_width();
        let mut value = None;
        let mut gradient = Vec::with_capacity(total);
        let mut hessian: Vec<Option<S>> = vec![None; total * total];
        for i in 0..total {
            for j in 0..=i {
                let result = pair_channel::<S>(family, states, u, v, i, j);
                if j == i {
                    gradient.push(result.base.rows[0].clone());
                }
                hessian[i * total + j] = Some(result.rows[0].rows[0].clone());
                hessian[j * total + i] = Some(result.rows[0].rows[0].clone());
                value = Some(result.base.base);
            }
        }
        (value.expect("at least one coefficient"), gradient,
            hessian.into_iter().map(|entry| entry.expect("every pair is replayed")).collect())
    }

    /// With a reference population, the Hessian and its first and second
    /// directional derivatives are the computed value's to the quadrature error
    /// of the two, and the gradient is the computed value's bit for bit (#2965).
    ///
    /// The Louis sweep carries the slopes of `log M`, and the reference law's own
    /// second derivatives enter against the posterior mean scores; a dropped
    /// term, a sign slip or a misplaced block moves an entry by the size of one
    /// of its parts. Seventeen coefficients make three blocks, the last holding
    /// one coefficient. Orders 17 and 33 give each route its own refinement step,
    /// and where the error at least halves from rung to rung the step bounds the
    /// error left at order 33.
    #[test]
    fn a_reference_population_enters_the_louis_hessian_2965() {
        type Parts = [Vec<f64>; 3];
        let read = |order: usize| -> (Parts, Parts) {
            let (family, states) = wide_reference_family(16, order);
            let total = family.total_width();
            assert_eq!(total, 17);
            let u = Array1::from_iter((0..total).map(|q| 1.0 / (q + 1) as f64));
            let v = Array1::from_iter((0..total).map(|q| if q % 2 == 0 { 0.5 } else { -0.25 }));
            let (value, hessian) = family.evaluate_generic::<f64>(&states, None, None).unwrap();
            let (computed_value, computed_gradient, computed) = pair_replay::<f64>(&family, &states, None, None);
            assert!((value - computed_value).abs() <= 1e-12 * value.abs(), "{value} vs {computed_value}");
            assert_eq!(family.exact_gradient(&states).unwrap(), computed_gradient);
            let first = family.evaluate_generic::<OneSeed>(&states, Some(&u), None).unwrap().1;
            let computed_first = pair_replay::<OneSeed>(&family, &states, Some(&u), None).2;
            let second = family.evaluate_generic::<TwoSeed>(&states, Some(&u), Some(&v)).unwrap().1;
            let computed_second = pair_replay::<TwoSeed>(&family, &states, Some(&u), Some(&v)).2;
            let one = |jets: &[OneSeed]| -> Vec<f64> { jets.iter().map(Directional::eps).collect() };
            let two = |jets: &[TwoSeed]| -> Vec<f64> { jets.iter().map(Directional::eps_del).collect() };
            ([hessian, one(&first), two(&second)], [computed, one(&computed_first), two(&computed_second)])
        };
        let (coarse, coarse_computed) = read(17);
        let (louis, computed) = read(33);
        for (part, label) in ["the Hessian", "its derivative along u", "its derivative along u and v"].iter().enumerate() {
            let largest = |values: &[f64]| values.iter().fold(0.0_f64, |max, x| max.max(x.abs()));
            let apart = |a: &[f64], b: &[f64]| largest(&a.iter().zip(b).map(|(x, y)| x - y).collect::<Vec<_>>());
            let scale = largest(&computed[part]);
            let steps = apart(&coarse[part], &louis[part]) + apart(&coarse_computed[part], &computed[part]);
            let gap = apart(&louis[part], &computed[part]);
            eprintln!("{label}: largest entry {scale:.3e}, gap at order 17 {:.3e}, at order 33 {gap:.3e}, refinement steps {steps:.3e}",
                apart(&coarse[part], &coarse_computed[part]));
            assert!(gap <= steps + 1e-10 * scale, "{label}: the routes are {gap:e} apart at order 33, their steps {steps:e}");
            assert!(gap <= 1e-4 * scale, "{label}: the routes are {gap:e} apart against a largest entry of {scale:e}");
        }
    }
}
