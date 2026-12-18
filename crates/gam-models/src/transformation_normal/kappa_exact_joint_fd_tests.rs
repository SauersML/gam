//! The transformation model where a length scale moves with the smoothing strengths: the gradient
//! that the search follows, and the walls of the coefficients, which move with the design. Every
//! point is built by the constructor that a fit uses.

#![cfg(test)]

use super::*;
use crate::custom_family::CustomFamilyWarmStart;
use crate::test_support::{assert_derivatives, entries, moved};
use gam_problem::EvalMode;
use gam_terms::basis::{
    CenterStrategy, DuchonBasisSpec, DuchonNullspaceOrder, DuchonOperatorPenaltySpec,
    MaternLengthScale, OneDimensionalBoundary, SpatialIdentifiability,
};
use gam_terms::smooth::{
    ShapeConstraint, SmoothBasisSpec, SmoothTermSpec, set_spatial_length_scale,
    spatial_term_psi_to_length_scale_and_aniso,
};
use ndarray::array;

/// The transformation of a response by one Duchon surface of its covariates. A point `θ` of its
/// search is the smoothing strengths and, last, `ψ`: the length scale is `e^{−ψ}`.
struct Surface {
    covariates: Array2<f64>,
    spec: TermCollectionSpec,
    config: TransformationNormalConfig,
    basis: Arc<ResponseBasis>,
    /// Where the search of a fit starts.
    start: Array1<f64>,
}

impl Surface {
    /// The response moves and spreads along the first three of `axes` covariates.
    fn new(
        order: DuchonNullspaceOrder,
        power: f64,
        axes: usize,
        rows: usize,
        centers: usize,
    ) -> Self {
        let covariates = Array2::from_shape_fn((rows, axes), |(i, axis)| {
            let stride = 0.618_033_988_749_894_9 * (axis + 1) as f64;
            let wave = 7.0 * i as f64 / (rows - 1) as f64 + axis as f64;
            1.6 * ((i as f64 * stride).fract() - 0.5) + 0.2 * wave.sin()
        });
        let response = Array1::from_shape_fn(rows, |i| {
            let [x, y, z] = [0, 1, 2].map(|axis| covariates[[i, axis]]);
            let noise = 0.7 * (3.7 * i as f64 + 1.0).sin() + 0.3 * (1.3 * i as f64).cos();
            0.8 * (2.0 * x).sin() + 0.4 * y + 0.3 * x * z + (0.35 * y).exp() * noise
        });
        let spec = TermCollectionSpec {
            linear_terms: vec![],
            random_effect_terms: vec![],
            smooth_terms: vec![SmoothTermSpec {
                frozen_parametric_residualization: None,
                name: "surface".to_string(),
                basis: SmoothBasisSpec::Duchon {
                    feature_cols: (0..axes).collect(),
                    spec: DuchonBasisSpec {
                        radial_reparam: None,
                        periodic: None,
                        center_strategy: CenterStrategy::FarthestPoint { num_centers: centers },
                        length_scale: Some(MaternLengthScale::auto_resolved(1.0)),
                        power,
                        nullspace_order: order,
                        identifiability: SpatialIdentifiability::default(),
                        aniso_log_scales: None,
                        operator_penalties: DuchonOperatorPenaltySpec::all_disabled(),
                        boundary: OneDimensionalBoundary::Open,
                    },
                    input_scale: None,
                },
                shape: ShapeConstraint::None.into(),
            }],
            level: Default::default(),
        };
        let design = build_term_collection_design(covariates.view(), &spec).expect("a design");
        let spec = freeze_term_collection_from_design(&spec, &design).expect("a frozen design");
        let defaults = TransformationNormalConfig::default();
        let config = TransformationNormalConfig {
            response_num_internal_knots: effective_response_num_internal_knots(
                &defaults,
                rows,
                design.design.ncols(),
                response.view(),
            ),
            ..defaults
        };
        let basis = Arc::new(build_response_basis(&response, &config).expect("a response basis"));
        let mut surface = Self { covariates, spec, config, basis, start: Array1::zeros(0) };
        let family = surface.family(&design).expect("the model");
        let strengths = family.penalty_scale_log_lambdas().expect("strengths to start from");
        surface.start = strengths.into_iter().chain([0.0]).collect();
        surface
    }

    /// The axis of `ψ`.
    fn psi(&self) -> usize {
        self.start.len() - 1
    }

    fn family(&self, design: &TermCollectionDesign) -> Result<TransformationNormalFamily, String> {
        let rows = self.covariates.nrows();
        let offset = design
            .compose_offset(Array1::zeros(rows).view(), "a transformation")
            .map_err(|error| error.to_string())?;
        let width = design.design.ncols();
        TransformationNormalFamily::new(
            Arc::clone(&self.basis),
            &Array1::ones(rows),
            &offset,
            &design.design,
            design.penalties.iter().map(|penalty| penalty.to_penalty_matrix(width)).collect(),
            &self.config,
        )
    }

    /// The model at `theta`: its design is built at the length scale, frozen and built again.
    fn at(&self, theta: &Array1<f64>) -> TransformationExactGeometryCache {
        let rho = theta.slice(s![..self.psi()]).to_owned();
        let psi = array![theta[self.psi()]];
        let (length_scale, _) = spatial_term_psi_to_length_scale_and_aniso(&[psi[0]]);
        let mut spec = self.spec.clone();
        set_spatial_length_scale(&mut spec, 0, length_scale.expect("one length scale"))
            .expect("the surface has a length scale");
        let design = build_term_collection_design(self.covariates.view(), &spec).expect("a design");
        let spec = freeze_term_collection_from_design(&spec, &design).expect("a frozen design");
        let family = |design: &TermCollectionDesign| self.family(design);
        build_transformation_exact_geometry(
            self.covariates.view(),
            spec,
            Vec::new(),
            &rho,
            &psi,
            &family,
        )
        .expect("the model at a length scale")
    }

    /// The criterion of the search at `theta`, and its gradient if `mode` asks for it.
    fn criterion(&self, theta: &Array1<f64>, mode: EvalMode) -> (f64, Array1<f64>) {
        let model = self.at(theta);
        let rho = theta.slice(s![..self.psi()]).to_owned();
        let layout = Arc::clone(&model.hyper_layout);
        let found = JointPoint::new(&model.family, &model.blocks, &options(), &rho, layout)
            .and_then(|point| point.lowest_mode(&[], mode))
            .expect("the criterion at a point")
            .result;
        (found.objective, found.gradient)
    }

    /// The gradient is the criterion's derivative along every axis from `first` on: where a search
    /// starts, at a shorter and a longer length scale, and under strong smoothing.
    fn assert_gradient(&self, first: usize) {
        let from_the_start = |psi: f64| moved(&self.start, self.psi(), psi);
        for (place, theta) in [
            ("the start", from_the_start(0.0)),
            ("a short length scale", from_the_start(0.3)),
            ("a long length scale", from_the_start(-0.3)),
            ("strong smoothing", moved(&(&self.start + 2.0), self.psi(), 0.15 - 2.0)),
        ] {
            let (_, gradient) = self.criterion(&theta, EvalMode::ValueAndGradient);
            assert_derivatives(
                place,
                &[("criterion", 1e-4)],
                theta.len() - first,
                |axis| vec![array![gradient[first + axis]]],
                |axis, step| {
                    let theta = moved(&theta, first + axis, step);
                    vec![array![self.criterion(&theta, EvalMode::ValueOnly).0]]
                },
            );
        }
    }
}

/// The inner solve is far closer than the differences of the criterion resolve.
fn options() -> BlockwiseFitOptions {
    BlockwiseFitOptions { inner_tol: 1e-10, compute_covariance: false, ..Default::default() }
}

/// Every smoothing strength and the length scale.
#[test]
fn ctn_exact_joint_gradient_matches_fd_duchon_linear_power2() {
    Surface::new(DuchonNullspaceOrder::Linear, 2.0, 3, 90, 7).assert_gradient(0);
}

/// Sixteen axes and 24 centers are the shape of a large cohort. There the gradient along the length
/// scale once pointed uphill, and no line search ended (#979). 700 rows are the fewest whose
/// distances to the centers are read from the tabulated radial profile, as they are in a cohort.
#[test]
fn ctn_exact_joint_gradient_matches_fd_duchon_order0_power9_16d() {
    let surface = Surface::new(DuchonNullspaceOrder::Zero, 9.0, 16, 700, 24);
    surface.assert_gradient(surface.psi());
}

/// The transformation rises where the coefficients stay behind walls made of the rows of the
/// covariates' design. So the walls move with the length scale, and the criterion with them.
#[test]
fn the_walls_of_a_rising_transformation_move_with_the_length_scale_3171() {
    let surface = Surface::new(DuchonNullspaceOrder::Linear, 2.0, 3, 240, 10);
    let theta = moved(&surface.start, surface.psi(), 0.15);
    let states = |model: &TransformationExactGeometryCache| {
        let (rows, width) = (model.blocks[0].design.nrows(), model.blocks[0].design.ncols());
        vec![ParameterBlockState { beta: Array1::zeros(width), eta: Array1::zeros(rows) }]
    };
    let dense = |walls: gam_problem::ConstraintSet| {
        vec![entries([walls.to_dense().expect("the walls' rows").a])]
    };
    assert_derivatives(
        "a surface of three covariates",
        &[("walls", 1e-6)],
        1,
        |_| {
            let model = surface.at(&theta);
            let (blocks, layout) = (&model.blocks, model.hyper_layout.as_ref());
            let rate = model
                .family
                .block_linear_constraint_psi_derivative(&states(&model), blocks, layout, 0, 0)
                .expect("the walls' rate");
            dense(rate.expect("the walls move"))
        },
        |_, step| {
            let model = surface.at(&moved(&theta, surface.psi(), step));
            let walls = model
                .family
                .block_linear_constraints(&states(&model), 0, &model.blocks[0])
                .expect("the walls");
            dense(walls.expect("a transformation has walls"))
        },
    );
}

/// gam#3173: a walk whose starts agreed follows one mode from step to step. Its last point is
/// solved from every start again, and so is every point the certificate moves on to: only an
/// accepted step lets a mode be followed. Here the length scale moves alone.
#[test]
fn nothing_is_followed_before_the_walk_has_accepted_a_step_3173() {
    use std::sync::atomic::Ordering;
    let surface = Surface::new(DuchonNullspaceOrder::Linear, 2.0, 3, 240, 10);
    let rho = surface.start.slice(s![..surface.psi()]).to_owned();
    let model = surface.at(&surface.start);
    let fixed_start = CustomFamilyWarmStart::from_cached_beta(
        &[model.blocks[0].design.ncols()],
        model.blocks[0].initial_beta.as_ref().expect("the block's own start"),
    )
    .expect("a start of the block's width");

    let signals = crate::exact_mode_branch::OuterWalkSignals::default();
    let mut branch = ExactCoefficientModeBranch::new(signals.clone());
    let mut follows = |psi: f64| {
        let mode = EvalMode::ValueAndGradient;
        let theta = moved(&surface.start, surface.psi(), psi);
        let model = surface.at(&theta);
        let starts = [branch.start(&theta, &rho), Some(fixed_start.clone())];
        let layout = Arc::clone(&model.hyper_layout);
        let found = JointPoint::new(&model.family, &model.blocks, &options(), &rho, layout)
            .and_then(|point| point.lowest_mode(&starts, mode))
            .expect("the convex criterion has a mode")
            .result
            .warm_start;
        let followed = found.was_followed();
        branch.record(mode, &theta, found);
        followed
    };
    let accept_step = || signals.accepted_steps.fetch_add(1, Ordering::Relaxed);

    assert!(!follows(0.0));
    assert!(!follows(0.1), "no step is accepted yet");
    accept_step();
    assert!(follows(0.2), "the starts agreed at the last step");
    accept_step();
    signals.walk_resets.fetch_add(1, Ordering::Relaxed);
    assert!(!follows(0.2), "the walk's last point");
    assert!(!follows(0.21), "a step of the certificate");
    accept_step();
    assert!(follows(0.22), "the next walk follows again");
}
