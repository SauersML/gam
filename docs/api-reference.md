# API reference

Generated from docstrings and type hints in the `gamfit` source. See the
topical guides for narrative explanations.

## Namespace layout

`import gamfit` exposes only the fit / load entry points and the fitted-model
classes (`gamfit.__all__`):

`fit`, `fit_array`, `load`, `loads`, `validate_formula`, `explain_error`,
`compare_models`, `build_info`, `competing_risks_cif`, `fit_event_history`,
`fit_joint_event_model`, `load_joint_event_model`, `Model`,
`MultinomialModel`, `ResponseGeometryModel`, `EventHistoryModel`,
`JointEventModel`, `CtnStage1`, `__version__`.

Everything else lives in a public submodule, imported on first access
(`gamfit.errors.GamfitError`, or `from gamfit.errors import GamfitError`):

| Submodule | Contents |
| --- | --- |
| `gamfit.errors` | exception hierarchy rooted at `GamfitError`, plus `GamInferenceWarning` |
| `gamfit.results` | prediction, summary, diagnostics, and posterior-sample result types |
| `gamfit.plot` | matplotlib plotting (optional `gamfit[plot]` extra) |
| `gamfit.smooth` | formula term specifications (`BSpline`, `Duchon`, `LatentCoord`, ...) |
| `gamfit.basis` | raw basis / penalty matrix builders and compositional `Smooth` |
| `gamfit.penalties` | analytic latent-coordinate penalties |
| `gamfit.reml` | array-level Gaussian / GLM REML and ridge primitives |
| `gamfit.topology` | latent topologies and topology selection |
| `gamfit.manifolds`, `gamfit.geometry` | manifold descriptors |
| `gamfit.inference` | conformal, Bartlett, and shared-precision inference helpers |
| `gamfit.response_geometry` | compositional / spherical response transforms |
| `gamfit.cuda` | CUDA runtime diagnostics |
| `gamfit.diagnostics`, `gamfit.kernels` | diagnostic tools, kernels |
| `gamfit.sklearn` | scikit-learn integration (optional extra) |

## Entry points

::: gamfit.fit

::: gamfit.fit_array

::: gamfit.load

::: gamfit.loads

::: gamfit.competing_risks_cif

::: gamfit.compare_models

::: gamfit.inference.cross_fit_shared_precision_groups

::: gamfit.validate_formula

::: gamfit.build_info

::: gamfit.cuda.cuda_diagnostics

::: gamfit.cuda.format_cuda_diagnostics

::: gamfit.cuda.cuda_subprocess_env

::: gamfit.cuda.cuda_subprocess_library_dirs

::: gamfit.explain_error

::: gamfit.inference.glm_full_conformal

::: gamfit.inference.lawley_bartlett_factor

## Fitted model

::: gamfit.Model

::: gamfit.results.SurvivalPrediction

::: gamfit.results.PredictionResult

::: gamfit.results.CompetingRisksPrediction

::: gamfit.results.CompetingRisksCIF

::: gamfit.results.PartialEffect

::: gamfit.results.AxisLevels

::: gamfit.MultinomialModel

::: gamfit.results.MultinomialPrediction

## Posterior sampling

::: gamfit.results.SamplingConfig

::: gamfit.results.PosteriorSamples

::: gamfit.results.PosteriorPredictive

## Diagnostics and metadata

::: gamfit.results.Summary

::: gamfit.results.Diagnostics

::: gamfit.results.SchemaCheck

::: gamfit.results.SchemaIssue

::: gamfit.results.FormulaValidation

::: gamfit.inference.SharedPrecisionGroup

## Basis and ridge primitives

::: gamfit.basis.bspline_basis

::: gamfit.basis.bspline_basis_derivative

::: gamfit.basis.duchon_basis

::: gamfit.basis.duchon_function_norm_penalty

::: gamfit.basis.matern_basis

::: gamfit.basis.periodic_spline_curve_basis

::: gamfit.basis.sphere_basis

::: gamfit.basis.sphere_basis_jet

::: gamfit.basis.smoothness_penalty

::: gamfit.reml.gaussian_weighted_ridge

::: gamfit.reml.gaussian_weighted_ridge_batch

## Gaussian REML primitives

::: gamfit.reml.gaussian_reml_fit

::: gamfit.reml.gaussian_reml_fit_backward

::: gamfit.reml.gaussian_reml_fit_batched

::: gamfit.reml.gaussian_reml_fit_batched_backward

::: gamfit.reml.gaussian_reml_fit_positions

::: gamfit.reml.gaussian_reml_fit_positions_backward

::: gamfit.reml.gaussian_reml_fit_positions_batched

::: gamfit.reml.gaussian_reml_fit_positions_batched_backward

::: gamfit.reml.gaussian_reml_fit_blocks_forward

::: gamfit.reml.gaussian_reml_fit_blocks_backward

::: gamfit.reml.gaussian_reml_fit_with_constraints_forward

::: gamfit.reml.gaussian_reml_fit_with_constraints_backward

::: gamfit.reml.gaussian_reml_fit_formula

::: gamfit.reml.gaussian_reml_fit_latent

::: gamfit.reml.gaussian_reml_fit_latent_backward

::: gamfit.reml.gaussian_reml_optimize_latent

::: gamfit.reml.glm_reml_fit_latent

::: gamfit.reml.glm_reml_fit_latent_backward

## Smooth term builders

::: gamfit.smooth.Smooth

::: gamfit.smooth.BSpline

::: gamfit.smooth.TensorBSpline

::: gamfit.smooth.PeriodicSplineCurve

::: gamfit.smooth.Duchon

::: gamfit.smooth.Matern

::: gamfit.smooth.Sphere

::: gamfit.smooth.MeasureJet

::: gamfit.smooth.Pca

::: gamfit.smooth.LatentCoord

::: gamfit.smooth.Categorical

::: gamfit.smooth.ShapeConstraintLiteral

::: gamfit.results.TermBlock

## Topology and smooth descriptors

::: gamfit.topology.Circle

::: gamfit.topology.Cylinder

::: gamfit.topology.Torus

::: gamfit.topology.Sphere

::: gamfit.topology.EuclideanPatch

::: gamfit.basis.PeriodicHarmonic

## Penalties and latent-coordinate tools

::: gamfit.penalties.ARDPenalty

::: gamfit.penalties.OrderedBetaBernoulliPenalty

::: gamfit.penalties.OrthogonalityPenalty

::: gamfit.penalties.BlockOrthogonalityPenalty

::: gamfit.penalties.SparsityPenalty

::: gamfit.penalties.SoftmaxAssignmentSparsityPenalty

::: gamfit.penalties.TopKActivationPenalty

::: gamfit.penalties.SmoothThresholdPenalty

::: gamfit.penalties.NuclearNormPenalty

::: gamfit.penalties.ScadMcpPenalty

::: gamfit.penalties.CompositePenalty

::: gamfit.penalties.Penalty

::: gamfit.penalties.AnalyticPenaltyKind

::: gamfit.penalties.PENALTY_MANIFEST

::: gamfit.penalties.AuxConditionalPriorPenalty

::: gamfit.penalties.ParametricAuxConditionalPriorPenalty

::: gamfit.penalties.BlockSparsityPenalty

::: gamfit.penalties.OrderedBetaBernoulliPenalty

::: gamfit.penalties.IsometryPenalty

::: gamfit.penalties.IvaeRidgeMeanGauge

::: gamfit.penalties.MechanismSparsityPenalty

::: gamfit.penalties.TotalVariationPenalty

::: gamfit.penalties.SheafConsistencyPenalty

::: gamfit.penalties.GatedSAEDecoder

## Descriptor protocol

::: gamfit.basis.BasisDescriptor

::: gamfit.manifolds.ManifoldDescriptor

::: gamfit.penalties.PenaltyDescriptor

## scikit-learn integration

::: gamfit.sklearn.GAMRegressor

::: gamfit.sklearn.GAMClassifier

## Exceptions

See [Exceptions](exceptions.md) for the hierarchy and when each is raised.

::: gamfit.errors.GamfitError

::: gamfit.errors.FormulaError

::: gamfit.errors.DataError

::: gamfit.errors.ConvergenceError

::: gamfit.errors.NotFittedError

::: gamfit.errors.InternalError

::: gamfit.errors.RustExtensionUnavailableError

::: gamfit.errors.BasisError

::: gamfit.errors.CalibratorError

::: gamfit.errors.ColumnNotFoundError

::: gamfit.errors.DictionaryConvergenceError

::: gamfit.errors.EigendecompositionError

::: gamfit.errors.FitConvergenceError

::: gamfit.errors.FitInputError

::: gamfit.errors.FitInvariantError

::: gamfit.errors.FitNumericalError

::: gamfit.errors.FitSeedError

::: gamfit.errors.GeometryError

::: gamfit.errors.GradientUnavailableError

::: gamfit.errors.HessianNotPositiveDefiniteError

::: gamfit.errors.IllConditionedError

::: gamfit.errors.InnerModeConvergenceError

::: gamfit.errors.IntegrationError

::: gamfit.errors.InvalidConfigurationError

::: gamfit.errors.InvalidInputError

::: gamfit.errors.InvalidSpecificationError

::: gamfit.errors.LayoutError

::: gamfit.errors.LinearSystemSolveError

::: gamfit.errors.MissingDependencyError

::: gamfit.errors.ModelOverparameterizedError

::: gamfit.errors.MonotoneRootError

::: gamfit.errors.ParameterConstraintError

::: gamfit.errors.PenaltySpectrumError

::: gamfit.errors.PerfectSeparationError

::: gamfit.errors.PirlsConvergenceError

::: gamfit.errors.PredictionError

::: gamfit.errors.RemlConvergenceError

::: gamfit.errors.SchemaMismatchError

## Manifolds

::: gamfit.geometry.CircleManifold

::: gamfit.geometry.EuclideanManifold

::: gamfit.geometry.GrassmannManifold

::: gamfit.geometry.ProductManifold

::: gamfit.geometry.SpdManifold

::: gamfit.geometry.SphereManifold

::: gamfit.geometry.StiefelManifold

::: gamfit.geometry.TorusManifold

## Topology selection

::: gamfit.topology.BasisSpec

::: gamfit.topology.ScoreKind

::: gamfit.topology.ScoreScale

::: gamfit.topology.SelectTopologyResult

::: gamfit.topology.TopologyAutoSelector

::: gamfit.topology.TopologyAutoSelectorRank

::: gamfit.topology.TopologyAutoSelectorResult

::: gamfit.topology.TopologyStack

::: gamfit.topology.select_topology

::: gamfit.topology.stack_topologies

## Plotting

`gamfit.plot` needs the optional matplotlib extra (`pip install 'gamfit[plot]'`);
the module imports without it and each function raises `ImportError` naming
the extra when matplotlib is missing.

::: gamfit.plot.model

::: gamfit.plot.trace

## Staged coordinates

::: gamfit.CtnStage1

## Compositional smooth specs

::: gamfit.basis.Smooth

::: gamfit.basis.SmoothSum

::: gamfit.smooth.Smooth

## Response geometry

::: gamfit.ResponseGeometryModel

::: gamfit.response_geometry.clr

::: gamfit.response_geometry.alr

::: gamfit.response_geometry.closure

::: gamfit.response_geometry.simplex_frechet_mean

::: gamfit.response_geometry.sphere_frechet_mean
