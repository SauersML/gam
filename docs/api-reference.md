# API reference

Generated from docstrings and type hints in the `gamfit` source. See the
topical guides for narrative explanations.

## Namespace layout

`import gamfit` exposes only the fit / load entry points and the fitted-model
classes (`gamfit.__all__`):

`fit`, `load`, `loads`, `validate_formula`,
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
| `gamfit.smooth` | smooth terms and their bases (`BSpline`, `Duchon`, ...), and `LatentCoord` |
| `gamfit.penalties` | analytic latent-coordinate penalties |
| `gamfit.reml` | array-level Gaussian / GLM REML and ridge primitives |
| `gamfit.topology` | topology selection and stacking |
| `gamfit.manifolds` | Riemannian manifolds: exponential and logarithm maps, metrics, distances |
| `gamfit.inference` | one precision shared by several fits |
| `gamfit.response_geometry` | log-ratios, means and the curvature of responses on a manifold |
| `gamfit.cuda` | CUDA runtime diagnostics |
| `gamfit.sklearn` | scikit-learn integration (optional extra) |

## Entry points

::: gamfit.fit

::: gamfit.load

::: gamfit.loads

::: gamfit.competing_risks_cif

::: gamfit.compare_models

::: gamfit.inference.cross_fit_shared_precision_groups

::: gamfit.validate_formula

::: gamfit.build_info

::: gamfit.cuda.cuda_diagnostics

::: gamfit.cuda.cuda_subprocess_env

## Fitted model

::: gamfit.Model
    options:
      filters:
        - "!^_"
        - "^__init__$"
        - "^__repr__$"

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

## Ridge primitives

::: gamfit.reml.gaussian_weighted_ridge

::: gamfit.reml.gaussian_weighted_ridge_batch

## Gaussian REML primitives

::: gamfit.reml.gaussian_reml_fit

::: gamfit.reml.gaussian_reml_fit_batched

::: gamfit.reml.gaussian_reml_fit_blocks

::: gamfit.reml.gaussian_reml_fit_blocks_orthogonal

::: gamfit.reml.gaussian_reml_fit_constrained

::: gamfit.reml.gaussian_reml_optimize_latent

## Smooth term builders

::: gamfit.smooth.Smooth

::: gamfit.smooth.BSpline

::: gamfit.smooth.TensorBSpline

::: gamfit.smooth.Duchon

::: gamfit.smooth.Matern

::: gamfit.smooth.Sphere

::: gamfit.smooth.MeasureJet

::: gamfit.smooth.Pca

::: gamfit.smooth.LatentCoord

::: gamfit.results.TermBlock

## Penalties and latent-coordinate tools

::: gamfit.penalties
    options:
      show_root_heading: false

## Manifolds

::: gamfit.manifolds
    options:
      show_root_heading: false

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

::: gamfit.errors.ColumnNotFoundError

::: gamfit.errors.SchemaMismatchError

## Topology selection

::: gamfit.topology.TopologySelection

::: gamfit.topology.RankedTopology

::: gamfit.topology.TopologyCandidateFailure

::: gamfit.topology.TopologySelectionError

::: gamfit.topology.TopologyStack

::: gamfit.topology.select_topology

::: gamfit.topology.stack_topologies

## Staged coordinates

::: gamfit.CtnStage1

## Response geometry

::: gamfit.ResponseGeometryModel

::: gamfit.response_geometry.clr

::: gamfit.response_geometry.estimate_curvature

::: gamfit.response_geometry.CurvatureEstimate

::: gamfit.response_geometry.simplex_frechet_mean

::: gamfit.response_geometry.sphere_frechet_mean
