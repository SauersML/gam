"""End-to-end Python reachability of the landed inference instruments.

Covers the instruments exposed through the ``gamfit`` Python API:

* #1013 functorial layer transport (``layer_transport_fit`` /
  ``layer_transport_ladder``),
* #984 anytime-valid structure discovery (``atom_birth_gate`` /
  ``e_bh_dictionary_certificate`` / ``split_likelihood_log_e`` /
  ``log_e_from_p_value``),
* #1109 KL-optimal steering-probe design (``plan_probe_for_contested_claim`` /
  ``select_probe_by_expected_evidence`` / ``expected_resolution_budget``).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

gamfit = pytest.importorskip("gamfit")
pytest.importorskip("gamfit._rust")


def test_shape_controlled_census_replays_the_exact_full_pipeline() -> None:
    rows = np.arange(64, dtype=np.float64)
    activations = np.column_stack(
        [
            1.0e6 + rows,
            -2.0e6 + np.sin(rows),
            (rows % 7.0) - 3.0,
            np.cos(0.25 * rows),
        ]
    )
    pristine = activations.copy()
    calls: list[tuple[np.ndarray, int]] = []

    def pipeline(matrix: np.ndarray, seed: int) -> dict[str, float | int]:
        snapshot = matrix.copy()
        calls.append((snapshot, seed))
        # A real training pipeline is allowed to mutate its working matrix. The
        # runner must isolate that mutation from both later controls.
        matrix.fill(np.nan)
        return {"seed": seed, "checksum": float(snapshot.sum())}

    result = gamfit.sae.run_shape_controlled_census(
        activations,
        pipeline,
        control_seed=2262,
        pipeline_seed=17,
    )
    assert isinstance(result, gamfit.sae.ShapeControlledCensus)
    assert len(calls) == 3
    assert [seed for _, seed in calls] == [17, 17, 17]
    np.testing.assert_array_equal(calls[0][0], pristine)
    np.testing.assert_array_equal(activations, pristine)

    expected_shuffle = gamfit.sae.shape_matched_control(
        pristine,
        "per_dimension_shuffle",
        seed=result.control_seed,
    )
    expected_hadamard = gamfit.sae.shape_matched_control(
        pristine,
        "covariance_exact_hadamard",
        seed=result.control_seed,
    )
    np.testing.assert_array_equal(calls[1][0], expected_shuffle)
    np.testing.assert_array_equal(calls[2][0], expected_hadamard)
    assert result.observed["checksum"] == pytest.approx(float(pristine.sum()))
    assert result.per_dimension_shuffle["checksum"] == pytest.approx(
        float(expected_shuffle.sum())
    )
    assert result.covariance_exact_hadamard["checksum"] == pytest.approx(
        float(expected_hadamard.sum())
    )


def test_shape_controlled_census_rejects_ambiguous_seeds_and_bad_data() -> None:
    def pipeline(matrix: np.ndarray, seed: int) -> tuple[tuple[int, ...], int]:
        return matrix.shape, seed

    with pytest.raises(TypeError, match="control_seed"):
        gamfit.sae.run_shape_controlled_census(
            np.ones((4, 2)), pipeline, control_seed=True
        )
    with pytest.raises(ValueError, match="pipeline_seed"):
        gamfit.sae.run_shape_controlled_census(
            np.ones((4, 2)), pipeline, pipeline_seed=-1
        )
    accepted = gamfit.sae.run_shape_controlled_census(
        np.ones((4, 2)),
        pipeline,
        control_seed=np.uint64(17),
        pipeline_seed=np.int64(23),
    )
    assert accepted.pipeline_seed == 23
    with pytest.raises(ValueError, match="finite"):
        gamfit.sae.run_shape_controlled_census(
            np.array([[1.0, np.nan], [2.0, 3.0]]), pipeline
        )
    with pytest.raises(TypeError, match="complex dtype"):
        gamfit.sae.run_shape_controlled_census(
            np.ones((4, 2), dtype=np.complex64) * (1.0 + 2.0j), pipeline
        )
    with pytest.raises(TypeError, match="complex dtype"):
        gamfit.sae.run_shape_controlled_census(
            [[1.0 + 2.0j, 3.0], [4.0, 5.0]], pipeline
        )


def test_float32_shape_controls_preserve_dtype_seed_marginals_and_covariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gamfit._shape_census as shape_census

    rows = np.arange(16_384, dtype=np.float32)
    phase = np.float32(2.0 * np.pi) * rows / np.float32(rows.size)
    activations = np.column_stack(
        [
            np.float32(10_000.0) + np.float32(2.0) * np.cos(phase),
            np.float32(-20_000.0)
            + np.float32(0.8) * np.cos(phase)
            + np.float32(1.2) * np.sin(phase),
            np.float32(5_000.0)
            - np.float32(0.6) * np.cos(phase)
            + np.float32(0.3) * np.sin(phase),
        ]
    ).astype(np.float32, copy=False)

    def forbid_float64_control(*args, **kwargs):
        raise AssertionError(
            "float32 census dispatched through the float64 native control"
        )

    monkeypatch.setattr(shape_census, "shape_matched_control", forbid_float64_control)
    calls: list[tuple[np.ndarray, int]] = []

    def pipeline(
        matrix: np.ndarray, seed: int
    ) -> tuple[np.dtype, tuple[int, ...], int]:
        assert matrix.dtype == np.float32
        assert matrix.nbytes == matrix.size * np.dtype(np.float32).itemsize
        calls.append((matrix.copy(), seed))
        return matrix.dtype, matrix.shape, seed

    result = gamfit.sae.run_shape_controlled_census(
        activations,
        pipeline,
        control_seed=2262,
        pipeline_seed=17,
    )
    assert len(calls) == 3
    assert [seed for _, seed in calls] == [17, 17, 17]
    assert all(matrix.dtype == np.float32 for matrix, _ in calls)

    shuffle = gamfit.sae.shape_matched_control_f32(
        activations,
        "per_dimension_shuffle",
        seed=result.control_seed,
    )
    repeated_shuffle = gamfit.sae.shape_matched_control_f32(
        activations,
        "per_dimension_shuffle",
        seed=result.control_seed,
    )
    assert shuffle.dtype == np.float32
    np.testing.assert_array_equal(shuffle, repeated_shuffle)
    np.testing.assert_array_equal(calls[1][0], shuffle)
    for col in range(activations.shape[1]):
        np.testing.assert_array_equal(
            np.sort(shuffle[:, col]), np.sort(activations[:, col])
        )

    hadamard = gamfit.sae.shape_matched_control_f32(
        activations,
        "covariance_exact_hadamard",
        seed=result.control_seed,
    )
    repeated_hadamard = gamfit.sae.shape_matched_control_f32(
        activations,
        "covariance_exact_hadamard",
        seed=result.control_seed,
    )
    assert hadamard.dtype == np.float32
    np.testing.assert_array_equal(hadamard, repeated_hadamard)
    np.testing.assert_array_equal(calls[2][0], hadamard)
    np.testing.assert_allclose(
        hadamard.astype(np.float64).mean(axis=0),
        activations.astype(np.float64).mean(axis=0),
        rtol=2.0e-6,
        atol=2.0e-3,
    )
    target_covariance = np.cov(activations.astype(np.float64), rowvar=False, bias=True)
    realized_covariance = np.cov(hadamard.astype(np.float64), rowvar=False, bias=True)
    scales = np.sqrt(np.diag(target_covariance))
    tolerance = 5.0e-3 * np.maximum(np.outer(scales, scales), 1.0e-8)
    np.testing.assert_array_less(
        np.abs(realized_covariance - target_covariance), tolerance
    )


def test_native_contiguous_source_is_shared_but_callbacks_are_private(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gamfit._shape_census as shape_census

    original = np.arange(96, dtype=np.float32).reshape(32, 3)
    native_sources: list[np.ndarray] = []
    callback_matrices: list[np.ndarray] = []

    def recording_control(source: np.ndarray, kind: str, *, seed: int) -> np.ndarray:
        del kind, seed
        native_sources.append(source)
        assert source.flags.c_contiguous
        assert not source.flags.writeable
        return source.copy(order="C")

    monkeypatch.setattr(shape_census, "shape_matched_control_f32", recording_control)

    def pipeline(matrix: np.ndarray, seed: int) -> int:
        assert seed == 11
        assert matrix.flags.c_contiguous
        assert matrix.flags.writeable
        assert not np.shares_memory(matrix, original)
        callback_matrices.append(matrix)
        return matrix.shape[0]

    gamfit.sae.run_shape_controlled_census(original, pipeline)
    assert original.flags.writeable
    assert len(native_sources) == 2
    assert all(np.shares_memory(source, original) for source in native_sources)
    assert len(callback_matrices) == 3
    assert all(
        not np.shares_memory(left, right)
        for index, left in enumerate(callback_matrices)
        for right in callback_matrices[index + 1 :]
    )


def test_shape_controlled_census_converts_non_native_dtype_once_to_float64(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gamfit._shape_census as shape_census

    def forbid_float32_control(*args, **kwargs):
        raise AssertionError(
            "non-float32 census dispatched through the float32 native control"
        )

    monkeypatch.setattr(
        shape_census, "shape_matched_control_f32", forbid_float32_control
    )
    source = np.arange(96, dtype=np.int16).reshape(32, 3)

    class CountingArrayLike:
        dtype = source.dtype

        def __init__(self) -> None:
            self.conversions = 0

        def __array__(self, dtype=None, copy=None):
            self.conversions += 1
            assert np.dtype(dtype) == np.dtype(np.float64)
            return source.astype(dtype, copy=True)

    counted_source = CountingArrayLike()
    seen_dtypes: list[np.dtype] = []

    def pipeline(matrix: np.ndarray, seed: int) -> int:
        seen_dtypes.append(matrix.dtype)
        return seed

    gamfit.sae.run_shape_controlled_census(counted_source, pipeline)
    assert counted_source.conversions == 1
    assert seen_dtypes == [np.dtype(np.float64)] * 3


def test_label_shuffle_margin_null_rebuilds_every_draw_and_is_exactly_reproducible():
    data = np.arange(48, dtype=np.float32).reshape(12, 4)
    labels = np.repeat(np.arange(4), 3)
    seen_labels: list[np.ndarray] = []

    def pipeline(
        matrix: np.ndarray, draw_labels: np.ndarray, seed: int
    ) -> dict[str, float]:
        assert seed == 29
        assert not matrix.flags.writeable
        assert draw_labels.flags.writeable
        seen_labels.append(draw_labels.copy())
        class_means = np.asarray(
            [matrix[draw_labels == label, 0].mean() for label in np.unique(draw_labels)]
        )
        return {"circular_margin": float(np.var(np.diff(class_means)))}

    first = gamfit.sae.run_label_shuffle_margin_null(
        data,
        labels,
        pipeline,
        n_draws=17,
        shuffle_seed=41,
        pipeline_seed=29,
    )
    first_labels = [value.copy() for value in seen_labels]
    seen_labels.clear()
    second = gamfit.sae.run_label_shuffle_margin_null(
        data,
        labels,
        pipeline,
        n_draws=17,
        shuffle_seed=41,
        pipeline_seed=29,
    )

    assert len(first_labels) == 18
    np.testing.assert_array_equal(first_labels[0], labels)
    for shuffled in first_labels[1:]:
        np.testing.assert_array_equal(np.sort(shuffled), np.sort(labels))
    np.testing.assert_array_equal(first.null_margins, second.null_margins)
    assert first.observed_margin == second.observed_margin
    assert first.exceedance_count == int(
        np.count_nonzero(first.null_margins >= first.observed_margin)
    )
    assert first.p_value == (1 + first.exceedance_count) / 18
    assert not first.null_margins.flags.writeable
    assert data.flags.writeable
    np.testing.assert_array_equal(labels, np.repeat(np.arange(4), 3))


def test_label_shuffle_margin_null_rejects_uncalibrated_contracts():
    data = np.arange(16, dtype=np.float64).reshape(8, 2)
    labels = np.repeat([0, 1], 4)
    with pytest.raises(ValueError, match="n_draws must be positive"):
        gamfit.sae.run_label_shuffle_margin_null(data, labels, lambda *_: {}, n_draws=0)
    with pytest.raises(ValueError, match="at least two distinct labels"):
        gamfit.sae.run_label_shuffle_margin_null(
            data, np.zeros(8), lambda *_: {"circular_margin": 0.0}
        )
    with pytest.raises(TypeError, match="circular_margin"):
        gamfit.sae.run_label_shuffle_margin_null(data, labels, lambda *_: {}, n_draws=1)


def test_layer_transport_fit_reaches_python():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0.0, 2.0 * math.pi, size=200))
    # Identity-ish circle->circle map plus small wiggle: degree 1, low defect.
    # The pairs are noiseless, so they are declared deterministic.
    s = (t + 0.05 * np.sin(t)) % (2.0 * math.pi)
    report = gamfit.sae.layer_transport_fit(
        t, s, "circle", "circle", pairs="deterministic"
    )
    assert report["degree"] == 1
    assert report["topology_preserved"] is True
    assert report["isometry_defect"] >= 0.0
    assert report["isometry_defect_se"] >= 0.0


def test_fit_transport_object_inverts_and_composes():
    # The live, invertible transport object (vs the summary dict). Its invert
    # is what lets a caller form g_B o g_A^-1 from two fitted transports.
    #
    # The warps are derivative-bounded strictly-monotone maps so the span-exact
    # monotonicity certificate accepts them everywhere on [0, 1] (a t^1.5 warp
    # has h'(0)=0 at the left endpoint and the whole-domain certificate would,
    # correctly, refuse to invert it).
    frm = np.linspace(0.0, 1.0, 64)
    # g_A(t) = t + 0.25*sin(2*pi*t)/(2*pi): h' = 1 + 0.25*cos(2*pi*t) in
    # [0.75, 1.25], strictly increasing.
    a_warp = frm + 0.25 * np.sin(2.0 * math.pi * frm) / (2.0 * math.pi)
    g_a = gamfit.sae.fit_transport(
        frm, a_warp, "interval", "interval", pairs="deterministic"
    )
    assert g_a.topology_preserved is True
    assert g_a.isometry_defect >= 0.0
    assert set(g_a.report().keys()) >= {
        "degree",
        "topology_preserved",
        "isometry_defect",
    }

    # eval / invert round-trip.
    probe = np.array([0.2, 0.5, 0.8])
    assert np.allclose(g_a.invert(g_a.eval(probe)), probe, atol=1e-6)

    # phi = g_B o g_A^-1 from two fitted transports. With no closed form for the
    # inverse of g_A, assert the composition is internally consistent: applying
    # g_A^-1 then evaluating g_B reproduces g_B at the true pre-image, and the
    # composed map is strictly monotone (an honest g_B o g_A^-1).
    # g_B(t) = t - 0.25*sin(2*pi*t)/(2*pi): h' = 1 - 0.25*cos(2*pi*t) in
    # [0.75, 1.25], strictly increasing.
    b_warp = frm - 0.25 * np.sin(2.0 * math.pi * frm) / (2.0 * math.pi)
    g_b = gamfit.sae.fit_transport(
        frm, b_warp, "interval", "interval", pairs="deterministic"
    )
    # Targets in g_A's image; recover the pre-image and compose.
    t_true = np.array([0.2, 0.5, 0.8])
    y = g_a.eval(t_true)
    t_pre = g_a.invert(y)
    assert np.allclose(t_pre, t_true, atol=1e-6)
    phi = g_b.eval(g_a.invert(y))
    # phi(y) == g_B(g_A^-1(y)) == g_B(t_true), the composition law.
    assert np.allclose(phi, g_b.eval(t_true), atol=1e-6)
    # And the composed map is monotone increasing across the probe.
    assert np.all(np.diff(phi) > 0.0)


def test_fit_transport_invert_rejects_non_finite_targets():
    # The #1361 finiteness guard, exercised through the Python API: a non-finite
    # inverse target must raise ValueError rather than silently returning a
    # boundary coordinate.
    frm = np.linspace(0.0, 1.0, 64)
    # Noiseless pairs are declared deterministic: the transport is the exact
    # minimum-curvature interpolant, so no dispersion needs to be identified.
    target = 0.5 * frm + 0.01 * np.sin(2.0 * math.pi * frm)
    g = gamfit.sae.fit_transport(
        frm, target, "interval", "interval", pairs="deterministic"
    )
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            g.invert(np.array([bad]))


def test_fit_transport_invert_rejects_folded_map():
    # A non-topology-preserving (folded) fit must refuse to invert. The target
    # is non-monotone in the source coordinate, so the fitted map folds and the
    # span-exact monotonicity certificate rejects the inverse.
    frm = np.linspace(0.0, 1.0, 200)
    # A clear fold: rises then falls (a non-monotone, fold-bearing map).
    target = np.sin(2.0 * math.pi * frm)
    lo, hi = float(target.min()), float(target.max())
    g = gamfit.sae.fit_transport(
        frm, target, "interval", "interval", pairs="deterministic"
    )
    assert g.topology_preserved is False
    with pytest.raises(ValueError):
        g.invert(np.array([0.5 * (lo + hi)]))


def test_fit_transport_degree_minus_one_circle_round_trips():
    # A degree -1 (orientation-reversing) circle cover must invert correctly
    # through the Python API.
    t = np.linspace(0.0, 2.0 * math.pi, 256, endpoint=False)
    s = (-t + 0.4 + 0.15 * np.sin(t)) % (2.0 * math.pi)
    g = gamfit.sae.fit_transport(t, s, "circle", "circle", pairs="deterministic")
    assert g.degree == -1
    assert g.topology_preserved is True
    probe = (np.arange(7) + 0.5) * (2.0 * math.pi / 7.0)
    back = g.invert(g.eval(probe))
    # Compare modulo 2π.
    d = np.abs((back - probe + math.pi) % (2.0 * math.pi) - math.pi)
    assert np.all(d < 1e-4)


def test_structure_discovery_gate_and_certificate():
    # split-LR log e-value is just the likelihood gap.
    assert gamfit.sae.split_likelihood_log_e(-8.0, -10.0) == pytest.approx(2.0)

    # Gate certifies once the running e-process supremum crosses 1/alpha.
    gate = gamfit.sae.atom_birth_gate(0.05)
    assert gate.certified() is False
    gate.absorb_shard(-8.0, -10.0)  # log e = 2.0
    gate.absorb_shard(-8.0, -10.0)  # cumulative 4.0 > log(1/0.05)
    assert gate.certified() is True
    verdict = gate.verdict()
    assert verdict["verdict"] == "certified"
    assert verdict["log_e"] == pytest.approx(4.0)

    # e-BH dictionary certificate confirms the overwhelming claim only.
    confirmed = gamfit.sae.e_bh_dictionary_certificate([25.0, 0.01, -0.2, 0.0], 0.05)
    assert confirmed == [0]

    # p->e calibration is the conservative 1/p lower bound family.
    assert gamfit.sae.log_e_from_p_value(0.04) == pytest.approx(math.log(2.5))


def test_kl_optimal_probe_design_reaches_python():
    # Row-aligned candidate probes. Candidate 0 has a large raw delta, but both
    # hypotheses predict the same response, so it teaches the e-process nothing.
    # Candidate 1 has a smaller raw delta but separates the hypotheses along the
    # high-Fisher axis, so it is the design-optimal probe.
    delta = np.array([[10.0, 0.0], [0.0, 1.0]])
    predicted_null = np.array([[4.0, 4.0], [0.0, 0.0]])
    predicted_alt = np.array([[4.0, 4.0], [1.0, 0.2]])
    fisher = np.array([[2.0, 0.0], [0.0, 0.5]])

    selected = gamfit.sae.select_probe_by_expected_evidence(
        delta, predicted_null, predicted_alt, fisher
    )
    assert selected is not None
    assert selected["probe"] == 1
    assert selected["expected_log_growth"] == pytest.approx(1.01)
    assert selected["delta"] == [0.0, 1.0]

    assert gamfit.sae.expected_resolution_budget(0.05, 1.01) == pytest.approx(
        -math.log(0.05) / 1.01
    )

    from_zero = gamfit.sae.plan_probe_for_contested_claim(
        delta, predicted_null, predicted_alt, fisher, 0.05
    )
    assert from_zero is not None
    assert from_zero["probe"] == 1
    assert from_zero["budget_from_scratch"] == pytest.approx(-math.log(0.05) / 1.01)
    assert from_zero["budget_remaining"] == pytest.approx(
        from_zero["budget_from_scratch"]
    )

    halfway = gamfit.sae.plan_probe_for_contested_claim(
        delta, predicted_null, predicted_alt, fisher, 0.05, current_log_e=1.5
    )
    assert halfway is not None
    assert halfway["budget_remaining"] == pytest.approx((-math.log(0.05) - 1.5) / 1.01)
    assert halfway["budget_remaining"] < from_zero["budget_remaining"]

    blind = gamfit.sae.plan_probe_for_contested_claim(
        delta[:1], predicted_null[:1], predicted_alt[:1], fisher, 0.05
    )
    assert blind is None

    # A malformed level is a ValueError, not the None that means "steering
    # cannot distinguish the hypotheses".
    with pytest.raises(ValueError):
        gamfit.sae.plan_probe_for_contested_claim(
            delta, predicted_null, predicted_alt, fisher, 1.5
        )
    with pytest.raises(ValueError):
        gamfit.sae.plan_probe_for_contested_claim(
            delta, predicted_null, predicted_alt, fisher, 0.05, current_log_e=math.nan
        )
    with pytest.raises(ValueError):
        gamfit.sae.expected_resolution_budget(0.0, 1.01)
    assert gamfit.sae.expected_resolution_budget(0.05, 0.0) is None


def test_glm_full_conformal_reaches_python_with_the_route_engine() -> None:
    # #942: the public instrument is the certified engine of the predict route.
    rng = np.random.default_rng(7)
    out = gamfit.inference.glm_full_conformal(
        x, y, np.eye(2), np.array([1.0, 0.6]), "bernoulli", 0.2
    )
    assert out["alpha"] == 0.2
    assert out["set_kind"] == "conservative_enclosure"
    pieces = [tuple(piece) for piece in out["intervals"]]
    for lo, hi in pieces:
        # Bernoulli pieces are integer runs inside the support {0, 1}.
        assert 0.0 <= lo <= hi <= 1.0
        assert lo in (0.0, 1.0) and hi in (0.0, 1.0)
    assert pieces == sorted(pieces)

    counts = rng.poisson(3.0, size=n).astype(float)
    with pytest.raises(ValueError, match="theta"):
        gamfit.inference.glm_full_conformal(
            x, counts, np.eye(2), np.array([1.0, 0.0]), "negative_binomial", 0.2
        )
    with pytest.raises(ValueError, match="theta"):
        gamfit.inference.glm_full_conformal(
            x, counts, np.eye(2), np.array([1.0, 0.0]), "poisson", 0.2, theta=2.0
        )


