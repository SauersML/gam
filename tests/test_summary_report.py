"""The summary of a fit is one table from Rust: the same in Python, from a saved model and from
``gam summary``. Its numbers are checked against closed forms of the data.
"""

import re
import subprocess

import numpy as np
import pandas as pd
import pytest

import gamfit

COLUMNS = ["name", "edf", "ref_df", "chi_sq", "p_value", "lambdas"]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    x, z, noise = rng.uniform(0.0, 1.0, (3, 400))
    mean = 0.5 + 0.8 * x + np.sin(2.0 * np.pi * z)
    return {
        "x": x,
        "z": z,
        "noise": noise,
        "y": mean + rng.normal(0.0, 0.3, 400),
        "spread": mean + np.exp(2.0 * x - 1.0) * rng.standard_normal(400),
        "count": rng.poisson(np.exp(mean)).astype(float),
    }


@pytest.fixture(scope="module")
def model(data):
    return gamfit.fit(data, "y ~ x + s(z) + s(noise)")


def test_the_program_and_a_saved_model_give_the_same_report(model, tmp_path, gam_program):
    path = tmp_path / "model.gam"
    model.save(path)
    text = str(model.summary())
    program = subprocess.run([gam_program, "summary", str(path)], capture_output=True, text=True)
    assert program.returncode == 0, program.stderr
    assert program.stdout == text
    saved = gamfit.load(path).summary()
    assert str(saved) == text
    assert saved.convergence == model.summary().convergence
    for part in (
        "Family: Gaussian Identity",
        "Link function: identity",
        "Formula: y ~ x + s(z) + s(noise)",
        "n: 400",
        "Parametric coefficients:",
        "t value",
        "Approximate significance of smooth terms:",
        "Deviance explained: ",
        "Adjusted R-squared: ",
        "Scale estimate: ",
        "REML score: ",
        "Log-likelihood: ",
        "Conditional AIC: ",
        "Corrected AIC: ",
        "Convergence: certified",
    ):
        assert part in text, (part, text)


def test_the_page_of_a_fit_has_the_numbers_of_its_summary(data, tmp_path):
    """Its ``REML / LAML`` was once the criterion of the search, which cannot be compared between
    models, and not the one that the summary has under this name."""
    path = tmp_path / "report.html"
    for formula in ("y ~ s(z)", "y ~ x + noise + s(z)"):
        fit = gamfit.fit(data, formula)
        fit.report(str(path))
        cells = re.sub(r"<[^>]+>", "|", path.read_text().split("</style>")[-1])
        cells = re.sub(r"(\|\s*)+", "|", cells)

        def printed(label):
            found = re.search(re.escape(label) + r"\|(-?[0-9][0-9.eE+-]*)", cells)
            assert found is not None, f"{formula}: no row {label!r}"
            return float(found.group(1))

        summary = fit.summary()
        assert abs(summary.reml_score - summary.raw_reml_score) > 1e-2, formula
        for label, value in (
            ("Deviance", summary.deviance),
            ("REML / LAML", summary.reml_score),
            ("EDF (total)", summary.edf_total),
            ("Observations", 400.0),
        ):
            assert printed(label) == pytest.approx(value, rel=5e-4, abs=5e-4), (formula, label)


def test_the_program_writes_the_same_page(data, model, tmp_path, gam_program):
    rows, saved, page = (tmp_path / name for name in ("rows.csv", "model.gam", "page.html"))
    table = pd.DataFrame(data)
    table.to_csv(rows, index=False)
    model.save(saved)
    subprocess.run([gam_program, "report", str(saved), str(rows), str(page)], check=True)
    own = model.report(data=table)
    assert "&lt;in-memory&gt;" in own
    assert own.replace("&lt;in-memory&gt;", str(saved)) == page.read_text()
    # Without the rows the page still has what the fit recorded.
    for text in (own, model.report()):
        assert "Smoothing parameters" in text and model.summary().model_class in text


def test_a_gaussian_summary_follows_from_the_fitted_values(data, model):
    y, summary = data["y"], model.summary()
    rss = np.sum((y - np.asarray(model.predict(data))) ** 2)
    tss = np.sum((y - y.mean()) ** 2)
    assert summary.deviance == pytest.approx(rss, rel=1e-10)
    assert summary.null_deviance == pytest.approx(tss, rel=1e-10)
    assert summary.deviance_explained == pytest.approx(1.0 - rss / tss, rel=1e-10)
    assert summary.deviance_explained_unavailable is None
    residual = rss / (400.0 - summary.edf_total)
    assert summary.adjusted_r_squared == pytest.approx(1.0 - residual / (tss / 399.0), rel=1e-10)
    assert summary.parametric_statistic == "t"
    assert [row["name"] for row in summary.parametric_terms] == ["Intercept", "x"]

    covariance = summary.covariance
    assert covariance.dtype == np.float64
    assert covariance.shape == (len(summary.coefficients),) * 2
    np.testing.assert_array_equal(covariance, covariance.T)
    errors = [row["std_error"] for row in summary.coefficients]
    np.testing.assert_allclose(np.sqrt(np.diag(covariance)), errors, rtol=1e-12)
    assert ">covariance</th>" not in summary._repr_html_()


def test_a_fit_without_noise_says_why_it_has_no_criterion():
    """Its restricted likelihood has no bound. The number for it was once rounding (#2595)."""
    x = np.linspace(-1.0, 1.0, 80)
    fit = gamfit.fit({"x": x, "y": 0.5 + 1.25 * x}, "y ~ x")
    summary = fit.summary()
    assert summary.deviance == 0.0
    assert summary.raw_reml_score is None and summary.reml_score is None
    assert "no REML/LAML criterion" in summary.reml_score_unavailable
    np.testing.assert_allclose(fit.predict({"x": x}), 0.5 + 1.25 * x, atol=1e-12)


def test_the_certificate_can_be_checked_from_its_own_numbers(model):
    """A caller who wants a stricter limit once had to read the log (#2411)."""
    summary = model.summary()
    assert summary.convergence["certified"] is True
    assert summary.convergence["inner_status"]
    outer = summary.convergence["outer"]
    assert outer["kind"] in {"analytic_gradient", "asymptote_rail"}
    assert 0.0 <= outer["projected_gradient_norm"] <= outer["gradient_norm"] + 1e-12
    assert outer["projected_gradient_norm"] <= outer["stationarity_bound"]
    assert set(outer["lambdas_railed"]) <= set(range(len(summary.lambdas)))


def test_every_smooth_has_a_row_of_its_own(data, model):
    """The rows once held coefficients of the term before (#1360), and the row of a tensor product
    counted its coefficients once for each penalty (#1219)."""
    summary = model.summary()
    assert summary.smooth_terms_unavailable is None
    assert set(COLUMNS) <= set(summary.smooth_terms_frame().columns)
    rows = {row["name"]: row for row in summary.smooth_terms}
    assert set(rows) == {"s(z)", "s(noise)"}
    assert rows["s(z)"]["edf"] > 3.0 and rows["s(z)"]["p_value"] < 1e-6
    assert rows["s(noise)"]["edf"] < 3.0 and rows["s(noise)"]["p_value"] > 1e-3

    tensor = gamfit.fit(data, "y ~ te(x, z, k=[6, 6])").summary()
    (row,) = tensor.smooth_terms
    assert row["edf"] <= min(tensor.edf_total, 35.0) + 1e-6


def _uneven(seed):
    """24 rows on the left and 8 on the right (#4666)."""
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.uniform(0, 0.15, 24), rng.uniform(0.6, 1.0, 8)])
    return {"x": x, "y": 0.3 * x + 0.4 * np.sin(6 * x) + rng.normal(0, 0.25, 32)}


def test_a_smooth_names_the_knots_it_took_4666(tmp_path, gam_program):
    """The data choose between two placements."""
    grid, path, taken = {"x": np.linspace(0, 1, 7)}, tmp_path / "model.gam", set()
    for seed in range(6):
        rows = _uneven(seed)
        design = {}
        for asked in ("uniform", "quantile"):
            fit = gamfit.fit(rows, f"y ~ s(x, k=12, knot_placement={asked})")
            assert fit.summary().smooth_terms[0]["knot_placement"] == asked
            design[asked] = np.asarray(fit.design_matrix(grid).matrix)
        fit = gamfit.fit(rows, "y ~ s(x, k=12)")
        fit.save(path)
        for model in (fit, gamfit.load(path)):
            summary = model.summary()
            placement = summary.smooth_terms[0]["knot_placement"]
            assert f"\n  s(x, k=12): knot_placement={placement}\n" in summary.text
            own = np.asarray(model.design_matrix(grid).matrix)
            same = {name for name, other in design.items() if np.allclose(own, other)}
            assert same == {placement}, seed
        taken.add(placement)
        assert f"s(x, k=12): knot_placement={placement}" in fit.report()
    assert taken == {"uniform", "quantile"}
    printed = subprocess.run([gam_program, "summary", str(path)], capture_output=True, text=True)
    assert f"s(x, k=12): knot_placement={placement}\n" in printed.stdout, printed.stderr


def test_a_smooth_without_a_size_names_knots_that_can_be_asked_for_4666(data):
    """`k` is one more than its coefficients, which are centred."""
    fit = gamfit.fit(data, "y ~ s(z)")
    assert fit.summary().smooth_terms[0]["knot_placement"] == "uniform"
    (block,) = (block for block in fit.term_blocks if block.name == "s(z)")
    size = block.end - block.start + 1
    named = gamfit.fit(data, f"y ~ s(z, k={size}, knot_placement=uniform)")
    np.testing.assert_allclose(
        fit.design_matrix(data).matrix, named.design_matrix(data).matrix, atol=1e-9
    )


def test_a_smooth_of_the_noise_names_its_knots_4666(data):
    """It has no row in the table of the summary."""
    fit = gamfit.fit(
        data, "spread ~ s(z, k=8)", family="gaussian", noise_formula="s(x, k=7, knot_placement=uniform)"
    )
    summary = fit.summary()
    assert [row["name"] for row in summary.smooth_terms] == ["s(z, k=8)"]
    assert summary.smooth_terms[0]["knot_placement"] in {"uniform", "quantile"}
    named = [note for note in summary.notes if "knot_placement" in note]
    assert named == ["[noise] s(x, k=7, knot_placement=uniform): knot_placement=uniform"]


def test_a_factor_takes_no_row_out_of_the_table():
    """One without a smooth of its own once took all of them."""
    rng = np.random.default_rng(31)
    x, code = rng.uniform(0.0, 1.0, 500), np.arange(500) % 5
    y = np.sin(2.0 * np.pi * x) + 0.3 * rng.standard_normal(500)
    rows = {"x": x, "g": np.array([f"g{level}" for level in code]), "code": 1.0 * code, "y": y}

    def table(terms):
        summary = gamfit.fit(rows, f"y ~ {terms}").summary()
        return {row["name"]: row for row in summary.smooth_terms}

    # Beside `group(g)` the statistic of `s(x)` is another one: its test keeps the prior of a
    # random effect and projects a fixed factor out.
    drawn, expected = table("s(x) + group(g)"), table("s(x) + factor(g)")
    for rows_of in (drawn, expected):
        assert set(rows_of) == {"g", "s(x)"} and rows_of["s(x)"]["p_value"] < 1e-6
    for terms in ("factor(g) + s(x)", "g + s(x)", "factor(code) + s(x)"):
        found = table(terms)
        for name in ("s(x)",) if "code" in terms else ("s(x)", "g"):
            assert found[name].keys() == expected[name].keys(), terms
            for field, value in expected[name].items():
                assert found[name][field] == pytest.approx(value, rel=1e-8, abs=0.0), (terms, field)


@pytest.mark.parametrize("seed", [2, 10])
def test_a_smooth_has_no_more_degrees_of_freedom_than_its_model(seed):
    """For these two samples the model once had 1.0 and its only smooth 70.9 (#1356)."""
    rng = np.random.default_rng(seed)
    x, z = (rng.uniform(-1.0, 1.0, 300) for _ in range(2))
    truth = np.sin(2.0 * x) + np.cos(1.5 * z) + 0.5 * x * z
    rows = {"x": x, "z": z, "y": truth + rng.normal(0.0, 0.1, 300)}
    fit = gamfit.fit(rows, "y ~ tps(x, z)")
    summary = fit.summary()
    (row,) = summary.smooth_terms
    assert 5.0 < row["edf"] <= summary.edf_total + 1e-6
    error = np.asarray(fit.predict(rows)) - truth
    assert np.mean(error**2) < 0.1 * np.var(truth)


def test_a_fit_without_smooths_has_an_empty_table_and_no_search(data):
    summary = gamfit.fit(data, "y ~ linear(x, double_penalty=false)").summary()
    assert summary.smooth_terms == [] and summary.smooth_terms_unavailable is None
    frame = summary.smooth_terms_frame()
    assert list(frame.columns) == COLUMNS and len(frame) == 0
    # No equation was solved. A gradient of zero would claim that one was.
    assert summary.convergence["certified"] is True
    assert summary.convergence["outer"] is None
    assert summary.convergence["outer_iterations"] == 0


def test_the_null_deviance_of_counts_is_that_of_their_mean(data):
    y = data["count"]
    counts = gamfit.fit(data, "count ~ s(z)", family="poisson")
    summary = counts.summary()
    positive = y[y > 0]
    null_deviance = 2.0 * np.sum(positive * np.log(positive / y.mean()))
    assert summary.null_deviance == pytest.approx(null_deviance, rel=1e-9)
    explained = 1.0 - summary.deviance / null_deviance
    assert 0.0 < explained < 1.0
    assert summary.deviance_explained == pytest.approx(explained, rel=1e-12)
    # The dispersion is known, so there is no residual variance and no t value.
    assert summary.adjusted_r_squared is None
    assert summary.parametric_statistic == "z"
    (row,) = summary.smooth_terms
    assert row["chi_sq"] > 0.0 and row["p_value"] < 1e-6
    assert "Score" in str(summary)

    as_numbers = gamfit.fit(data, "count ~ s(z)", family="gaussian")
    with pytest.raises(ValueError, match="different response families"):
        gamfit.compare_models([counts, as_numbers])


def test_fits_to_other_rows_are_not_compared(data, model):
    fewer = gamfit.fit({name: values[:300] for name, values in data.items()}, "y ~ x + s(z)")
    with pytest.raises(ValueError, match="different data"):
        gamfit.compare_models([model, fewer])


def test_a_location_scale_fit_has_a_table_and_no_aic(data):
    fit = gamfit.fit(data, "spread ~ s(z) + s(noise)", family="gaussian", noise_formula="s(x)")
    summary = fit.summary()
    assert repr(fit).startswith("Model(")
    assert summary.smooth_terms_unavailable is None
    rows = {row["name"]: row for row in summary.smooth_terms}
    assert {"s(z)", "s(noise)"} <= set(rows)
    assert rows["s(z)"]["p_value"] < 1e-6 < rows["s(noise)"]["p_value"] <= 1.0
    # The other criteria must not take its place (#2670).
    assert summary.aic_corrected is None
    with pytest.raises(ValueError, match=re.escape(summary.aic_corrected_unavailable)):
        gamfit.compare_models([fit])
