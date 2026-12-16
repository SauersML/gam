# Examples

Each script simulates its data, fits a model, checks it and predicts. Run one
with:

```bash
pip install "gamfit[pandas]"
python examples/gaussian.py
```

| Script | Model |
| --- | --- |
| [`gaussian.py`](gaussian.py) | Continuous response with smooths and groups |
| [`student_t.py`](student_t.py) | Continuous response with outliers |
| [`expectile.py`](expectile.py) | The tails of a distribution |
| [`binomial.py`](binomial.py) | Yes or no |
| [`multinomial.py`](multinomial.py) | Three or more classes |
| [`counts.py`](counts.py) | Counts with an exposure |
| [`positive.py`](positive.py) | Positive responses, with and without zeros |
| [`proportions.py`](proportions.py) | Proportions |
| [`location_scale.py`](location_scale.py) | Noise that varies |
| [`transformation_normal.py`](transformation_normal.py) | The whole conditional distribution |
| [`marginal_slope.py`](marginal_slope.py) | A risk score whose effect varies |
| [`survival.py`](survival.py) | Time to event |
| [`competing_risks.py`](competing_risks.py) | Several causes that compete |
| [`event_history.py`](event_history.py) | Repeated and terminal events |
| [`response_geometry.py`](response_geometry.py) | Compositions |
| [`smooths.py`](smooths.py) | One example of each main smooth |

The other files here cover lower-level parts of the library: latent coordinates,
custom penalties, streaming bases and GPU timing. Some of them do not run at the
moment.
