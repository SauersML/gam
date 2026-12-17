"""An engine exception crosses a process boundary: its class is importable (#773)."""

import pickle
from concurrent.futures import ProcessPoolExecutor

import pytest

pytest.importorskip("gamfit._rust")

from gamfit import errors

CLASSES = [
    getattr(errors, name)
    for name in errors.__all__
    if issubclass(getattr(errors, name), errors.GamfitError)
]


def _raise(cls):
    raise cls("payload")


@pytest.mark.parametrize("cls", CLASSES)
def test_a_class_and_its_instances_survive_pickling(cls):
    assert cls.__module__ == "gamfit._rust"
    assert pickle.loads(pickle.dumps(cls)) is cls
    restored = pickle.loads(pickle.dumps(cls("payload")))
    assert type(restored) is cls and restored.args == ("payload",)


def test_an_exception_raised_in_a_worker_process_reaches_the_caller():
    with ProcessPoolExecutor(max_workers=1) as pool:
        with pytest.raises(errors.ConvergenceError, match="payload"):
            pool.submit(_raise, errors.ConvergenceError).result(timeout=60)
