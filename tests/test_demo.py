"""The demo's query explanations must agree with the filters they explain."""

from functools import lru_cache

import pytest

pytest.importorskip("lightgbm")

from lbf.demo.explain import explain  # noqa: E402
from lbf.filters import REGISTRY  # noqa: E402
from lbf.models import GBDTModel  # noqa: E402
from tests.helpers import random_strings  # noqa: E402


@lru_cache(maxsize=None)
def data():
    keys = ["http://" + s + ".com/" + s[:4] for s in random_strings(1500, 1)]
    keys += [s.replace(".", "") for s in random_strings(1500, 9)]
    negs = [s.replace(".", "") for s in random_strings(6000, 2)]
    model = GBDTModel(n_estimators=12, num_leaves=15).fit(keys, negs[:2000])
    return keys, negs[2000:4000], negs[4000:], model


@pytest.mark.parametrize("variant", ["bloom", "lbf", "sandwiched", "plbf", "adabf", "clbf"])
@pytest.mark.parametrize("fpr", [0.01, 0.2])
def test_explanation_matches_the_filter(variant, fpr):
    keys, tune, test, model = data()
    config = {"fpr": fpr, "seed": 3}
    if variant != "bloom":
        config.update(model=model, model_format="q8" if variant == "clbf" else "compact")
    f = REGISTRY[variant]().build(keys, tune, config)
    for x in keys[:300] + test[:600]:
        e = explain(f, x)
        assert e.answer == f.contains(x), (variant, x, e)
        assert e.steps and e.answered_by
    assert all(explain(f, k).answer for k in keys[:300])  # no false negatives in the explanation either


def test_clbf_explanation_counts_trees():
    keys, tune, test, model = data()
    f = REGISTRY["clbf"]().build(keys, tune, {"fpr": 0.01, "model": model, "model_format": "q8", "lam": 0.9})
    for x in test[:200]:
        e = explain(f, x)
        assert e.trees is None or 0 <= e.trees <= f.depth


def test_app_runs_on_the_built_artifacts():
    """Smoke test: every tab renders without an exception (skipped until `python -m lbf.demo.build` ran)."""
    from pathlib import Path

    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parents[1]
    if not (root / "demo" / "artifacts" / "metadata.json").exists():
        pytest.skip("demo artifacts not built")
    app = AppTest.from_file(str(root / "demo" / "app.py"), default_timeout=120).run()
    assert not app.exception, app.exception
    assert len(app.tabs) == 5
    app.text_input[0].set_value("https://www.wikipedia.org").run()
    assert not app.exception, app.exception
    for value in (0.001, 0.05):
        app.select_slider[0].set_value(value).run()
        assert not app.exception, app.exception
