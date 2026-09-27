import pandas as pd
import pytest

from lbf.data.store import write_dataset
from tests.helpers import random_strings


@pytest.fixture
def tiny_dataset(tmp_path, monkeypatch):
    """A small processed dataset written through the real writer, in a temp data dir."""
    monkeypatch.setenv("LBF_DATA_DIR", str(tmp_path / "data"))
    keys = random_strings(2000, 1, prefix="k:")
    negs = random_strings(3000, 2, prefix="n:")
    shift = random_strings(500, 3, prefix="s:")
    write_dataset(
        "tiny",
        pd.DataFrame({"key": keys}),
        {
            "train": pd.DataFrame({"key": negs[:1800]}),
            "val": pd.DataFrame({"key": negs[1800:2400]}),
            "test": pd.DataFrame({"key": negs[2400:]}),
        },
        {"other_source": pd.DataFrame({"key": shift})},
        params={"seed": 0},
        stats={},
    )
    return "tiny"
