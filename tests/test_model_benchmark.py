import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from lbf.eval import model_benchmark


def test_model_comparison_reads_only_training_and_validation(tmp_path, monkeypatch):
    reads = []
    keys = [f"http://192.168.0.{i}/login" for i in range(60)]
    negatives = [f"site{i}.com/news" for i in range(60)]
    monkeypatch.setattr(model_benchmark, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(model_benchmark, "load_keys", lambda dataset: keys)
    def load_negatives(dataset, split):
        reads.append(split)
        assert split in ("train", "val")
        return negatives
    monkeypatch.setattr(model_benchmark, "load_negatives", load_negatives)
    config = dict(dataset="url", seed=0, training=dict(keys=40, negatives=40),
                  eval=dict(keys=10, negatives=10, thresholds=[0.5]),
                  timing=dict(n_queries=2, batch_queries=4, repeats=1),
                  variants={"gbdt": [dict(target_kb=10, n_estimators=2)],
                            "char_cnn": [], "char_gru": [], "tiny_transformer": []},
                  pruning=dict(target_kb=50, fractions=[0.5]), output="models.csv", prefix_output="prefix.csv")
    df = model_benchmark.run(config)
    assert reads == ["train", "val"]
    assert len(df) == 2 and set(df["format"]) == {"native", "compact"}
    assert np.isfinite(df["key_recall"]).all()
    assert set(p.name for p in tmp_path.iterdir()) == {"models.csv", "prefix.csv"}
