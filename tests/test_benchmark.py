import pandas as pd
import pytest

from lbf.eval import benchmark
from lbf.eval.benchmark import ROW_FIELDS, FalseNegativeError, expand_grid, run_config
from lbf.filters import REGISTRY, BloomFilter


def _cfg(tmp_path, **extra):
    return {
        "name": "t",
        "dataset": "synthetic",
        "synthetic": {"n_keys": 3000, "n_negatives": 30000},
        "variant": "bloom",
        "params": {},
        "grid": {"fpr": [0.01, 0.1]},
        "seeds": [0, 1],
        "eval": {"split": "val"},
        "timing": {"n_queries": 500, "repeats": 1},
        "output": str(tmp_path / "out.csv"),
        **extra,
    }


def test_expand_grid():
    assert expand_grid({}) == [{}]
    assert expand_grid({"a": [1, 2], "b": ["x"]}) == [{"a": 1, "b": "x"}, {"a": 2, "b": "x"}]


def test_runner_writes_one_row_per_point_seed_and_eval_set(tmp_path):
    df = run_config(_cfg(tmp_path))
    on_disk = pd.read_csv(tmp_path / "out.csv")
    assert list(on_disk.columns) == ROW_FIELDS
    assert len(df) == len(on_disk) == 2 * 2 * 1
    assert (df["false_negatives"] == 0).all()
    for target, group in df.groupby("target_fpr"):
        assert group["fpr"].mean() == pytest.approx(target, rel=0.35)
        assert (group["memory_bytes"] > 0).all()
    assert (df["mean_reject_ns"] > 0).all() and (df["batch_query_ns"] > 0).all()


def test_runner_appends_and_checks_header(tmp_path):
    run_config(_cfg(tmp_path))
    run_config(_cfg(tmp_path))
    assert len(pd.read_csv(tmp_path / "out.csv")) == 8
    (tmp_path / "out.csv").write_text("other,header\n")
    with pytest.raises(ValueError, match="header"):
        run_config(_cfg(tmp_path))


def test_runner_refuses_a_filter_with_false_negatives(tmp_path, monkeypatch):
    class Leaky(BloomFilter):
        name = "leaky"

        def contains_batch(self, xs):
            out = super().contains_batch(xs)
            out[0] = False
            return out

    monkeypatch.setitem(REGISTRY, "leaky", Leaky)
    with pytest.raises(FalseNegativeError):
        run_config(_cfg(tmp_path, variant="leaky"))


def test_test_split_evaluation_opens_the_guard_and_logs_it(tiny_dataset, tmp_path, monkeypatch):
    log = tmp_path / "access.log"
    monkeypatch.setenv("LBF_ACCESS_LOG", str(log))
    cfg = _cfg(tmp_path, dataset=tiny_dataset, eval={"split": "test", "shifted": "all"}, seeds=[0])
    df = run_config(cfg)
    assert sorted(df["eval_set"].unique()) == ["shift:other_source", "test"]
    assert (df["false_negatives"] == 0).all() and df["n_keys"].iloc[0] == 2000
    assert "benchmark t: split=test" in log.read_text()


def test_val_split_evaluation_does_not_touch_the_guard(tiny_dataset, tmp_path, monkeypatch):
    log = tmp_path / "access.log"
    monkeypatch.setenv("LBF_ACCESS_LOG", str(log))
    run_config(_cfg(tmp_path, dataset=tiny_dataset, seeds=[0]))
    assert not log.exists()


def test_learned_variants_run_end_to_end_with_caches(tiny_dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("LBF_ACCESS_LOG", str(tmp_path / "access.log"))
    cfg = _cfg(tmp_path, dataset=tiny_dataset, seeds=[0, 1], grid={"fpr": [0.02]},
               model={"family": "hash_stub", "seed": 3}, timing={"n_queries": 200, "repeats": 1, "seeds": [0]},
               runs=[{"variant": "bloom"}, {"variant": "lbf"}, {"variant": "sandwiched"},
                     {"variant": "plbf", "params": {"segments": 50, "regions": 4}}, {"variant": "adabf"}])
    df = run_config(cfg)
    assert sorted(df["variant"].unique()) == ["adabf", "bloom", "lbf", "plbf", "sandwiched"]
    assert set(df["eval_set"]) == {"val_holdout"} and (df["false_negatives"] == 0).all()
    learned = df[df["variant"] != "bloom"]
    assert (learned["model_bytes"] > 0).all() and (learned["memory_bytes"] > learned["model_bytes"]).all()
    # timing runs only for the seeds listed in timing.seeds
    assert df[df["seed"] == 0]["mean_query_ns"].notna().all() and df[df["seed"] == 1]["mean_query_ns"].isna().all()
    cache = tmp_path / "data" / "cache"
    assert any(cache.glob("models/*.bin")) and any(cache.glob("scores/*/*.npy"))
    again = run_config(cfg, overwrite=True)  # second run reuses the caches and gives identical filters
    assert again["memory_bytes"].tolist() == df["memory_bytes"].tolist()


def test_learned_variant_without_a_model_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="model"):
        run_config(_cfg(tmp_path, variant="lbf"))


def test_real_dataset_requires_preparation(tmp_path, monkeypatch):
    monkeypatch.setenv("LBF_DATA_DIR", str(tmp_path / "nothing"))
    with pytest.raises(FileNotFoundError, match="prepare"):
        benchmark.load_data({"dataset": "url", "name": "x", "eval": {"split": "val"}})


def test_cascaded_filter_runs_in_the_benchmark(tiny_dataset, tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    monkeypatch.setenv("LBF_ACCESS_LOG", str(tmp_path / "access.log"))
    cfg = _cfg(tmp_path, dataset=tiny_dataset, variant="clbf", seeds=[0], grid={"fpr": [0.02], "lam": [1.0, 0.5]},
               model={"family": "gbdt", "params": {"n_estimators": 8, "num_leaves": 7}, "format": "compact"},
               timing={"n_queries": 50, "repeats": 1})
    df = run_config(cfg)
    assert len(df) == 2 and (df["false_negatives"] == 0).all()
    assert df["details"].str.contains('"depth"').all()
    # Top-level memory describes what CLBF actually retains, not its candidate.
    import json
    for row in df.to_dict('records'):
        details = json.loads(row['details'])
        assert row['model_bytes'] == details['model_bytes']
        assert row['model_bytes'] <= details['candidate_model_bytes']


def test_compression_aware_cascade_runs_in_the_benchmark(tiny_dataset, tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    monkeypatch.setenv("LBF_ACCESS_LOG", str(tmp_path / "access.log"))
    gbdt = {"family": "gbdt", "params": {"n_estimators": 8, "num_leaves": 7}}
    cfg = _cfg(tmp_path, dataset=tiny_dataset, variant="clbf", seeds=[0], grid={"fpr": [0.02]},
               models=[{**gbdt, "format": "auto"}], timing={"n_queries": 50, "repeats": 1})
    df = run_config(cfg)
    assert len(df) == 1 and (df["false_negatives"] == 0).all() and (df["model_format"] == "auto").all()
    assert df["details"].str.contains('"format_report"').all()
    assert (df["memory_bytes"] >= df["model_bytes"]).all()
    with pytest.raises(ValueError, match="only for clbf"):
        run_config({**cfg, "variant": "lbf", "grid": {"fpr": [0.02]}}, overwrite=True)
