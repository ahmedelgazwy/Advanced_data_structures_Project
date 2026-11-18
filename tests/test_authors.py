import json

import pytest

from lbf.eval.authors import load


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_joins_results_with_filter_and_model_info(tmp_path):
    xgb = "models/url/xgboost/max_depth_4"
    _write(tmp_path / xgb / "info.json", {"max_depth": 4, "model_size_kb": 160.1})
    model = "models/url/clbf/F_0001"
    _write(tmp_path / model / "info.json", {"model_type": "clbf", "F": 0.001, "lambda": 1,
                                            "trained_ml_folder_path": xgb, "model_size_kb": 187.1,
                                            "model_construct_time_ms": 11057})
    _write(tmp_path / model / "config.json", {"d": 16})
    _write(tmp_path / "results/clbf/F_0001/result.json", {
        "bf_model_folder_path": model, "query_num": 10000, "fpr": 0.0006, "false_positives": 6,
        "false_negatives": 0, "query_neg_num": 10000, "test_time_ms": 3.67})
    bloom = "models/url/bloom/F_0001"
    _write(tmp_path / bloom / "info.json", {"model_type": "bloom", "F": 0.001, "model_size_kb": 401.0})
    _write(tmp_path / "results/bloom/F_0001/result.json", {
        "bf_model_folder_path": bloom, "query_num": 10000, "fpr": 0.0004, "false_positives": 4,
        "false_negatives": 0, "query_neg_num": 10000, "test_time_ms": 0.2})
    df = load(tmp_path).set_index("variant")
    assert df.loc["clbf", "trees"] == 16 and df.loc["clbf", "max_depth"] == 4
    assert df.loc["clbf", "memory_kb"] == 187.1 and df.loc["clbf", "query_ns"] == pytest.approx(367.0)
    assert df.loc["bloom", "max_depth"] == 0 and df.loc["bloom", "fp_count"] == 4


def test_missing_results_say_how_to_make_them(tmp_path):
    with pytest.raises(FileNotFoundError, match="authors_clbf_docker"):
        load(tmp_path)
