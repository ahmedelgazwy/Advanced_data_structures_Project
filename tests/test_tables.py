from lbf.eval.tables import _ablation_label


def test_ablation_runs_are_told_apart_by_their_params():
    assert _ablation_label({"fpr": 0.01, "lam": 1.0}) == "full CLBF (q8)"
    assert _ablation_label({"fpr": 0.01, "branches": False}) == "no branch exits"
    assert _ablation_label({"fpr": 0.01, "trunks": False}) == "no trunk filters"
    assert _ablation_label({"fpr": 0.01, "regions": 1}) == "one final region"
    assert _ablation_label({"fpr": 0.01, "fixed_depth": 1, "allow_bloom": False}) == "forced depth 1"
    assert _ablation_label({"fpr": 0.01, "fixed_depth": 280, "allow_bloom": False}) == "forced depth 280 (whole model)"
    assert _ablation_label({"fpr": 0.01, "fixed_costs": False}) == "reference objective (no fixed costs)"
    assert _ablation_label({"fpr": 0.01, "branches": False, "trunks": False}) is None
