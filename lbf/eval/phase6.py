"""Validate the two frozen evaluation CSVs and regenerate their report tables.

Run from the repository: python -m lbf.eval.phase6
Only saved benchmark outputs are read. This does not open any dataset.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from lbf.eval.benchmark import expand_grid, load_config
from lbf.eval.metrics import wilson_interval

ROOT = Path(__file__).resolve().parents[2]
LABELS = {
    "bloom": "Bloom filter",
    "lbf": "Basic LBF",
    "sandwiched": "Sandwiched LBF",
    "plbf": "PLBF",
    "adabf": "Ada-BF",
}
WORDS_MODELS = {
    "bloom": "--",
    "lbf": "CNN",
    "sandwiched": "GRU",
    "plbf": "GRU",
    "adabf": "Transformer",
}


def read_final(name: str, n_keys: int, counts: dict[str, int]) -> pd.DataFrame:
    config = load_config(ROOT / "experiments/configs" / f"{name}.yaml")
    frame = pd.read_csv(ROOT / config["output"])
    frame["model_config"] = frame.model_config.fillna("")
    expected = {
        (run["variant"], json.dumps(run["model"], sort_keys=True) if run.get("model") else "",
         json.dumps({**run.get("params", {}), **point}, sort_keys=True), seed, split)
        for run in config["runs"]
        for point in expand_grid(run.get("grid", config["grid"]))
        for seed in config["seeds"]
        for split in counts
    }
    identity = ["variant", "model_config", "params", "seed", "eval_set"]
    assert not frame.duplicated(identity).any()
    assert set(frame[identity].itertuples(index=False, name=None)) == expected
    assert frame.experiment.eq(name).all() and frame.dataset.eq(config["dataset"]).all()
    assert frame.n_keys.eq(n_keys).all()
    assert frame.n_eval.eq(frame.eval_set.map(counts)).all()
    assert frame.false_negatives.eq(0).all()
    assert frame.fp_count.between(0, frame.n_eval).all()
    np.testing.assert_allclose(frame.fpr, frame.fp_count / frame.n_eval)
    np.testing.assert_allclose(frame[["fpr_ci_low", "fpr_ci_high"]], [
        wilson_interval(fp, n) for fp, n in zip(frame.fp_count, frame.n_eval)
    ], atol=1e-14)
    assert frame.memory_bytes.gt(frame.model_bytes).all()
    assert frame.model_bytes.ge(0).all()
    assert frame.model_bytes.eq(0).eq(frame.variant.eq("bloom")).all()
    np.testing.assert_allclose(frame.bits_per_key, 8 * frame.memory_bytes / n_keys)
    details = frame.details.map(json.loads)
    np.testing.assert_array_equal(frame.model_bytes, details.map(lambda row: row.get("model_bytes", 0)))
    assert frame.groupby(identity[:-1])[["memory_bytes", "model_bytes", "bits_per_key"]].nunique().eq(1).all().all()
    timed = frame.seed.isin(config["timing"]["seeds"])
    assert frame.n_timing_queries.eq(np.where(timed, config["timing"]["n_queries"], 0)).all()
    timing = frame[["mean_query_ns", "p99_query_ns", "mean_reject_ns", "batch_query_ns"]]
    assert timing[~timed].isna().all().all()
    assert np.isfinite(timing.loc[timed, ["mean_query_ns", "p99_query_ns", "batch_query_ns"]]).all().all()
    # Reject times may be undefined when every sampled negative was accepted.
    assert timing.stack().dropna().ge(0).all()
    frame["treatment"] = np.where(
        frame.variant.eq("bloom"), "Bloom",
        np.where(frame.model_config.str.contains("training_augmentation"), "Augmented", "Original"),
    )
    print(f"{name}: {len(frame)} rows, zero false negatives, metrics and coverage verified")
    return frame


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    group = ["variant", "treatment", "target_fpr", "eval_set"]
    return frame.groupby(group).agg(
        kb=("memory_bytes", lambda values: values.mean() / 1000),
        fpr=("fpr", "mean"),
        query_us=("mean_query_ns", lambda values: values.mean() / 1000),
    )


def write_tables(url: pd.DataFrame, words: pd.DataFrame) -> None:
    url_summary = summarize(url)
    words_summary = summarize(words)
    rows = []
    for variant, label in LABELS.items():
        for target in (0.001, 0.01):
            treatment = "Bloom" if variant == "bloom" else "Original"
            test = words_summary.loc[variant, treatment, target, "test"]
            shift = words_summary.loc[variant, treatment, target, "shift:markov4"]
            rows.append(
                f"{label} & {WORDS_MODELS[variant]} & {100 * target:g} & {test.kb:.1f} & "
                f"{100 * test.fpr:.3f} & {100 * shift.fpr:.3f} & {shift.fpr / test.fpr:.2f} & "
                f"{test.query_us:.1f}"
            )
    write_rows("phase6_words_rows.tex", "PhaseSixWordsRows", rows)

    rows = []
    for variant, label in LABELS.items():
        for treatment in ("Bloom",) if variant == "bloom" else ("Original", "Augmented"):
            key = (variant, treatment, 0.01)
            test = url_summary.loc[(*key, "test")]
            phi = url_summary.loc[(*key, "shift:phiusiil_2024")].fpr
            top = url_summary.loc[(*key, "shift:top_sites")].fpr
            unseen = url_summary.loc[(*key, "shift:unseen_domains")].fpr
            rows.append(
                f"{label} & {treatment if treatment != 'Bloom' else '--'} & {test.kb:.1f} & "
                f"{100 * test.fpr:.3f} & {100 * phi:.3f} & {phi / test.fpr:.2f} & "
                f"{top / test.fpr:.2f} & {unseen / test.fpr:.2f}"
            )
    write_rows("phase6_idea3_rows.tex", "PhaseSixIdeaThreeRows", rows)


def write_rows(filename: str, command: str, rows: list[str]) -> None:
    path = ROOT / "report" / filename
    lines = ["% Generated by python -m lbf.eval.phase6", r"\newcommand{\%s}{%%" % command]
    lines.extend(row + r" \\" for row in rows)
    lines.append("}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    url = read_final("final_idea3_url", 211577, {
        "test": 77746, "shift:phiusiil_2024": 134850,
        "shift:top_sites": 99017, "shift:unseen_domains": 38650,
    })
    words = read_final("final_neural_words", 370105, {"test": 80000, "shift:markov4": 100000})
    write_tables(url, words)


if __name__ == "__main__":
    main()
