"""Training/validation-only model-size comparison (no learned filters).

    python -m lbf.eval.model_benchmark experiments/configs/models_url.yaml --overwrite
"""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from lbf.data.splits import REPO_ROOT, load_keys, load_negatives
from lbf.models import GBDTModel, CharacterCNN, CharacterGRU, TinyTransformer


def run(config: dict) -> pd.DataFrame:
    seed = config["seed"]
    rng = np.random.default_rng(seed)
    def sample(xs, n):
        if n > len(xs):
            raise ValueError("sample exceeds available data")
        return [xs[i] for i in rng.permutation(len(xs))[:n]]

    all_keys = load_keys(config["dataset"])
    train_keys = sample(all_keys, config["training"]["keys"])
    train_negatives = sample(load_negatives(config["dataset"], "train"), config["training"]["negatives"])
    # All keys belong to the set; distinguish the training-key diagnostic from unseen keys.
    eval_keys = sample(all_keys, config["eval"]["keys"])
    val = sample(load_negatives(config["dataset"], "val"), config["eval"]["negatives"])
    rows, prefixes = [], []
    environment = dict(python=platform.python_version(), numpy=np.__version__, torch=version("torch"),
                       lightgbm=version("lightgbm"), machine=f"{platform.system()} {platform.machine()}")
    classes = (GBDTModel, CharacterCNN, CharacterGRU, TinyTransformer)
    with threadpool_limits(limits=1):
        for cls in classes:
            for variant in config["variants"][cls.name]:
                architecture = {k: v for k, v in variant.items() if k != "target_kb"}
                options = dict(seed=seed, **architecture)
                if cls is not GBDTModel:
                    options.update({k: v for k, v in config["training"].items() if k not in ("keys", "negatives")})
                    options["max_length"] = config["max_length"]
                start = time.perf_counter()
                model = cls(**options).fit(train_keys, train_negatives)
                training_s = time.perf_counter() - start
                native = cls.from_bytes(model.to_bytes("native"))
                key_reference = native.score_batch(eval_keys)
                val_reference = native.score_batch(val)
                print(f"{cls.name} {variant['target_kb']} KB: trained in {training_s:.2f}s", flush=True)
                if cls is GBDTModel:
                    compact = cls.from_bytes(model.to_bytes("compact"))
                    queries = eval_keys[:128] + val[:128]
                    for d in sorted(set([1, max(1, model.num_trees // 2), model.num_trees])):
                        a, b = model.score_prefix_batch(queries, d), compact.score_prefix_batch(queries, d)
                        prefixes.append(dict(target_kb=variant["target_kb"], prefix=d, num_trees=model.num_trees,
                                             max_native_compact_difference=float(np.max(np.abs(a - b))),
                                             full_score_difference=float(np.max(np.abs(a - model.score_batch(queries))))))
                candidates = [(model, 0)]
                if cls is not GBDTModel and variant["target_kb"] == config["pruning"]["target_kb"]:
                    candidates.extend((cls.from_bytes(model.to_bytes()).prune(f), f) for f in config["pruning"]["fractions"])
                for candidate, fraction in candidates:
                    for fmt in ("native", "compact"):
                        blob = candidate.to_bytes(fmt)
                        restored = cls.from_bytes(blob)
                        key_scores, val_scores = restored.score_batch(eval_keys), restored.score_batch(val)
                        train_scores = restored.score_batch(train_keys)
                        delta = max(float(np.max(np.abs(key_scores - key_reference))),
                                    float(np.max(np.abs(val_scores - val_reference))))
                        single_ns = restored.latency_ns(val[:config["timing"]["n_queries"]])
                        batch_ns = min(restored.latency_ns(val[:config["timing"]["batch_queries"]], batched=True)
                                       for _ in range(config["timing"]["repeats"]))
                        for threshold in config["eval"]["thresholds"]:
                            rows.append(dict(
                                family=cls.name, target_kb=variant["target_kb"], format=fmt,
                                pruning_fraction=fraction, seed=seed, config=json.dumps(options, sort_keys=True),
                                n_train_keys=len(train_keys), n_train_negatives=len(train_negatives),
                                n_eval_keys=len(eval_keys), n_val_negatives=len(val), serialized_bytes=len(blob),
                                training_s=training_s, threshold=threshold,
                                training_key_recall=float((train_scores >= threshold).mean()),
                                key_recall=float((key_scores >= threshold).mean()),
                                validation_classifier_fpr=float((val_scores >= threshold).mean()),
                                max_score_change=delta, single_query_ns=single_ns, batch_query_ns=batch_ns,
                                n_single_queries=config["timing"]["n_queries"],
                                n_batch_queries=config["timing"]["batch_queries"],
                                quantization="int8_weight_only" if fmt == "compact" and cls is not GBDTModel else "none",
                                **environment,
                            ))
                # Flush only aggregate results; never store URLs or model checkpoints.
                pd.DataFrame(rows).to_csv(REPO_ROOT / config["output"], index=False)
                pd.DataFrame(prefixes).to_csv(REPO_ROOT / config["prefix_output"], index=False)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing aggregate result CSV")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if not args.overwrite and any((REPO_ROOT / config[k]).exists() for k in ("output", "prefix_output")):
        parser.error("results already exist; use --overwrite to replace them")
    run(config)


if __name__ == "__main__":
    main()
