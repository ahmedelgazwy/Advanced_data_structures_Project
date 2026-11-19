"""Train/cache all distinct models in a filter config without opening held-out data.

    python -m lbf.eval.train_models experiments/configs/neural_url_dev.yaml

The normal benchmark reuses these exact native checkpoints and restores the chosen
format before calibration. Per-epoch loss/count metadata lives beside each cache.
If URL training augmentation is configured, the validation split is read only to
exclude transformed training strings that collide with development data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lbf.data import splits
from lbf.eval.benchmark import load_config, _runs, _model_specs
from lbf.eval.model_cache import fitted_model


def train_config(cfg: dict, family: str | None = None) -> list[dict]:
    dataset = cfg['dataset']
    if not splits.is_available(dataset):
        raise FileNotFoundError(f'dataset {dataset!r} is not prepared; run python -m lbf.data.prepare {dataset}')
    keys = splits.load_keys(dataset)
    negatives = splits.load_negatives(dataset, 'train')
    specs = [spec for run in _runs(cfg) for spec in _model_specs(run) if spec is not None]
    validation = (splits.load_negatives(dataset, 'val')
                  if any(spec.get('training_augmentation') for spec in specs) else None)
    seen, trained = set(), []
    for run in _runs(cfg):
        for spec in _model_specs(run):
            if spec is None or family is not None and spec['family'] != family:
                continue
            # Storage formats reuse one training fit.
            training_spec = {k: v for k, v in spec.items() if k != 'format'}
            key = json.dumps(training_spec, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            print(f"Training/cache: {key}", flush=True)
            model = fitted_model(dataset, spec, keys, negatives, validation=validation)
            metadata = dict(family=spec['family'], **model.training_metadata)
            trained.append(metadata)
            print(json.dumps(metadata, sort_keys=True), flush=True)
    if not trained:
        raise ValueError('no matching models in this config')
    return trained


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config', type=Path)
    parser.add_argument('--family', help='train only this configured model family')
    args = parser.parse_args()
    train_config(load_config(args.config), args.family)


if __name__ == '__main__':
    main()
