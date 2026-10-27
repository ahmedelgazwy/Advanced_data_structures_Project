"""Full-input training, cache reuse, and development-only neural filter integration."""

import json
import numpy as np
import pytest

pytest.importorskip('torch')

from lbf.data import splits
from lbf.eval.benchmark import load_config, run_config
from lbf.eval.train_models import train_config
from lbf.eval.model_cache import cache_dir, model_cache_key


def config(tmp_path, dataset):
    return dict(name='neural_test', dataset=dataset, params={}, grid={'fpr': [.05]},
                seeds=[0], eval={'split': 'val'}, timing={'n_queries': 5, 'repeats': 1},
                models=[dict(family='char_cnn', seed=3, format=fmt,
                             params=dict(embedding_dim=4, channels=[4], epochs=1, max_length=12))
                        for fmt in ('native', 'compact')],
                runs=[{'variant': 'lbf'}, {'variant': 'sandwiched'},
                      {'variant': 'plbf', 'params': {'segments': 20, 'regions': 2, 'smoothing': 1}},
                      {'variant': 'adabf'}], output=str(tmp_path / 'neural.csv'))


def test_train_only_reads_all_training_inputs_and_reuses_cache(tiny_dataset, tmp_path, monkeypatch):
    cfg = config(tmp_path, tiny_dataset)
    original = splits.load_negatives
    reads = []
    def train_only(dataset, split):
        reads.append(split)
        assert split == 'train'
        return original(dataset, split)
    monkeypatch.setattr(splits, 'load_negatives', train_only)
    records = train_config(cfg)
    assert len(records) == 1  # native/compact share one fit across every variant
    assert reads == ['train']
    assert records[0]['n_keys'] == 2000 and records[0]['n_negatives'] == 1800
    history = records[0]['history']
    assert len(history) == 1 and history[0]['examples'] == 3800 and np.isfinite(history[0]['loss'])
    spec = cfg['models'][0]
    path = cache_dir() / 'models' / f"char_cnn-{model_cache_key(tiny_dataset, spec)}.bin"
    before = path.stat().st_mtime_ns
    assert train_config(cfg) == records
    assert path.stat().st_mtime_ns == before
    assert json.loads(path.with_suffix('.json').read_text())['history'] == history
    with pytest.raises(ValueError, match='matching'):
        train_config(cfg, family='missing')


def test_neural_filters_use_development_holdout_and_frozen_formats(tiny_dataset, tmp_path, monkeypatch):
    log = tmp_path / 'test_access.log'
    monkeypatch.setenv('LBF_ACCESS_LOG', str(log))
    rows = run_config(config(tmp_path, tiny_dataset))
    assert len(rows) == 8 and set(rows.eval_set) == {'val_holdout'}
    assert (rows.false_negatives == 0).all() and set(rows.model_format) == {'native', 'compact'}
    assert not log.exists()
    for details in rows.details.map(json.loads):
        assert details['training']['n_keys'] == 2000
        assert details['training']['n_negatives'] == 1800
        assert details['training']['history'][0]['examples'] == 3800


def test_full_data_config_covers_all_neural_families():
    cfg = load_config('experiments/configs/neural_url_dev.yaml')
    assert cfg['eval'] == {'split': 'val'}
    assert {m['family'] for m in cfg['models']} == {'char_cnn', 'char_gru', 'tiny_transformer'}
    assert all(m['params']['epochs'] == 5 for m in cfg['models'])
    assert {r['variant'] for r in cfg['runs']} == {'bloom', 'lbf', 'sandwiched', 'plbf', 'adabf'}
