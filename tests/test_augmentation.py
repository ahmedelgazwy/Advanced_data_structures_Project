from lbf.data.augmentation import (
    randomize_url_training_negatives,
    url_surface_form,
    validation_surface_proxy,
)
from lbf.eval.model_cache import model_cache_key


def test_url_surface_form_changes_only_the_requested_prefixes():
    assert url_surface_form("example.test/a?q=1", "https://", True) == "https://www.example.test/a?q=1"
    assert url_surface_form("http://www.example.test/a?q=1", "", False) == "example.test/a?q=1"
    assert url_surface_form("https://example.test", "http://", True) == "http://www.example.test"


def test_training_augmentation_is_seeded_label_count_preserving_and_disjoint():
    negatives = [f"site{i}.example/path" for i in range(200)]
    keys = ["https://www.site0.example/path"]
    validation = ["https://www.validation.example/path"]
    first, metadata = randomize_url_training_negatives(negatives, keys, validation, seed=71)
    second, again = randomize_url_training_negatives(negatives, keys, validation, seed=71)

    assert first == second
    assert metadata == again
    assert len(first) == len(negatives) == metadata["output_negatives"]
    assert metadata["changed_negatives"] > 0
    assert len(first) == len(set(first))
    assert not set(first) & set(keys)
    assert not set(first) & set(validation)
    assert not set(first) & {url_surface_form(x, "https://", True) for x in validation}


def test_validation_proxy_uses_only_novel_rewrites_of_holdout():
    holdout = ["example.test", "http://example.test", "https://www.same.test"]
    proxy, metadata = validation_surface_proxy(
        holdout,
        keys=["https://www.blocked.test"],
        train=["http://www.training.test"],
        full_validation=holdout,
    )

    assert proxy == ["https://www.example.test"]
    assert metadata == {
        "method": "https_www_from_validation_holdout_v1",
        "source_rows": 3,
        "proxy_rows": 1,
        "unchanged": 1,
        "split_collisions": 0,
        "duplicate_proxies": 1,
    }


def test_augmented_model_cache_key_includes_augmentation_spec(tiny_dataset):
    base = {"family": "char_cnn", "seed": 0, "params": {"epochs": 1}}
    a = {**base, "training_augmentation": {"method": "url_surface_v1", "seed": 17}}
    b = {**base, "training_augmentation": {"method": "url_surface_v1", "seed": 18}}
    assert model_cache_key(tiny_dataset, a) != model_cache_key(tiny_dataset, b)
