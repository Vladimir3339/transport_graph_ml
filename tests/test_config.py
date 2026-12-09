"""Обязательный параметр без значения останавливает запуск понятной ошибкой.

Второй тест проверяет, что train.yaml и inference.yaml — разные файлы.
"""

import pytest

from tgml.config import load_yaml, require_env


def test_require_env_missing(monkeypatch):
    monkeypatch.delenv("TGML_REQUIRED_TEST", raising=False)
    with pytest.raises(SystemExit, match="TGML_REQUIRED_TEST"):
        require_env("TGML_REQUIRED_TEST")


def test_train_and_inference_are_separate_files():
    train = load_yaml("train.yaml")
    inference = load_yaml("inference.yaml")
    assert train["preprocess"] == "v3_neighbors"
    assert "winner_rule" in train
    assert inference["map_limit"] == 8000
    assert "winner_rule" not in inference
