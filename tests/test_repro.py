import pytest

from common.repro import config_hash, load_config


@pytest.mark.parametrize("text", ["- 1\n", "name: x\n", "seed: abc\n", "seed: true\n"])
def test_load_config_rejects_invalid_input(tmp_path, text):
    path = tmp_path / "bad.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


def test_config_hash_ignores_key_order():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})


def test_config_hash_changes_with_values():
    assert config_hash({"seed": 1}) != config_hash({"seed": 2})
