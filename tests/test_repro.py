import json

import numpy as np
import pytest

from common.repro import config_hash, load_config, save_result, spawn_rngs


def test_config_hash_ignores_key_order():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})


def test_config_hash_changes_with_values():
    assert config_hash({"seed": 1}) != config_hash({"seed": 2})


def test_streams_are_reproducible_and_distinct():
    first = spawn_rngs(7, ["x", "y"])
    second = spawn_rngs(7, ["x", "y"])
    x = first["x"].normal(size=5)
    assert np.array_equal(x, second["x"].normal(size=5))
    assert not np.array_equal(x, first["y"].normal(size=5))


def test_appending_a_stream_keeps_earlier_streams():
    short = spawn_rngs(7, ["x"])["x"].normal(size=5)
    long = spawn_rngs(7, ["x", "y"])["x"].normal(size=5)
    assert np.array_equal(short, long)


def test_duplicate_stream_names_are_rejected():
    with pytest.raises(ValueError):
        spawn_rngs(7, ["x", "x"])


@pytest.mark.parametrize("text", ["- 1\n", "name: x\n", "seed: abc\n", "seed: true\n"])
def test_load_config_rejects_invalid_input(tmp_path, text):
    path = tmp_path / "bad.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


def test_result_records_its_config_and_is_not_overwritten(tmp_path):
    config = {"seed": 3, "alpha": 0.0}
    path = save_result(tmp_path, config, {"detected": False})
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["config"] == config
    assert record["config_hash"] == config_hash(config)
    with pytest.raises(FileExistsError):
        save_result(tmp_path, config, {"detected": True})
