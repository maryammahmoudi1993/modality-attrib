import pytest

from common.repro import load_config


@pytest.mark.parametrize("text", ["- 1\n", "name: x\n", "seed: abc\n", "seed: true\n"])
def test_load_config_rejects_invalid_input(tmp_path, text):
    path = tmp_path / "bad.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)
