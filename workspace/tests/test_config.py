import pytest
import yaml

from ranker.config import load_train_config, read_yaml, to_dict

TRAINING = "workspace/config/training/catboost/debug.yml"


def test_unknown_keys_are_rejected(tmp_path):
    values = read_yaml(TRAINING)
    values["feature_group"] = ["raw"]  # typo
    path = tmp_path / "bad.yml"
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="unknown keys"):
        load_train_config(path)


def test_resolved_config_round_trips(tmp_path):
    config = load_train_config(TRAINING)
    path = tmp_path / "resolved.yml"
    path.write_text(yaml.safe_dump(to_dict(config)))
    assert load_train_config(path) == config
