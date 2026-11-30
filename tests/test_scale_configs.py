"""Width-scaling configs: they load, pass the key contract and build the expected architectures."""

from pathlib import Path

import pytest
import torch

from core.pretraining_config import check_yaml_keys, create_pretraining_config, load_config_yaml
from core.pretraining_model import PretrainingESAModel

CORE = Path(__file__).resolve().parents[1] / "core"
BASE = CORE / "pretraining_config_multidomain_1m_coconut_unimol_hidden.yaml"

# width, heads, MLP width, downstream encoder, pretraining heads, total
SIZES = {
    "6m": (256, 16, 512, 5_056_730, 317_843, 5_374_573),
    "15m": (448, 28, 896, 15_180_506, 943_187, 16_123_693),
    "30m": (640, 40, 1280, 30_760_154, 1_900_307, 32_660_461),
}
# Keys a scale config may set differently from its base; everything else is inherited.
SCALE_KEYS = {
    "wandb_run_name", "graph_dim", "hidden_dims", "num_heads", "mlp_hidden_size",
    "early_stopping_patience", "lr_schedule_interval", "checkpoint_every_n_epochs",
}


def _load(size):
    path = CORE / f"pretraining_config_scale_{size}.yaml"
    values = load_config_yaml(path)
    check_yaml_keys(values, path)
    return values


@pytest.mark.parametrize("size", sorted(SIZES))
def test_scale_config_changes_only_width_schedule_stopping_and_checkpoints(size):
    width, heads, mlp, *_ = SIZES[size]
    values, base = _load(size), load_config_yaml(BASE)
    differing = {key for key in base.keys() | values.keys() if base.get(key) != values.get(key)}
    assert differing <= SCALE_KEYS
    assert values["layer_types"] == ["M", "S", "M", "S", "M", "S"]
    assert values["graph_dim"] == width and values["hidden_dims"] == [width] * 6
    assert values["num_heads"] == [heads] * 6 and width // heads == 16
    assert values["mlp_hidden_size"] == mlp
    assert values["lr"] == base["lr"]
    assert values["lr_schedule_interval"] == "step" and values["lr_warmup_fraction"] == 0.1
    assert values["checkpoint_every_n_epochs"] == 10
    assert values["early_stopping_patience"] == 100000

    config = create_pretraining_config(**values)
    assert config.unimol_masked_geometry_hiding == {"enabled": True, "bond_threshold_angstrom": 2.1}
    assert "P" not in config.layer_types


@pytest.mark.parametrize("size", sorted(SIZES))
def test_scale_config_parameter_counts(size):
    *_, encoder, heads, total = SIZES[size]
    config = create_pretraining_config(**_load(size))
    with torch.device("meta"):
        model = PretrainingESAModel(config)
    assert model.parameter_counts() == {
        "downstream_encoder": encoder, "pretraining_heads": heads, "graph_readout": 0, "total": total,
    }
    assert not hasattr(model.esa_backbone, "decoder")
