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
    "60m": (896, 56, 1792, 60_019_930, 3_692_563, 63_712_493),
    "100m": (1152, 72, 2304, 98_979_034, 6_074_643, 105_053_677),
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


COCONUT_HIDDEN = CORE / "pretraining_config_scale_30m_coconut_hidden.yaml"
COCONUT_HIDDEN_DROP = CORE / "pretraining_config_scale_30m_coconut_hidden_bonddrop.yaml"


def test_scale_30m_coconut_hidden_overlay_differs_from_its_base_only_in_the_flag_and_run_name():
    base, values = _load("30m"), load_config_yaml(COCONUT_HIDDEN)
    check_yaml_keys(values, COCONUT_HIDDEN)
    differing = {key for key in base.keys() | values.keys() if base.get(key) != values.get(key)}
    assert differing == {"wandb_run_name", "coconut_masked_geometry_hiding"}
    assert values["wandb_run_name"] != base["wandb_run_name"]
    assert base["coconut_masked_geometry_hiding"] == {"enabled": False, "bond_drop_max": 0.0}
    assert values["coconut_masked_geometry_hiding"] == {"enabled": True, "bond_drop_max": 0.0}
    # width, schedule, data, sampling and every other setting are those of the control
    assert values["lr"] == base["lr"] and values["lr_schedule_interval"] == "step"
    assert create_pretraining_config(**values).unimol_masked_geometry_hiding["enabled"] is True


def test_scale_30m_bond_drop_overlay_differs_from_the_level_one_overlay_only_in_the_drop():
    level1, level2 = load_config_yaml(COCONUT_HIDDEN), load_config_yaml(COCONUT_HIDDEN_DROP)
    check_yaml_keys(level2, COCONUT_HIDDEN_DROP)
    differing = {key for key in level1.keys() | level2.keys() if level1.get(key) != level2.get(key)}
    assert differing == {"wandb_run_name", "coconut_masked_geometry_hiding"}
    assert level2["coconut_masked_geometry_hiding"] == {"enabled": True, "bond_drop_max": 0.5}
    assert create_pretraining_config(**level2).coconut_masked_geometry_hiding["bond_drop_max"] == 0.5


@pytest.mark.parametrize("path", [COCONUT_HIDDEN, COCONUT_HIDDEN_DROP])
def test_the_hiding_overlays_add_no_parameter(path):
    *_, encoder, heads, total = SIZES["30m"]
    with torch.device("meta"):
        model = PretrainingESAModel(create_pretraining_config(**load_config_yaml(path)))
    assert model.parameter_counts() == {
        "downstream_encoder": encoder, "pretraining_heads": heads, "graph_readout": 0, "total": total,
    }


UNIMOL_V2 = CORE / "pretraining_config_scale_30m_unimol_v2.yaml"


def test_scale_30m_unimol_v2_differs_from_its_base_only_in_the_unimol_splits_and_run_name():
    base, values = _load("30m"), load_config_yaml(UNIMOL_V2)
    check_yaml_keys(values, UNIMOL_V2)
    differing = {key for key in base.keys() | values.keys() if base.get(key) != values.get(key)}
    assert differing == {"wandb_run_name", "multi_domain"}
    assert values["wandb_run_name"] != base["wandb_run_name"]
    # inside multi_domain only datasets.unimol.splits differs
    base_md, new_md = base["multi_domain"], values["multi_domain"]
    assert {k for k in base_md.keys() | new_md.keys() if base_md.get(k) != new_md.get(k)} == {"datasets"}
    base_ds, new_ds = base_md["datasets"], new_md["datasets"]
    assert {k for k in base_ds.keys() | new_ds.keys() if base_ds.get(k) != new_ds.get(k)} == {"unimol"}
    base_um, new_um = base_ds["unimol"], new_ds["unimol"]
    assert {k for k in base_um.keys() | new_um.keys() if base_um.get(k) != new_um.get(k)} == {"splits"}
    # the new build: one prefix per split, one validation and one test chunk as in the base
    splits = new_um["splits"]
    assert set(splits) == {"train", "val", "test"}
    for name, expected_range in (("train", None), ("val", [0, 0]), ("test", [0, 0])):
        assert splits[name]["chunk_dir"].endswith(f"/small_molecules/unimol/unimol_v2_full_{name}")
        assert splits[name]["chunk_range"] == expected_range
    assert base_um["splits"]["val"]["chunk_range"] == [198, 198] and base_um["splits"]["test"]["chunk_range"] == [199, 199]
    assert create_pretraining_config(**values).unimol_masked_geometry_hiding["enabled"] is True


OPEN_ENDED = CORE / "pretraining_config_scale_30m_open_ended.yaml"
OPEN_ENDED_KEYS = {
    "wandb_run_name", "lr_schedule_mode", "lr_warmup_steps", "lr_stable_fraction", "lr_decay_epochs",
    "lr_switch_from_cosine", "lr_switch_ramp_steps", "checkpoint_every_n_epochs",
    "convergence_stopping",
}


def test_scale_30m_open_ended_overlay_changes_only_the_schedule_and_the_stop_rule():
    base, values = _load("30m"), load_config_yaml(OPEN_ENDED)
    check_yaml_keys(values, OPEN_ENDED)
    differing = {key for key in base.keys() | values.keys() if base.get(key) != values.get(key)}
    assert differing == OPEN_ENDED_KEYS
    # the base keeps the cosine schedule and no stop rule: the new keys exist there with their defaults
    assert base["lr_schedule_mode"] == "cosine" and base["convergence_stopping"] is None
    config = create_pretraining_config(**values)
    assert config.lr_schedule_mode == "stable_decay" and config.lr_schedule_interval == "step"
    assert (config.lr_stable_fraction, config.lr_decay_epochs, config.lr_decay_floor_fraction) == (0.4, 25, 0.1)
    assert config.lr_switch_from_cosine is True and config.lr_switch_ramp_steps == 2 * 6400
    assert config.lr_warmup_steps == 64000
    rule = config.convergence_stopping
    assert (rule["window_epochs"], rule["min_epochs"], rule["patience_windows"]) == (10, 100, 1)
    assert [item["name"] for item in rule["metrics"]] == [
        "val_protein_mlm/residue_identity_acc", "val_rna_mlm/nucleotide_identity_acc", "val_total_loss"]
    # data, sampling, masking and width are those of the cosine 30M config
    for key in ("multi_domain", "graph_dim", "hidden_dims", "num_heads", "mlp_hidden_size", "lr"):
        assert values[key] == base[key]


UNIMOL_V2_100M = CORE / "pretraining_config_scale_100m_unimol_v2.yaml"
WIDTH_KEYS = {"wandb_run_name", "graph_dim", "hidden_dims", "num_heads", "mlp_hidden_size"}


def test_scale_100m_unimol_v2_differs_from_the_clean_30m_baseline_config_only_in_width_and_run_name():
    baseline, values = load_config_yaml(UNIMOL_V2), load_config_yaml(UNIMOL_V2_100M)
    check_yaml_keys(values, UNIMOL_V2_100M)
    differing = {key for key in baseline.keys() | values.keys() if baseline.get(key) != values.get(key)}
    assert differing == WIDTH_KEYS
    assert values["wandb_run_name"] == "scale-100m-unimol-v2"
    assert (values["graph_dim"], values["hidden_dims"], values["num_heads"], values["mlp_hidden_size"]) == (
        1152, [1152] * 6, [72] * 6, 2304)
    # the recipe is the baseline recipe: the peak LR stays the base file's value (the run passes --lr), cosine per step,
    # no stop rule, no mask-ratio range, COCONUT hiding off, UniMol hiding on, the same data and sampler
    for key in ("lr", "lr_schedule_interval", "lr_warmup_fraction", "lr_schedule_mode", "early_stopping_patience",
                "checkpoint_every_n_epochs", "max_epochs", "layer_types", "multi_domain", "gradient_clip_val",
                "coconut_masked_geometry_hiding", "unimol_masked_geometry_hiding"):
        assert values[key] == baseline[key], key
    assert values["convergence_stopping"] is None and values["protein_block_mlm_ratio_range"] is None
    assert values["lr_schedule_mode"] == "cosine" and values["lr_schedule_interval"] == "step"
    assert values["coconut_masked_geometry_hiding"] == {"enabled": False, "bond_drop_max": 0.0}
    config = create_pretraining_config(**values)
    assert config.unimol_masked_geometry_hiding["enabled"] is True and config.convergence_stopping is None
    assert config.multi_domain["corpus_exclusions"] is None   # the exclusion manifest comes from the command line
    assert config.multi_domain["datasets"]["unimol"]["splits"]["train"]["chunk_dir"].endswith("/unimol_v2_full_train")


def test_scale_100m_unimol_v2_parameter_counts_are_those_of_the_plan():
    config = create_pretraining_config(**load_config_yaml(UNIMOL_V2_100M))
    with torch.device("meta"):
        model = PretrainingESAModel(config)
    assert model.parameter_counts() == {
        "downstream_encoder": 98_979_034, "pretraining_heads": 6_074_643, "graph_readout": 0, "total": 105_053_677,
    }
