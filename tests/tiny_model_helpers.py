"""Saved hyperparameters of a tiny real model, as a checkpoint stores them."""

from pathlib import Path

from core.pretraining_config import load_config_yaml

CORE = Path(__file__).resolve().parents[1] / "core"


def tiny_hparams(width=32, layers=("M", "S"), domains=("pdb", "rna")):
    """Config dict the registry can build on the meta device to count parameters."""
    values = load_config_yaml(CORE / "pretraining_config_multidomain_1m_coconut_unimol_hidden.yaml")
    values.update(graph_dim=width, hidden_dims=[width] * len(layers), num_heads=[width // 8] * len(layers),
                  layer_types=list(layers), mlp_hidden_size=2 * width, gaussian_kernels=16)
    values["multi_domain"] = {"datasets": {name: {"enabled": True} for name in domains}}
    return values
