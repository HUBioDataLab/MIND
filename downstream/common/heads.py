"""Prediction heads shared by probing and fine-tuning."""

from __future__ import annotations

from torch import nn

HEADS = ("linear", "mlp")
MLP_VARIANTS = ("relu", "hf_tanh")  # relu: the default MLP head; hf_tanh: Hugging Face classification-head layout


def build_head(kind: str, in_dim: int, out_dim: int, *, hidden_dim: int = 512, dropout: float = 0.0,
               variant: str = "relu") -> nn.Module:
    """``linear``: one affine map. ``mlp``: Linear-ReLU-Dropout-Linear (variant ``relu``, the default).

    Variant ``hf_tanh`` (``mlp`` only, opt-in): Dropout-Linear(in, in)-Tanh-Dropout-Linear(in, out), the layout of the
    Hugging Face ``RobertaClassificationHead``; its hidden width is the input width, so ``hidden_dim`` must equal ``in_dim``.
    """
    if variant not in MLP_VARIANTS:
        raise ValueError(f"unknown head variant {variant!r}; choose from {MLP_VARIANTS}")
    if kind == "linear":
        if variant != "relu":
            raise ValueError(f"head variant {variant!r} applies to the mlp head only, not {kind!r}")
        return nn.Linear(in_dim, out_dim)
    if kind == "mlp":
        if variant == "hf_tanh":
            if hidden_dim != in_dim:
                raise ValueError(f"head variant 'hf_tanh' has hidden width = input width ({in_dim}), got {hidden_dim}")
            return nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, in_dim), nn.Tanh(), nn.Dropout(dropout),
                                 nn.Linear(in_dim, out_dim))
        return nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, out_dim)
        )
    raise ValueError(f"unknown head {kind!r}; choose from {HEADS}")
