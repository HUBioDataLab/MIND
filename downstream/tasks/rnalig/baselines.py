"""Prior baselines that sit next to every RNA-ligand number: what the entities alone already explain.

A pair table with few RNAs (Robin: 26) lets the identity of the RNA predict the label; a pooled-embedding result
means little until it clears these floors. They are computed from the stored arrays only (CPU):

``baseline_rna_rate``      score = positive rate of the pair's RNA among the TRAIN pairs (no ligand, no structure); an
                           RNA absent from train gets the global train rate (counted in ``unseen_pairs``, so a split
                           whose test RNAs are all unseen scores a constant, ROC-AUC 0.5)
``baseline_ligand_rate``   the same lookup on the pair's ligand (no RNA, no structure); on a data set with few ligands
                           (Biosensor: 89) this frequency prior alone is a strong predictor
``baseline_ligand_only``   the probe head trained on the pooled ligand vector ``l`` alone
``baseline_rna_only``      the probe head trained on the pooled RNA vector ``r`` alone

The last two use the same head, settings, seed and validation rule as the model's probe (``downstream.probe``).
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from downstream.common.metrics import evaluate_pair_classification

RATE_BASELINES = {"baseline_rna_rate": "rna", "baseline_ligand_rate": "ligand"}     # name -> entity axis looked up
HEAD_BASELINES = {"baseline_ligand_only": "ligand", "baseline_rna_only": "rna"}      # name -> feature block kept
BASELINES = (*RATE_BASELINES, *HEAD_BASELINES)


def block_columns(total_dim: int) -> Dict[str, slice]:
    """Column ranges of the RNA vector ``r`` and the ligand vector ``l`` inside a ``[r, l, r*l]`` feature row."""
    if total_dim <= 0 or total_dim % 3:
        raise ValueError(f"a [r, l, r*l] feature row has 3 equal blocks, but the feature dimension is {total_dim}")
    width = total_dim // 3
    return {"rna": slice(0, width), "ligand": slice(width, 2 * width)}


def rate_lookup_scores(train_entity: np.ndarray, train_labels: np.ndarray, eval_entity: np.ndarray) -> tuple:
    """``(scores, unseen mask)``: the train positive rate of each evaluated pair's entity; unseen entities get the global rate."""
    train_entity = np.asarray(train_entity, dtype=np.int64).reshape(-1)
    train_labels = np.asarray(train_labels, dtype=np.float64).reshape(-1)
    eval_entity = np.asarray(eval_entity, dtype=np.int64).reshape(-1)
    if train_entity.shape != train_labels.shape or train_entity.size == 0:
        raise ValueError(f"train entities {train_entity.shape} and labels {train_labels.shape} must be equal non-empty vectors")
    size = int(max(train_entity.max(), eval_entity.max() if eval_entity.size else 0)) + 1
    total = np.bincount(train_entity, minlength=size).astype(np.float64)
    positive = np.bincount(train_entity, weights=train_labels, minlength=size)
    global_rate = float(train_labels.mean())
    seen = total > 0
    rate = np.full(size, global_rate)
    rate[seen] = positive[seen] / total[seen]
    return rate[eval_entity], ~seen[eval_entity]


def rate_lookup_baseline(train_entity, train_labels, eval_entity, eval_labels) -> dict:
    """ROC-AUC / PRC-AUC of the rate lookup on one evaluated split; an unscorable split says why (``undefined``)."""
    scores, unseen = rate_lookup_scores(train_entity, train_labels, eval_entity)
    try:
        block = evaluate_pair_classification(eval_labels, scores)
    except ValueError as exc:
        return {"undefined": str(exc), "pairs": int(np.size(eval_labels)), "unseen_pairs": int(unseen.sum())}
    block["unseen_pairs"] = int(unseen.sum())
    return block
