"""Counterfactual inputs for the masked atoms of COCONUT graphs (evaluation only).

COCONUT masks an atom by setting its element token to 0. Everything else of the atom stays
visible: its position, the radius edges around it, the distances and distance-derived features
that follow from them, and its explicit bonds. Masked-element accuracy near 1 therefore does not
show that the element is inferred from the molecule: it could be read from the geometry (bond
lengths, neighbour counts) or from the valence of the atom. These modes remove one information
channel at a time for a frozen checkpoint, at evaluation time only, so that the drop of the
masked-element top-1 accuracy and the rise of its cross-entropy show which channel carries the
element. Targets, masks and the clean ``batch.pos`` used by the distance losses are untouched.
Nothing here is a training feature or a masking strategy.

Modes (``masked`` = atoms selected by the MLM mask of a COCONUT graph; protein, RNA and UniMol
graphs and every unmasked COCONUT atom pass through unchanged):

``coconut_geometry_hidden``  (b) mirrors ``core/unimol_geometry_hiding.py`` for graphs with explicit bonds.
``coconut_topology_hidden``  (b2) additionally drops the explicit bonds of the masked atoms.
``coconut_context_shuffle``  (c) control: the masked atoms keep clean geometry and bonds, the elements
                             of the visible atoms are permuted within their graph.

Condition (a), the normal input, is ``--counterfactual none`` on the same split, seed and domains.

Channels that reach the encoder or ESA for a node and what each mode does with them (the encoder
of ``core/molecular_encoder.py`` has no other geometry input; ESA here runs without distance bias
and without the equivariant branch, so it receives no coordinates, only edge lists):

* element token ``z``: 0 for masked atoms in every mode. In (c) the visible atoms' tokens are
  permuted (multiset kept); a masked atom's token stays 0.
* position ``pos``: only enters the encoder through ``|pos[src] - pos[dst]|`` of ``edge_index`` columns.
  (b)/(b2) set the encoder position of masked atoms to the constant 0 and centre the visible atoms
  on their own centroid, so neither the masked coordinates nor a centre computed from them is left.
* radius edges ``edge_index`` (encoder): every column with a masked endpoint is removed in (b)/(b2).
  This removes the masked atom's own distance-derived features (3 A and cutoff neighbour counts,
  minimum and mean close distance) and the distance to it from the features of its neighbours
  (their node RBF sums, counts and minimum/mean distances). The RBF of the masked atom itself is
  already zeroed by the token-0 padding rule of the encoder; (b)/(b2) do not rely on that.
* ESA attention edges ``attention_edge_index``: the radius edges of masked atoms are removed in
  (b)/(b2). In (b) the explicit bonds of masked atoms replace them (binary topology, both
  directions, no value); in (b2) nothing replaces them.
* explicit bonds ``bond_edge_index`` (encoder: chemical coordination = bond degree of a node):
  kept in (b), so the bond degree and bonded neighbours of a masked atom remain visible context,
  exactly as the UniMol hiding keeps a binary bond topology. Dropped at masked atoms (both
  endpoints) in (b2), which also lowers the bond degree of their neighbours by one.
* bond types: the COCONUT adapter reads them but the batch carries none, so there is no bond-type
  channel; a test asserts that the stored per-edge ``edge_attr`` (stored radius distances) does not
  influence the encoder.
* distance-proxy bonds: only graphs without an explicit bond list use the 1.85 A proxy. A COCONUT
  graph with several atoms and no explicit bond list is refused (the proxy would carry the
  distance of a masked atom back in); a single-atom graph has nothing to hide and is counted.
* geometry of the visible atoms: unchanged. It still constrains where the masked atom sits and
  how long its bonds would be; this is context and is not removed.
* what (b) keeps on purpose: valence. If (b) stays near (a) and (b2) falls, bond degree is the
  channel; if (b2) also stays near (a), the element is read from the molecule-global context.

Reading the results against the element-frequency baseline (the most frequent element, carbon,
is the share reported as ``majority_baseline_top1``):

* (b) near (a): masked-atom geometry is not what the element is read from.
* (b) collapses toward the baseline: the geometry channel is real.
* (c) stays near (a): geometry and bonds alone suffice; (c) low: the element needs its context.
  A masked-geometry leak shows as (b) low together with (c) high.

Limit of the reading: a frozen checkpoint never saw a masked atom without edges or with permuted
neighbours, so a drop shows that the model depends on the removed channel and is also partly a
distribution shift. A model that reaches (a) through context should still beat the baseline under
(b); a result far below the baseline (cross-entropy above that of the element frequencies) is a
sign of out-of-distribution input, not of the element-frequency floor. Only a model trained with
the channel hidden shows what is learnable without it.

All draws (only (c) draws) come from per-graph generators seeded by the graph's ``eval_mask_seed``
and the mode (``core.counterfactual_eval._generator``), so a graph gets the same permutation
regardless of its batch, the checkpoint or the global RNG.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch

from core.counterfactual_eval import (
    COCONUT_MODES,
    CounterfactualSettings,
    _generator,
    _incident_mask,
    _validate,
)
from core.metrics.domain_mlm_metrics import canonical_domain
from data_loading.bond_contract import validate_graph_edges


@dataclass(frozen=True)
class CoconutCounterfactualInputs:
    """What the encoder and ESA receive; indices are those of the input tensors."""

    z: torch.Tensor
    pos: torch.Tensor
    edge_index: torch.Tensor
    attention_edge_index: torch.Tensor
    bond_edge_index: torch.Tensor


def _symmetric_unique(edges: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Both directions of the undirected pairs of ``edges``, one column each, self loops dropped."""
    lo = torch.minimum(edges[0], edges[1])
    hi = torch.maximum(edges[0], edges[1])
    keys = torch.unique((lo * num_nodes + hi)[lo != hi])
    lo, hi = keys // num_nodes, keys % num_nodes
    return torch.stack((torch.cat((lo, hi)), torch.cat((hi, lo))))


def _check_bond_source(mode, has_explicit_bonds, batch_mapping, masked, mol_ids) -> int:
    """Refuse a multi-atom graph with masked atoms and no explicit bonds; return the single-atom count."""
    num_graphs = has_explicit_bonds.numel()
    sizes = torch.bincount(batch_mapping, minlength=num_graphs)
    single_atom = 0
    for graph in torch.unique(batch_mapping[masked]).tolist():
        if bool(has_explicit_bonds[graph]):
            continue
        if int(sizes[graph]) > 1:
            raise ValueError(
                f"counterfactual mode {mode!r} needs an explicit bond list: COCONUT graph without one has "
                f"{int(sizes[graph])} atoms; mol_id={mol_ids[graph] if mol_ids is not None else '?'} graph={graph}"
            )
        single_atom += 1
    return single_atom


def _hide(settings, z, pos, edge_index, attention_edge_index, bond_edge_index, batch_mapping, target_node, masked):
    mode = settings.mode
    stats = settings.stats
    num_nodes = pos.size(0)
    num_graphs = int(batch_mapping.max()) + 1
    visible = target_node & ~masked
    count = torch.zeros(num_graphs, device=pos.device, dtype=pos.dtype).index_add_(
        0, batch_mapping[visible], torch.ones(int(visible.sum()), device=pos.device, dtype=pos.dtype))
    total = torch.zeros(num_graphs, 3, device=pos.device, dtype=pos.dtype).index_add_(
        0, batch_mapping[visible], pos[visible])
    centre = total / count.clamp(min=1).unsqueeze(1)
    new_pos = pos.clone()
    new_pos[target_node] = pos[target_node] - centre[batch_mapping[target_node]]
    new_pos[masked] = 0.0

    new_edges = edge_index[:, ~_incident_mask(edge_index, masked)]
    kept_attention = attention_edge_index[:, ~_incident_mask(attention_edge_index, masked)]
    at_masked = _incident_mask(bond_edge_index, masked)
    if mode == "coconut_geometry_hidden":
        added = _symmetric_unique(bond_edge_index[:, at_masked], num_nodes)
        new_attention = torch.cat((kept_attention, added), dim=1)
        new_bonds = bond_edge_index
        stats["attention_bond_edges_added"] += int(added.size(1))
    else:
        new_attention = kept_attention
        new_bonds = bond_edge_index[:, ~at_masked]
        stats["bond_edges_removed"] += int(at_masked.sum())
    stats["atoms_hidden"] += int(masked.sum())
    stats["encoder_edges_removed"] += int(edge_index.size(1) - new_edges.size(1))
    stats["attention_edges_removed"] += int(attention_edge_index.size(1) - kept_attention.size(1))
    return z, new_pos, new_edges, new_attention, new_bonds


def _shuffle_context(settings, z, batch_mapping, target_node, masked, seeds):
    stats = settings.stats
    new_z = z.clone()
    visible_ids = torch.where(target_node & ~masked)[0]
    graphs = batch_mapping[visible_ids]
    unique, counts = torch.unique_consecutive(graphs, return_counts=True)
    for graph, nodes in zip(unique.tolist(), torch.split(visible_ids, counts.tolist())):
        if nodes.numel() < 2:
            stats["graphs_without_shuffle"] += 1
            continue
        permutation = torch.randperm(nodes.numel(), generator=_generator(seeds[graph], settings.mode))
        new_z[nodes] = z[nodes[permutation.to(nodes.device)]]
    stats["atoms_context_changed"] += int((new_z != z).sum())
    return new_z


def apply_coconut_counterfactual(
    settings: CounterfactualSettings,
    *,
    z: torch.Tensor,
    pos: torch.Tensor,
    edge_index: torch.Tensor,
    attention_edge_index: torch.Tensor,
    bond_edge_index: torch.Tensor,
    has_explicit_bonds: torch.Tensor,
    batch_mapping: torch.Tensor,
    mlm_mask: torch.Tensor,
    graph_domains: Sequence[str],
    eval_mask_seeds: Sequence[int],
    mol_ids: Optional[Sequence[str]] = None,
) -> CoconutCounterfactualInputs:
    """Build the encoder/ESA inputs of one batch for a ``coconut_*`` mode; inputs are never modified in place.

    ``z`` is the (masked) element token the encoder receives. The tensors are the encoder-level
    view of the batch (the compact view when a geometry-neutral graph view exists).
    """
    if not isinstance(settings, CounterfactualSettings) or settings.mode not in COCONUT_MODES:
        raise TypeError(f"apply_coconut_counterfactual needs CounterfactualSettings of a mode in {COCONUT_MODES}")
    domains = [canonical_domain(domain) for domain in graph_domains]
    seeds = [int(seed) for seed in eval_mask_seeds]
    _validate(settings, pos, edge_index, attention_edge_index, batch_mapping, mlm_mask, domains, seeds)
    num_nodes = pos.size(0)
    if z.dtype != torch.long or z.shape != (num_nodes,):
        raise ValueError("z must be a torch.long tensor with one element token per node")
    validate_graph_edges(bond_edge_index, batch_mapping, name="bond_edge_index")
    if (not isinstance(has_explicit_bonds, torch.Tensor) or has_explicit_bonds.dtype != torch.bool
            or has_explicit_bonds.shape != (len(domains),)):
        raise ValueError("has_explicit_bonds must be a torch.bool tensor with one value per graph")
    if mol_ids is not None and len(mol_ids) != len(domains):
        raise ValueError(f"mol_ids has {len(mol_ids)} entries for {len(domains)} graphs")

    target_graph = torch.tensor([d in settings.domains for d in domains], dtype=torch.bool, device=pos.device)
    target_node = target_graph[batch_mapping]
    masked = mlm_mask.to(pos.device) & target_node
    stats = settings.stats
    stats["batches_seen"] += 1  # includes batches without any COCONUT graph (pass-through)
    if not masked.any():
        return CoconutCounterfactualInputs(z, pos, edge_index, attention_edge_index, bond_edge_index)
    stats["batches"] += 1
    stats["masked_atoms"] += int(masked.sum())
    stats["graphs"] += int(torch.unique(batch_mapping[masked]).numel())

    if settings.mode == "coconut_context_shuffle":
        new_z = _shuffle_context(settings, z, batch_mapping, target_node, masked, seeds)
        return CoconutCounterfactualInputs(new_z, pos, edge_index, attention_edge_index, bond_edge_index)
    stats["single_atom_graphs"] += _check_bond_source(settings.mode, has_explicit_bonds, batch_mapping, masked, mol_ids)
    return CoconutCounterfactualInputs(*_hide(
        settings, z, pos, edge_index, attention_edge_index, bond_edge_index, batch_mapping, target_node, masked))
