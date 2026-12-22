"""Geometry hiding for masked COCONUT atoms: one function for training and evaluation.

Why: COCONUT masks an atom by element token 0 only. Its position, the radius edges around it, every
distance-derived feature and its explicit bonds stay visible, so the masked element can be read from
bond lengths and neighbour counts instead of from the molecule. ``core/coconut_counterfactual.py``
measures this on a frozen checkpoint (mode ``coconut_geometry_hidden``); the config switch
``coconut_masked_geometry_hiding`` trains with the same view. Both call ``hide_masked_coconut_geometry``,
so what a trained model sees and what the evaluation removes are the same tensors by construction.

What the encoder and ESA see of a masked COCONUT atom after this view:

* no position: the encoder position of a masked atom is the constant 0; the visible atoms of the graph
  are centred on their own centroid, so neither the masked coordinates nor a centre computed from them
  is left;
* no radius edge: every column of the encoder ``edge_index`` and of the ESA ``attention_edge_index`` that
  touches a masked atom is removed, so no RBF, no 3 A / cutoff neighbour count and no min/mean close
  distance of a masked atom, and none of its neighbours, contains a distance to it;
* explicit bonds only: the bonds of a masked atom are kept, made symmetric and unique, and added to the
  ESA attention edges (binary topology, no value). ``bond_edge_index`` (the encoder's chemical
  coordination = bond degree) is unchanged at level 1, so the valence of a masked atom stays visible.

Visible-visible edges, distances and features are unchanged (they are legitimate context, e.g. the angle
between two neighbours of the masked atom). Protein, RNA and UniMol graphs pass through untouched; the
domain gate is ``canonical_domain(...) == "coconut"``. ``batch.pos``, ``batch.z`` and the targets are never
passed in or modified: the distance losses keep the clean frame and the clean element targets.

Levels
------
Level 1 (``bond_drop_max == 0``) is the pure geometry hiding above.

Level 2 (``bond_drop_max > 0``, training only) additionally weakens the valence channel: for every
COCONUT graph of the call one probability ``p ~ U(0, bond_drop_max)`` is drawn, and every explicit bond
incident to a masked atom is dropped independently with probability ``p``. A bond is an undirected pair:
both directions leave ``bond_edge_index`` and neither direction is added to the ESA attention edges, so the
two lists stay consistent and the bond degree of the visible neighbour falls with it. A masked atom whose
bonds are all dropped keeps only its mask token and the molecule-global S layers.

The randomness is explicit: ``generator`` is a CPU ``torch.Generator`` supplied by the caller; the function
draws, in this order, ``p`` for the COCONUT graphs in ascending graph order (one ``torch.rand`` call) and then
one uniform per undirected bond pair incident to a masked atom, pairs sorted by ``(low atom, high atom)``
(one ``torch.rand`` call). Nothing else consumes it, so the same generator state and the same batch give the
same drops. The model builds the generator from the global torch RNG (seeded by the run seed and restored by
the resume checkpoints), see ``PretrainingESAModel._coconut_hiding_generator``. Level 2 with
``bond_drop_max == 0`` is level 1 and needs no generator.

Evaluation: the model passes ``bond_drop_max=0`` whenever it is not in training mode, so validation, test and
``core/evaluate_pretrain.py`` see level 1 (no bond drop) for a level-2 checkpoint. Reason: a drop of
bonds needs a draw, and any draw tied to the batch would make the metric depend on the batch composition,
while a per-molecule fixed-seed drop (e.g. from ``eval_mask_seed``) would score one random corrupted topology
per molecule instead of the topology the molecule has. Level 1 at evaluation is deterministic, equals the
view the counterfactual tool builds, and is the stronger input (all bonds present) the model was trained
to handle at ``p`` near 0. A loss measured under hiding is not comparable to the loss of a control model
that sees the masked geometry: the hidden task is harder by construction, so a higher loss or lower top-1
is the price of the removed channel, not a regression.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch

from core.metrics.domain_mlm_metrics import canonical_domain
from core.pretraining_config import validate_coconut_bond_drop_max
from data_loading.bond_contract import validate_graph_edges

TARGET_DOMAIN = "coconut"


@dataclass(frozen=True)
class HiddenCoconutView:
    """Encoder/ESA inputs of one batch after hiding; indices are those of the input tensors."""

    pos: torch.Tensor
    edge_index: torch.Tensor
    attention_edge_index: torch.Tensor
    bond_edge_index: torch.Tensor
    hidden_nodes: torch.Tensor  # masked atoms of COCONUT graphs (bool [N])
    stats: dict


def incident_mask(edge_index: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
    """Columns of ``edge_index`` with an endpoint in the boolean node mask ``nodes``."""
    return nodes[edge_index[0]] | nodes[edge_index[1]]


def symmetric_unique(edges: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Both directions of the undirected pairs of ``edges``, one column each, self loops dropped."""
    lo = torch.minimum(edges[0], edges[1])
    hi = torch.maximum(edges[0], edges[1])
    keys = torch.unique((lo * num_nodes + hi)[lo != hi])
    lo, hi = keys // num_nodes, keys % num_nodes
    return torch.stack((torch.cat((lo, hi)), torch.cat((hi, lo))))


def hide_masked_positions(
    pos: torch.Tensor, batch_mapping: torch.Tensor, target_node: torch.Tensor, masked: torch.Tensor
) -> torch.Tensor:
    """Encoder positions: atoms of the target graphs centred on their visible centroid, masked atoms at 0."""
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
    return new_pos


def check_explicit_bond_source(context, has_explicit_bonds, batch_mapping, masked, mol_ids) -> int:
    """Refuse a multi-atom graph with masked atoms and no explicit bonds; return the single-atom count.

    A single-atom graph has nothing to hide (no bond, no neighbour) and is counted, not refused.
    """
    num_graphs = has_explicit_bonds.numel()
    with_mask = torch.zeros(num_graphs, dtype=torch.bool, device=masked.device)
    with_mask[batch_mapping[masked]] = True
    without_bonds = with_mask & ~has_explicit_bonds
    sizes = torch.bincount(batch_mapping, minlength=num_graphs)
    refused = without_bonds & (sizes > 1)
    if bool(refused.any()):
        graph = int(torch.where(refused)[0][0])
        raise ValueError(
            f"{context} needs an explicit bond list: COCONUT graph without one has "
            f"{int(sizes[graph])} atoms; mol_id={mol_ids[graph] if mol_ids is not None else '?'} graph={graph}"
        )
    return int(without_bonds.sum())


def _check(name: str, condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"{name}: {message}")


def _validate_inputs(pos, edge_index, attention_edge_index, bond_edge_index, has_explicit_bonds, batch_mapping,
                     mlm_mask, graph_domains, mol_ids) -> None:
    _check("pos", pos.ndim == 2 and pos.size(1) == 3 and torch.is_floating_point(pos),
           "pos must be a floating tensor of shape [N, 3]")
    num_nodes = int(pos.size(0))
    _check("batch_mapping", batch_mapping.ndim == 1 and batch_mapping.numel() == num_nodes
           and batch_mapping.dtype == torch.long, "batch_mapping must be a torch.long tensor with one graph id per node")
    _check("mlm_mask", mlm_mask.dtype == torch.bool and mlm_mask.shape == (num_nodes,),
           "mlm_mask must be a torch.bool tensor with one value per node")
    if num_nodes:
        _check("batch_mapping", int(batch_mapping.min()) >= 0 and not bool((batch_mapping[1:] < batch_mapping[:-1]).any()),
               "graph ids must be non-negative and sorted (the nodes of a graph contiguous and ascending)")
    num_graphs = len(graph_domains)
    _check("graph_domains", not num_nodes or int(batch_mapping.max()) < num_graphs,
           f"graph_domains has {num_graphs} entries but graph ids reach {int(batch_mapping.max()) if num_nodes else -1}")
    _check("has_explicit_bonds", isinstance(has_explicit_bonds, torch.Tensor) and has_explicit_bonds.dtype == torch.bool
           and has_explicit_bonds.shape == (num_graphs,),
           f"has_explicit_bonds must be a torch.bool tensor with one value per graph ({num_graphs}), got "
           f"{getattr(has_explicit_bonds, 'dtype', None)} {tuple(getattr(has_explicit_bonds, 'shape', ()))}")
    if mol_ids is not None:
        _check("mol_ids", len(mol_ids) == num_graphs, f"mol_ids has {len(mol_ids)} entries for {num_graphs} graphs")
    validate_graph_edges(edge_index, batch_mapping, name="edge_index")
    validate_graph_edges(attention_edge_index, batch_mapping, name="attention_edge_index")
    validate_graph_edges(bond_edge_index, batch_mapping, name="bond_edge_index")
    if bond_edge_index.numel() and not bool(has_explicit_bonds[batch_mapping[bond_edge_index[0]]].all()):
        raise ValueError("has_explicit_bonds is false for a graph with explicit bonds")


def _dropped_pair_keys(pairs, batch_mapping, target_graph, bond_drop_max, generator, num_nodes):
    """Level 2: (sorted keys ``low * N + high`` of the undirected bond pairs to drop, number of pairs).

    ``pairs`` are the undirected pairs (low, high) of the bonds at masked atoms. Draw order: ``p`` per COCONUT
    graph (ascending graph id), then one uniform per pair in ascending key order.
    """
    coconut_graphs = torch.where(target_graph)[0]
    probability = torch.zeros(target_graph.numel(), dtype=torch.float32)
    probability[coconut_graphs.cpu()] = bond_drop_max * torch.rand(
        int(coconut_graphs.numel()), generator=generator, dtype=torch.float32)
    pair_keys = torch.unique(pairs[0] * num_nodes + pairs[1])
    draws = torch.rand(int(pair_keys.numel()), generator=generator, dtype=torch.float32)
    pair_graph = batch_mapping[pair_keys // num_nodes].cpu()
    return pair_keys[(draws < probability[pair_graph]).to(pair_keys.device)], int(pair_keys.numel())


def hide_masked_coconut_geometry(
    *,
    pos: torch.Tensor,
    edge_index: torch.Tensor,
    attention_edge_index: torch.Tensor,
    bond_edge_index: torch.Tensor,
    has_explicit_bonds: torch.Tensor,
    batch_mapping: torch.Tensor,
    mlm_mask: torch.Tensor,
    graph_domains: Sequence[str],
    mol_ids: Optional[Sequence[str]] = None,
    context: str = "coconut_masked_geometry_hiding",
    bond_drop_max: float = 0.0,
    generator: Optional[torch.Generator] = None,
) -> HiddenCoconutView:
    """Build the hidden view of the masked atoms of every COCONUT graph (see the module docstring).

    Inputs are encoder-level tensors (the compact view when a geometry-neutral graph view exists), never
    modified in place. ``context`` names the caller in error messages. ``bond_drop_max > 0`` needs a CPU
    ``generator`` (level 2); with 0 the function is deterministic and takes none. A call without any masked
    COCONUT atom returns the inputs unchanged.
    """
    bond_drop_max = validate_coconut_bond_drop_max(bond_drop_max, "bond_drop_max")
    if bond_drop_max > 0 and not isinstance(generator, torch.Generator):
        raise ValueError(f"{context}: bond_drop_max={bond_drop_max} needs a torch.Generator (the drops must be seeded)")
    domains = [canonical_domain(domain) for domain in graph_domains]
    _validate_inputs(pos, edge_index, attention_edge_index, bond_edge_index, has_explicit_bonds, batch_mapping,
                     mlm_mask, domains, mol_ids)
    num_nodes = int(pos.size(0))
    target_graph = torch.tensor([domain == TARGET_DOMAIN for domain in domains], dtype=torch.bool, device=pos.device)
    target_node = target_graph[batch_mapping] if num_nodes else torch.zeros(0, dtype=torch.bool, device=pos.device)
    masked = mlm_mask.to(pos.device) & target_node
    stats = {"masked_atoms": 0, "graphs": 0, "single_atom_graphs": 0, "atoms_hidden": 0, "encoder_edges_removed": 0,
             "attention_edges_removed": 0, "attention_bond_edges_added": 0, "bond_pairs_at_masked": 0,
             "bond_pairs_dropped": 0, "masked_atoms_without_bond": 0}
    if not bool(masked.any()):
        return HiddenCoconutView(pos, edge_index, attention_edge_index, bond_edge_index, masked, stats)
    stats["masked_atoms"] = int(masked.sum())
    stats["graphs"] = int(torch.unique(batch_mapping[masked]).numel())
    stats["single_atom_graphs"] = check_explicit_bond_source(context, has_explicit_bonds, batch_mapping, masked, mol_ids)

    new_pos = hide_masked_positions(pos, batch_mapping, target_node, masked)
    new_edges = edge_index[:, ~incident_mask(edge_index, masked)]
    kept_attention = attention_edge_index[:, ~incident_mask(attention_edge_index, masked)]
    at_masked = incident_mask(bond_edge_index, masked)
    incident_bonds = bond_edge_index[:, at_masked]
    new_bonds = bond_edge_index
    if bond_drop_max > 0:
        pairs = symmetric_unique(incident_bonds, num_nodes)
        pairs = pairs[:, pairs[0] < pairs[1]]
        dropped_keys, considered = _dropped_pair_keys(
            pairs, batch_mapping, target_graph, bond_drop_max, generator, num_nodes)
        lo = torch.minimum(bond_edge_index[0], bond_edge_index[1])
        hi = torch.maximum(bond_edge_index[0], bond_edge_index[1])
        gone = torch.isin(lo * num_nodes + hi, dropped_keys) & (lo != hi)
        new_bonds = bond_edge_index[:, ~gone]
        incident_bonds = bond_edge_index[:, at_masked & ~gone]
        stats["bond_pairs_at_masked"] = considered
        stats["bond_pairs_dropped"] = int(dropped_keys.numel())
    added = symmetric_unique(incident_bonds, num_nodes)
    if bond_drop_max == 0:
        stats["bond_pairs_at_masked"] = int(added.size(1) // 2)
    new_attention = torch.cat((kept_attention, added), dim=1)

    has_bond = torch.zeros(num_nodes, dtype=torch.bool, device=pos.device)
    has_bond[new_bonds[0]] = True
    stats["atoms_hidden"] = stats["masked_atoms"]
    stats["encoder_edges_removed"] = int(edge_index.size(1) - new_edges.size(1))
    stats["attention_edges_removed"] = int(attention_edge_index.size(1) - kept_attention.size(1))
    stats["attention_bond_edges_added"] = int(added.size(1))
    stats["masked_atoms_without_bond"] = int((masked & ~has_bond).sum())
    return HiddenCoconutView(new_pos, new_edges, new_attention, new_bonds, masked, stats)
