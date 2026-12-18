"""Extract and cache chain embeddings for a downstream task (GPU workload; user-run via Make).

    python -m downstream.embed --task ec --model current_best --device cuda:0
    python -m downstream.embed --task lba --model current_best --device cuda:0 [--representation joint]
    python -m downstream.embed --task npass_ptp1b --model current_best --device cuda:0 --split-tag seed0
    python -m downstream.embed --task rnalig_robin --model current_best --device cuda:0 --split-tag random
    python -m downstream.embed --task ec --model current_best --random-init --device cuda:0
    python -m downstream.embed --task ec --model current_best --layer-depths --device cuda:0
    python -m downstream.embed --task ec --model esm2_t12_35M_UR50D --hf-cache-dir DIR --device cuda:0
    python -m downstream.embed --task ec --model saprot_650m_pdb --hf-cache-dir DIR --device cuda:0

SaProt reads the Foldseek 3Di cache of ``downstream.baselines.foldseek_3di``
(``<data_root>/foldseek_3di_<processed_revision>/<split>.json`` unless ``--foldseek-3di-dir`` is given);
the cache must describe the same processed split (sha256 and chain list).

Writes ``outputs/downstream/<task>/<model_id>/embeddings/<split>.npz`` (chains,
labels, one ``emb_<pooling>`` array per pooling) plus a ``.json`` provenance
record; existing files are never overwritten. A task with one split per seed (NPASS) needs ``--split-tag seed<k>``
and writes ``<tag>.<split>.npz``; LBA writes ``<split tag>.<representation>.<split>.npz``. A pair task (RNA-ligand) needs
``--split-tag`` (one of its fixed splits), writes ``<tag>.<split>.npz`` and embeds the distinct RNA graphs and ligand graphs
of the split once each; the stored feature of a pair is ``[r, l, r*l]`` (``pair_rna_index`` / ``pair_ligand_index`` name the
entities).

``--layer-depths`` (diagnostic, MIND encoders, plain per-chain tasks) stores ``mean_atoms`` and the same mean over atoms at every
ESA depth, ``mean_atoms_d0`` (block input) .. ``mean_atoms_d<L>`` (``downstream.common.encoder.BlockStateCapture``; the last
depth equals ``mean_atoms``), from one forward pass; probe a depth with ``downstream.probe --pooling mean_atoms_d<k>``.
Depth embeddings are not ledger cells: use a separate ``--outputs-root`` and never ingest it into the ledger.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import torch

from core.deterministic import enable_deterministic_algorithms
from downstream.baselines import esm2, foldseek_3di, saprot
from downstream.common import encoder as mind_encoder
from downstream.common import split_replicates
from downstream.common.registry import (
    RANDOM_INIT_SUFFIX, embeddings_path, git_commit, resolve_model, sha256_file,
)
from downstream.tasks import TASKS, load_task


def batches_by_atoms(split, model_config, *, seed: int, max_atoms: int):
    """Yield ``(indices, samples)`` in stored order with at most ``max_atoms`` nodes per batch."""
    indices, samples, atoms = [], [], 0
    for index, sample in split.iter_runtime(model_config, seed=seed):
        if samples and atoms + sample.num_nodes > max_atoms:
            yield indices, samples
            indices, samples, atoms = [], [], 0
        indices.append(index)
        samples.append(sample)
        atoms += sample.num_nodes
    if samples:
        yield indices, samples


def embed_split_mind(model, split, device, *, seed: int, poolings: Sequence[str],
                     max_atoms: int, layer_depths: bool = False) -> Dict[str, np.ndarray]:
    """Chain embeddings ``{pooling: [num_chains, D]}`` for one processed split.

    ``layer_depths`` (off by default) makes ``poolings`` the names of ``mind_encoder.layer_pooling_names``: the mean over
    atoms of the standard read-out and of every ESA depth, from one forward pass per batch."""
    per_sample = {mode: [None] * len(split) for mode in poolings}
    for indices, samples in batches_by_atoms(split, model.config, seed=seed, max_atoms=max_atoms):
        if layer_depths:
            pooled = mind_encoder.embed_batch_depths(model, samples, device)
            if sorted(pooled) != sorted(poolings):
                raise ValueError(f"layer-wise embedding returned {sorted(pooled)}, expected {sorted(poolings)}")
        else:
            pooled = mind_encoder.embed_batch(model, samples, device, poolings)
        for mode, values in pooled.items():
            for row, index in enumerate(indices):
                per_sample[mode][index] = values[row].numpy()
    return {mode: split.chain_embeddings(np.stack(rows)) for mode, rows in per_sample.items()}


def embed_pair_split(model, split, device, *, seed: int, poolings: Sequence[str], max_atoms: int):
    """``({pooling: [pairs, 3D]}, extra arrays)`` of a pair split: ``[r, l, r*l]`` from the pooled distinct entities.

    The RNA graphs and the ligand graphs are embedded in separate batches (one domain per batch); every entity once,
    however many pairs use it.
    """
    rna = embed_split_mind(model, split.rna_view, device, seed=seed, poolings=poolings, max_atoms=max_atoms)
    ligand = embed_split_mind(model, split.ligand_view, device, seed=seed, poolings=poolings, max_atoms=max_atoms)
    arrays = {mode: split.pair_embeddings(rna[mode], ligand[mode]) for mode in poolings}
    extra = {"pair_rna_index": split.rna_index, "pair_ligand_index": split.ligand_index}
    return arrays, extra


def embed_split_residues(model, split, device, *, seed: int, modes: Sequence[str], max_atoms: int):
    """Residue vectors of the labelled residues of a per-residue split.

    Returns ``({mode: [num_labelled_residues, D]}, labelled_rows_in_masked_blocks)`` in the row order of
    ``split.labels`` / ``split.row_chains`` (sample order, residue order). Unlabelled residues are graph context only.
    """
    rows = {mode: [] for mode in modes}
    masked_rows = 0
    for indices, samples in batches_by_atoms(split, model.config, seed=seed, max_atoms=max_atoms):
        states, _, masked = mind_encoder.embed_residues(model, samples, device, modes)
        counts = [int(split.sample_residues[i]) for i in indices]
        if sum(counts) != len(masked):
            raise ValueError(f"{split.path}: batch has {len(masked)} residues, the processed split lists {sum(counts)}")
        start = 0
        for index, count in zip(indices, counts):
            labelled = (split.sample_labels[index] >= 0).numpy()
            for mode in modes:
                rows[mode].append(states[mode][start:start + count].numpy()[labelled])
            masked_rows += int(masked[start:start + count].numpy()[labelled].sum())
            start += count
    out = {mode: np.concatenate(parts) for mode, parts in rows.items()}
    if any(len(v) != len(split.labels) for v in out.values()):
        raise ValueError(f"{split.path}: embedded {len(next(iter(out.values())))} residues, expected {len(split.labels)}")
    return out, masked_rows


def check_sibling_init_fingerprints(task: str, model_id: str, prefix: str, splits: Sequence[str],
                                    fingerprint: str, *, root=None) -> None:
    """Refuse to add a split to random-init embeddings that were built from other initial weights.

    Every existing ``.json`` of the same task, model id and split prefix must record
    ``fingerprint``; a record without one (written before fingerprints were recorded)
    cannot be verified and also raises."""
    for split in splits:
        record = embeddings_path(task, model_id, f"{prefix}{split}", root=root).with_suffix(".json")
        if not record.is_file():
            continue
        found = json.loads(record.read_text()).get("init_fingerprint")
        if found != fingerprint:
            raise ValueError(f"{record} records init_fingerprint {found!r}, but this random-init encoder has "
                             f"{fingerprint!r}: the splits would come from different weights. Embed every split "
                             "again under a new OUTPUTS_ROOT (or move this model's embeddings away).")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument("--model", required=True, help="snapshot name/alias, or an ESM-2 / SaProt name")
    parser.add_argument("--random-init", action="store_true", help="same architecture, untrained weights")
    parser.add_argument("--init-seed", type=int, default=0)
    parser.add_argument("--splits", nargs="+", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--outputs-root", type=Path, default=None)
    parser.add_argument("--hf-cache-dir", default=None, help="required for ESM-2 and SaProt")
    parser.add_argument("--foldseek-3di-dir", type=Path, default=None,
                        help="SaProt 3Di cache directory (default <data_root>/foldseek_3di_<processed_revision>)")
    parser.add_argument("--hf-local-files-only", action="store_true")
    parser.add_argument("--esm-batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=8, help="CPU threads for torch; the machine is shared with training runs")
    parser.add_argument("--split-tag", default=None,
                        help="LBA: identity30 (default) | identity60; NPASS: seed<k> (required); RNA-ligand: one of "
                             "random | rna | mol | both (required)")
    parser.add_argument("--representation", default=None, help="LBA only: joint (default) | separate")
    parser.add_argument("--layer-depths", action="store_true",
                        help="diagnostic: also store the mean_atoms embedding at every ESA depth (mean_atoms_d0..d<L>)")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    torch.set_num_threads(args.threads)

    task = load_task(args.task)
    if args.model in saprot.SAPROT_MODELS and args.task != "ec":
        parser.error("SaProt needs a Foldseek 3Di cache, which exists for the ec task only")
    config = task.load_task_config(task.TASK_YAML, data_root=args.data_root)
    per_residue = bool(getattr(task, "PER_RESIDUE", False))
    if per_residue and (args.model in saprot.SAPROT_MODELS or args.model in esm2.ESM2_MODELS):
        parser.error("per-residue tasks (ss_q3, ss_q8) embed MIND snapshots only")
    replicated = split_replicates.is_replicated(config)
    pair = bool(getattr(task, "PAIR", False))
    if pair and (args.model in saprot.SAPROT_MODELS or args.model in esm2.ESM2_MODELS):
        parser.error("pair tasks embed MIND snapshots only")
    if args.representation and args.task != "lba":
        parser.error("--representation applies to the lba task only")
    if args.split_tag and args.task != "lba" and not replicated and not getattr(task, "SPLIT_TAGGED", False):
        parser.error("--split-tag applies to the lba task, to tasks with fixed split tags and to tasks with one split "
                     "per seed only")
    if args.layer_depths and (args.model in saprot.SAPROT_MODELS or args.model in esm2.ESM2_MODELS or pair or per_residue
                              or args.task == "lba"):
        parser.error("--layer-depths applies to MIND snapshots on plain per-chain tasks only (no ESM-2 / SaProt, pair, "
                     "per-residue or lba tasks)")
    ProcessedSplit = task.ProcessedSplit
    split_kwargs, embedding_prefix = {}, ""
    if replicated:
        split_tag, representation = args.split_tag, None
        if split_tag not in config["split_tags"]:
            parser.error(f"--split-tag must be one of {config['split_tags']} (the split of run seed k is seed<k>)")
        embedding_prefix = f"{split_tag}."
        processed_dir = lambda cfg: task.processed_dir(cfg, split_tag)  # noqa: E731
    elif getattr(task, "SPLIT_TAGGED", False):
        split_tag, representation = args.split_tag, None
        if split_tag not in config["split_tags"]:
            parser.error(f"--split-tag must be one of {config['split_tags']} (the fixed splits of {args.task})")
        embedding_prefix = f"{split_tag}."
        processed_dir = lambda cfg: task.processed_dir(cfg, split_tag)  # noqa: E731
    elif args.task == "lba":
        split_tag = args.split_tag or config["primary_split_tag"]
        representation = args.representation or config["representation"]
        if representation not in config["representations"]:
            parser.error(f"--representation must be one of {config['representations']}")
        split_kwargs = {"representation": representation}
        # Split tag and representation change the data, so they must not share
        # an embeddings directory with another combination.
        embedding_prefix = f"{split_tag}.{representation}."
        processed_dir = lambda cfg: task.processed_dir(cfg, split_tag)  # noqa: E731
    else:
        split_tag = representation = None
        processed_dir = task.processed_dir
    device = torch.device(args.device)
    if device.type == "cuda":
        enable_deterministic_algorithms()
    seed = int(config["embedding"]["seed"])
    is_esm = args.model in esm2.ESM2_MODELS
    is_saprot = args.model in saprot.SAPROT_MODELS
    provenance = {"task": args.task, "started_utc": datetime.now(timezone.utc).isoformat(),
                  "git": git_commit(), "device": str(device), "seed": seed,
                  "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    if is_esm:
        if args.random_init:
            parser.error("--random-init applies to MIND snapshots only")
        if not args.hf_cache_dir:
            parser.error("--hf-cache-dir is required for ESM-2 (the default HF cache is not writable)")
        tokenizer, model = esm2.load_esm2(args.model, device, cache_dir=args.hf_cache_dir,
                                          local_files_only=args.hf_local_files_only)
        model_id, poolings = args.model, [esm2.POOLING]
        provenance.update(model=esm2.ESM2_MODELS[args.model],
                          hf_revision=getattr(model.config, "_commit_hash", None))
    elif is_saprot:
        if args.random_init:
            parser.error("--random-init applies to MIND snapshots only")
        if not args.hf_cache_dir:
            parser.error("--hf-cache-dir is required for SaProt (the default HF cache is not writable)")
        three_di_dir = args.foldseek_3di_dir or foldseek_3di.cache_dir(config)
        tokenizer, model = saprot.load_saprot(args.model, device, cache_dir=args.hf_cache_dir,
                                              local_files_only=args.hf_local_files_only)
        model_id, poolings = args.model, [saprot.POOLING]
        provenance.update(model=saprot.SAPROT_MODELS[args.model],
                          hf_revision=getattr(model.config, "_commit_hash", None),
                          structure_tokens="<AA><3Di lower>; '#' for MIND-masked residues and residues "
                                           "without a Foldseek state")
    else:
        if device.type != "cuda":
            parser.error("the MIND encoder needs CUDA (flash_varlen attention has no CPU kernel)")
        resolved = resolve_model(args.model, root=args.outputs_root)
        model = mind_encoder.load_mind_encoder(str(resolved.ckpt_path), device,
                                               random_init=args.random_init, init_seed=args.init_seed,
                                               domains=mind_encoder.geometry_domains(config.get("modality")))
        model_id = resolved.model_id
        if args.random_init:
            model_id += RANDOM_INIT_SUFFIX + (f"_s{args.init_seed}" if args.init_seed else "")
        poolings = list(config["embedding"]["poolings"])
        if args.layer_depths:
            poolings = mind_encoder.layer_pooling_names(model)
        if args.task == "lba" and representation == "separate":
            poolings = list(config["embedding"]["poolings_separate"])
        provenance.update(model_ref=args.model, snapshot=resolved.model_id, sha256=resolved.card["sha256"],
                          random_init=args.random_init, init_seed=args.init_seed)
        if args.layer_depths:
            provenance.update(layer_depths=True, esa_blocks=len(model.esa_backbone.encoder),
                              layer_depth_definition="depth 0 = ESA input rows X; depth k = block_k output + X "
                                                     "(the model read-out enc + X on an encoder cut after block k)")
        if args.random_init:
            provenance["init_fingerprint"] = mind_encoder.init_fingerprint(model)
            check_sibling_init_fingerprints(args.task, model_id, embedding_prefix, config["splits"],
                                            provenance["init_fingerprint"], root=args.outputs_root)

    for split_name in args.splits or config["splits"]:
        out = embeddings_path(args.task, model_id, f"{embedding_prefix}{split_name}", root=args.outputs_root)
        if out.exists():
            raise FileExistsError(f"refusing to overwrite {out}")
        source = processed_dir(config) / f"{split_name}.pt"
        split = ProcessedSplit(source, **split_kwargs)
        processed_sha256 = sha256_file(source)
        split_provenance = {}
        started = time.monotonic()
        if is_saprot:
            cache = three_di_dir / f"{split_name}.json"
            records, cache_provenance = foldseek_3di.load_cache(cache, split.chains, split.sequences)
            if cache_provenance["processed_sha256"] != processed_sha256:
                raise ValueError(f"{cache} was built from another version of {source}")
            tokens = saprot.split_tokens(records)
            split_provenance = dict(
                foldseek_3di=str(cache), foldseek_3di_sha256=sha256_file(cache),
                foldseek_version=cache_provenance["foldseek_version"],
                structure_unknown_fraction=round(sum(t.endswith("#") for c in tokens for t in c)
                                                 / sum(len(c) for c in tokens), 6))
            arrays = {saprot.POOLING: saprot.embed_tokens(tokenizer, model, tokens, device,
                                                          batch_size=args.esm_batch_size)}
        elif is_esm:
            arrays = {esm2.POOLING: esm2.embed_sequences(tokenizer, model, split.sequences, device,
                                                       batch_size=args.esm_batch_size)}
        elif pair:
            arrays, pair_extra = embed_pair_split(model, split, device, seed=seed, poolings=poolings,
                                                  max_atoms=int(config["embedding"]["max_atoms_per_batch"]))
            split_provenance = {"pair_feature": list(config["pair_feature"]), "rnas": len(split.rna_view),
                                "ligands": len(split.ligand_view),
                                "entities_sha256": dict(split.schema["entities_sha256"])}
        elif per_residue:
            arrays, masked_rows = embed_split_residues(model, split, device, seed=seed, modes=poolings,
                                                       max_atoms=int(config["embedding"]["max_atoms_per_batch"]))
            split_provenance = {"coverage": split.coverage, "labelled_rows_in_masked_blocks": masked_rows,
                                "label_set": split.label_set, "rows": len(split.labels)}
        else:
            arrays = embed_split_mind(model, split, device, seed=seed, poolings=poolings,
                                      max_atoms=int(config["embedding"]["max_atoms_per_batch"]),
                                      layer_depths=args.layer_depths)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, chains=split.row_chains if per_residue else np.array(split.chains), labels=np.asarray(split.labels),
                 **({"residue_index": split.row_residue_index} if per_residue else {}),  # unique row key with the chain id
                 **{f"emb_{mode}": value for mode, value in arrays.items()}, **(pair_extra if pair else {}))
        if pair:
            split_provenance["embedding_sha256"] = sha256_file(out)
        record = dict(provenance, **split_provenance, split=split_name, split_tag=split_tag,
                      representation=representation, model_id=model_id, processed=str(source),
                      processed_sha256=processed_sha256, chains=len(split.chains),
                      poolings=sorted(arrays), dim=int(next(iter(arrays.values())).shape[1]),
                      seconds=round(time.monotonic() - started, 1))
        out.with_suffix(".json").write_text(json.dumps(record, indent=1))
        print(json.dumps(record), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
