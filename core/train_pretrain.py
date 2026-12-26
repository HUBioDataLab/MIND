
import sys
import os
import argparse
import copy
import json
import math
import re
import socket
import torch
import wandb
import numpy as np
import pytorch_lightning as pl
import yaml

from datetime import datetime, timezone
from pathlib import Path
import torch
torch.manual_seed(42)
from torch_geometric.loader import DataLoader as GeometricDataLoader
from torch.utils.data import DataLoader
from torch.utils.data import Subset, random_split
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, TQDMProgressBar, Callback, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger, WandbLogger

# Imports from this project
sys.path.append(os.path.realpath("."))

# Add parent directory to path for imports (relative to current file)
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from core.pretraining_model import PretrainingESAModel, PretrainingConfig, create_pretraining_config
from core.pretraining_config import check_yaml_keys, load_config_yaml
from core.batch_statistics_callback import BatchStatisticsCallback
from core.milestone_checkpoint import MilestoneCheckpoint
from core import launch_guard
from core.resume_checkpoint import ResumeCheckpoint, ResumeIdentityError, check_resume_identity
from core.metrics.rna_per_atom_metrics_callback import PerAtomMetricsCallback
from core.metrics.protein_per_atom_metrics_callback import ProteinPerAtomMetricsCallback
from core.metrics.virtual_slot_diagnostics_callback import (
    VirtualSlotDiagnosticsCallback,
)
from core.metrics.domain_mlm_metrics_callback import DomainMLMMetricsCallback
from core import lr_schedule
from core.convergence_stopping import ConvergenceStopping
from data_loading.cache_to_pyg import OptimizedUniversalQM9Dataset
from data_loading.pretraining_transforms import MaskAtomTypes, AddRandomNoise
from data_loading.chunk_names import is_staging_chunk_dir
from data_loading.chunk_sampler import ChunkAwareSampler
from data_loading.corpus_exclusions import (
    corpus_exclusions_from_config_value, enforce_manifest_pin, verify_manifest_identity)
from data_loading.dynamic_chunk_sampler import DynamicChunkAwareBatchSampler
from data_loading.pt_schema import edge_free_runtime_contract_from_config
from data_loading.improved_dynamic_sampler import ImprovedDynamicBatchSampler
from data_loading.protein_dynamic_random_edges import OptimizedProteinDynamicRandomEdges
from torch_geometric.transforms import Compose
from glob import glob

os.environ["WANDB__SERVICE_WAIT"] = "500"

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def create_pretraining_data_transforms(config: PretrainingConfig):
    """Create data transforms for pretraining"""
    transforms = []

    # Add dynamic random edges transform if enabled
    # This generates different random edges each epoch to prevent bias
    use_dynamic_random_edges = getattr(config, 'use_dynamic_random_edges', False)
    if use_dynamic_random_edges:
        num_random_edges = getattr(config, 'num_random_edges', 8)
        random_edge_min_distance = getattr(config, 'random_edge_min_distance', 10.0)
        replace_existing = getattr(config, 'replace_existing_random_edges', False)

        print(f"⚡ Dynamic Random Edges enabled:")
        print(f"   - Edges per CA atom: {num_random_edges}")
        print(f"   - Min distance: {random_edge_min_distance}Å")
        print(f"   - Replace existing: {replace_existing}")
        print(f"   - Different edges each epoch (prevents bias)")

        sequence_neighbors_k = getattr(config, 'sequence_neighbors_k', 3)
        transforms.append(OptimizedProteinDynamicRandomEdges(
            num_random_edges=num_random_edges,
            min_distance=random_edge_min_distance,
            sequence_neighbors_k=sequence_neighbors_k,
            replace_existing_random_edges=replace_existing,
            seed=None  # None = different edges each epoch
        ))

    # Add the per-sample atom transform only when no domain needs batch-time
    # block masking. Protein/RNA block modes must see the collated graph and
    # block indices before making their single shared selection.
    uses_batch_time_block_mlm = (
        getattr(config, 'protein_block_mlm', False)
        or getattr(config, 'rna_block_mlm', False)
    )
    if "mlm" in config.pretraining_tasks and not uses_batch_time_block_mlm:
        mask_ratio = getattr(config, 'mlm_mask_ratio', 0.15)
        coconut_mask_ratio = getattr(config, 'coconut_mask_ratio', mask_ratio)
        coconut_masking_method = getattr(config, 'coconut_masking_method', 'random_atom')
        coconut_num_random_walks = getattr(config, 'coconut_num_random_walks', 1)
        transforms.append(MaskAtomTypes(
            mask_ratio=mask_ratio,
            mask_token=0,
            coconut_mask_ratio=coconut_mask_ratio,
            coconut_masking_method=coconut_masking_method,
            coconut_num_random_walks=coconut_num_random_walks,
        ))

    # Add coordinate denoising transform (noise on pos, clean_pos + coord_mask)
    if "coordinate_denoising" in config.pretraining_tasks:
        noise_std = getattr(config, 'coordinate_denoising_noise_std', 0.1)
        mask_ratio = getattr(config, 'coordinate_denoising_mask_ratio', 0.15)
        coconut_mask_ratio = getattr(config, 'coconut_mask_ratio', mask_ratio)
        coconut_masking_method = getattr(config, 'coconut_masking_method', 'random_atom')
        coconut_num_random_walks = getattr(config, 'coconut_num_random_walks', 1)
        transforms.append(AddRandomNoise(
            noise_std=noise_std,
            mask_ratio=mask_ratio,
            coconut_mask_ratio=coconut_mask_ratio,
            coconut_masking_method=coconut_masking_method,
            coconut_num_random_walks=coconut_num_random_walks,
        ))

    return Compose(transforms) if len(transforms) > 0 else None


# Config dataset keys whose chunk metadata uses a different dataset_type name.
METADATA_DOMAIN_NAMES = {'pdb': 'protein', 'metabolite': 'coconut'}
SPLIT_NAMES = ('train', 'val', 'test')


def _discover_chunk_files(label: str, chunk_dir: str, chunk_range) -> list:
    """Return the data PT of each ``<chunk_dir>_chunk_*`` directory (sorted by name)."""
    if not chunk_dir:
        print(f"⚠️  {label.upper()}: chunk_dir not specified")
        return []
    dataset_dir_path = Path(chunk_dir)
    if is_staging_chunk_dir(dataset_dir_path):
        # the same rule as for the globbed siblings: a staging directory is never read as data
        raise ValueError(f"{label}: chunk_dir {chunk_dir} is a staging directory of an unfinished chunk (a builder "
                         "is writing, or one was interrupted); name the finished chunk or the prefix")
    parent_dir = dataset_dir_path.parent
    base_name = dataset_dir_path.name
    chunk_dirs = sorted(list(parent_dir.glob(f"{base_name}_chunk_*")))
    staging = [path for path in chunk_dirs if is_staging_chunk_dir(path)]
    if staging:
        print(f"⚠️  {label.upper()}: {len(staging)} unfinished chunk director{'y' if len(staging) == 1 else 'ies'} "
              f"ignored (a builder is writing, or one was interrupted): {', '.join(p.name for p in staging[:3])}"
              + (" ..." if len(staging) > 3 else ""))
        chunk_dirs = [path for path in chunk_dirs if path not in staging]
    if not chunk_dirs:
        if not dataset_dir_path.exists():
            print(f"⚠️  {label.upper()}: chunk_dir not found: {chunk_dir} (and no chunk directories found)")
            return []
        # Try loading from the directory itself (non-chunked)
        processed_dir = dataset_dir_path / "processed"
        if processed_dir.exists():
            pt_files = [f for f in processed_dir.glob("*.pt")
                        if 'pre_filter' not in f.name and 'pre_transform' not in f.name]
            if pt_files:
                print(f"   ✓ {label.upper()}: {pt_files[0].name} (single file)")
                return [str(pt_files[0])]
        print(f"⚠️  {label.upper()}: No chunks or processed files found in {chunk_dir}")
        return []

    # Apply chunk_range filter if specified (inclusive [start, end]; null = use all)
    num_chunks_total = len(chunk_dirs)
    if chunk_range is not None and isinstance(chunk_range, (list, tuple)) and len(chunk_range) >= 2:
        start, end = int(chunk_range[0]), int(chunk_range[1])
        chunk_dirs = chunk_dirs[start : end + 1]
        if not chunk_dirs:
            print(f"⚠️  {label.upper()}: chunk_range [{start}, {end}] yielded no chunks (have {num_chunks_total} total)")
            return []
        print(f"   📌 {label.upper()}: using chunks {start}..{end} ({len(chunk_dirs)} of {num_chunks_total})")

    # Collect .pt files from the finished chunks (staging directories were dropped above).
    dtype_chunks = []
    for chunk_dir_path in chunk_dirs:
        processed_dir = chunk_dir_path / "processed"
        if processed_dir.exists():
            pt_files = [f for f in processed_dir.glob("*.pt")
                        if 'pre_filter' not in f.name and 'pre_transform' not in f.name]
            if pt_files:
                dtype_chunks.append(str(pt_files[0]))
                continue
        raise FileNotFoundError(f"{label}: chunk directory {chunk_dir_path} has no processed data file")
    if dtype_chunks:
        print(f"   ✓ {label.upper()}: {len(dtype_chunks)} chunks loaded")
    return dtype_chunks


def _inventory_chunk_files(chunk_dir: str) -> list:
    """Data PT of every finished ``<chunk_dir>_chunk_*`` directory, ignoring ``chunk_range`` and printing nothing."""
    dataset_dir_path = Path(chunk_dir)
    chunk_dirs = sorted(dataset_dir_path.parent.glob(f"{dataset_dir_path.name}_chunk_*"))
    found = []
    for chunk_dir_path in chunk_dirs:
        if is_staging_chunk_dir(chunk_dir_path):
            continue
        pt_files = [f for f in (chunk_dir_path / "processed").glob("*.pt")
                    if 'pre_filter' not in f.name and 'pre_transform' not in f.name]
        if pt_files:
            found.append(str(pt_files[0]))
    return found


def corpus_exclusion_dataset_kwargs(multi_domain_config: dict, loaded_chunk_files: list,
                                    selected_dataset_keys=None):
    """Return ``(manifest, LazyUniversalDataset kwargs)`` for ``multi_domain.corpus_exclusions``.

    The default (key absent or null) returns ``(None, {})``: no keyword reaches the dataset and
    nothing changes. Otherwise the manifest is read and validated, and the inventory of chunks that
    exist for each manifest domain but are not loaded (other splits, chunks outside ``chunk_range``)
    is listed so the dataset can tell ids in unloaded chunks from ids that exist nowhere.

    ``selected_dataset_keys`` (default None = every enabled dataset, as in training) limits the build-identity
    check and the inventory to the ``multi_domain.datasets`` keys that are actually opened (offline evaluation of
    some domains). Every selected domain keeps the full check; an unselected domain is not touched on disk and the
    dataset reports it as ``domain_loaded: false``.
    """
    manifest = corpus_exclusions_from_config_value(multi_domain_config.get('corpus_exclusions'))
    if manifest is None:
        return None, {}
    loaded = {str(Path(f).resolve()) for f in loaded_chunk_files}
    inventory = {}
    identity_dirs = {}
    unimol_prefix = None
    for dtype, dtype_config in multi_domain_config['datasets'].items():
        domain = METADATA_DOMAIN_NAMES.get(dtype, dtype)
        if not dtype_config.get('enabled', False) or domain not in manifest.mol_ids:
            continue
        if selected_dataset_keys is not None and dtype not in selected_dataset_keys:
            continue
        splits_config = dtype_config.get('splits')
        split_dirs = ({name: (splits_config.get(name) or {}).get('chunk_dir') for name in ('train', 'val', 'test')}
                      if splits_config is not None else None)
        identity_dirs[domain] = split_dirs if split_dirs is not None and all(split_dirs.values()) else None
        if domain == 'unimol' and identity_dirs[domain] is not None and split_dirs['train'].endswith('_train'):
            unimol_prefix = split_dirs['train'][:-len('_train')]
        chunk_dirs = ([s['chunk_dir'] for s in splits_config.values() if s is not None and s.get('chunk_dir')]
                      if splits_config is not None else [dtype_config.get('chunk_dir', '')])
        for chunk_dir in chunk_dirs:
            if not chunk_dir:
                continue
            for pt_file in _inventory_chunk_files(chunk_dir):
                if str(Path(pt_file).resolve()) not in loaded:
                    inventory.setdefault(domain, [])
                    if pt_file not in inventory[domain]:
                        inventory[domain].append(pt_file)
    # The recorded build/plan/metadata identity must equal that of the data opened here (fails on any difference).
    verify_manifest_identity(manifest, identity_dirs, unimol_build_prefix=unimol_prefix)
    return manifest, {
        'excluded_ids_by_domain': manifest.mol_ids,
        'exclusion_inventory_chunk_files': inventory,
    }


def corpus_exclusion_provenance(manifest, dataset) -> dict:
    """Manifest path, sha256, requested ids and the dataset's per-domain exclusion report."""
    return {
        'manifest': manifest.path,
        'sha256': manifest.sha256,
        'requested_ids_by_domain': manifest.requested_counts(),
        'verified_identity': manifest.verified_identity,
        'per_domain': dataset.corpus_exclusion_report,
    }


def load_universal_dataset(config: PretrainingConfig, dataset_name: str, dataset_dir: str):
    """
    Load universal dataset with optimized caching.

    Automatically detects chunked datasets and uses LazyUniversalDataset
    for memory-efficient loading.

    Supports multi-domain training when config.multi_domain.enabled = True
    """
    # Create transform
    transforms = create_pretraining_data_transforms(config)

    # Check if multi-domain mode is enabled
    multi_domain_config = getattr(config, 'multi_domain', None)
    is_multi_domain = multi_domain_config and multi_domain_config.get('enabled', False)

    if is_multi_domain:
        print("=" * 60)
        print("🌐 MULTI-DOMAIN MODE ENABLED")
        print("=" * 60)

        from data_loading.lazy_universal_dataset import LazyUniversalDataset

        # Collect chunks from all enabled dataset types
        all_chunk_files = []
        enabled_types = []

        chunk_split_tags = []
        for dtype, dtype_config in multi_domain_config['datasets'].items():
            if not dtype_config.get('enabled', False):
                continue

            splits_config = dtype_config.get('splits')
            if splits_config is not None:
                # Fixed splits: every chunk of a split prefix belongs to that split.
                if dtype_config.get('chunk_dir') or dtype_config.get('chunk_range') is not None:
                    raise ValueError(
                        f"{dtype}: use either 'splits' or 'chunk_dir'/'chunk_range', not both"
                    )
                unknown = set(splits_config) - set(SPLIT_NAMES)
                if unknown or 'train' not in splits_config:
                    raise ValueError(
                        f"{dtype}: 'splits' needs a train entry and only "
                        f"{SPLIT_NAMES} keys, got {sorted(splits_config)}"
                    )
                for split in SPLIT_NAMES:
                    split_config = splits_config.get(split)
                    if split_config is None:
                        continue
                    split_files = _discover_chunk_files(
                        f"{dtype}/{split}",
                        split_config.get('chunk_dir', ''),
                        split_config.get('chunk_range'),
                    )
                    if not split_files:
                        raise FileNotFoundError(f"{dtype}/{split}: no chunks found")
                    all_chunk_files.extend(split_files)
                    chunk_split_tags.extend([split] * len(split_files))
                enabled_types.append(dtype)
                continue

            dtype_chunks = _discover_chunk_files(
                dtype, dtype_config.get('chunk_dir', ''), dtype_config.get('chunk_range')
            )
            if not dtype_chunks:
                # An enabled domain whose chunks are missing must stop the run: skipping it
                # would silently train on less data than the config says.
                raise FileNotFoundError(
                    f"{dtype}: enabled in the config but no chunks found for "
                    f"chunk_dir={dtype_config.get('chunk_dir', '')!r} "
                    f"chunk_range={dtype_config.get('chunk_range')!r}"
                )
            all_chunk_files.extend(dtype_chunks)
            chunk_split_tags.extend([None] * len(dtype_chunks))
            enabled_types.append(dtype)

        if not all_chunk_files:
            raise FileNotFoundError("No chunk files found for any enabled dataset type!")

        if len(enabled_types) == 1:
            print(f"\n⚠️  WARNING: Only one dataset type ({enabled_types[0]}) is available.")
            print(f"   Multi-domain sampling will fall back to single-domain mode.")

        # Create LazyUniversalDataset with metadata loading
        # Load metadata if multi-domain OR if improved sampler is enabled (requires metadata)
        use_improved_sampler = getattr(config, 'use_improved_sampler', True)
        load_metadata = len(enabled_types) > 1 or use_improved_sampler

        # Add metadata search paths (for cases where we can't write to original chunk directories)
        metadata_search_paths = []
        base_metadata_dir = Path(__file__).parent.parent / "metadata"
        for sub in base_metadata_dir.iterdir() if base_metadata_dir.exists() else []:
            if sub.is_dir():
                metadata_search_paths.append(str(sub))

        exclusion_manifest, exclusion_kwargs = corpus_exclusion_dataset_kwargs(multi_domain_config, all_chunk_files)

        full_dataset = LazyUniversalDataset(
            chunk_pt_files=all_chunk_files,
            transform=transforms,
            max_cache_chunks=multi_domain_config.get('max_cache_chunks', 10),
            verbose=True,
            load_metadata=load_metadata,
            metadata_search_paths=metadata_search_paths if metadata_search_paths else None,
            max_graph_atoms_by_domain={
                METADATA_DOMAIN_NAMES.get(dtype, dtype): int(dtype_config['max_graph_atoms'])
                for dtype, dtype_config in multi_domain_config['datasets'].items()
                if dtype_config.get('enabled', False)
                and dtype_config.get('max_graph_atoms') is not None
            },
            oversized_graph_policy_by_domain={
                METADATA_DOMAIN_NAMES.get(dtype, dtype): dtype_config['oversized_graphs']
                for dtype, dtype_config in multi_domain_config['datasets'].items()
                if dtype_config.get('enabled', False)
                and dtype_config.get('oversized_graphs') is not None
            },
            edge_free_runtime=edge_free_runtime_contract_from_config(config),
            chunk_split_tags=chunk_split_tags,
            **exclusion_kwargs,
        )
        if exclusion_manifest is not None:
            full_dataset.corpus_exclusion_provenance = corpus_exclusion_provenance(exclusion_manifest, full_dataset)
            print(f"Corpus exclusions: {full_dataset.corpus_exclusion_provenance}")

        print(f"\n✅ Multi-domain dataset loaded:")
        print(f"   Total chunks: {len(all_chunk_files)}")
        print(f"   Total samples: {len(full_dataset):,}")
        print(f"   Dataset types: {', '.join(enabled_types)}")
        print(f"   Metadata loaded: {full_dataset.metadata_loaded}")
        print("=" * 60)

        return full_dataset

    if (multi_domain_config or {}).get('corpus_exclusions') is not None:
        raise ValueError("multi_domain.corpus_exclusions needs multi_domain.enabled: true (single-dataset mode has no chunk ids)")

    # SINGLE-DOMAIN MODE (original behavior)
    print(f"🔄 Loading universal representation dataset: {dataset_name}")

    # AUTO-DETECT CHUNKED DATASETS
    dataset_dir_path = Path(dataset_dir)
    parent_dir = dataset_dir_path.parent
    base_name = dataset_dir_path.name

    # Look for chunk directories: e.g., processed_graphs_40k_chunk_0, processed_graphs_40k_chunk_1, ...
    chunk_dirs = sorted(list(parent_dir.glob(f"{base_name}_chunk_*")))

    if chunk_dirs:
        print(f"📦 Detected {len(chunk_dirs)} chunked datasets")
        print(f"📦 Using LazyUniversalDataset for memory-efficient loading...")

        from data_loading.lazy_universal_dataset import LazyUniversalDataset

        # Collect all .pt files from chunks
        chunk_pt_files = []
        for chunk_dir in chunk_dirs:
            # Find the processed .pt file
            processed_dir = chunk_dir / "processed"
            if processed_dir.exists():
                pt_files = list(processed_dir.glob("*.pt"))
                # Filter out pre_filter.pt and pre_transform.pt
                pt_files = [f for f in pt_files if 'pre_filter' not in f.name and 'pre_transform' not in f.name]
                if pt_files:
                    chunk_pt_files.append(str(pt_files[0]))
                    print(f"   ✓ {chunk_dir.name}: {pt_files[0].name}")

        if not chunk_pt_files:
            raise FileNotFoundError(f"No processed .pt files found in chunk directories")

        # Determine if metadata is needed
        use_improved_sampler = getattr(config, 'use_improved_sampler', True)
        load_metadata = use_improved_sampler  # ImprovedDynamicBatchSampler requires metadata

        # Create LazyUniversalDataset
        full_dataset = LazyUniversalDataset(
            chunk_pt_files=chunk_pt_files,
            transform=transforms,
            max_cache_chunks=3,
            verbose=True,
            load_metadata=load_metadata,
            edge_free_runtime=edge_free_runtime_contract_from_config(config),
        )

        print(f"📊 Caching strategy: {len(chunk_pt_files)} chunks will be loaded into RAM")

        print(f"✅ LazyDataset loaded: {len(full_dataset):,} total samples")
        return full_dataset

    else:
        # SINGLE DATASET (original behavior)
        print(f"📦 Loading single dataset from: {dataset_dir}")

        if dataset_name.upper() == 'UNIMOL':
            from data_loading.cache_to_pyg import OptimizedUniversalUniMolDataset
            max_samples = getattr(config, 'max_samples', None)
            print(f"📊 Loading {'all' if max_samples is None else f'{max_samples:,}'} samples from universal cache...")

            full_dataset = OptimizedUniversalUniMolDataset(
                root=dataset_dir,
                universal_cache_path=getattr(config, 'universal_cache_path', None),
                max_samples=max_samples,
                molecule_max_atoms=getattr(config, 'molecule_max_atoms', None),
                cutoff_distance=getattr(config, 'cutoff_distance', 5.0),
                max_neighbors=getattr(config, 'max_neighbors', 32),
                transform=transforms
            )

        elif dataset_name.upper() == 'QM9':
            max_samples = getattr(config, 'max_samples', 50000)
            print(f"📊 Loading {max_samples:,} samples from universal cache...")

            full_dataset = OptimizedUniversalQM9Dataset(
                root=dataset_dir,
                universal_cache_path=getattr(config, 'universal_cache_path', None),
                max_samples=max_samples,
                molecule_max_atoms=getattr(config, 'molecule_max_atoms', None),
                cutoff_distance=getattr(config, 'cutoff_distance', 5.0),
                max_neighbors=getattr(config, 'max_neighbors', 32),
                transform=transforms
            )

        elif dataset_name.upper() == 'LBA':
            from data_loading.cache_to_pyg import OptimizedUniversalLBADataset
            max_samples = getattr(config, 'max_samples', 50000)
            print(f"📊 Loading {max_samples:,} samples from universal cache...")

            full_dataset = OptimizedUniversalLBADataset(
                root=dataset_dir,
                universal_cache_path=getattr(config, 'universal_cache_path', None),
                max_samples=max_samples,
                molecule_max_atoms=getattr(config, 'molecule_max_atoms', None),
                cutoff_distance=getattr(config, 'cutoff_distance', 5.0),
                max_neighbors=getattr(config, 'max_neighbors', 32),
                transform=transforms
            )

        elif dataset_name.upper() == 'PDB':
            from data_loading.cache_to_pyg import OptimizedUniversalDataset
            max_samples = getattr(config, 'max_samples', 50000)
            print(f"📊 Loading {max_samples:,} samples from universal cache...")

            full_dataset = OptimizedUniversalDataset(
                root=dataset_dir,
                universal_cache_path=getattr(config, 'universal_cache_path', None),
                max_samples=max_samples,
                molecule_max_atoms=getattr(config, 'molecule_max_atoms', None),
                cutoff_distance=getattr(config, 'cutoff_distance', 5.0),
                max_neighbors=getattr(config, 'max_neighbors', 32),
                transform=transforms
            )

        elif dataset_name.upper() == 'RNA':
            from data_loading.cache_to_pyg import OptimizedUniversalRNADataset
            max_samples = getattr(config, 'max_samples', None)

            if max_samples:
                print(f"📊 Loading {max_samples:,} RNA samples from universal cache...")
            else:
                print(f"📊 Loading all RNA samples from universal cache...")

            full_dataset = OptimizedUniversalRNADataset(
                root=dataset_dir,
                universal_cache_path=getattr(config, 'universal_cache_path', None),
                max_samples=max_samples,
                molecule_max_atoms=getattr(config, 'molecule_max_atoms', None),
                cutoff_distance=getattr(config, 'cutoff_distance', 8.0),  # RNA-specific
                max_neighbors=getattr(config, 'max_neighbors', 32),       # RNA-specific
                transform=transforms
            )

        elif dataset_name.upper() == 'COCONUT':
            from data_loading.cache_to_pyg import OptimizedUniversalCOCONUTDataset

            # Get max_samples from config
            max_samples = getattr(config, 'max_samples', 50000)  # Default to 50K for training
            print(f"📊 Loading {max_samples} samples from universal cache...")

            full_dataset = OptimizedUniversalCOCONUTDataset(
                root=os.path.join(dataset_dir, 'processed'),
                universal_cache_path=getattr(config, 'universal_cache_path', None),
                max_samples=max_samples,
                cutoff_distance=getattr(config, 'cutoff_distance', 5.0),
                max_neighbors=getattr(config, 'max_neighbors', 32),
                transform=transforms
            )
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")

        print(f"✅ Single dataset loaded: {len(full_dataset):,} samples")
        return full_dataset


def _build_train_batch_sampler(
    train_dataset,
    config: PretrainingConfig,
    max_atoms_per_batch: int,
    is_multi_domain: bool,
    use_improved_sampler: bool,
):
    """Build training batch sampler consistently for both initial and fallback creation."""
    multi_domain_config = getattr(config, 'multi_domain', None) or {}
    atom_sampling_config = (
        multi_domain_config.get('atom_sampling', {}) if is_multi_domain else {}
    )
    use_atom_quota_sampling = bool(atom_sampling_config.get('enabled', False))

    if use_improved_sampler:
        return ImprovedDynamicBatchSampler(
            train_dataset,
            max_atoms_per_batch=max_atoms_per_batch,
            shuffle_chunks=True,
            shuffle_within_chunk=True,
            seed=config.seed,
            enable_cross_modal_batches=is_multi_domain,
            cycle_short_domains=(
                bool(atom_sampling_config.get('cycle_to_quota', False))
                if use_atom_quota_sampling
                else False
            ),
            epoch_atom_budget=(
                int(atom_sampling_config['epoch_atom_budget'])
                if use_atom_quota_sampling and atom_sampling_config.get('epoch_atom_budget') is not None
                else None
            ),
            domain_atom_weights=(
                atom_sampling_config.get('domain_weights')
                if use_atom_quota_sampling
                else None
            ),
            epoch_num_batches=(
                atom_sampling_config.get('epoch_num_batches', 'auto')
                if use_atom_quota_sampling
                else None
            ),
        )
    else:
        return DynamicChunkAwareBatchSampler(
            train_dataset,
            max_atoms_per_batch=max_atoms_per_batch,
            shuffle_chunks=True,
            shuffle_within_chunk=True,
            seed=config.seed,
            enable_cross_modal_batches=is_multi_domain,
            cycle_short_domains=False,
        )


def _random_split_sizes(total_samples: int) -> list:
    train_size = int(0.8 * total_samples)
    val_size = int(0.1 * total_samples)
    test_size = total_samples - train_size - val_size
    return [train_size, val_size, test_size]


def _require_train_and_val(subsets) -> None:
    """Training needs a train split, and the checkpoint monitor needs a val split."""
    if not len(subsets[0]):
        raise ValueError("training split is empty")
    if not len(subsets[1]):
        raise ValueError(
            "validation split is empty: the checkpoint monitor needs validation data; "
            "tag a chunk as val or use more samples"
        )


def split_dataset(dataset, seed: int):
    """Return train/val/test subsets.

    Without fixed-split chunks or size exclusions this is exactly the legacy
    seeded ``random_split`` over all samples. Chunks tagged with a split go
    to that split as a whole; untagged chunks are random-split 80/10/10 with
    the same seed. Graphs excluded by a ``skip`` size policy are removed.
    """
    tags = list(getattr(dataset, 'chunk_split_tags', None) or [])
    excluded = set(getattr(dataset, 'excluded_indices', None) or ())
    if not any(tags) and not excluded:
        sizes = _random_split_sizes(len(dataset))
        print(f"📊 Total samples: {len(dataset)}, Splitting into: Train={sizes[0]}, Val={sizes[1]}, Test={sizes[2]}")
        # Use random_split to avoid materializing slices into memory
        subsets = tuple(random_split(dataset, sizes, generator=torch.Generator().manual_seed(seed)))
        _require_train_and_val(subsets)
        return subsets

    fixed = {split: [] for split in SPLIT_NAMES}
    pooled = []
    if tags:
        for chunk_idx, (start_idx, end_idx, _) in enumerate(dataset.file_ranges):
            target = fixed[tags[chunk_idx]] if tags[chunk_idx] else pooled
            target.extend(range(start_idx, end_idx))
    else:
        pooled = list(range(len(dataset)))
    if pooled:
        sizes = _random_split_sizes(len(pooled))
        permutation = torch.randperm(
            len(pooled), generator=torch.Generator().manual_seed(seed)
        ).tolist()
        offset = 0
        for split, size in zip(SPLIT_NAMES, sizes):
            fixed[split].extend(pooled[i] for i in permutation[offset:offset + size])
            offset += size
    subsets = []
    for split in SPLIT_NAMES:
        indices = sorted(index for index in fixed[split] if index not in excluded)
        subsets.append(Subset(dataset, indices))
    print(
        f"📊 Total samples: {len(dataset)}, fixed-split chunks + random pool "
        f"({len(pooled)}), excluded {len(excluded)}: "
        + ", ".join(f"{split}={len(subset)}" for split, subset in zip(SPLIT_NAMES, subsets))
    )
    if getattr(dataset, 'metadata_loaded', False):
        for split, subset in zip(SPLIT_NAMES, subsets):
            counts = {}
            for index in subset.indices:
                dtype = dataset.sample_metadata_index[index]['dataset_type']
                counts[dtype] = counts.get(dtype, 0) + 1
            print(f"   {split}: {counts}")
    _require_train_and_val(subsets)
    return tuple(subsets)


def create_data_loaders(dataset, config: PretrainingConfig):
    """Create train/val/test data loaders"""
    print("🔄 Creating data loaders...")

    train_dataset, val_dataset, test_dataset = split_dataset(dataset, config.seed)

    # Check if using LazyUniversalDataset (chunked dataset)
    from data_loading.lazy_universal_dataset import LazyUniversalDataset
    is_lazy_dataset = isinstance(dataset, LazyUniversalDataset)

    # Check multi-domain configuration
    multi_domain_config = getattr(config, 'multi_domain', None)
    is_multi_domain = multi_domain_config and multi_domain_config.get('enabled', False)
    atom_sampling_config = (
        multi_domain_config.get('atom_sampling', {}) if is_multi_domain else {}
    )
    use_atom_quota_sampling = bool(atom_sampling_config.get('enabled', False))

    # Check if using atom-based dynamic batching
    use_dynamic_batching = getattr(config, 'use_dynamic_batching', False)
    max_atoms_per_batch = getattr(config, 'max_atoms_per_batch', None)

    # UNIFIED APPROACH: Use DynamicChunkAwareBatchSampler for BOTH single and multi-domain
    train_sampler = None  # Initialize to avoid UnboundLocalError
    train_batch_sampler = None  # Initialize to avoid UnboundLocalError

    if use_dynamic_batching and max_atoms_per_batch and is_lazy_dataset:
        # Check if using improved sampler (default: True)
        use_improved_sampler = getattr(config, 'use_improved_sampler', True)
        if use_atom_quota_sampling and not use_improved_sampler:
            raise ValueError(
                "multi_domain.atom_sampling requires use_improved_sampler: true"
            )

        if use_improved_sampler:
            print(f"⚡ Using ImprovedDynamicBatchSampler with max {max_atoms_per_batch:,} atoms/batch")
            print(f"   ✅ Metadata-only (no slow disk access)")
            if use_atom_quota_sampling:
                print(
                    f"   ✅ Atom-quota sampling: "
                    f"{int(atom_sampling_config['epoch_atom_budget']):,} atoms/epoch"
                )
            else:
                print(f"   ✅ Simplified proportional sampling")
            print(f"   ✅ Cache-optimized chunk ordering")
        else:
            print(f"⚡ Using DynamicChunkAwareBatchSampler with max {max_atoms_per_batch:,} atoms/batch")

            print(f"   This ensures consistent GPU memory usage across varying molecule sizes")

        # Enable cross-modal batching for multi-domain
        if is_multi_domain:
            print(f"   🌐 Multi-domain mode: Enabling cross-modal batching")
            print(f"   💡 Batches will mix different dataset types (PDB, QM9, etc.)")

        # Select sampler
        train_batch_sampler = _build_train_batch_sampler(
            train_dataset=train_dataset,
            config=config,
            max_atoms_per_batch=max_atoms_per_batch,
            is_multi_domain=is_multi_domain,
            use_improved_sampler=use_improved_sampler,
        )

        # Create DataLoader with batch_sampler
        num_workers = getattr(config, 'num_workers', 0)
        train_loader = GeometricDataLoader(
            train_dataset,
            batch_sampler=train_batch_sampler,
            num_workers=num_workers,
            pin_memory=True
        )

    elif is_lazy_dataset:
        # Fallback to ChunkAwareSampler for non-dynamic batching
        print(f"🚀 Using ChunkAwareSampler for chunked dataset:")
        print(f"   - Shuffle chunk order: Yes")
        print(f"   - Sequential chunk reading: Yes (optimal disk I/O)")

        train_sampler = ChunkAwareSampler(
            train_dataset,
            shuffle_chunks=True,
            shuffle_within_chunk=True
        )

        # Create train loader with sampler
        num_workers = getattr(config, 'num_workers', 0)
        train_loader = GeometricDataLoader(
            train_dataset,
            batch_size=config.batch_size,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True if num_workers > 0 else False,
            prefetch_factor=2 if num_workers > 0 else None
        )
    else:
        # Standard loader for non-chunked datasets
        num_workers = getattr(config, 'num_workers', 0)
        train_loader = GeometricDataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=num_workers
        )

    # Val and test loaders (no shuffling needed, but apply optimizations)
    if is_lazy_dataset:
        # Apply dynamic batching to val/test if enabled (for consistency with train)
        if use_dynamic_batching and max_atoms_per_batch:
            # Use same dynamic batching as train (but no shuffling)
            use_improved_sampler = getattr(config, 'use_improved_sampler', True)

            if use_improved_sampler:
                val_batch_sampler = ImprovedDynamicBatchSampler(
                    val_dataset,
                    max_atoms_per_batch=max_atoms_per_batch,
                    shuffle_chunks=False,  # No shuffle for validation
                    shuffle_within_chunk=False,  # No shuffle for validation
                    seed=config.seed,
                    enable_cross_modal_batches=is_multi_domain,  # Same as train
                    cycle_short_domains=False
                )
            else:
                val_batch_sampler = DynamicChunkAwareBatchSampler(
                    val_dataset,
                    max_atoms_per_batch=max_atoms_per_batch,
                    shuffle_chunks=False,
                    shuffle_within_chunk=False,
                    seed=config.seed,
                    enable_cross_modal_batches=is_multi_domain,
                    cycle_short_domains=False
                )

            num_workers = getattr(config, 'num_workers', 0)
            val_loader = GeometricDataLoader(
                val_dataset,
                batch_sampler=val_batch_sampler,
                num_workers=num_workers,
                pin_memory=True
            )

            # Test loader (same as val)
            if use_improved_sampler:
                test_batch_sampler = ImprovedDynamicBatchSampler(
                    test_dataset,
                    max_atoms_per_batch=max_atoms_per_batch,
                    shuffle_chunks=False,
                    shuffle_within_chunk=False,
                    seed=config.seed,
                    enable_cross_modal_batches=is_multi_domain,
                    cycle_short_domains=False
                )
            else:
                test_batch_sampler = DynamicChunkAwareBatchSampler(
                    test_dataset,
                    max_atoms_per_batch=max_atoms_per_batch,
                    shuffle_chunks=False,
                    shuffle_within_chunk=False,
                    seed=config.seed,
                    enable_cross_modal_batches=is_multi_domain,
                    cycle_short_domains=False
                )

            test_loader = GeometricDataLoader(
                test_dataset,
                batch_sampler=test_batch_sampler,
                num_workers=num_workers,
                pin_memory=True
            )
        else:
            # Use ChunkAwareSampler for val/test (fixed batch size)
            val_sampler = ChunkAwareSampler(
                val_dataset,
                shuffle_chunks=False,  # Keep chunk order for validation
                shuffle_within_chunk=False  # Keep sample order too
            )

            num_workers = getattr(config, 'num_workers', 0)
            val_loader = GeometricDataLoader(
                val_dataset,
                batch_size=config.batch_size,
                sampler=val_sampler,
                num_workers=num_workers,
                pin_memory=True,
                persistent_workers=True if num_workers > 0 else False,
                prefetch_factor=2 if num_workers > 0 else None
            )

            test_sampler = ChunkAwareSampler(
                test_dataset,
                shuffle_chunks=False,
                shuffle_within_chunk=False
            )

            test_loader = GeometricDataLoader(
                test_dataset,
                batch_size=config.batch_size,
                sampler=test_sampler,
                num_workers=num_workers,
                pin_memory=True,
                persistent_workers=True if num_workers > 0 else False,
                prefetch_factor=2 if num_workers > 0 else None
            )
    else:
        # Standard loaders for non-chunked datasets
        num_workers = getattr(config, 'num_workers', 0)
        val_loader = GeometricDataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=num_workers
        )

        test_loader = GeometricDataLoader(
            test_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=num_workers
        )

    print(f"📊 Data loaders created:")
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")
    print(f"   Test batches: {len(test_loader)}")

    if is_lazy_dataset:
        print(f"   ⚡ ChunkAwareSampler enabled")
        print("   📏 Cache hit rate and throughput will be measured during training")
    else:
        print(f"   ℹ️  Using standard DataLoader (non-chunked)")
        print(f"   💡 To enable chunking for this dataset:")
        print(f"      python data_loading/process_chunked_dataset.py \\")
        print(f"          --config-yaml-path <your_config>.yaml \\")
        print(f"          --data-path <data_path> \\")
        print(f"          --manifest-file <manifest.csv> \\")
        print(f"          --num-chunks 10")

    print(f"\n📋 Validation Data Loader Info:")
    print(f"   Validation batches: {len(val_loader)}")
    print(f"   Validation samples: {len(val_dataset)}")
    print(f"   Test batches: {len(test_loader)}")
    print(f"   Test samples: {len(test_dataset)}")

    return train_loader, val_loader, test_loader


def set_data_loader_epoch(data_loader, epoch: int):
    """Propagate an epoch to the samplers actually attached to a DataLoader."""
    updated = []
    seen = set()
    for attribute in ("batch_sampler", "sampler"):
        sampler = getattr(data_loader, attribute, None)
        if sampler is None or id(sampler) in seen:
            continue
        seen.add(id(sampler))
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
            updated.append(attribute)
    return updated


def create_experiment_logger(
    config: PretrainingConfig,
    *,
    project: str,
    run_name: str,
    output_dir: str,
):
    """Resolve and announce the experiment logger before model construction."""
    use_wandb = bool(getattr(config, "use_wandb", False))
    if not use_wandb:
        print("🧾 Experiment logger: disabled (use_wandb=false)")
        return False

    logger = WandbLogger(
        project=project,
        name=run_name,
        save_dir=output_dir,
        config=vars(config),
    )
    print(
        "🧾 Experiment logger: W&B enabled "
        f"(project={project}, run={run_name}, group={os.environ.get('WANDB_RUN_GROUP')}, "
        f"tags={os.environ.get('WANDB_TAGS')}, save_dir={output_dir})"
    )
    return logger


# <YYMMDD>_<exp>_<arm>_<size>_s<seed>_ep<epochs>_<cur|clean> (the run-naming rule in AGENTS.md)
RUN_NAME_PATTERN = re.compile(r"^\d{6}_.+_s\d+_ep\d+_(cur|clean)(_aborted)?$")


def wandb_naming_warnings(config, cli_run_name: str | None, environ=None) -> list:
    """WARNING lines about the W&B run name; nothing here refuses a run."""
    if not getattr(config, "use_wandb", False):
        return []
    environ = os.environ if environ is None else environ
    lines = []
    if cli_run_name is None:
        lines.append(
            f"WARNING: no --wandb-run-name (make train RUN_NAME=...): the W&B run name is the YAML value "
            f"{getattr(config, 'wandb_run_name', None)!r}; the run-naming rule wants "
            "<YYMMDD>_<exp>_<arm>_<size>_s<seed>_ep<epochs>_<cur|clean>"
        )
    elif not RUN_NAME_PATTERN.match(cli_run_name):
        lines.append(
            f"WARNING: --wandb-run-name {cli_run_name!r} does not match "
            "<YYMMDD>_<exp>_<arm>_<size>_s<seed>_ep<epochs>_<cur|clean>"
        )
    if environ.get("WANDB_NAME"):
        lines.append("WARNING: WANDB_NAME is ignored (the name comes from --wandb-run-name or the YAML)")
    return lines


CSV_LOG_NAME = "csv_logs"


def create_trainer_loggers(experiment_logger, output_dir: str) -> list:
    """W&B (when enabled) plus a CSV logger, so metrics persist offline and a logger always exists.

    Each start writes ``<output_dir>/csv_logs/version_<n>/metrics.csv``; a resumed run gets a
    new version, because Lightning's CSV writer deletes an existing metrics.csv in its directory.
    """
    csv_logger = CSVLogger(save_dir=output_dir, name=CSV_LOG_NAME)
    print(f"🧾 CSV logger: {csv_logger.log_dir}/metrics.csv")
    return ([experiment_logger] if experiment_logger else []) + [csv_logger]


def write_process_record(output_dir, argv=None, now=None) -> Path:
    """Write ``<output_dir>/process.json`` with the identity of this training process."""
    record = {
        "pid": os.getpid(),
        "pgid": os.getpgid(0),
        "ppid": os.getppid(),
        "hostname": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "start_utc": (now or datetime.now(timezone.utc)).isoformat(),
        "python": sys.executable,
        "argv": list(sys.argv if argv is None else argv),
        "cwd": os.getcwd(),
    }
    path = Path(output_dir) / "process.json"
    partial = path.with_name(f".process.json.{os.getpid()}.partial")
    partial.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    os.replace(partial, path)
    return path


def describe_unimol_geometry_hiding(config: PretrainingConfig) -> str:
    """One startup line for ``unimol_masked_geometry_hiding``; the model treats a missing key as disabled."""
    hiding = getattr(config, "unimol_masked_geometry_hiding", None) or {}
    if not hiding.get("enabled", False):
        return "UniMol masked-geometry hiding: DISABLED"
    return (
        "UniMol masked-geometry hiding: ENABLED "
        f"(bond_threshold_angstrom={hiding['bond_threshold_angstrom']})"
    )


def describe_coconut_geometry_hiding(config: PretrainingConfig) -> str:
    """One startup line for ``coconut_masked_geometry_hiding``; the model treats a missing key as disabled."""
    hiding = getattr(config, "coconut_masked_geometry_hiding", None) or {}
    if not hiding.get("enabled", False):
        return "COCONUT masked-geometry hiding: DISABLED"
    bond_drop_max = hiding.get("bond_drop_max", 0.0)
    level = "level 2, random bond drop in training only" if bond_drop_max > 0 else "level 1, geometry hidden, bonds kept"
    return f"COCONUT masked-geometry hiding: ENABLED ({level}; bond_drop_max={bond_drop_max})"


def train_universal_pretraining(
    config: PretrainingConfig,
    dataset_name: str,
    dataset_dir: str,
    output_dir: str,
    wandb_project: str,
    wandb_run_name: str,
    ckpt_path: str | None = None,
    resume_every: int | None = None,
    resume_keep: int = 2,
):
    """Train universal pretraining model with ESA optimizations.

    ``resume_every``: None adds no resume callback; 0 records the random state in every checkpoint; k > 0 also
    writes ``resume-epoch-NNN.ckpt`` every k completed epochs and keeps the newest ``resume_keep``.
    """

    if ckpt_path is not None:
        check_resume_identity(ckpt_path, config, output_dir)  # before any data is opened or any record is written

    print("🚀 Starting Universal Representation Pretraining")
    print("=" * 60)
    print(f"Dataset: {dataset_name}")
    print(f"Batch size: {config.batch_size}")
    print(f"Max epochs: {config.max_epochs}")
    print(f"Learning rate: {config.lr}")
    print(f"Tasks: {config.pretraining_tasks}")
    if "mlm" in config.pretraining_tasks:
        if getattr(config, 'protein_block_mlm', False):
            block_ratio = getattr(config, 'protein_block_mlm_ratio', 0.15)
            print(f"✅ Protein Block-MLM ENABLED — residue-level mask "
                  f"(ratio={block_ratio}); other molecule types stay atom-level.")
            ratio_range = getattr(config, 'protein_block_mlm_ratio_range', None)
            if ratio_range is not None:
                print(f"   Protein training ratio drawn per graph uniformly from "
                      f"[{ratio_range[0]}, {ratio_range[1]}]; validation stays at {block_ratio}.")
        else:
            print("ℹ️  Protein Block-MLM disabled — proteins stay atom-level.")
        if getattr(config, 'rna_block_mlm', False):
            block_ratio = getattr(config, 'rna_block_mlm_ratio', 0.15)
            print(f"✅ RNA Block-MLM ENABLED — nucleotide-level mask "
                  f"(ratio={block_ratio}); non-enabled domains stay atom-level.")
    print(describe_unimol_geometry_hiding(config))
    print(describe_coconut_geometry_hiding(config))
    print("=" * 60)

    # Set random seed
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.seed)
        torch.cuda.manual_seed_all(config.seed)

    # Load dataset
    print("🔄 Loading universal dataset...")
    full_dataset = load_universal_dataset(config, dataset_name, dataset_dir)
    exclusion_provenance = getattr(full_dataset, 'corpus_exclusion_provenance', None)
    if exclusion_provenance is not None and os.environ.get("LOCAL_RANK", "0") == "0":
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        (Path(output_dir) / "corpus_exclusions.json").write_text(
            json.dumps(exclusion_provenance, indent=2, sort_keys=True) + "\n")

    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(full_dataset, config)

    # Resolve logging before constructing the model so the selected backend is
    # visible even if model initialization fails.
    experiment_logger = create_experiment_logger(
        config,
        project=wandb_project,
        run_name=wandb_run_name,
        output_dir=output_dir,
    )

    # Create model
    print("🔄 Creating model...")
    model = PretrainingESAModel(config)
    # Every checkpoint of this run records the corpus it was trained on; a resume checks it.
    model.corpus_identity = {"manifest_present": exclusion_provenance is not None,
                             "manifest_sha256": (exclusion_provenance or {}).get("sha256")}
    print(f"Parameters: {model.parameter_counts()}")

    # Custom callback for chunk-aware sampler epoch updates
    class ChunkSamplerEpochCallback(Callback):
        """Update chunk sampler epoch at the start of each training epoch"""
        def on_train_epoch_start(self, trainer, pl_module):
            epoch = trainer.current_epoch
            train_loader = trainer.train_dataloader
            updated = set_data_loader_epoch(train_loader, epoch)
            if epoch == 0 and updated:
                print(f"🔄 DataLoader sampler epoch set through: {', '.join(updated)}")

    # Create callbacks
    callbacks = [
        ModelCheckpoint(
            dirpath=output_dir,
            filename="best-checkpoint-{epoch:02d}-{val_total_loss:.4f}",
            monitor=config.monitor_loss_name,
            mode="min",
            save_top_k=1,
            save_last=True,
        ),
        TQDMProgressBar(refresh_rate=10),  # Reduce log clutter
        ChunkSamplerEpochCallback(),  # Update chunk sampler each epoch
        LearningRateMonitor(logging_interval='step'),
    ]
    if getattr(config, "convergence_stopping", None) is None:
        callbacks.insert(1, EarlyStopping(
            monitor=config.monitor_loss_name,
            patience=config.early_stopping_patience,
            mode="min",
            verbose=True,
        ))
    else:
        print("ℹ️  Loss-only early stopping is replaced by convergence_stopping (several metrics)")
    if getattr(config, "convergence_stopping", None) is not None or lr_schedule.open_ended(config):
        # before the checkpoint callbacks: their end-of-epoch checkpoints must hold this epoch's record
        callbacks.append(ConvergenceStopping(getattr(config, "convergence_stopping", None), config, output_dir))
    milestone_checkpoint = MilestoneCheckpoint.from_config(config, output_dir)
    if milestone_checkpoint is not None:
        callbacks.append(milestone_checkpoint)
        print(f"✅ Milestone checkpoints: {milestone_checkpoint.describe()}")
    if resume_every is not None:
        resume_checkpoint = ResumeCheckpoint(output_dir, every_n_epochs=resume_every, keep=resume_keep)
        callbacks.append(resume_checkpoint)
        print(f"✅ Resume checkpoints: {resume_checkpoint.describe()}")

    # Add batch statistics callback if enabled
    log_batch_stats = getattr(config, 'log_batch_statistics', False)
    batch_stats_frequency = getattr(config, 'batch_stats_log_frequency', 10)
    if log_batch_stats:
        callbacks.append(BatchStatisticsCallback(
            log_every_n_batches=batch_stats_frequency,
            enabled=True
        ))

    # Add per-atom metrics callback for RNA atom classification tracking
    metrics_callback = PerAtomMetricsCallback(
        enabled=True,
        only_rna=True,
        compute_groups=True,
        log_every_n_epochs=1
    )
    callbacks.append(metrics_callback)
    print("✅ Per-atom metrics callback enabled for validation monitoring")

    # Add per-atom + per-AA metrics callback for protein batches (bf16-safe,
    # element-aware; logs under val_protein_atom_metrics/*,
    # val_protein_aa_metrics/* (binary 1/0 residue) and val_protein_aa_block/*
    # (atom-level backbone vs sidechain accuracy) so protein metrics don't
    # collide with RNA ones).
    protein_metrics_callback = ProteinPerAtomMetricsCallback(
        enabled=True,
        only_protein=True,
        compute_groups=True,
        compute_per_aa=True,
        compute_per_aa_block=True,
        log_every_n_epochs=1,
    )
    callbacks.append(protein_metrics_callback)
    print("✅ Protein per-atom + per-AA (binary & block) metrics callback enabled")

    virtual_slot_diagnostics = VirtualSlotDiagnosticsCallback(
        enabled=bool(
            (getattr(config, "geometry_neutral_virtual_slots", None) or {}).get(
                "enabled", False
            )
        )
    )
    callbacks.append(virtual_slot_diagnostics)
    print("✅ Virtual-slot prior/context diagnostics callback enabled")

    # Per-domain masked-atom metrics (top-k, CE/PPL, ECE, element P/R, residue
    # and nucleotide identity) for every enabled domain: val_<domain>_mlm/*.
    callbacks.append(DomainMLMMetricsCallback(enabled=True, log_every_n_epochs=1, print_every_n_epochs=5))

    # Validation and logging frequency (from config)
    val_check_interval = getattr(config, 'val_check_interval', 0.25)
    log_every_n_steps = getattr(config, 'log_every_n_steps', 1)

    devices = getattr(config, 'devices', 1)
    strategy = getattr(config, 'strategy', 'auto')

    # DDP Strategy setup
    if strategy == "ddp" or (isinstance(devices, int) and devices > 1) or (isinstance(devices, (list, tuple)) and len(devices) > 1):
        from pytorch_lightning.strategies import DDPStrategy
        strategy = DDPStrategy(find_unused_parameters=True)

    print(f"⚙️ Multi-GPU Strategy: {strategy} | Devices: {devices}")

    # Create trainer with ESA optimizations and Multi-GPU support
    trainer = pl.Trainer(
        max_epochs=config.max_epochs,
        callbacks=callbacks,
        logger=create_trainer_loggers(experiment_logger, output_dir),
        gradient_clip_val=config.gradient_clip_val,
        precision="bf16-mixed" if config.use_bfloat16 else "32",
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=devices,
        strategy=strategy,
        use_distributed_sampler=False,
        num_sanity_val_steps=getattr(config, 'num_sanity_val_steps', 0),
        log_every_n_steps=log_every_n_steps,
        val_check_interval=val_check_interval,
    )

    print("🚀 Starting training...")
    print(f"📊 Training details:")

    # Check if dynamic batching is enabled (for proper batch count display)
    use_dynamic_batching = getattr(config, 'use_dynamic_batching', False)
    max_atoms_per_batch = getattr(config, 'max_atoms_per_batch', None)

    if use_dynamic_batching and max_atoms_per_batch:
        print(f"   • Total batches per epoch: Variable (dynamic batching)")
        print(f"   • Validation batches: Variable (dynamic batching)")
    else:
        print(f"   • Total batches per epoch: {len(train_loader)}")
        print(f"   • Validation batches: {len(val_loader)}")

    vi = trainer.val_check_interval
    val_desc = f"{vi} steps" if isinstance(vi, int) else f"{vi} of epoch ({1/vi:.0f}x per epoch)"
    print(f"   • Log every N steps: {log_every_n_steps}")
    print(f"   • Validation: every {val_desc}")

    # CRITICAL FIX: Re-apply batch_sampler before training
    # PyTorch Lightning sometimes replaces the custom batch_sampler
    if use_dynamic_batching and max_atoms_per_batch:
        from data_loading.lazy_universal_dataset import LazyUniversalDataset
        is_lazy = isinstance(full_dataset, LazyUniversalDataset)

        if is_lazy:
            print(f"\n🔧 CRITICAL FIX: Re-applying batch_sampler before training...")
            print(f"   Current batch_sampler: {type(train_loader.batch_sampler).__name__}")
            print(f"   Current batch_size: {train_loader.batch_size}")

            # Check if using improved sampler
            use_improved_sampler = getattr(config, 'use_improved_sampler', True)
            expected_sampler = ImprovedDynamicBatchSampler if use_improved_sampler else DynamicChunkAwareBatchSampler

            # If batch_sampler is wrong, recreate the DataLoader
            if not isinstance(train_loader.batch_sampler, expected_sampler):
                print(f"   ⚠️  batch_sampler was replaced! Recreating DataLoader...")

                # Get DataLoader parameters
                train_dataset = train_loader.dataset
                num_workers = train_loader.num_workers
                pin_memory = train_loader.pin_memory

                # Check if multi-domain
                multi_domain_config = getattr(config, 'multi_domain', None)
                is_multi_domain = multi_domain_config and multi_domain_config.get('enabled', False)

                # Recreate batch sampler
                train_batch_sampler = _build_train_batch_sampler(
                    train_dataset=train_dataset,
                    config=config,
                    max_atoms_per_batch=max_atoms_per_batch,
                    is_multi_domain=is_multi_domain,
                    use_improved_sampler=use_improved_sampler,
                )

                # Recreate DataLoader
                train_loader = GeometricDataLoader(
                    train_dataset,
                    batch_sampler=train_batch_sampler,
                    num_workers=num_workers,
                    pin_memory=pin_memory
                )
                updated = set_data_loader_epoch(train_loader, epoch=0)
                if "batch_sampler" not in updated:
                    raise RuntimeError("Recreated DataLoader did not expose an epoch-aware batch sampler")
                print(f"   ✅ Recreated DataLoader with DynamicChunkAwareBatchSampler")

            print(f"   ✅ Final check: batch_sampler = {type(train_loader.batch_sampler).__name__}, batch_size = {train_loader.batch_size}")

    # Train the model. Passing ckpt_path lets Lightning restore model,
    # optimizer, scheduler, callback, epoch, and global-step state.
    if ckpt_path is not None:
        print(f"♻️ Resuming full training state from: {ckpt_path}")
    trainer.fit(model, train_loader, val_loader, ckpt_path=ckpt_path)

    print("✅ Training completed!")

    return model, trainer


def _positive_finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive finite number, got {text!r}")
    return value


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be a non-negative integer, got {text!r}")
    return value


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text!r}")
    return value


def _non_empty_text(text: str) -> str:
    value = text.strip()
    if not value:
        raise argparse.ArgumentTypeError("must not be empty")
    return value


def _positive_int_list(text: str) -> list:
    try:
        values = [int(item) for item in text.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected comma-separated integers, got {text!r}") from exc
    if not values or any(value < 1 for value in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(f"expected distinct positive integers, got {text!r}")
    return sorted(values)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Optimized ESA Universal Pretraining", allow_abbrev=False)   # the launch guard scans argv for --output-dir
    parser.add_argument("--config-yaml-path", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--max-samples", type=int, default=None, help="Maximum number of samples to use")
    parser.add_argument("--max-epochs", type=int, default=None, help="Maximum number of epochs")
    parser.add_argument("--seed", type=int, default=None, help="Override the config random seed")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--max-atoms-per-batch", type=int, default=None, help="Override the dynamic atom budget per batch")
    parser.add_argument("--devices", type=str, default=None, help="Number of GPUs or device IDs (e.g. 2, '0,1,2', or 'auto')")
    parser.add_argument("--strategy", type=str, default=None, help="Multi-GPU strategy (e.g. 'ddp', 'ddp_spawn', 'auto')")
    parser.add_argument("--ckpt-path", type=str, default=None, help="Lightning checkpoint to resume with full optimizer/trainer state (low-level path: nothing is validated against the run; use core.scaling for the checks)")
    parser.add_argument("--output-dir", type=str, default="./outputs/universal_pretrain", help="Output directory")
    parser.add_argument("--allow-existing-output", action="store_true",
                        help="Start from scratch into an output directory that already holds checkpoints (ALLOW_EXISTING_OUTPUT=1; "
                             "new checkpoints can mix with the old ones); without it only a --ckpt-path inside the directory "
                             "or --resume-latest is accepted")
    parser.add_argument("--resume-latest", action="store_true",
                        help="Continue the newest intact epoch-boundary checkpoint of --output-dir (RESUME=1); fails when "
                             "there is none. Replaces --ckpt-path; seed and cosine schedule length (--max-epochs) must "
                             "equal the checkpoint's")
    parser.add_argument("--lr", type=_positive_finite_float, default=None, help="Override the config peak learning rate")
    parser.add_argument("--corpus-exclusions", type=str, default=None,
                        help="Override multi_domain.corpus_exclusions: a mind_corpus_exclusions_v1 JSON manifest of graph ids "
                             "removed from train, val and test at load time")
    parser.add_argument("--corpus-exclusions-sha256", type=str, default=None,
                        help="Clean control: require the manifest to have exactly this SHA-256 and to record a "
                             "downstream reference scope equal to the active downstream tasks (default: off)")
    parser.add_argument("--checkpoint-every-n-epochs", type=_non_negative_int, default=None,
                        help="Override checkpoint_every_n_epochs (0 = off)")
    parser.add_argument("--checkpoint-epochs", type=_positive_int_list, default=None,
                        help="Override checkpoint_milestone_epochs: completed epochs, e.g. 25,50,75,100")
    parser.add_argument("--checkpoint-steps", type=_positive_int_list, default=None,
                        help="Override checkpoint_milestone_steps: optimizer steps, e.g. 1000,2000")
    parser.add_argument("--resume-every", type=_non_negative_int, default=None,
                        help="Write resume-epoch-NNN.ckpt every N completed epochs and store the random state in "
                             "every checkpoint (0 = random state only)")
    parser.add_argument("--wandb-run-name", type=_non_empty_text, default=None,
                        help="W&B run name; overrides wandb_run_name of the YAML "
                             "(<YYMMDD>_<exp>_<arm>_<size>_s<seed>_ep<epochs>_<cur|clean>)")
    parser.add_argument("--resume-keep", type=_positive_int, default=2,
                        help="Resume checkpoints kept (newest first); milestones are never deleted")
    return parser


def apply_cli_overrides(config_dict: dict, args, parser) -> dict:
    """Apply command-line overrides to a loaded YAML dict; the result is saved in hyperparameters."""
    if args.max_samples is not None:
        config_dict['max_samples'] = args.max_samples
        print(f"🔬 Using max_samples: {args.max_samples} (for testing)")

    if args.max_epochs is not None:
        config_dict['max_epochs'] = args.max_epochs

    if args.seed is not None:
        config_dict['seed'] = args.seed
        print(f"🎲 Using random seed: {args.seed}")

    if args.batch_size is not None:
        config_dict['batch_size'] = args.batch_size

    if args.max_atoms_per_batch is not None:
        if args.max_atoms_per_batch < 1:
            parser.error("--max-atoms-per-batch must be at least 1")
        config_dict['max_atoms_per_batch'] = args.max_atoms_per_batch
        print(f"⚛️ Using max_atoms_per_batch: {args.max_atoms_per_batch}")

    if args.devices is not None:
        # Convert numeric string to int if possible (e.g. "4" -> 4)
        if args.devices.isdigit():
            config_dict['devices'] = int(args.devices)
        elif ',' in args.devices:
            config_dict['devices'] = [int(x.strip()) for x in args.devices.split(',')]
        else:
            config_dict['devices'] = args.devices

    if args.strategy is not None:
        config_dict['strategy'] = args.strategy

    if args.lr is not None:
        config_dict['lr'] = args.lr
        print(f"Using learning rate: {args.lr}")

    if args.corpus_exclusions is not None:
        if not isinstance(config_dict.get('multi_domain'), dict):
            parser.error("--corpus-exclusions needs a config with a multi_domain section")
        config_dict['multi_domain'] = {**config_dict['multi_domain'], 'corpus_exclusions': args.corpus_exclusions}
        print(f"Using corpus exclusion manifest: {args.corpus_exclusions}")
    enforce_manifest_pin((config_dict.get('multi_domain') or {}).get('corpus_exclusions'), args.corpus_exclusions_sha256)

    if args.checkpoint_every_n_epochs is not None:
        config_dict['checkpoint_every_n_epochs'] = args.checkpoint_every_n_epochs
    if args.checkpoint_epochs is not None:
        config_dict['checkpoint_milestone_epochs'] = args.checkpoint_epochs
    if args.checkpoint_steps is not None:
        config_dict['checkpoint_milestone_steps'] = args.checkpoint_steps
    if args.wandb_run_name is not None:
        config_dict['wandb_run_name'] = args.wandb_run_name
    return config_dict


def main():
    """Main function"""
    # Single-threaded optimization (same as official ESA)
    torch.set_num_threads(1)

    print("🚀 Starting optimized ESA pretraining script...")

    parser = build_arg_parser()
    args = parser.parse_args()
    ckpt_path = None
    if args.ckpt_path is not None:
        candidate = Path(args.ckpt_path).expanduser().resolve()
        if not candidate.is_file():
            parser.error(f"checkpoint does not exist or is not a file: {candidate}")
        ckpt_path = str(candidate)
    if args.resume_latest:
        if ckpt_path is not None or args.allow_existing_output:
            parser.error("--resume-latest replaces --ckpt-path and --allow-existing-output; give only one of them")
        picked = launch_guard.newest_resume_checkpoint(args.output_dir)
        if picked is None:
            raise SystemExit(f"LAUNCH GUARD REFUSED: --resume-latest (RESUME=1) but {launch_guard.canonical(args.output_dir)} "
                             "holds no intact epoch-boundary checkpoint (a ready resume-epoch-NNN.ckpt or an epoch-NNN.ckpt); "
                             "nothing was started")
        ckpt_path = str(picked[1].resolve())
        print(f"Resuming from the newest intact epoch-boundary checkpoint: {ckpt_path} (completed epochs {picked[0]})")
    print(f"📋 Parsed arguments: {args}")

    # Load config from YAML
    print(f"📂 Loading config from: {args.config_yaml_path}")
    config_dict = load_config_yaml(args.config_yaml_path)
    check_yaml_keys(config_dict, args.config_yaml_path)
    print(f"✅ Config loaded: {config_dict['dataset']}")

    # Override config with command line arguments
    config_dict = apply_cli_overrides(config_dict, args, parser)

    # Create config object
    config = create_pretraining_config(**config_dict)
    if ckpt_path is not None:
        try:
            check_resume_identity(ckpt_path, config, args.output_dir)  # before the output directory or any record is written
        except ResumeIdentityError as error:
            parser.error(str(error))

    # Refuse a directory another run is writing or one that already holds checkpoints (spawned DDP ranks skip this).
    if os.environ.get("LOCAL_RANK", "0") == "0":
        try:
            launch_guard.guard_worker_start(args.output_dir, ckpt_path, args.allow_existing_output)
        except launch_guard.LaunchRefused as exc:
            raise SystemExit(f"LAUNCH GUARD REFUSED: {exc}") from None
        if args.resume_latest:
            # The pick above ran before the lock was held: a run may have ended in this directory since. Pick again now.
            repicked = launch_guard.newest_resume_checkpoint(args.output_dir)
            if repicked is None or str(repicked[1].resolve()) != ckpt_path:
                raise SystemExit(f"LAUNCH GUARD REFUSED: --resume-latest picked {ckpt_path} before the run lock was taken, but the "
                                 f"newest intact epoch-boundary checkpoint is now {repicked[1].resolve() if repicked else None}; "
                                 "nothing was started, repeat the command")

    for line in wandb_naming_warnings(config, args.wandb_run_name):
        print(line)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    # Spawned DDP ranks set LOCAL_RANK > 0; only the launching process records itself.
    if os.environ.get("LOCAL_RANK", "0") == "0":
        print(f"🧾 Process record: {write_process_record(args.output_dir)}")

    # Train the model
    model, trainer = train_universal_pretraining(
        config=config,
        dataset_name=config.dataset,
        dataset_dir=config.dataset_download_dir,
        output_dir=args.output_dir,
        wandb_project=getattr(config, 'wandb_project_name', 'MIND-Project-Pretraining'),
        wandb_run_name=getattr(config, 'wandb_run_name', 'multidomain-pretrain'),
        ckpt_path=ckpt_path,
        resume_every=args.resume_every,
        resume_keep=args.resume_keep,
    )

    print("🎉 Training completed successfully!")


if __name__ == "__main__":
    main()
