#!/usr/bin/env python3
"""
Lazy-Loading Universal Dataset

Memory-efficient dataset that loads PyG data on-demand from disk.
Ideal for large-scale datasets (1M+ samples) that don't fit in RAM.

Usage:
    from lazy_universal_dataset import LazyUniversalDataset
    
    dataset = LazyUniversalDataset(
        chunk_pt_files=[
            'processed/chunk_0/processed/data.pt',
            'processed/chunk_1/processed/data.pt',
            ...
        ],
        transform=my_transform
    )
    
    # Works with PyTorch DataLoader
    loader = DataLoader(dataset, batch_size=8, shuffle=True)
"""

import re
import torch
import json
import hashlib
import os
import time
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.data.separate import separate
from collections import OrderedDict
from pathlib import Path
from typing import List, Optional, Callable, Dict, Any, Iterable
from tqdm import tqdm

from data_loading.atom_position_vocab import (
    RARE_ATOMIC_NUMBER,
    VIRTUAL_ATOMIC_NUMBER,
    is_virtual_position_code,
)
from data_loading.bond_contract import validate_graph_edges
from data_loading.corpus_exclusions import validate_excluded_ids
from data_loading.pt_schema import (
    PT_SCHEMA_NAME,
    EdgeFreeRuntimeContract,
    decode_edge_free_sample,
    normalize_schema_domain,
    split_chunk_payload,
    validate_edge_free_schema,
)

INDEX_MAP_SUFFIX = "_index_map.json"


def normalize_legacy_atom_ids(sample: Data) -> Data:
    """Repair legacy V and Br ids from semantic position labels.

    Existing production caches predate the explicit V=120 mapping. Their
    semantic ``pos_code`` still distinguishes V1..Vn from real rare atoms, so
    the migration can happen safely at load time without rewriting the .pt.
    Older RNA caches also encoded atom-name BR as boron z=5; BR is one of the
    11 common elements and is restored to bromine z=35 here.
    """
    if not hasattr(sample, 'z') or sample.z is None:
        return sample
    if not hasattr(sample, 'pos_code') or sample.pos_code is None:
        return sample

    pos_codes = sample.pos_code
    if (len(pos_codes) == 1
            and isinstance(pos_codes[0], (list, tuple))):
        pos_codes = pos_codes[0]
    if len(pos_codes) != sample.z.numel():
        raise ValueError(
            "Cannot disambiguate legacy virtual atoms: "
            f"pos_code/z length mismatch ({len(pos_codes)} != {sample.z.numel()})"
        )

    virtual_mask = torch.tensor(
        [is_virtual_position_code(code) for code in pos_codes],
        dtype=torch.bool,
        device=sample.z.device,
    )
    legacy_virtual_mask = virtual_mask & (sample.z == RARE_ATOMIC_NUMBER)
    bromine_mask = torch.tensor(
        [str(code).strip().upper() == 'BR' for code in pos_codes],
        dtype=torch.bool,
        device=sample.z.device,
    ) & (sample.z != 35)
    if legacy_virtual_mask.any() or bromine_mask.any():
        sample.z = sample.z.clone()
        sample.z[legacy_virtual_mask] = VIRTUAL_ATOMIC_NUMBER
        sample.z[bromine_mask] = 35
    return sample


class LazyUniversalDataset(Dataset):
    """
    Lazy-loading dataset for PyG data stored in multiple .pt files.
    
    Key Features:
    - Memory-efficient: Only loads chunks on-demand
    - LRU caching: Keeps most recently used chunks in memory
    - Compatible with PyTorch DataLoader and random_split
    - Supports transforms
    
    RAM Usage:
    - Metadata: ~10KB per chunk
    - Cache: max_cache_chunks × chunk_size × 20KB (default: ~1.5GB)
    - Total: ~2GB for 1M proteins (vs ~50GB with InMemoryDataset)
    """
    
    def __init__(
        self,
        chunk_pt_files: List[str],
        transform: Optional[Callable] = None,
        max_cache_chunks: int = 3,
        verbose: bool = True,
        load_metadata: bool = False,
        metadata_search_paths: Optional[List[str]] = None,
        max_graph_atoms_by_domain: Optional[Dict[str, int]] = None,
        edge_free_runtime: Optional[EdgeFreeRuntimeContract] = None,
        chunk_split_tags: Optional[List[Optional[str]]] = None,
        oversized_graph_policy_by_domain: Optional[Dict[str, str]] = None,
        excluded_ids_by_domain: Optional[Dict[str, Iterable[str]]] = None,
        exclusion_inventory_chunk_files: Optional[Dict[str, List[str]]] = None,
    ):
        """
        Initialize LazyUniversalDataset
        
        Args:
            chunk_pt_files: List of paths to processed .pt files
            transform: Optional transform to apply to each sample
            max_cache_chunks: Maximum number of chunks to keep in RAM (default: 3)
            verbose: Print loading information
            load_metadata: If True, load metadata for atom-aware sampling (default: False)
            edge_free_runtime: Config-derived contract required to decode
                versioned edge-free protein/RNA chunks (``data_loading.pt_schema``).
            chunk_split_tags: Per-chunk fixed split (``train``/``val``/``test``) or
                ``None`` for chunks that are randomly split by sample.
            oversized_graph_policy_by_domain: ``error`` (default) or ``skip`` per
                metadata dataset type for graphs above ``max_graph_atoms``. Skipped
                graphs stay indexed but are listed in ``excluded_indices``.
            excluded_ids_by_domain: Optional ``{domain: mol_ids}`` (domain = metadata
                ``dataset_type``: ``protein``, ``rna`` or ``coconut``). Every loaded graph of that
                domain whose chunk-metadata ``mol_id`` is listed joins ``excluded_indices`` and is
                recorded in ``id_excluded_records`` (separate from the oversized ``excluded_records``).
                Needs ``load_metadata=True``. See ``_apply_id_exclusions`` for the exact contract.
            exclusion_inventory_chunk_files: Optional ``{domain: chunk .pt files}`` of chunks that
                exist for the domain but are NOT loaded here (other splits, chunks outside
                ``chunk_range``). Only their metadata is read, to tell an id that lives in an
                unloaded chunk from an id that exists nowhere.
        """
        # Filter out PyG metadata files (pre_transform.pt, pre_filter.pt)
        self.chunk_pt_files = [
            str(Path(f).resolve()) for f in chunk_pt_files 
            if not Path(f).name.startswith('pre_')
        ]
        self.transform = transform
        self.max_cache_chunks = max_cache_chunks
        self.verbose = verbose
        self.load_metadata = load_metadata
        self.metadata_search_paths = metadata_search_paths or []
        self.max_graph_atoms_by_domain = max_graph_atoms_by_domain or {}
        self.edge_free_runtime = edge_free_runtime
        if chunk_split_tags is None:
            chunk_split_tags = [None] * len(self.chunk_pt_files)
        if len(chunk_split_tags) != len(self.chunk_pt_files):
            raise ValueError("chunk_split_tags must have one entry per chunk")
        invalid_tags = set(chunk_split_tags) - {None, 'train', 'val', 'test'}
        if invalid_tags:
            raise ValueError(f"invalid chunk split tags: {sorted(invalid_tags)}")
        self.chunk_split_tags = list(chunk_split_tags)
        self.oversized_graph_policy_by_domain = oversized_graph_policy_by_domain or {}
        invalid_policies = {
            domain: policy
            for domain, policy in self.oversized_graph_policy_by_domain.items()
            if policy not in ('error', 'skip')
        }
        if invalid_policies:
            raise ValueError(f"oversized graph policy must be error or skip: {invalid_policies}")
        # Global sample indices excluded by a ``skip`` size policy, with their records.
        self.excluded_indices: set = set()
        self.excluded_records: list = []
        # Graphs excluded by id (corpus exclusion manifest); kept apart from the oversized records.
        self.id_excluded_records: list = []
        self.corpus_exclusion_report: Optional[dict] = None
        self.corpus_exclusion_provenance: Optional[dict] = None  # set by core.train_pretrain with the manifest sha256
        self.excluded_ids_by_domain = None
        if excluded_ids_by_domain is not None:
            if not isinstance(excluded_ids_by_domain, dict) or not excluded_ids_by_domain:
                raise ValueError("excluded_ids_by_domain must be a non-empty {domain: mol_ids} mapping")
            self.excluded_ids_by_domain = {
                domain: validate_excluded_ids(domain, ids, "excluded_ids_by_domain")
                for domain, ids in excluded_ids_by_domain.items()
            }
            if not load_metadata:
                raise ValueError("excluded_ids_by_domain needs load_metadata=True (ids live in the chunk metadata)")
        elif exclusion_inventory_chunk_files is not None:
            raise ValueError("exclusion_inventory_chunk_files was given without excluded_ids_by_domain")
        self.exclusion_inventory_chunk_files = {
            domain: [str(Path(f).resolve()) for f in files]
            for domain, files in (exclusion_inventory_chunk_files or {}).items()
        }
        
        # LRU cache for loaded chunks
        self._cache = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0
        self._cache_loads = 0
        self._cache_load_seconds = 0.0
        self._template_metadata_cache = {}
        self._template_metadata_hits = 0
        self._template_metadata_misses = 0
        
        # Metadata storage
        self.metadata_loaded = False
        self.chunk_metadata = []  # List of metadata dicts (one per chunk)
        self.sample_metadata_index = []  # Global index -> metadata mapping
        # Edge-free schema declared by each chunk's metadata (None = legacy PT)
        self.metadata_schemas = [None] * len(self.chunk_pt_files)
        
        # Build index map: which sample is in which file?
        self._build_index_map()
        
        # Load metadata if requested
        if self.load_metadata:
            self._load_metadata()
            self._validate_graph_size_limits()
            if self.excluded_ids_by_domain is not None:
                self._apply_id_exclusions()
        
        if self.verbose:
            print(f"✅ LazyUniversalDataset initialized:")
            print(f"   Total chunks: {len(self.chunk_pt_files)}")
            print(f"   Total samples: {self.total_samples:,}")
            print(f"   Cache size: {self.max_cache_chunks} chunks")
            print(f"   Estimated cache RAM: ~{self._estimate_cache_ram():.0f}MB")
            if self.load_metadata:
                print(f"   Metadata loaded: {'✅ Yes' if self.metadata_loaded else '⚠️ No (fallback mode)'}")

    @staticmethod
    def _index_map_cache_path(chunk_pt_files: List[str]) -> Path:
        """Derive a selection-specific path outside the production data tree."""
        if not chunk_pt_files:
            raise ValueError("chunk_pt_files is empty")

        resolved_files = [str(Path(path).resolve()) for path in chunk_pt_files]
        first = Path(resolved_files[0])
        chunk_dir = first.parent.parent
        base_name = re.sub(r"_chunk_\d+$", "", chunk_dir.name)
        selection_key = hashlib.sha256(
            json.dumps(resolved_files, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        cache_dir = Path(
            os.environ.get(
                "MIND_INDEX_MAP_CACHE_DIR",
                Path.home() / ".cache" / "mind" / "index_maps",
            )
        ).expanduser()
        return cache_dir / f"{base_name}_{selection_key}{INDEX_MAP_SUFFIX}"
    
    def _build_index_map(self):
        """Build index map: (global_idx -> (file_idx, local_idx, pt_file)). Uses a cache when available."""
        cache_path = self._index_map_cache_path(self.chunk_pt_files)
        resolved_files = [str(Path(f).resolve()) for f in self.chunk_pt_files]

        if cache_path.exists():
            try:
                with open(cache_path, "r") as f:
                    cached = json.load(f)
            except Exception:
                cached = None

            if cached and cached.get("chunk_pt_files") == resolved_files:
                self.samples_per_file = cached["samples_per_file"]
                self.total_samples = cached["total_samples"]
                self.file_ranges = []
                cumsum = 0
                for n_samples, pt_file in zip(self.samples_per_file, self.chunk_pt_files):
                    self.file_ranges.append((cumsum, cumsum + n_samples, pt_file))
                    cumsum += n_samples
                if self.verbose:
                    print(f"   Index map loaded from cache: {cache_path}")
                return

        self.file_ranges = []
        self.samples_per_file = []
        cumsum = 0
        
        desc = "Building index map" if self.verbose else None
        for pt_file in tqdm(self.chunk_pt_files, desc=desc, disable=not self.verbose):
            if not Path(pt_file).exists():
                raise FileNotFoundError(f"Chunk file not found: {pt_file}")
            
            # Load only slices to count samples (minimal RAM)
            try:
                payload = torch.load(
                    pt_file,
                    map_location='cpu',
                    weights_only=False,
                    mmap=True,
                )
            except Exception as e:
                raise RuntimeError(f"Failed to load {pt_file}: {e}")
            _, slices, _ = split_chunk_payload(payload, origin=pt_file)
            
            # Determine number of samples
            # Use 'pos' as reference (every sample must have positions)
            if 'pos' not in slices:
                raise ValueError(f"Invalid .pt file (no 'pos' in slices): {pt_file}")
            
            n_samples = len(slices['pos']) - 1
            self.samples_per_file.append(n_samples)
            self.file_ranges.append((cumsum, cumsum + n_samples, pt_file))
            cumsum += n_samples
            
            # Free memory immediately
            del slices
        
        self.total_samples = cumsum
        
        if self.total_samples == 0:
            raise ValueError("No samples found in any chunk files!")

        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "w") as f:
                json.dump(
                    {
                        "chunk_pt_files": resolved_files,
                        "samples_per_file": self.samples_per_file,
                        "total_samples": self.total_samples,
                    },
                    f,
                    indent=2,
                )
            if self.verbose:
                print(f"   Index map saved to cache: {cache_path}")
        except Exception as e:
            if self.verbose:
                print(f"   Could not save index map cache: {e}")
    
    def _estimate_cache_ram(self):
        """Estimate RAM usage for cache (in MB)"""
        # Rough estimate: 20KB per protein sample
        avg_samples_per_chunk = sum(self.samples_per_file) / len(self.samples_per_file)
        ram_per_chunk_mb = avg_samples_per_chunk * 20 / 1024  # KB to MB
        total_cache_ram = ram_per_chunk_mb * self.max_cache_chunks
        return total_cache_ram
    
    def __len__(self):
        """Return total number of samples"""
        return self.total_samples
    
    def __getitem__(self, idx: int) -> Data:
        """
        Get a single sample by index.
        
        This method:
        1. Finds which chunk file contains the sample
        2. Loads the chunk (or retrieves from cache)
        3. Extracts the specific sample using PyG's separate() function
        4. Applies transform if specified
        
        Args:
            idx: Global sample index
            
        Returns:
            PyG Data object
        """
        if idx < 0 or idx >= self.total_samples:
            raise IndexError(f"Index {idx} out of range [0, {self.total_samples})")
        
        # Find which file contains this sample
        for chunk_idx, (start_idx, end_idx, pt_file) in enumerate(self.file_ranges):
            if start_idx <= idx < end_idx:
                local_idx = idx - start_idx
                
                # Load chunk if not in cache
                if pt_file not in self._cache:
                    self._cache_misses += 1
                    self._load_chunk(pt_file)
                else:
                    self._cache_hits += 1
                    # Move to end (most recently used)
                    self._cache.move_to_end(pt_file)
                
                # Extract sample
                data, slices, schema = self._cache[pt_file]
                sample = self._extract_sample(data, slices, local_idx)
                if schema is not None:
                    sample = decode_edge_free_sample(
                        sample, schema, self.edge_free_runtime
                    )
                sample = normalize_legacy_atom_ids(sample)
                sample = self._normalize_sample_for_collate(sample)
                
                # Add dataset_type for batch statistics
                if self.metadata_loaded and chunk_idx < len(self.chunk_metadata):
                    sample.dataset_type = self.chunk_metadata[chunk_idx].get('dataset_type', 'unknown')
                else:
                    # Fallback: infer from filename
                    filename = pt_file.lower()
                    if 'pdb' in filename or 'protein' in filename:
                        sample.dataset_type = 'protein'
                    elif 'qm9' in filename:
                        sample.dataset_type = 'qm9'
                    elif 'metabolite' in filename:
                        sample.dataset_type = 'metabolite'
                    elif 'rna' in filename:
                        sample.dataset_type = 'rna'
                    else:
                        sample.dataset_type = 'unknown'

                # Build transient numeric template roles after graph extraction.
                # They are collated into batches but never persisted to source PTs.
                from core.masked_slot_mapping import attach_runtime_template_metadata
                domain = str(sample.dataset_type).lower()
                caches_template_metadata = domain in ("pdb", "protein", "rna")
                cached_template_metadata = (
                    self._template_metadata_cache.get(idx)
                    if caches_template_metadata else None
                )
                if cached_template_metadata is None:
                    if caches_template_metadata:
                        self._template_metadata_misses += 1
                    sample = attach_runtime_template_metadata(sample)
                    if caches_template_metadata:
                        self._template_metadata_cache[idx] = tuple(
                            getattr(sample, name)
                            for name in (
                                "template_domain_id",
                                "template_slot_order",
                                "template_anchor_order",
                                "template_virtual_slot",
                                "template_reason_bits",
                            )
                        )
                else:
                    self._template_metadata_hits += 1
                    for name, value in zip(
                        (
                            "template_domain_id",
                            "template_slot_order",
                            "template_anchor_order",
                            "template_virtual_slot",
                            "template_reason_bits",
                        ),
                        cached_template_metadata,
                    ):
                        setattr(sample, name, value)
                
                # Apply transform
                if self.transform is not None:
                    sample = self.transform(sample)
                
                return sample
        
        # Should never reach here
        raise IndexError(f"Could not locate index {idx}")
    
    def _load_chunk(self, pt_file: str):
        """Load a chunk file into cache"""
        started_at = time.perf_counter()
        # Evict oldest chunk if cache is full
        if len(self._cache) >= self.max_cache_chunks:
            oldest_file = next(iter(self._cache))
            del self._cache[oldest_file]
        
        # Load new chunk
        payload = torch.load(pt_file, map_location='cpu', weights_only=False)
        data, slices, schema = split_chunk_payload(payload, origin=pt_file)
        chunk_idx = self.chunk_pt_files.index(pt_file)
        if self.metadata_loaded and schema != self.metadata_schemas[chunk_idx]:
            raise ValueError(
                f"{pt_file}: PT schema does not match its metadata JSON "
                f"({PT_SCHEMA_NAME} in PT: {schema is not None}, "
                f"in metadata: {self.metadata_schemas[chunk_idx] is not None})"
            )
        if schema is not None:
            self._require_edge_free_runtime(schema, pt_file)
        self._cache[pt_file] = (data, slices, schema)
        self._cache_loads += 1
        self._cache_load_seconds += time.perf_counter() - started_at

    @staticmethod
    def _normalize_sample_for_collate(sample: Data) -> Data:
        """Normalize legacy bonds and record graph-level source before compaction.

        Legacy empty tensors also represent missing information, so only a
        nonempty full list establishes an explicit source. Never infer this
        flag from atom degrees or from the later compact bond list.
        """
        graph_ids = torch.zeros(sample.num_nodes, dtype=torch.long, device=sample.z.device)
        if not hasattr(sample, "bond_edge_index") or sample.bond_edge_index is None:
            sample.bond_edge_index = torch.empty((2, 0), dtype=torch.long, device=sample.z.device)
        validate_graph_edges(
            sample.bond_edge_index, graph_ids,
            name=f"bond_edge_index (mol_id={getattr(sample, 'mol_id', '?')}, "
                 f"dataset_type={getattr(sample, 'dataset_type', '?')})",
        )
        sample.has_explicit_bonds = torch.tensor(
            [sample.bond_edge_index.numel() > 0], dtype=torch.bool, device=sample.z.device,
        )
        return sample
    
    def _extract_sample(self, data: Data, slices: dict, idx: int) -> Data:
        """
        Extract a single sample from collated data.
        
        This uses PyG's separate() function which handles:
        - Tensor slicing based on slices dictionary
        - Edge index offsetting
        - Heterogeneous data structures
        
        Args:
            data: Collated PyG Data object
            slices: Slices dictionary
            idx: Local index within this chunk
            
        Returns:
            Individual PyG Data object
        """
        # Use PyG's built-in separate function
        sample = separate(
            cls=data.__class__,
            batch=data,
            idx=idx,
            slice_dict=slices,
            inc_dict=None,
            decrement=False
        )
        
        return sample
    
    def get_chunk_stats(self):
        """Get statistics about chunks"""
        return {
            'num_chunks': len(self.chunk_pt_files),
            'total_samples': self.total_samples,
            'samples_per_chunk': self.samples_per_file,
            'avg_samples_per_chunk': sum(self.samples_per_file) / len(self.samples_per_file),
            'cache_size': self.max_cache_chunks,
            'cached_chunks': list(self._cache.keys()),
        }

    def get_cache_telemetry(self):
        """Return measured in-process chunk-cache counters."""
        requests = self._cache_hits + self._cache_misses
        return {
            'hits': self._cache_hits,
            'misses': self._cache_misses,
            'loads': self._cache_loads,
            'load_seconds': self._cache_load_seconds,
            'hit_rate': self._cache_hits / requests if requests else 0.0,
            'template_metadata_hits': self._template_metadata_hits,
            'template_metadata_misses': self._template_metadata_misses,
        }
    
    def clear_cache(self):
        """Clear the chunk cache to free memory"""
        self._cache.clear()
        self._template_metadata_cache.clear()
    
    def _read_chunk_metadata(self, pt_file: str) -> dict:
        """Read the metadata JSON next to ``pt_file`` (or in a search path); missing or unreadable raises."""
        pt_path = Path(pt_file)
        metadata_path = pt_path.parent / f"{pt_path.stem}_metadata.json"

        # If not found in same directory, check alternative search paths
        if not metadata_path.exists():
            for search_path in self.metadata_search_paths:
                alt_path = Path(search_path) / f"{pt_path.stem}_metadata.json"
                if alt_path.exists():
                    metadata_path = alt_path
                    break
            else:
                raise FileNotFoundError(
                    f"Chunk metadata missing for {pt_file} (expected {metadata_path}); "
                    "run data_loading/create_chunk_metadata.py --chunk-dir <chunk directory>"
                )

        try:
            with open(metadata_path, 'r') as f:
                return json.load(f)
        except (OSError, ValueError) as e:
            raise ValueError(f"Cannot read chunk metadata {metadata_path}: {e}") from e

    def _load_metadata(self):
        """
        Load metadata from JSON files for all chunks.
        
        Metadata files are expected to be in the same directory as .pt files
        with naming convention: <chunk_name>_metadata.json
        
        Missing or unreadable metadata raises: the caller asked for metadata, and a silent
        metadata-free mode would change sampling and dataset types without notice.
        """
        if self.verbose:
            print("🔄 Loading chunk metadata...")
        
        for chunk_idx, pt_file in enumerate(self.chunk_pt_files):
            self.chunk_metadata.append(self._read_chunk_metadata(pt_file))
        
        self.metadata_loaded = True
        self._load_metadata_schemas()
        self._build_metadata_index()
        
        if self.verbose:
            total_atoms = sum(m['total_atoms'] for m in self.chunk_metadata)
            dataset_types = set(m['dataset_type'] for m in self.chunk_metadata)
            print(f"✅ Metadata loaded for {len(self.chunk_metadata)} chunks")
            print(f"   Total atoms: {total_atoms:,}")
            print(f"   Dataset types: {', '.join(sorted(dataset_types))}")
    
    def _require_edge_free_runtime(self, schema: dict, origin: str) -> None:
        if self.edge_free_runtime is None:
            raise ValueError(
                f"{origin}: edge-free {schema['domain']} chunk requires an "
                "edge_free_runtime contract derived from the training config"
            )
        self.edge_free_runtime.require_domain(schema['domain'], origin=origin)

    def _load_metadata_schemas(self):
        """Validate edge-free schemas declared in metadata before any split."""
        for chunk_idx, metadata in enumerate(self.chunk_metadata):
            pt_file = self.chunk_pt_files[chunk_idx]
            schema = metadata.get(PT_SCHEMA_NAME)
            if schema is None:
                continue
            schema = validate_edge_free_schema(schema, origin=f"{pt_file} metadata")
            if normalize_schema_domain(metadata.get('dataset_type')) != schema['domain']:
                raise ValueError(
                    f"{pt_file}: metadata dataset_type {metadata.get('dataset_type')!r} "
                    f"does not match schema domain {schema['domain']!r}"
                )
            self._require_edge_free_runtime(schema, pt_file)
            self.metadata_schemas[chunk_idx] = schema
        for chunk_idx, metadata in enumerate(self.chunk_metadata):
            declared = metadata.get('split')
            assigned = self.chunk_split_tags[chunk_idx]
            if declared is not None and declared != assigned:
                raise ValueError(
                    f"{self.chunk_pt_files[chunk_idx]}: metadata declares split "
                    f"{declared!r} but the config assigns {assigned!r}; configure "
                    "this domain with explicit train/val/test splits"
                )

    def _build_metadata_index(self):
        """
        Build global sample index -> metadata mapping.
        
        This enables O(1) metadata lookup by global sample index.
        """
        self.sample_metadata_index = []
        
        for chunk_idx, metadata in enumerate(self.chunk_metadata):
            for sample_meta in metadata['samples']:
                self.sample_metadata_index.append({
                    'chunk_idx': chunk_idx,
                    'local_idx': sample_meta['idx'],
                    'num_atoms': sample_meta['num_atoms'],
                    'num_edges': sample_meta['num_edges'],
                    'bucket': sample_meta['bucket'],
                    'dataset_type': metadata['dataset_type']
                })

    def _validate_graph_size_limits(self):
        """Apply per-domain graph-size limits before train/val/test splitting.

        Limits are keyed by metadata ``dataset_type``. A graph above its limit
        raises under the ``error`` policy and is recorded in
        ``excluded_indices`` under the ``skip`` policy.
        """
        if not self.max_graph_atoms_by_domain:
            return
        if not self.metadata_loaded:
            raise ValueError("max_graph_atoms requires complete chunk metadata")
        loaded_domains = {str(m.get('dataset_type', 'unknown')) for m in self.chunk_metadata}
        unknown = sorted(set(self.max_graph_atoms_by_domain) - loaded_domains)
        if unknown:
            raise ValueError(
                f"max_graph_atoms configured for {unknown}, but loaded chunk "
                f"dataset types are {sorted(loaded_domains)}"
            )

        for chunk_idx, metadata in enumerate(self.chunk_metadata):
            domain = str(metadata.get('dataset_type', 'unknown'))
            limit = self.max_graph_atoms_by_domain.get(domain)
            if limit is None:
                continue
            policy = self.oversized_graph_policy_by_domain.get(domain, 'error')
            start_idx = self.file_ranges[chunk_idx][0]
            for sample in metadata['samples']:
                node_count = int(sample['num_atoms'])
                if node_count <= limit:
                    continue
                structure_id = sample.get('mol_id', '<metadata-unavailable>')
                if policy == 'skip':
                    self.excluded_indices.add(start_idx + int(sample['idx']))
                    self.excluded_records.append({
                        'mol_id': structure_id, 'domain': domain,
                        'num_atoms': node_count, 'limit': limit,
                        'chunk': self.chunk_pt_files[chunk_idx],
                        'split': self.chunk_split_tags[chunk_idx],
                    })
                    continue
                raise ValueError(
                    "Oversized graph rejected before split assignment: "
                    f"structure_id={structure_id}, domain={domain}, "
                    f"node_count={node_count}, split=all, configured_limit={limit}, "
                    f"chunk={self.chunk_pt_files[chunk_idx]}, local_idx={sample['idx']}"
                )
        if self.excluded_records:
            by_domain = {}
            for record in self.excluded_records:
                by_domain[record['domain']] = by_domain.get(record['domain'], 0) + 1
            print(
                f"⚠️  Oversized graphs skipped by policy: {by_domain} "
                f"(first: {self.excluded_records[:3]})"
            )
    
    def _apply_id_exclusions(self):
        """Add graphs named by ``excluded_ids_by_domain`` to ``excluded_indices``.

        Contract, per domain in the exclusion mapping:

        * Every LOADED chunk whose metadata ``dataset_type`` is the domain is scanned; a sample
          without a string ``mol_id`` raises (the domain cannot be matched by id). A sample whose
          ``mol_id`` is listed joins ``excluded_indices`` (global index ``chunk start + idx``)
          and ``id_excluded_records`` (never the oversized ``excluded_records``). A graph that is
          also oversized is still counted once in ``excluded_indices``; the report counts it under
          ``already_excluded_as_oversized``.
        * A listed id found in no loaded chunk is classified with ``exclusion_inventory_chunk_files``
          (chunks of the domain that are not loaded: other splits, chunks outside ``chunk_range``):
          found in one of them -> counted in ``ids_outside_loaded_range`` and reported, not an
          error; found nowhere (or no inventory for the domain was given) -> ValueError naming the
          first ids, because such an id was expected in the corpus and is missing.
        * A domain with no loaded chunk at all is reported under ``domain_loaded: false`` with all
          its ids in ``ids_domain_not_loaded`` (a run may load a subset of domains).
        * An id matched by more than one graph excludes all of them and is counted in
          ``ids_matched_more_than_once``.
        * Default (``excluded_ids_by_domain`` is None): this method is not called.
        """
        if not self.metadata_loaded:
            raise ValueError("excluded_ids_by_domain requires complete chunk metadata")
        match_counts = {domain: {} for domain in self.excluded_ids_by_domain}
        loaded = {domain: False for domain in self.excluded_ids_by_domain}
        report = {
            domain: {
                'requested_ids': len(ids), 'domain_loaded': False, 'excluded_graphs': 0,
                'excluded_by_split': {}, 'ids_matched_more_than_once': 0,
                'already_excluded_as_oversized': 0, 'ids_outside_loaded_range': 0,
                'ids_domain_not_loaded': 0,
            }
            for domain, ids in self.excluded_ids_by_domain.items()
        }
        for chunk_idx, metadata in enumerate(self.chunk_metadata):
            domain = str(metadata.get('dataset_type', 'unknown'))
            ids = self.excluded_ids_by_domain.get(domain)
            if ids is None:
                continue
            loaded[domain] = True
            start_idx = self.file_ranges[chunk_idx][0]
            split = self.chunk_split_tags[chunk_idx]
            for sample in metadata['samples']:
                mol_id = sample.get('mol_id')
                if not isinstance(mol_id, str):
                    raise ValueError(
                        f"cannot exclude {domain} graphs by id: chunk {self.chunk_pt_files[chunk_idx]} has a "
                        f"sample without a string mol_id (idx={sample.get('idx')}, mol_id={mol_id!r}); the "
                        f"chunk stores no per-graph ids, so a manifest that lists {domain} ids cannot be "
                        f"applied to it (use chunks that store ids, or a manifest without a {domain} section)"
                    )
                if mol_id not in ids:
                    continue
                index = start_idx + int(sample['idx'])
                match_counts[domain][mol_id] = match_counts[domain].get(mol_id, 0) + 1
                if index in self.excluded_indices:
                    report[domain]['already_excluded_as_oversized'] += 1
                self.excluded_indices.add(index)
                self.id_excluded_records.append({
                    'mol_id': mol_id, 'domain': domain,
                    'chunk': self.chunk_pt_files[chunk_idx], 'split': split,
                })
                key = split if split is not None else 'random_pool'
                by_split = report[domain]['excluded_by_split']
                by_split[key] = by_split.get(key, 0) + 1
                report[domain]['excluded_graphs'] += 1

        for domain, ids in self.excluded_ids_by_domain.items():
            entry = report[domain]
            entry['domain_loaded'] = loaded[domain]
            if not loaded[domain]:
                entry['ids_domain_not_loaded'] = len(ids)
                continue
            entry['ids_matched_more_than_once'] = sum(1 for n in match_counts[domain].values() if n > 1)
            unmatched = ids - set(match_counts[domain])
            if not unmatched:
                continue
            outside = self._ids_in_unloaded_chunks(domain, unmatched)
            missing = unmatched - outside
            if missing:
                raise ValueError(
                    f"corpus exclusion lists {len(missing)} {domain} id(s) found in no loaded chunk and "
                    f"in none of the {len(self.exclusion_inventory_chunk_files.get(domain, []))} unloaded "
                    f"{domain} chunks given for the inventory; first: {sorted(missing)[:10]}"
                )
            entry['ids_outside_loaded_range'] = len(outside)

        self.corpus_exclusion_report = report
        print(f"Corpus exclusion by id: {report}")

    def _ids_in_unloaded_chunks(self, domain: str, wanted: frozenset) -> set:
        """Ids of ``wanted`` that appear in the metadata of the unloaded ``domain`` chunks."""
        found = set()
        for pt_file in self.exclusion_inventory_chunk_files.get(domain, []):
            metadata = self._read_chunk_metadata(pt_file)
            if str(metadata.get('dataset_type', 'unknown')) != domain:
                raise ValueError(
                    f"exclusion inventory chunk {pt_file} has dataset_type "
                    f"{metadata.get('dataset_type')!r}, expected {domain!r}"
                )
            for sample in metadata['samples']:
                mol_id = sample.get('mol_id')
                if not isinstance(mol_id, str):
                    raise ValueError(
                        f"exclusion inventory chunk {pt_file} has a sample without a string mol_id "
                        f"(idx={sample.get('idx')}, mol_id={mol_id!r}); the chunk stores no per-graph ids, "
                        f"so a manifest that lists {domain} ids cannot be applied to it"
                    )
                if mol_id in wanted:
                    found.add(mol_id)
            if found == wanted:
                break
        return found

    def get_sample_metadata(self, idx: int) -> Optional[Dict[str, Any]]:
        """
        Get metadata for a sample without loading the chunk.
        
        Args:
            idx: Global sample index
            
        Returns:
            Dictionary with metadata or None if metadata not loaded
        """
        if not self.metadata_loaded:
            return None
        
        if idx < 0 or idx >= len(self.sample_metadata_index):
            raise IndexError(f"Index {idx} out of range [0, {len(self.sample_metadata_index)})")
        
        return self.sample_metadata_index[idx]
    
    def get_chunk_metadata(self, chunk_idx: int) -> Optional[Dict[str, Any]]:
        """
        Get metadata for an entire chunk.
        
        Args:
            chunk_idx: Chunk index (0 to num_chunks-1)
            
        Returns:
            Dictionary with chunk metadata or None if metadata not loaded
        """
        if not self.metadata_loaded:
            return None
        
        if chunk_idx < 0 or chunk_idx >= len(self.chunk_metadata):
            raise IndexError(f"Chunk index {chunk_idx} out of range [0, {len(self.chunk_metadata)})")
        
        return self.chunk_metadata[chunk_idx]
    
    def get_chunks_by_type(self, dataset_type: str) -> List[int]:
        """
        Get all chunk indices for a specific dataset type.
        
        Args:
            dataset_type: Dataset type (e.g., 'pdb', 'qm9', 'metabolite')
            
        Returns:
            List of chunk indices
        """
        if not self.metadata_loaded:
            return []
        
        return [
            i for i, meta in enumerate(self.chunk_metadata)
            if meta['dataset_type'] == dataset_type
        ]
    
    def get_chunk_indices(self, chunk_idx: int) -> List[int]:
        """
        Get all global sample indices for a specific chunk.
        
        Used by ChunkAwareSampler to enable sequential chunk reading.
        
        Args:
            chunk_idx: Index of the chunk (0 to num_chunks-1)
            
        Returns:
            List of global sample indices in this chunk
        """
        if chunk_idx < 0 or chunk_idx >= len(self.chunk_pt_files):
            raise IndexError(f"Chunk index {chunk_idx} out of range [0, {len(self.chunk_pt_files)})")
        
        start_idx, end_idx, _ = self.file_ranges[chunk_idx]
        return list(range(start_idx, end_idx))
