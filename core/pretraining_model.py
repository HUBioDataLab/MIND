import contextlib
import copy
import io
import math
from types import SimpleNamespace
import torch
import pytorch_lightning as pl
from pytorch_lightning.trainer.states import TrainerFn
import bitsandbytes as bnb

from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import to_dense_batch
from collections import Counter, defaultdict
from typing import Optional, List, Dict

from esa.utils.norm_layers import BN, LN
from esa.masked_layers import ESA
from esa.mlp_utils import SmallMLP
# Sub-module imports
from core import lr_schedule
from core.pretraining_config import PretrainingConfig, create_pretraining_config
from core.resume_checkpoint import CORPUS_IDENTITY_KEY
from core.block_masking import legacy_oxt_eligible_node_mask, select_whole_blocks
from core.masked_coordinate_corruption import apply_masked_slot_template_
from core.masked_slot_mapping import flatten_pos_codes
from core.coconut_counterfactual import apply_coconut_counterfactual
from core.coconut_geometry_hiding import hide_masked_coconut_geometry
from core.counterfactual_eval import COCONUT_MODES, apply_counterfactual
from core.unimol_geometry_hiding import hide_masked_unimol_geometry
from core.metrics.domain_mlm_metrics import canonical_domain
from core.molecular_encoder import (
    UniversalMolecularEncoder,
    build_domain_local_slot_ids,
    nearest_multiple_of_8,
)
from core.pretraining_tasks import PretrainingTasks
from core.virtual_slot_graph import (
    build_geometry_neutral_graph_view,
    build_slot_readout_edges_for_owner_mode,
)
from data_loading.bond_contract import resolve_bond_sources
from data_loading.masking_utils import (
    compute_coconut_masking_metrics,
    get_graph_dataset_type,
    is_coconut_dataset_type,
    select_mask_indices,
    slice_bond_edge_index,
)

# Backward-compatibility re-exports (other files can still import from here)
__all__ = [
    'PretrainingConfig',
    'create_pretraining_config',
    'UniversalMolecularEncoder',
    'nearest_multiple_of_8',
    'PretrainingTasks',
    'PretrainingESAModel',
]


_LEGACY_INVARIANT_SAB_TOKEN = ".sab.invariant_sab."
_REAL_EQUIVARIANT_STATE_TOKENS = (
    ".equivariant_interaction.",
    ".equivariant_to_scalar.",
    ".inv_to_equiv.",
    ".equiv_to_inv_gate.",
)


def _migrate_legacy_invariant_sab_state_dict(state_dict, expected_keys):
    """Rename wrapper-only SAB keys for the direct invariant architecture.

    Historical configs requested equivariance even though NequIP/e3nn were
    unavailable. Those checkpoints contain only invariant SAB tensors nested
    under ``sab.invariant_sab``. The tensor values are directly compatible
    with today's invariant SAB; only their names differ.
    """
    if any(
        token in key
        for key in state_dict
        for token in _REAL_EQUIVARIANT_STATE_TOKENS
    ):
        raise RuntimeError(
            "checkpoint contains real equivariant branch weights and cannot "
            "be silently loaded into an invariant-only model"
        )

    legacy_keys = [
        key for key in state_dict if _LEGACY_INVARIANT_SAB_TOKEN in key
    ]
    if not legacy_keys:
        return state_dict, 0

    original_keys = set(state_dict)
    expected_keys = set(expected_keys)
    migrated = state_dict.__class__()
    for key, value in state_dict.items():
        target = key.replace(_LEGACY_INVARIANT_SAB_TOKEN, ".sab.")
        if target != key:
            if target in original_keys:
                raise RuntimeError(
                    f"checkpoint contains both legacy and direct SAB key: {target}"
                )
            if target not in expected_keys:
                raise RuntimeError(
                    f"legacy SAB key has no invariant-model target: {target}"
                )
        if target in migrated:
            raise RuntimeError(f"checkpoint key migration collision: {target}")
        migrated[target] = value

    metadata = getattr(state_dict, "_metadata", None)
    if metadata is not None:
        migrated._metadata = metadata.__class__(
            (
                key.replace(".sab.invariant_sab", ".sab"),
                value,
            )
            for key, value in metadata.items()
        )
    return migrated, len(legacy_keys)


# Graph readout of a terminal 'P' layer (PMA decoder and its output projection).
_GRAPH_READOUT_PREFIXES = ("esa_backbone.decoder.", "esa_backbone.decoder_linear.")
# Heads built only when their task is enabled or the config has 'P'
# (core.pretraining_tasks.PretrainingTasks).
_OPTIONAL_HEAD_PREFIXES = ("pretraining_tasks.coordinate_denoising_head.",)


def _drop_unbuilt_module_keys(state_dict, expected_keys):
    """Drop checkpoint tensors of optional modules the model does not build.

    A model whose layer_types has no 'P' builds no graph readout, and the
    coordinate-denoising head only when its task is enabled or layer_types has 'P'. No pretraining
    loss reads the graph readout and a disabled task's head receives no gradient, so
    their tensors are dropped. Any other key difference raises.

    Returns the filtered state dict and the dropped keys in checkpoint order.
    """
    expected_keys = set(expected_keys)
    unbuilt_prefixes = tuple(
        prefix
        for prefix in _GRAPH_READOUT_PREFIXES + _OPTIONAL_HEAD_PREFIXES
        if not any(key.startswith(prefix) for key in expected_keys)
    )
    dropped = [
        key for key in state_dict
        if key not in expected_keys and key.startswith(unbuilt_prefixes)
    ]
    unexpected = [
        key for key in state_dict
        if key not in expected_keys and not key.startswith(unbuilt_prefixes)
    ]
    missing = sorted(expected_keys - set(state_dict))
    if unexpected or missing:
        raise RuntimeError(
            "checkpoint does not match the model architecture: "
            f"{len(unexpected)} unexpected key(s) {unexpected[:8]}, "
            f"{len(missing)} missing key(s) {missing[:8]}"
        )
    if not dropped:
        return state_dict, dropped
    dropped_set = set(dropped)
    filtered = state_dict.__class__(
        (key, value) for key, value in state_dict.items() if key not in dropped_set
    )
    metadata = getattr(state_dict, "_metadata", None)
    if metadata is not None:
        filtered._metadata = metadata
    return filtered, dropped


def _drop_optimizer_entries(optimizer_states, checkpoint_param_names, dropped):
    """Remove dropped parameters from saved optimizer states and renumber the rest.

    ``checkpoint_param_names`` lists the parameters of the model that wrote the
    checkpoint in ``model.parameters()`` order. Only the layout ``configure_optimizers``
    writes is supported: one parameter group whose ids are ``0..n-1`` in that order. Any
    other layout (several groups, reordered or partial ids, saved ``param_names`` that
    disagree) raises, since unnamed ids could otherwise pair a moment history with the
    wrong parameter. State entries that are not parameter ids are kept unchanged. A
    dropped parameter must have no optimizer state: dropping trained optimizer state
    would change a resumed run, so that case raises.
    """
    dropped = set(dropped)
    names = list(checkpoint_param_names)
    expected_ids = list(range(len(names)))
    remapped_states = []
    for opt_state in optimizer_states:
        groups = opt_state["param_groups"]
        if len(groups) != 1 or list(groups[0]["params"]) != expected_ids:
            covered = [len(group["params"]) for group in groups]
            raise RuntimeError(
                "unsupported optimizer layout: expected one parameter group with ids "
                f"0..{len(names) - 1} in model.parameters() order (the checkpoint's model has "
                f"{len(names)} parameters), got {len(groups)} group(s) covering {covered} ids"
            )
        group = groups[0]
        saved_names = group.get("param_names")
        if saved_names is not None and list(saved_names) != names:
            raise RuntimeError("optimizer param_names disagree with the checkpoint's parameter order")
        state = opt_state["state"]
        foreign = [key for key in state if isinstance(key, int) and key not in expected_ids]
        if foreign:
            raise RuntimeError(f"optimizer state has entries {foreign[:8]} outside the parameter ids")
        trained = sorted(
            names[pid] for pid in expected_ids if names[pid] in dropped and pid in state
        )
        if trained:
            raise RuntimeError(
                f"checkpoint has optimizer state for {len(trained)} parameter(s) of unbuilt "
                f"modules {trained[:8]}; refusing to drop trained state"
            )
        new_id = {}
        for pid in expected_ids:
            if names[pid] not in dropped:
                new_id[pid] = len(new_id)
        new_group = {**group, "params": list(range(len(new_id)))}
        if saved_names is not None:
            new_group["param_names"] = [names[pid] for pid in new_id]
        new_state = {
            (new_id[key] if isinstance(key, int) else key): value
            for key, value in state.items()
            if not isinstance(key, int) or key in new_id
        }
        remapped_states.append({**opt_state, "param_groups": [new_group], "state": new_state})
    return remapped_states


def _checkpoint_parameter_names(model_cls, checkpoint, state_keys):
    """Parameter names of the model that wrote ``checkpoint``, in optimizer order.

    The model is rebuilt from the checkpoint's saved hyperparameters (with the random
    state restored afterwards), and must reproduce the checkpoint's state-dict keys
    exactly; buffers are therefore never mistaken for parameters.
    """
    hparams = checkpoint.get("hyper_parameters")
    if not hparams:
        raise RuntimeError(
            "cannot renumber the optimizer state: the checkpoint stores no hyper_parameters, "
            "so the architecture that wrote it is unknown"
        )
    with torch.random.fork_rng(devices=[]), contextlib.redirect_stdout(io.StringIO()):
        source = model_cls(**hparams)
    source_keys = set(source.state_dict())
    if source_keys != set(state_keys):
        raise RuntimeError(
            "the checkpoint's saved config does not rebuild its state dict: "
            f"{sorted(source_keys - set(state_keys))[:8]} missing from the checkpoint, "
            f"{sorted(set(state_keys) - source_keys)[:8]} not built by the config"
        )
    return [name for name, _ in source.named_parameters()]


def epoch_lr_factor(epoch: int, total_epochs: int, warmup_fraction: float = 0.1) -> float:
    """Per-epoch LR factor: stepped linear warmup, then cosine towards 0.1x."""
    warmup_epochs = max(1, int(total_epochs * warmup_fraction))
    if epoch < warmup_epochs:
        return float(epoch + 1) / float(warmup_epochs)
    progress = (epoch - warmup_epochs) / max(1, (total_epochs - warmup_epochs))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return 0.1 + 0.9 * cosine


def step_warmup_steps(total_steps: int, warmup_fraction: float) -> int:
    if warmup_fraction <= 0.0:
        return 0
    return max(1, int(total_steps * warmup_fraction))


def step_lr_factor(step: int, total_steps: int, warmup_steps: int) -> float:
    """LR factor used by optimizer step ``step`` (zero-based).

    Linear warmup reaches 1.0 at step ``warmup_steps - 1``; the cosine then ends at
    exactly 0.1x on the last step ``total_steps - 1`` and stays there if training runs longer.
    """
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = min(1.0, (step - warmup_steps + 1) / max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return 0.1 + 0.9 * cosine


def resolve_total_optimizer_steps(trainer) -> int:
    """Optimizer steps of the whole run as the trainer resolves them (max_steps caps epochs)."""
    if trainer is None:
        raise RuntimeError("lr_schedule_interval=step needs the model to be attached to a Trainer")
    total = trainer.estimated_stepping_batches
    if not math.isfinite(total) or int(total) < 1:
        raise ValueError(f"cannot build a step LR schedule: the trainer resolves {total!r} optimizer steps")
    return int(total)


def build_lr_scheduler(optimizer, config, trainer=None) -> dict:
    """Lightning scheduler config for ``config.lr_schedule_interval`` (epoch or step)."""
    interval = getattr(config, "lr_schedule_interval", "epoch")
    fraction = float(getattr(config, "lr_warmup_fraction", 0.1))
    if lr_schedule.open_ended(config):
        if interval != "step":
            raise ValueError(f"lr_schedule_mode={config.lr_schedule_mode} needs lr_schedule_interval: step")
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_schedule.build_open_ended_factor(config))
        return {"scheduler": scheduler, "interval": interval, "monitor": config.monitor_loss_name}
    if interval == "epoch":
        total_epochs = getattr(config, "max_epochs", 100)
        lr_lambda = lambda epoch: epoch_lr_factor(epoch, total_epochs, fraction)
    elif interval == "step":
        total_steps = resolve_total_optimizer_steps(trainer)
        warmup_steps = step_warmup_steps(total_steps, fraction)
        lr_lambda = lambda step: step_lr_factor(step, total_steps, warmup_steps)
        print(f"LR schedule: per step, total_steps={total_steps}, warmup_steps={warmup_steps}, floor=0.1x")
    else:
        raise ValueError(f"lr_schedule_interval must be 'epoch' or 'step', got {interval!r}")
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return {"scheduler": scheduler, "interval": interval, "monitor": config.monitor_loss_name}


def gradient_norm_fp32(parameters) -> Optional[torch.Tensor]:
    """Global L2 norm of all gradients in FP32 as one tensor (no host synchronization)."""
    grads = [p.grad.detach() for p in parameters if p.grad is not None]
    if not grads:
        return None
    norms = torch._foreach_norm(grads, 2, dtype=torch.float32)
    return torch.linalg.vector_norm(torch.stack(norms), 2)


class PretrainingESAModel(pl.LightningModule):
    """
    Universal pretraining ESA model for all molecular systems.
    Orchestrates the encoder, ESA backbone, and all pretraining task losses.
    """

    def __init__(
        self,
        config: Optional[PretrainingConfig] = None,
        **legacy_hparams,
    ):
        super().__init__()
        if config is None:
            if not legacy_hparams:
                raise TypeError("PretrainingESAModel requires a config")
            # Lightning checkpoints written before the nested-config format
            # stored every config field as a top-level hyperparameter. Their
            # equivariant=true setting produced no equivariant parameters in
            # the supported training environment, so reconstruct the actual
            # invariant architecture before loading those tensors.
            config = create_pretraining_config(**legacy_hparams)
            config.use_equivariant_features = False
        elif isinstance(config, dict):
            if legacy_hparams:
                raise TypeError(
                    "nested config cannot be combined with legacy hyperparameters"
                )
            config = create_pretraining_config(**config)
        elif legacy_hparams:
            raise TypeError(
                "config object cannot be combined with legacy hyperparameters"
            )

        self.config = config
        self.save_hyperparameters({"config": dict(vars(config))})

        # Universal molecular encoder
        self.encoder = UniversalMolecularEncoder(config)

        # ESA backbone (with layer-wise equivariant integration if enabled)
        st_args = dict(
            num_outputs=32,
            dim_output=config.graph_dim,
            xformers_or_torch_attn=config.xformers_or_torch_attn,
            dim_hidden=config.hidden_dims,
            num_heads=config.num_heads,
            sab_dropout=config.sab_dropout,
            mab_dropout=config.mab_dropout,
            pma_dropout=config.pma_dropout,
            use_mlps=config.use_mlps,
            mlp_hidden_size=config.mlp_hidden_size,
            mlp_type=config.mlp_type,
            norm_type=config.norm_type,
            node_or_edge=config.apply_attention_on,
            residual_dropout=config.attn_residual_dropout,
            set_max_items=nearest_multiple_of_8(config.set_max_items + 1),
            use_bfloat16=config.use_bfloat16,
            layer_types=config.layer_types,
            num_mlp_layers=config.num_mlp_layers,
            pre_or_post=config.pre_or_post,
            pma_residual_dropout=config.pma_residual_dropout,
            use_mlp_ln=config.use_mlp_ln,
            mlp_dropout=config.mlp_dropout,
            use_equivariant=config.use_equivariant_features,
            equivariant_lmax=config.equivariant_lmax,
            equivariant_num_features=config.equivariant_num_features,
            equivariant_fusion_method=config.equivariant_fusion_method,
            equivariant_cross_connection=config.equivariant_cross_connection,
        )

        self.esa_backbone = ESA(**st_args)

        if hasattr(config, 'use_distance_bias') and config.use_distance_bias:
            self.esa_backbone.use_distance_bias = True
            self.esa_backbone.distance_bias_scale = getattr(config, 'distance_bias_scale', 1.0)
            self.esa_backbone.distance_bias_cutoff = getattr(config, 'distance_bias_cutoff', 10.0)
            print(f"✅ Distance-based attention bias enabled: scale={self.esa_backbone.distance_bias_scale}, cutoff={self.esa_backbone.distance_bias_cutoff}Å")

        # Pretraining tasks (all loss heads)
        self.pretraining_tasks = PretrainingTasks(config)
        self._loss_skip_totals = Counter()
        # Validation/test-only diagnostics read by DomainMLMMetricsCallback:
        # number of encoder-visible node states sampled per batch for the
        # embedding-health metrics (0 = off). Never used by training_step.
        self.eval_embedding_sample_nodes = 0
        # Evaluation-only counterfactual corruption of masked UniMol or COCONUT atoms
        # (core/counterfactual_eval.CounterfactualSettings); set by
        # core/evaluate_pretrain.py only, None in every other run.
        self.counterfactual_eval = None

        self.equivariant_requested = bool(config.use_equivariant_features)
        self.equivariant_effective = bool(
            self.esa_backbone.use_equivariant
        )
        print(
            "Pretraining geometry: "
            f"invariant_3d={'ENABLED' if config.use_3d_coordinates else 'DISABLED'} | "
            f"equivariant_requested={self.equivariant_requested} | "
            f"equivariant_effective={self.equivariant_effective}"
        )

        # Output projection for node-level tasks
        if config.apply_attention_on == "edge":
            self.node_edge_mlp = None  # Created dynamically on first forward pass
        else:
            if config.mlp_type in ["standard", "gated_mlp"]:
                self.node_mlp = SmallMLP(
                    in_dim=config.graph_dim,
                    inter_dim=128,
                    out_dim=config.hidden_dims[0],
                    use_ln=False,
                    dropout_p=0,
                    num_layers=config.num_mlp_layers if config.num_mlp_layers > 1 else config.num_mlp_layers + 1,
                )

        # Normalization
        norm_fn = BN if config.norm_type == "BN" else LN
        self.mlp_norm = norm_fn(config.hidden_dims[0])

        # Metrics tracking
        self.train_metrics = defaultdict(list)
        self.val_metrics = defaultdict(list)
        self.test_metrics = defaultdict(list)

        if self.config.apply_attention_on == "node":
            self.config.is_node_task = True

    def on_save_checkpoint(self, checkpoint):
        # Set by the trainer once the corpus is open; absent for models built without a dataset.
        identity = getattr(self, "corpus_identity", None)
        if identity is not None:
            checkpoint[CORPUS_IDENTITY_KEY] = dict(identity)

    def on_load_checkpoint(self, checkpoint):
        if self.equivariant_effective:
            return
        state_dict, migrated_count = _migrate_legacy_invariant_sab_state_dict(
            checkpoint["state_dict"], self.state_dict().keys()
        )
        checkpoint["state_dict"] = state_dict
        if migrated_count:
            print(
                "Migrated "
                f"{migrated_count} legacy invariant SAB checkpoint keys "
                "to the direct invariant layout."
            )
        model_keys = self.state_dict().keys()
        filtered, dropped = _drop_unbuilt_module_keys(state_dict, model_keys)
        if not dropped:
            return
        # The optimizer state is read only when a fit resumes from this checkpoint
        # (Lightning restores optimizers for TrainerFn.FITTING only); a weight-only
        # load (load_from_checkpoint, validate/test) leaves it untouched.
        if "optimizer_states" in checkpoint and self._restores_training_state():
            if migrated_count:
                raise RuntimeError(
                    "resuming optimizer state of a checkpoint with legacy SAB keys into a model "
                    "without its graph readout is not supported"
                )
            checkpoint["optimizer_states"] = _drop_optimizer_entries(
                checkpoint["optimizer_states"],
                _checkpoint_parameter_names(type(self), checkpoint, state_dict.keys()),
                dropped,
            )
        dropped_numel = sum(int(state_dict[key].numel()) for key in dropped)
        modules = sorted(
            prefix.rstrip(".")
            for prefix in _GRAPH_READOUT_PREFIXES + _OPTIONAL_HEAD_PREFIXES
            if any(key.startswith(prefix) for key in dropped)
        )
        checkpoint["state_dict"] = filtered
        print(
            f"Dropped {len(dropped)} checkpoint tensors ({dropped_numel:,} values) of modules "
            f"this model does not build: {modules}"
        )

    def _restores_training_state(self) -> bool:
        """True while a Trainer fits this model, the only case Lightning restores optimizers."""
        trainer = getattr(self, "_trainer", None)
        return trainer is not None and trainer.state.fn == TrainerFn.FITTING

    def _inject_latent_slot_readouts(
        self,
        batch,
        graph_view,
        full_node_embeddings: torch.Tensor,
        full_slot_ids: torch.Tensor,
        slot_readout_mode: str,
    ) -> torch.Tensor:
        """Create hidden side/base slot states from encoded backbone states.

        The fixed-width slots stay available to MLM and masked-distance heads,
        but they are not ESA nodes. Each state is the mean of its residue or
        nucleotide backbone plus its existing domain-local slot embedding.
        """
        target_nodes = torch.where(graph_view.target_slot_mask)[0]
        if target_nodes.numel() == 0:
            return full_node_embeddings

        slot_embedding = getattr(
            self.encoder, "domain_local_slot_embedding", None
        )
        if slot_embedding is None:
            raise RuntimeError(
                "latent slot readout requires use_domain_local_slot_embedding=true"
            )

        readout_edges = build_slot_readout_edges_for_owner_mode(
            batch, graph_view, slot_readout_mode
        )
        context_sum = full_node_embeddings.new_zeros(
            full_node_embeddings.shape
        )
        context_count = full_node_embeddings.new_zeros(
            (full_node_embeddings.size(0),)
        )
        if readout_edges.numel():
            slots, anchors = readout_edges
            context_sum.index_add_(
                0, slots, full_node_embeddings.index_select(0, anchors)
            )
            context_count.index_add_(
                0,
                slots,
                torch.ones(
                    slots.numel(),
                    dtype=full_node_embeddings.dtype,
                    device=full_node_embeddings.device,
                ),
            )
        if slot_readout_mode == "correct" and bool(
            (context_count[target_nodes] == 0).any()
        ):
            raise RuntimeError("a latent slot has no owner-backbone readout")

        context = context_sum[target_nodes] / context_count[
            target_nodes
        ].clamp_min(1).unsqueeze(-1)
        slot_states = slot_embedding(full_slot_ids[target_nodes])
        if slot_states.size(-1) != context.size(-1):
            raise RuntimeError(
                "latent slot/readout dimensions differ: "
                f"slot={slot_states.size(-1)}, backbone={context.size(-1)}"
            )
        slot_states = F.layer_norm(
            context + slot_states, (context.size(-1),)
        )
        result = full_node_embeddings.clone()
        # Under bf16 autocast the layer norm runs in float32. On CUDA the ESA states
        # are float32 too, so this is a no-op there; the CPU path keeps bf16 states.
        result.index_copy_(0, target_nodes, slot_states.to(result.dtype))
        return result

    def _apply_counterfactual_eval(
        self, batch, pos, edge_index, attention_edge_index, batch_mapping, encoder_batch, active
    ):
        """Evaluation-only corruption of what the encoder/ESA see of masked UniMol atoms.

        Returns (encoder pos, ESA edges, encoder batch). ``batch.pos`` (the frame of the
        distance losses), ``batch.z`` and the mask stay clean. See core/counterfactual_eval.py.
        """
        settings = self.counterfactual_eval
        if self.training:
            raise RuntimeError("counterfactual_eval is evaluation-only and cannot run in training mode")
        if self.config.apply_attention_on != "node":
            raise ValueError("counterfactual_eval supports apply_attention_on='node' only")
        mlm_mask = getattr(batch, "mlm_mask", None)
        if mlm_mask is None:
            raise ValueError("counterfactual_eval needs batch.mlm_mask (MLM masking must run first)")
        seeds = getattr(batch, "eval_mask_seed", None)
        if seeds is None:
            raise ValueError(
                "counterfactual_eval needs the per-graph batch.eval_mask_seed of core/evaluate_pretrain.py"
            )
        graph_types = self._graph_dtype_list(batch)
        if graph_types is None:
            raise ValueError("counterfactual_eval needs batch.dataset_type")
        graph_domains = [canonical_domain(value) for value in graph_types]
        if active is not None:
            mlm_mask = mlm_mask[active]
        if settings.mode in COCONUT_MODES:
            return self._apply_coconut_counterfactual_eval(
                batch, pos, edge_index, attention_edge_index, batch_mapping, encoder_batch, active,
                graph_domains, mlm_mask, seeds,
            )
        if active is None:
            has_explicit_bonds = resolve_bond_sources(batch, batch_mapping, len(graph_domains))[1]
        else:
            has_explicit_bonds = encoder_batch.has_explicit_bonds
        # Graphs whose bond list is the distance-proxy topology of unimol_masked_geometry_hiding
        # are bond-less in the data: the check below concerns the stored bonds.
        hidden_graphs = getattr(encoder_batch, "unimol_hidden_graphs", None)
        if hidden_graphs is not None:
            has_explicit_bonds = has_explicit_bonds & ~hidden_graphs
        for index, domain in enumerate(graph_domains):
            if domain in settings.domains and bool(has_explicit_bonds[index]):
                raise ValueError(
                    f"counterfactual_eval is defined for graphs without explicit bonds; "
                    f"mol_id={getattr(batch, 'mol_id', '?')} graph={index} domain={domain}"
                )
        result = apply_counterfactual(
            settings,
            pos=pos,
            edge_index=edge_index,
            attention_edge_index=attention_edge_index,
            batch_mapping=batch_mapping,
            mlm_mask=mlm_mask.bool(),
            graph_domains=graph_domains,
            eval_mask_seeds=seeds.detach().long().cpu().tolist(),
        )
        # Never write into the shared batch: the encoder gets a shallow copy with the new edges.
        if isinstance(encoder_batch, SimpleNamespace):
            encoder_batch = SimpleNamespace(**vars(encoder_batch))
        else:
            encoder_batch = copy.copy(encoder_batch)
        encoder_batch.edge_index = result.edge_index
        if result.edge_distances is not None:
            encoder_batch.counterfactual_edge_distances = result.edge_distances
        if settings.mode == "masked_edges_remove" and hidden_graphs is not None:
            # With geometry hiding the topology of a masked atom lives in the bond list: cut it too,
            # so that the atom keeps only its mask token and the molecule-global S layers.
            masked = encoder_batch.unimol_hidden_nodes
            bonds = encoder_batch.bond_edge_index
            encoder_batch.bond_edge_index = bonds[:, ~(masked[bonds[0]] | masked[bonds[1]])]
        return result.pos, result.attention_edge_index, encoder_batch

    def _apply_coconut_counterfactual_eval(
        self, batch, pos, edge_index, attention_edge_index, batch_mapping, encoder_batch, active,
        graph_domains, mlm_mask, seeds,
    ):
        """Evaluation-only ``coconut_*`` modes: the masked COCONUT atoms of graphs with explicit bonds.

        Returns (encoder pos, ESA edges, encoder batch) like the UniMol modes. The encoder batch carries the
        new edge and bond lists and, in the context control, ``counterfactual_z`` (the element tokens the
        encoder must read instead of ``batch.z``). See core/coconut_counterfactual.py.
        """
        z = batch.z if active is None else batch.z[active]
        # encoder_batch holds the bond source the encoder reads (compact view, or the batch itself)
        bond_edge_index, has_explicit_bonds = resolve_bond_sources(encoder_batch, batch_mapping, len(graph_domains))
        mol_ids = getattr(batch, "mol_id", None)
        if not isinstance(mol_ids, (list, tuple)) or len(mol_ids) != len(graph_domains):
            mol_ids = None
        result = apply_coconut_counterfactual(
            self.counterfactual_eval,
            z=z,
            pos=pos,
            edge_index=edge_index,
            attention_edge_index=attention_edge_index,
            bond_edge_index=bond_edge_index,
            has_explicit_bonds=has_explicit_bonds,
            batch_mapping=batch_mapping,
            mlm_mask=mlm_mask.bool(),
            graph_domains=graph_domains,
            eval_mask_seeds=seeds.detach().long().cpu().tolist(),
            mol_ids=mol_ids,
        )
        if isinstance(encoder_batch, SimpleNamespace):
            encoder_batch = SimpleNamespace(**vars(encoder_batch))
        else:
            encoder_batch = copy.copy(encoder_batch)
        encoder_batch.edge_index = result.edge_index
        encoder_batch.bond_edge_index = result.bond_edge_index
        encoder_batch.has_explicit_bonds = has_explicit_bonds
        encoder_batch.counterfactual_z = result.z
        return result.pos, result.attention_edge_index, encoder_batch

    def _apply_unimol_geometry_hiding(
        self, batch, pos, edge_index, attention_edge_index, batch_mapping, encoder_batch, active
    ):
        """Hide the geometry of masked UniMol atoms from the encoder and ESA (core/unimol_geometry_hiding.py).

        Returns (encoder pos, ESA edges, encoder batch). ``batch.pos`` (frame of the distance losses),
        ``batch.z`` and the mask stay clean. Called only when the feature is enabled.
        """
        mlm_mask = getattr(batch, "mlm_mask", None)
        if mlm_mask is None:
            if self.training:
                raise ValueError(
                    "unimol_masked_geometry_hiding needs batch.mlm_mask (MLM masking must run before forward in training)"
                )
            # evaluation / embedding without any mask: nothing is masked, nothing to hide
            return pos, attention_edge_index, encoder_batch
        graph_types = self._graph_dtype_list(batch)
        if graph_types is None:
            raise ValueError("unimol_masked_geometry_hiding needs batch.dataset_type")
        graph_domains = [canonical_domain(value) for value in graph_types]
        if active is not None:
            mlm_mask = mlm_mask[active]
            bond_edge_index = encoder_batch.bond_edge_index
            has_explicit_bonds = encoder_batch.has_explicit_bonds
        else:
            bond_edge_index, has_explicit_bonds = resolve_bond_sources(batch, batch_mapping, len(graph_domains))
        mol_ids = getattr(batch, "mol_id", None)
        if not isinstance(mol_ids, (list, tuple)) or len(mol_ids) != len(graph_domains):
            mol_ids = None
        view = hide_masked_unimol_geometry(
            pos=pos,
            edge_index=edge_index,
            attention_edge_index=attention_edge_index,
            batch_mapping=batch_mapping,
            mlm_mask=mlm_mask.bool(),
            graph_domains=graph_domains,
            bond_edge_index=bond_edge_index,
            has_explicit_bonds=has_explicit_bonds,
            bond_threshold_angstrom=self.config.unimol_masked_geometry_hiding["bond_threshold_angstrom"],
            mol_ids=mol_ids,
        )
        # Never write into the shared batch: the encoder gets a shallow copy with the hidden view.
        if isinstance(encoder_batch, SimpleNamespace):
            encoder_batch = SimpleNamespace(**vars(encoder_batch))
        else:
            encoder_batch = copy.copy(encoder_batch)
        encoder_batch.edge_index = view.edge_index
        encoder_batch.bond_edge_index = view.bond_edge_index
        encoder_batch.has_explicit_bonds = view.has_explicit_bonds
        encoder_batch.unimol_hidden_graphs = view.hidden_graphs
        encoder_batch.unimol_hidden_nodes = view.hidden_nodes
        batch.unimol_geometry_hiding_stats = view.stats
        return view.pos, view.attention_edge_index, encoder_batch

    def _coconut_hiding_generator(self):
        """CPU generator of the level-2 bond drops (core/coconut_geometry_hiding.py); ``None`` without drops.

        Drops happen in training mode only, and only when ``bond_drop_max > 0``. The generator is seeded with
        one 62-bit draw from the global CPU RNG (seeded by the run seed and restored by the resume
        checkpoints), so a run is reproducible and a resumed run continues the same draws; evaluation
        never draws, and nothing else is consumed from the global RNG when the feature is off.
        """
        bond_drop_max = self.config.coconut_masked_geometry_hiding.get("bond_drop_max", 0.0)
        if not self.training or bond_drop_max <= 0:
            return 0.0, None
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(torch.randint(0, 2 ** 62, (1,), dtype=torch.long).item()))
        return bond_drop_max, generator

    def _apply_coconut_geometry_hiding(
        self, batch, pos, edge_index, attention_edge_index, batch_mapping, encoder_batch, active
    ):
        """Hide the geometry of masked COCONUT atoms from the encoder and ESA (core/coconut_geometry_hiding.py).

        Returns (encoder pos, ESA edges, encoder batch) like ``_apply_unimol_geometry_hiding``; ``edge_index`` is
        the encoder edge set at this point (after the UniMol view). ``batch.pos`` (frame of the distance losses),
        ``batch.z`` and the mask stay clean. Called only when the feature is enabled.
        """
        mlm_mask = getattr(batch, "mlm_mask", None)
        if mlm_mask is None:
            if self.training:
                raise ValueError(
                    "coconut_masked_geometry_hiding needs batch.mlm_mask (MLM masking must run before forward in training)"
                )
            # evaluation / embedding without any mask: nothing is masked, nothing to hide
            return pos, attention_edge_index, encoder_batch
        graph_types = self._graph_dtype_list(batch)
        if graph_types is None:
            raise ValueError("coconut_masked_geometry_hiding needs batch.dataset_type")
        graph_domains = [canonical_domain(value) for value in graph_types]
        if active is not None:
            mlm_mask = mlm_mask[active]
        # encoder_batch holds the bond source the encoder reads (compact view, UniMol view, or the batch itself)
        bond_edge_index, has_explicit_bonds = resolve_bond_sources(encoder_batch, batch_mapping, len(graph_domains))
        mol_ids = getattr(batch, "mol_id", None)
        if not isinstance(mol_ids, (list, tuple)) or len(mol_ids) != len(graph_domains):
            mol_ids = None
        bond_drop_max, generator = self._coconut_hiding_generator()
        view = hide_masked_coconut_geometry(
            pos=pos,
            edge_index=edge_index,
            attention_edge_index=attention_edge_index,
            bond_edge_index=bond_edge_index,
            has_explicit_bonds=has_explicit_bonds,
            batch_mapping=batch_mapping,
            mlm_mask=mlm_mask.bool(),
            graph_domains=graph_domains,
            mol_ids=mol_ids,
            bond_drop_max=bond_drop_max,
            generator=generator,
        )
        # Never write into the shared batch: the encoder gets a shallow copy with the hidden view.
        if isinstance(encoder_batch, SimpleNamespace):
            encoder_batch = SimpleNamespace(**vars(encoder_batch))
        else:
            encoder_batch = copy.copy(encoder_batch)
        encoder_batch.edge_index = view.edge_index
        encoder_batch.bond_edge_index = view.bond_edge_index
        encoder_batch.has_explicit_bonds = has_explicit_bonds
        batch.coconut_geometry_hiding_stats = view.stats
        return view.pos, view.attention_edge_index, encoder_batch

    def forward(self, batch, slot_readout_mode: str = "correct"):
        """
        Forward pass for pretraining.

        Returns:
            (graph_embeddings, node_embeddings): node_embeddings are the ESA node
            states every pretraining loss and downstream task reads. graph_embeddings
            is the PMA graph readout when layer_types contains 'P' (no loss reads it),
            otherwise None.
        """
        edge_index, batch_mapping = batch.edge_index, batch.batch
        attention_edge_index = edge_index
        pos = getattr(batch, 'pos', None)

        assert hasattr(batch, 'z') and batch.z is not None, \
            "Batch must have 'z' attribute with atomic numbers"
        x = batch.z

        assert pos is not None, "Coordinates (pos) are required for pretraining tasks"

        full_num_nodes = int(x.size(0))
        graph_view = build_geometry_neutral_graph_view(batch, self.config)
        if graph_view is not None:
            full_slot_ids = build_domain_local_slot_ids(
                batch, full_num_nodes, x.device
            )
            active = graph_view.compact_to_full
            x = x[active]
            pos = graph_view.compact_pos
            batch_mapping = batch.batch[active]
            edge_index = graph_view.compact_edge_index
            # ESA sees only the physical graph. Owner routing is a post-ESA
            # latent readout and therefore cannot affect attention geometry.
            attention_edge_index = graph_view.compact_attention_edge_index
            encoder_batch = SimpleNamespace(
                batch=batch_mapping,
                block_idx=batch.block_idx[active],
                edge_index=edge_index,
                bond_edge_index=graph_view.compact_bond_edge_index,
                has_explicit_bonds=graph_view.has_explicit_bonds,
                geometry_valid_mask=graph_view.geometry_valid_mask[active],
                domain_local_slot_ids=full_slot_ids[active],
                dataset_type=getattr(batch, 'dataset_type', None),
                num_graphs=getattr(batch, 'num_graphs', 1),
            )

            # Full-index diagnostics and loss routing remain on the original
            # batch. Clean target coordinates are never copied into encoder_batch.
            batch.active_node_mask = graph_view.active_node_mask
            batch.geometry_valid_mask = graph_view.geometry_valid_mask
            batch.target_slot_mask = graph_view.target_slot_mask
            batch.target_real_slot_mask = graph_view.target_real_slot_mask
            batch.domain_local_slot_ids = full_slot_ids
            batch.slot_readout_edge_index = (
                graph_view.slot_readout_edge_index
            )
            batch.physical_edge_index = graph_view.physical_edge_index
            raw_edges = batch.edge_index
            valid_cached_edges = (
                graph_view.geometry_valid_mask[raw_edges[0]]
                & graph_view.geometry_valid_mask[raw_edges[1]]
            )
            batch.virtual_slot_graph_stats = {
                'visible_virtual_nodes_removed': int(
                    (
                        ~graph_view.active_node_mask
                        & ~graph_view.target_slot_mask
                    ).sum().item()
                ),
                'latent_slot_nodes': int(
                    graph_view.target_slot_mask.sum().item()
                ),
                'latent_real_slot_nodes': int(
                    graph_view.target_real_slot_mask.sum().item()
                ),
                'invalid_cached_edges_removed': int(
                    (~valid_cached_edges).sum().item()
                ),
                'physical_edges': int(
                    graph_view.physical_edge_index.size(1)
                ),
                'slot_readout_links': int(
                    graph_view.slot_readout_edge_index.size(1)
                ),
            }
            # Keep existing downstream loss code in the same centered frame,
            # but compute the center from physical atoms only. Invalid slot
            # coordinates remain unavailable to the encoder view above.
            batch.pos = graph_view.centered_full_pos_for_losses
        else:
            # Preserve the legacy path exactly when the feature is disabled.
            pos_centered = pos.clone()
            for graph_id in torch.unique(batch_mapping):
                mask = batch_mapping == graph_id
                if mask.sum() > 0:
                    com = pos[mask].mean(dim=0, keepdim=True)
                    pos_centered[mask] = pos[mask] - com
            pos = pos_centered
            batch.pos = pos_centered
            encoder_batch = batch

        active_nodes = graph_view.compact_to_full if graph_view is not None else None
        if (getattr(self.config, "unimol_masked_geometry_hiding", None) or {}).get("enabled", False):
            pos, attention_edge_index, encoder_batch = self._apply_unimol_geometry_hiding(
                batch, pos, edge_index, attention_edge_index, batch_mapping, encoder_batch, active_nodes,
            )
        if (getattr(self.config, "coconut_masked_geometry_hiding", None) or {}).get("enabled", False):
            # encoder_batch.edge_index is the encoder's edge set (edge_index itself unless hidden above)
            pos, attention_edge_index, encoder_batch = self._apply_coconut_geometry_hiding(
                batch, pos, encoder_batch.edge_index, attention_edge_index, batch_mapping, encoder_batch,
                active_nodes,
            )

        if getattr(self, "counterfactual_eval", None) is not None:
            # encoder_batch.edge_index is the encoder's edge set (edge_index itself unless hidden above)
            pos, attention_edge_index, encoder_batch = self._apply_counterfactual_eval(
                batch, pos, encoder_batch.edge_index, attention_edge_index, batch_mapping, encoder_batch,
                active_nodes,
            )
            # element tokens of the COCONUT context control (absent in every other mode)
            x = getattr(encoder_batch, "counterfactual_z", x)

        # Encode nodes
        node_embeddings = self.encoder(x, pos, encoder_batch)
        if node_embeddings is None:
            raise ValueError("Encoder returned None embeddings")

        # ============================================================
        # EDGE ATTENTION PATH
        # ============================================================
        if self.config.apply_attention_on == "edge":
            source = node_embeddings[edge_index[0]]
            target = node_embeddings[edge_index[1]]
            h = torch.cat((source, target), dim=1)

            edge_attr = getattr(batch, 'edge_attr', None)
            if edge_attr is not None:
                h = torch.cat((h, edge_attr.float()), dim=1)

            # Route large/RNA batches through a separate MLP to preserve checkpoint compat
            is_rna = False
            if hasattr(batch, 'dataset_type'):
                dataset_type = batch.dataset_type
                if isinstance(dataset_type, (list, tuple)):
                    is_rna = any(str(dt).upper() == 'RNA' for dt in dataset_type)
                elif isinstance(dataset_type, str):
                    is_rna = dataset_type.upper() == 'RNA'

            num_atoms = x.size(0)
            use_sparse_computation = is_rna or (num_atoms > 500)

            device = node_embeddings.device
            h = h.to(device)

            if use_sparse_computation:
                if not hasattr(self, 'rna_node_edge_mlp') or self.rna_node_edge_mlp is None:
                    self.rna_node_edge_mlp = SmallMLP(
                        in_dim=h.shape[1],
                        inter_dim=128,
                        out_dim=self.config.hidden_dims[0],
                        use_ln=False,
                        dropout_p=0,
                        num_layers=max(2, self.config.num_mlp_layers),
                    ).to(device)
                h = self.rna_node_edge_mlp(h)
            else:
                if self.node_edge_mlp is None:
                    target_num_layers = self.config.num_mlp_layers if self.config.num_mlp_layers > 1 else self.config.num_mlp_layers + 1
                    self.node_edge_mlp = SmallMLP(
                        in_dim=h.shape[1],
                        inter_dim=128,
                        out_dim=self.config.hidden_dims[0],
                        use_ln=False,
                        dropout_p=0,
                        num_layers=target_num_layers,
                    ).to(device)
                h = self.node_edge_mlp(h)

            edge_index = edge_index.to(device)
            batch_mapping = batch_mapping.to(device)
            edge_batch_index = batch_mapping.index_select(0, edge_index[0])

            if self.config.set_max_items and self.config.set_max_items > 0:
                num_max_items = nearest_multiple_of_8(self.config.set_max_items + 1)
            else:
                counts = torch.bincount(edge_batch_index)
                num_max_items = int(counts.max().item())
                num_max_items = nearest_multiple_of_8(num_max_items + 1)

            h, _ = to_dense_batch(h, edge_batch_index, fill_value=0, max_num_nodes=num_max_items)

            unique_nodes = torch.unique(edge_index)
            node_id_map = {int(n.item()): i for i, n in enumerate(unique_nodes)}
            local_edge_index = edge_index.clone()
            local_edge_index[0] = torch.tensor(
                [node_id_map[int(i)] for i in edge_index[0].tolist()], device=edge_index.device
            )
            local_edge_index[1] = torch.tensor(
                [node_id_map[int(i)] for i in edge_index[1].tolist()], device=edge_index.device
            )

            esa_output = self.esa_backbone(h, local_edge_index, batch_mapping, num_max_items=num_max_items, pos=pos)
            graph_emb, _ = esa_output
            h = graph_emb
            h_node_level = node_embeddings  # pre-attention for node-level tasks in edge mode

        # ============================================================
        # NODE ATTENTION PATH
        # ============================================================
        else:
            device = node_embeddings.device
            h = self.mlp_norm(self.node_mlp(node_embeddings))
            batch_mapping = batch_mapping.to(device)

            if self.config.set_max_items and self.config.set_max_items > 0:
                num_max_items = nearest_multiple_of_8(self.config.set_max_items + 1)
            else:
                counts = torch.bincount(batch_mapping)
                num_max_items = nearest_multiple_of_8(int(counts.max().item()) + 1)

            if getattr(self.config, "esa_packed_rows", False):
                # Packed rows: [T, D] in node order, no padded [B, N, D] tensor.
                dense_batch_index = None
            else:
                h, dense_batch_index = to_dense_batch(
                    h, batch_mapping, fill_value=0, max_num_nodes=num_max_items
                )

            esa_output = self.esa_backbone(
                h,
                attention_edge_index,
                batch_mapping=batch_mapping,
                num_max_items=num_max_items,
                pos=pos,
            )
            graph_emb, node_emb_before_pma = esa_output

            if node_emb_before_pma.dim() == 3:
                h_node_level = node_emb_before_pma[dense_batch_index]
            else:
                h_node_level = node_emb_before_pma

            h = graph_emb

        if graph_view is not None:
            compact_node_embeddings = h_node_level
            h_node_level = compact_node_embeddings.new_zeros(
                (full_num_nodes, compact_node_embeddings.size(-1))
            )
            h_node_level.index_copy_(
                0, graph_view.compact_to_full, compact_node_embeddings
            )
            h_node_level = PretrainingESAModel._inject_latent_slot_readouts(
                self,
                batch,
                graph_view,
                h_node_level,
                full_slot_ids,
                slot_readout_mode,
            )

        return h, h_node_level

    # ------------------------------------------------------------------
    # Pre-encoder masking helpers (called before forward() in each step)
    # ------------------------------------------------------------------

    def _graph_masking_params(self, dataset_type: Optional[str], for_coord: bool = False):
        """Ratio and bond edges config for a single graph in a batch."""
        if is_coconut_dataset_type(dataset_type):
            ratio = getattr(self.config, 'coconut_mask_ratio', 0.15)
            method = getattr(self.config, 'coconut_masking_method', 'random_atom')
            num_walks = getattr(self.config, 'coconut_num_random_walks', 1)
        else:
            if for_coord:
                ratio = getattr(self.config, 'coordinate_denoising_mask_ratio', 0.15)
            else:
                ratio = getattr(self.config, 'mlm_mask_ratio', 0.15)
            method = 'random_atom'
            num_walks = 1
        return ratio, method, num_walks

    def _select_graph_mask_indices(
        self,
        batch,
        graph_idx: int,
        indices: torch.Tensor,
        for_coord: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        n = indices.size(0)
        device = indices.device
        dtype = get_graph_dataset_type(getattr(batch, 'dataset_type', None), graph_idx)
        ratio, coconut_method, num_walks = self._graph_masking_params(dtype, for_coord=for_coord)
        bond_edge_index = getattr(batch, 'bond_edge_index', None)
        bond_sub = None
        if bond_edge_index is not None and bond_edge_index.numel() > 0:
            node_offset = int(indices[0].item())
            bond_sub = slice_bond_edge_index(bond_edge_index, node_offset, n)
            if bond_sub.numel() > 0:
                bond_sub = bond_sub.to(device)
        local_indices = select_mask_indices(
            n,
            ratio,
            method='random_atom',
            bond_edge_index=bond_sub,
            dataset_type=dtype,
            coconut_method=coconut_method,
            num_walks=num_walks,
            device=device,
            generator=generator,
        )
        return indices[local_indices]

    def _ensure_mlm_attributes(self, batch, batch_idx: int = 0, is_validation: bool = False):
        """Add MLM masking on-the-fly if not already present.

        Default: atom-level random masking for all graph types — applied
        identically to proteins, metabolites, QM9, RNA, etc.

        `config.protein_block_mlm=True` switches protein/pdb graphs to whole
        residue masking. `config.rna_block_mlm=True` independently switches
        RNA graphs to whole nucleotide masking. Other domains remain
        atom-level. Both block paths use one shared selection object so future
        coordinate templating can consume the MLM selection without a second
        random draw.

        Args:
            batch_idx: Batch index used for deterministic val/test masking.
            is_validation: True for validation/test steps; activates the
                deterministic seed path for MLM masks across cycles. Other
                randomized geometry/target paths can still vary the losses.
        """
        if "mlm" not in self.config.pretraining_tasks:
            return
        if hasattr(batch, 'mlm_mask') and batch.mlm_mask is not None:
            return
        if not hasattr(batch, 'z') or batch.z is None:
            return

        use_block_for_protein = getattr(self.config, 'protein_block_mlm', False)
        use_block_for_rna = getattr(self.config, 'rna_block_mlm', False)
        atom_mask_ratio = getattr(self.config, 'mlm_mask_ratio', 0.15)
        protein_block_mask_ratio = getattr(
            self.config, 'protein_block_mlm_ratio', 0.15
        )
        rna_block_mask_ratio = getattr(self.config, 'rna_block_mlm_ratio', 0.15)
        # Training only: a per-graph protein ratio drawn from this range. Validation, test and
        # offline evaluation always use the fixed protein_block_mlm_ratio.
        protein_ratio_range = (
            None if is_validation
            else getattr(self.config, 'protein_block_mlm_ratio_range', None)
        )
        mask_token = 0
        z = batch.z.long()
        batch.original_types = z.clone()
        num_nodes = z.size(0)
        device = z.device
        mlm_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
        masked_types = z.clone()

        # Per-graph dtype map. PyG collates dataset_type as a list-of-strings
        # over graphs in the batch; len == batch.num_graphs.
        dtype_list = self._graph_dtype_list(batch)
        protein_keys = {'pdb', 'protein'}
        rna_keys = {'rna'}
        template_settings = getattr(self.config, 'masked_slot_template', None) or {}
        neutral_slot_settings = getattr(
            self.config, 'geometry_neutral_virtual_slots', None
        ) or {}
        exclude_legacy_oxt = bool(
            getattr(
                self.config,
                'protein_block_mlm_exclude_legacy_oxt',
                False,
            )
            or (
                template_settings.get('enabled', False)
                and template_settings.get('protein', False)
            )
        )
        pos_codes = None
        if exclude_legacy_oxt:
            pos_codes = flatten_pos_codes(batch.pos_code, num_nodes)

        # Deterministic generator for val/test so each validation batch keeps
        # exactly the same masked blocks across every validation cycle and
        # epoch. Training stays stochastic.
        gen = None
        if is_validation:
            seed = int(getattr(self.config, 'seed', 0)) + int(batch_idx) * 100003
            gen = torch.Generator(device='cpu')
            gen.manual_seed(seed)
        # Offline evaluation (core/evaluate_pretrain.py) attaches one seed per
        # graph, derived from the sample's chunk and index. Each graph then
        # gets its own generator, so its mask does not depend on the batch_idx
        # or on the other graphs of its batch. Training batches never carry it.
        per_graph_seeds = (
            getattr(batch, 'eval_mask_seed', None) if is_validation else None
        )
        if per_graph_seeds is not None:
            expected_graphs = int(getattr(batch, 'num_graphs', 1) or 1)
            if per_graph_seeds.numel() != expected_graphs:
                raise ValueError(
                    f"eval_mask_seed has {per_graph_seeds.numel()} entries for "
                    f"{expected_graphs} graphs"
                )
            per_graph_seeds = per_graph_seeds.detach().long().cpu().tolist()

        def _randperm(n: int) -> torch.Tensor:
            if gen is not None:
                return torch.randperm(n, generator=gen).to(device)
            return torch.randperm(n, device=device)

        if hasattr(batch, 'batch') and batch.batch is not None:
            graph_idx = batch.batch
            for g in graph_idx.unique().tolist():
                node_mask = (graph_idx == g)
                indices = torch.where(node_mask)[0]
                n = indices.size(0)
                if n == 0:
                    continue
                if per_graph_seeds is not None:
                    seed = int(per_graph_seeds[g])
                    gen = torch.Generator(device='cpu')
                    gen.manual_seed(seed)

                g_dtype = dtype_list[g] if (dtype_list is not None and g < len(dtype_list)) else None
                is_protein = (g_dtype is not None
                              and str(g_dtype).lower() in protein_keys)
                is_rna = (g_dtype is not None
                          and str(g_dtype).lower() in rna_keys)
                has_block_idx = (
                    hasattr(batch, 'block_idx')
                    and batch.block_idx is not None
                    and batch.block_idx.numel() == num_nodes
                )

                block_mask_ratio = None
                if is_protein and use_block_for_protein:
                    block_mask_ratio = protein_block_mask_ratio
                    if protein_ratio_range is not None:
                        low, high = protein_ratio_range
                        block_mask_ratio = low + (high - low) * float(torch.rand(1).item())
                elif is_rna and use_block_for_rna:
                    block_mask_ratio = rna_block_mask_ratio

                if block_mask_ratio is not None and has_block_idx:
                    eligible_node_mask = None
                    if is_protein and exclude_legacy_oxt:
                        graph_pos_codes = tuple(
                            pos_codes[int(index)] for index in indices
                        )
                        eligible_node_mask = legacy_oxt_eligible_node_mask(
                            batch.block_idx[indices], graph_pos_codes
                        )
                    needs_exact_slot_block = (
                        neutral_slot_settings.get('enabled', False)
                        and (
                            (is_protein and neutral_slot_settings.get('protein', False))
                            or (is_rna and neutral_slot_settings.get('rna', False))
                        )
                    )
                    if needs_exact_slot_block:
                        reason_bits = getattr(
                            batch, 'template_reason_bits', None
                        )
                        if reason_bits is None or reason_bits.numel() != num_nodes:
                            raise ValueError(
                                "geometry-neutral block masking requires "
                                "template_reason_bits runtime metadata"
                            )
                        exact_block_nodes = reason_bits[indices] == 0
                        eligible_node_mask = (
                            exact_block_nodes
                            if eligible_node_mask is None
                            else eligible_node_mask & exact_block_nodes
                        )
                    selection = select_whole_blocks(
                        batch.block_idx[indices],
                        block_mask_ratio,
                        generator=gen,
                        eligible_node_mask=eligible_node_mask,
                    )
                    selected = indices[selection.selected_node_mask]
                    mlm_mask[selected] = True
                    masked_types[selected] = mask_token
                else:
                    if is_coconut_dataset_type(g_dtype):
                        # COCONUT may opt into bond-aware masking. Keep that
                        # feature isolated, including the legacy validation RNG
                        # stream used by protein/RNA blocks and UniMol atoms.
                        coconut_gen = None
                        if gen is not None:
                            coconut_gen = torch.Generator(device='cpu')
                            coconut_gen.manual_seed(
                                seed if per_graph_seeds is not None
                                else seed + (int(g) + 1) * 1009
                            )
                        selected = PretrainingESAModel._select_graph_mask_indices(
                            self, batch, int(g), indices, for_coord=False,
                            generator=coconut_gen,
                        )
                    else:
                        k = max(1, int(n * atom_mask_ratio))
                        selected = indices[_randperm(n)[:k]]
                    mlm_mask[selected] = True
                    masked_types[selected] = mask_token
        else:
            # No batch index → treat whole tensor as single graph
            dtype = get_graph_dataset_type(getattr(batch, 'dataset_type', None), 0)
            if is_coconut_dataset_type(dtype):
                ratio, coconut_method, num_walks = PretrainingESAModel._graph_masking_params(
                    self, dtype, for_coord=False
                )
                bond_edge_index = getattr(batch, 'bond_edge_index', None)
                local = select_mask_indices(
                    num_nodes,
                    ratio,
                    method='random_atom',
                    bond_edge_index=bond_edge_index,
                    dataset_type=dtype,
                    coconut_method=coconut_method,
                    num_walks=num_walks,
                    device=z.device,
                    generator=gen,
                )
            else:
                k = max(1, int(num_nodes * atom_mask_ratio))
                local = _randperm(num_nodes)[:k]
            mlm_mask[local] = True
            masked_types[local] = mask_token

        batch.mlm_mask = mlm_mask
        batch.masked_types = masked_types
        batch.z = masked_types
        batch.x = masked_types

    @staticmethod
    def _graph_dtype_list(batch):
        """Return per-graph dtype list (len = batch.num_graphs) or None."""
        if not hasattr(batch, 'dataset_type') or batch.dataset_type is None:
            return None
        dt = batch.dataset_type
        if isinstance(dt, (list, tuple)):
            return list(dt)
        # Single string → broadcast to num_graphs entries.
        n = getattr(batch, 'num_graphs', 1) or 1
        return [dt] * n

    def _log_coconut_masking_metrics(self, batch, batch_idx: int) -> None:
        """Log coconut-only masking diagnostics to wandb under the ``masking/`` namespace."""
        if "mlm" not in self.config.pretraining_tasks:
            return
        if not getattr(self.config, "log_coconut_masking_stats", True):
            return
        freq = int(getattr(self.config, "log_coconut_masking_frequency", 50))
        if freq > 0 and batch_idx % freq != 0:
            return

        metrics = compute_coconut_masking_metrics(batch, self.config)
        if metrics is None:
            return

        for key in (
            "mask_frac",
            "mask_target_frac",
            "mask_connected_frac",
            "bond_edges_per_graph",
            "mask_fallback_rate",
        ):
            self.log(
                f"masking/{key}",
                float(metrics[key]),
                on_step=True,
                on_epoch=False,
                logger=True,
                batch_size=1,
            )

    def _ensure_coord_denoising_attributes(self, batch):
        """Add coordinate noise on-the-fly if not already present."""
        if "coordinate_denoising" not in self.config.pretraining_tasks:
            return
        if hasattr(batch, 'clean_pos') and batch.clean_pos is not None:
            return
        if not hasattr(batch, 'pos') or batch.pos is None:
            return

        noise_std = getattr(self.config, 'coordinate_denoising_noise_std', 0.1)
        batch.clean_pos = batch.pos.clone()
        noise = torch.randn_like(batch.pos, device=batch.pos.device, dtype=batch.pos.dtype) * noise_std
        batch.pos = batch.clean_pos + noise
        num_nodes = batch.pos.size(0)

        if hasattr(batch, 'mlm_mask') and batch.mlm_mask is not None:
            batch.coord_mask = batch.mlm_mask.clone()
            return

        coord_mask = torch.zeros(num_nodes, dtype=torch.bool, device=batch.pos.device)
        if hasattr(batch, 'batch') and batch.batch is not None:
            for g in batch.batch.unique().tolist():
                node_mask = (batch.batch == g)
                indices = torch.where(node_mask)[0]
                if indices.size(0) > 0:
                    selected = self._select_graph_mask_indices(batch, int(g), indices, for_coord=True)
                    coord_mask[selected] = True
        else:
            dtype = get_graph_dataset_type(getattr(batch, 'dataset_type', None), 0)
            ratio, coconut_method, num_walks = self._graph_masking_params(dtype, for_coord=True)
            bond_edge_index = getattr(batch, 'bond_edge_index', None)
            local = select_mask_indices(
                num_nodes,
                ratio,
                method='random_atom',
                bond_edge_index=bond_edge_index,
                dataset_type=dtype,
                coconut_method=coconut_method,
                num_walks=num_walks,
                device=batch.pos.device,
            )
            coord_mask[local] = True
        batch.coord_mask = coord_mask

    def _ensure_masked_slot_template(self, batch):
        """Apply the runtime template only when its explicit feature flag is on."""
        return apply_masked_slot_template_(batch, self.config)

    # ------------------------------------------------------------------
    # Loss computation
    # ------------------------------------------------------------------

    def _compute_pretraining_losses(self, batch, graph_embeddings, node_embeddings, is_training: bool = True):
        """Dispatch to all active task loss functions and accumulate total loss."""
        losses = {}
        total_loss = 0.0

        if "long_range_distance" in self.config.pretraining_tasks:
            losses['long_range_distance'] = self.pretraining_tasks.long_range_distance_loss(node_embeddings, batch)
            total_loss += self.config.task_weights['long_range_distance'] * losses['long_range_distance']

        if "short_range_distance" in self.config.pretraining_tasks:
            if getattr(batch, 'edge_index', None) is None or getattr(batch, 'pos', None) is None:
                raise ValueError("short_range_distance requires batch.edge_index and batch.pos")
            edge_index = getattr(
                batch, 'physical_edge_index', batch.edge_index
            )
            pos = batch.pos
            distances = torch.norm(pos[edge_index[1]] - pos[edge_index[0]], dim=1)
            if is_training:
                mask = (torch.rand(edge_index.size(1)) < 0.15).to(distances.device)
            else:
                mask = torch.ones(edge_index.size(1), dtype=torch.bool, device=distances.device)
            template_nodes = getattr(batch, 'template_node_mask', None)
            if template_nodes is not None:
                mask = mask & ~(
                    template_nodes[edge_index[0]]
                    | template_nodes[edge_index[1]]
                )
            dist_loss = self.pretraining_tasks.short_range_distance_loss(
                node_embeddings, edge_index, distances, mask
            )
            losses['short_range_distance'] = dist_loss
            total_loss += self.config.task_weights['short_range_distance'] * dist_loss

        if "mlm" in self.config.pretraining_tasks:
            losses['mlm'] = self.pretraining_tasks.mlm_loss(node_embeddings, batch)
            total_loss += self.config.task_weights['mlm'] * losses['mlm']

        if "coordinate_denoising" in self.config.pretraining_tasks:
            losses['coordinate_denoising'] = self.pretraining_tasks.coordinate_denoising_loss(node_embeddings, batch)
            w = self.config.task_weights.get('coordinate_denoising', 1.0)
            total_loss += w * losses['coordinate_denoising']

        return losses, total_loss

    def _compute_per_type_losses(self, batch, graph_embeddings, node_embeddings, is_training: bool = True):
        """
        Compute losses separately for each dataset type using the same embeddings.

        Returns:
            Dict[str, Dict[str, float]]: {dtype: {task: loss_value}}
        """
        if getattr(batch, 'dataset_type', None) is None:
            raise ValueError("compute_per_type_losses requires batch.dataset_type")

        type_losses = {}
        unique_types = set(batch.dataset_type) if isinstance(batch.dataset_type, (list, tuple)) else {batch.dataset_type}
        device = node_embeddings.device

        for dtype in unique_types:
            if isinstance(batch.dataset_type, (list, tuple)):
                graph_mask = torch.tensor([dt == dtype for dt in batch.dataset_type], device=device)
            else:
                graph_mask = torch.ones(batch.num_graphs, dtype=torch.bool, device=device)

            graph_indices = torch.where(graph_mask)[0]
            node_mask = torch.isin(batch.batch, graph_indices)

            if node_mask.sum() == 0:
                continue

            dtype_losses = {}
            dtype_total = 0.0

            if "short_range_distance" in self.config.pretraining_tasks:
                if getattr(batch, 'edge_index', None) is None or getattr(batch, 'pos', None) is None:
                    raise ValueError("short_range_distance requires batch.edge_index and batch.pos")
                source_edge_index = getattr(
                    batch, 'physical_edge_index', batch.edge_index
                )
                edge_mask = node_mask[source_edge_index[0]] & node_mask[source_edge_index[1]]
                if edge_mask.sum() == 0:
                    # Legitimate when every graph of this domain in the batch
                    # has no physical edge (e.g. single-atom molecules).
                    self.pretraining_tasks.record_loss_skip(
                        "short_range_distance", "no_edges", scope=dtype
                    )
                else:
                    masked_edge_index = source_edge_index[:, edge_mask]
                    masked_pos = batch.pos[node_mask]
                    node_mapping = torch.zeros(batch.num_nodes, dtype=torch.long, device=device)
                    node_mapping[node_mask] = torch.arange(node_mask.sum(), device=device)
                    remapped_edge_index = node_mapping[masked_edge_index]
                    distances = torch.norm(
                        masked_pos[remapped_edge_index[1]] - masked_pos[remapped_edge_index[0]], dim=1
                    )
                    if is_training:
                        random_mask = (torch.rand(remapped_edge_index.size(1)) < 0.15).to(distances.device)
                    else:
                        random_mask = torch.ones(remapped_edge_index.size(1), dtype=torch.bool, device=distances.device)
                    template_nodes = getattr(batch, 'template_node_mask', None)
                    if template_nodes is not None:
                        global_edges = masked_edge_index
                        random_mask = random_mask & ~(
                            template_nodes[global_edges[0]]
                            | template_nodes[global_edges[1]]
                        )
                    masked_node_emb = node_embeddings[node_mask]
                    dist_loss = self.pretraining_tasks.short_range_distance_loss(
                        masked_node_emb, remapped_edge_index, distances, random_mask,
                        scope=dtype,
                    )
                    dtype_losses['short_range_distance'] = dist_loss
                    dtype_total += self.config.task_weights['short_range_distance'] * dist_loss

            if "long_range_distance" in self.config.pretraining_tasks:
                if getattr(batch, 'pos', None) is None:
                    raise ValueError("long_range_distance requires batch.pos")
                masked_batch = batch.__class__()
                if hasattr(batch, 'x') and batch.x is not None:
                    masked_batch.x = batch.x[node_mask]
                masked_batch.pos = batch.pos[node_mask]
                _, compact_graph_ids = torch.unique(
                    batch.batch[node_mask], sorted=True, return_inverse=True
                )
                masked_batch.batch = compact_graph_ids
                masked_batch.num_graphs = int(
                    compact_graph_ids.max().item()
                ) + 1
                if getattr(batch, 'template_node_mask', None) is not None:
                    masked_batch.template_node_mask = batch.template_node_mask[node_mask]
                if getattr(batch, 'geometry_valid_mask', None) is not None:
                    masked_batch.geometry_valid_mask = batch.geometry_valid_mask[node_mask]
                masked_node_emb = node_embeddings[node_mask]
                long_range_loss = self.pretraining_tasks.long_range_distance_loss(
                    masked_node_emb, masked_batch, scope=dtype
                )
                dtype_losses['long_range_distance'] = long_range_loss
                dtype_total += self.config.task_weights['long_range_distance'] * long_range_loss

            # Per-type MLM tracking is enabled for ALL dataset types — including
            # protein/pdb. When `protein_block_mlm` / `rna_block_mlm` is active
            # the loss is logged under the `block_mlm` task key so W&B shows
            # e.g. `val_pdb_block_mlm_loss` distinctly from atom-level runs.
            if "mlm" in self.config.pretraining_tasks:
                if getattr(batch, 'mlm_mask', None) is None:
                    raise ValueError("per-type MLM loss requires batch.mlm_mask")
                masked_mlm = batch.mlm_mask[node_mask]
                if masked_mlm.sum() == 0:
                    # Legitimate when no block of this domain's graphs was
                    # eligible for masking; the key is not logged as 0.0.
                    self.pretraining_tasks.record_loss_skip(
                        "mlm", "no_masked_atoms", scope=dtype
                    )
                else:
                    masked_batch = batch.__class__()
                    if hasattr(batch, 'x') and batch.x is not None:
                        masked_batch.x = batch.x[node_mask]
                    if hasattr(batch, 'z') and batch.z is not None:
                        masked_batch.z = batch.z[node_mask]
                    masked_batch.mlm_mask = masked_mlm
                    if getattr(batch, 'original_types', None) is not None:
                        masked_batch.original_types = batch.original_types[node_mask]
                    if getattr(batch, 'masked_types', None) is not None:
                        masked_batch.masked_types = batch.masked_types[node_mask]
                    if (
                        hasattr(batch, 'domain_local_slot_ids')
                        and batch.domain_local_slot_ids is not None
                    ):
                        masked_batch.domain_local_slot_ids = (
                            batch.domain_local_slot_ids[node_mask]
                        )
                    masked_node_emb = node_embeddings[node_mask]
                    mlm_loss = self.pretraining_tasks.mlm_loss(
                        masked_node_emb, masked_batch, scope=dtype
                    )
                    normalized_dtype = dtype.lower()
                    protein_block_active = (
                        normalized_dtype in ('protein', 'pdb')
                        and getattr(self.config, 'protein_block_mlm', False)
                    )
                    rna_block_active = (
                        normalized_dtype == 'rna'
                        and getattr(self.config, 'rna_block_mlm', False)
                    )
                    key = (
                        'block_mlm'
                        if protein_block_active or rna_block_active
                        else 'mlm'
                    )
                    dtype_losses[key] = mlm_loss
                    dtype_total += self.config.task_weights['mlm'] * mlm_loss

            if "coordinate_denoising" in self.config.pretraining_tasks:
                if getattr(batch, 'clean_pos', None) is None or getattr(batch, 'coord_mask', None) is None:
                    raise ValueError(
                        "per-type coordinate_denoising requires batch.clean_pos and batch.coord_mask"
                    )
                masked_coord = batch.coord_mask[node_mask]
                if masked_coord.sum() == 0:
                    self.pretraining_tasks.record_loss_skip(
                        "coordinate_denoising", "no_masked_atoms", scope=dtype
                    )
                else:
                    masked_batch = batch.__class__()
                    masked_batch.clean_pos = batch.clean_pos[node_mask]
                    masked_batch.pos = batch.pos[node_mask]
                    masked_batch.coord_mask = masked_coord
                    masked_node_emb = node_embeddings[node_mask]
                    coord_loss = self.pretraining_tasks.coordinate_denoising_loss(
                        masked_node_emb, masked_batch, scope=dtype
                    )
                    dtype_losses['coordinate_denoising'] = coord_loss
                    dtype_total += self.config.task_weights.get('coordinate_denoising', 1.0) * coord_loss

            dtype_losses['total'] = dtype_total
            type_losses[dtype] = dtype_losses

        return type_losses

    def _log_loss_skips(self, stage: str) -> None:
        """Log the legitimate empty-loss cases counted by the task heads.

        Train values are cumulative since process start (robust to the
        log_every_n_steps cadence); val/test values are per-epoch sums.
        """
        skips = self.pretraining_tasks.pop_loss_skips()
        for key, count in sorted(skips.items()):
            name = f"loss_skipped/{stage}_{key}"
            if name not in self._loss_skip_totals:
                print(
                    f"ℹ️  {name}: legitimate empty loss case (zero loss, or "
                    "per-type key omitted); counted under this W&B key"
                )
            self._loss_skip_totals[name] += count
            if stage == "train":
                self.log(name, float(self._loss_skip_totals[name]), on_step=True,
                         on_epoch=False, logger=True, batch_size=1)
            else:
                self.log(name, float(count), on_step=False, on_epoch=True,
                         reduce_fx="sum", logger=True, batch_size=1)

    def _audit_representation_gradient_norms(
        self,
        losses: dict,
        node_embeddings: torch.Tensor,
        batch_idx: int,
    ) -> None:
        """Measure each weighted task's gradient at the shared node states.

        This is a diagnostic, not a loss term. Measuring at the shared ESA
        output avoids extra backward passes through the FlashAttention kernel
        while still showing the signal each task sends into the backbone.
        """
        settings = getattr(
            self.config, "geometry_neutral_virtual_slots", None
        ) or {}
        max_batches = int(settings.get("gradient_audit_batches", 0))
        if max_batches <= 0 or batch_idx >= max_batches:
            return

        weighted = {}
        for name, loss in losses.items():
            if not isinstance(loss, torch.Tensor) or not loss.requires_grad:
                continue
            if name in self.config.task_weights:
                weight = self.config.task_weights[name]
            elif name == "coordinate_denoising":
                weight = self.config.task_weights.get(name, 1.0)
            else:
                continue
            weighted[name] = float(weight) * loss

        norms = {}
        for name, weighted_loss in weighted.items():
            gradient = torch.autograd.grad(
                weighted_loss,
                node_embeddings,
                retain_graph=True,
                allow_unused=True,
            )[0]
            norm = 0.0 if gradient is None else float(
                torch.linalg.vector_norm(gradient.detach().float()).item()
            )
            norms[name] = norm
            self.log(
                f"gradient_audit_{name}_representation_l2",
                norm,
                on_step=True,
                on_epoch=False,
                logger=True,
            )

        if norms and int(getattr(self, "global_rank", 0)) == 0:
            total = sum(norms.values())
            details = " | ".join(
                f"{name}={value:.6f} ({value / total:.1%})"
                if total > 0.0 else f"{name}={value:.6f}"
                for name, value in norms.items()
            )
            print(
                "GRADIENT AUDIT (weighted task L2 at shared node states; "
                f"ratios are descriptive, not additive shares): {details}"
            )

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def training_step(self, batch, batch_idx):
        self._ensure_mlm_attributes(batch, batch_idx=batch_idx, is_validation=False)
        template_stats = self._ensure_masked_slot_template(batch)
        self._ensure_coord_denoising_attributes(batch)
        self._log_coconut_masking_metrics(batch, batch_idx)

        for name, value in template_stats.items():
            self.log(
                f"virtual_template_{name}",
                float(value),
                on_step=True,
                on_epoch=False,
                logger=True,
            )

        if getattr(self.config, 'log_batch_stats', False) and batch_idx % 10 == 0:
            if hasattr(batch, 'dataset_type'):
                print(f"✅ Batch {batch_idx} has dataset_type: {batch.dataset_type}")
            else:
                print(f"⚠️  Batch {batch_idx} MISSING dataset_type attribute!")
        if getattr(self.config, 'log_batch_stats', False) and batch_idx % 10 == 0:
            num_graphs = batch.num_graphs if hasattr(batch, 'num_graphs') else 1
            num_atoms = batch.num_nodes if hasattr(batch, 'num_nodes') else batch.x.size(0)
            if hasattr(batch, 'batch'):
                atoms_per_graph = [(batch.batch == i).sum().item() for i in range(num_graphs)]
                avg_atoms = sum(atoms_per_graph) / len(atoms_per_graph)
                min_atoms = min(atoms_per_graph)
                max_atoms = max(atoms_per_graph)
            else:
                avg_atoms = num_atoms / num_graphs
                min_atoms = max_atoms = int(avg_atoms)
            print(f"\n{'='*80}")
            print(f"📊 BATCH {batch_idx} | Epoch {self.current_epoch}")
            print(f"{'='*80}")
            print(f"  Total Graphs: {num_graphs:4d} | Total Atoms: {num_atoms:6,d}")
            print(f"  Avg Atoms:    {avg_atoms:6.1f} | Min: {min_atoms:6,d} | Max: {max_atoms:6,d}")
            if hasattr(batch, 'dataset_type'):
                from collections import Counter
                if isinstance(batch.dataset_type, (list, tuple)):
                    type_counts = Counter(batch.dataset_type)
                elif hasattr(batch.dataset_type, 'tolist'):
                    type_counts = Counter(batch.dataset_type.tolist() if hasattr(batch.dataset_type, 'tolist') else [batch.dataset_type.item()])
                else:
                    type_counts = {batch.dataset_type: num_graphs}
                print(f"  Dataset Mix:")
                for dtype, count in sorted(type_counts.items()):
                    pct = count / num_graphs * 100
                    if hasattr(batch, 'batch') and isinstance(batch.dataset_type, (list, tuple)):
                        type_atoms = sum(atoms_per_graph[i] for i, dt in enumerate(batch.dataset_type) if dt == dtype)
                        print(f"    {dtype.upper():12s}: {count:4d} graphs ({pct:5.1f}%) | {type_atoms:6,d} atoms")
                    else:
                        print(f"    {dtype.upper():12s}: {count:4d} graphs ({pct:5.1f}%)")
            print(f"{'='*80}")

        graph_embeddings, node_embeddings = self.forward(batch)
        for name, value in getattr(
            batch, 'virtual_slot_graph_stats', {}
        ).items():
            self.log(
                f"virtual_slot_graph_{name}",
                float(value),
                on_step=True,
                on_epoch=False,
                logger=True,
            )
        losses, total_loss = self._compute_pretraining_losses(batch, graph_embeddings, node_embeddings)
        self._audit_representation_gradient_norms(
            losses, node_embeddings, batch_idx
        )

        for task_name, loss_value in losses.items():
            self.log(f"train_{task_name}_loss", loss_value, prog_bar=True, on_step=True, on_epoch=True, logger=True)
            if batch_idx % 50 == 0:
                print(f"  {task_name}: {loss_value:.4f}")

        if batch_idx % 50 == 0:
            loss_str = " | ".join([f"{k}: {v:.4f}" for k, v in losses.items()])
            print(f"Step {batch_idx} - {loss_str} | Total: {total_loss:.4f}")

        self.log("train_total_loss", total_loss, prog_bar=True, on_step=True, on_epoch=True, logger=True)

        num_atoms = batch.num_nodes if hasattr(batch, 'num_nodes') else batch.x.size(0)
        self.log("batch_total_atoms", float(num_atoms), on_step=True, logger=True)
        if hasattr(batch, 'dataset_type') and isinstance(batch.dataset_type, (list, tuple)) and hasattr(batch, 'batch'):
            num_graphs = batch.num_graphs if hasattr(batch, 'num_graphs') else 1
            atoms_per_graph = [(batch.batch == i).sum().item() for i in range(num_graphs)]
            from collections import Counter
            type_counts = Counter(batch.dataset_type)
            for dtype, count in type_counts.items():
                dtype_atoms = sum(atoms_per_graph[i] for i, dt in enumerate(batch.dataset_type) if dt == dtype)
                self.log(f"batch_{dtype}_atom_ratio", dtype_atoms / num_atoms, on_step=True, logger=True)

        if self.config.compute_per_type_losses and batch_idx % self.config.log_per_type_frequency == 0:
            type_losses = self._compute_per_type_losses(batch, graph_embeddings, node_embeddings)
            for dtype, dtype_losses in type_losses.items():
                for task_name, loss_value in dtype_losses.items():
                    self.log(f"train_{dtype}_{task_name}_loss", loss_value, on_step=True, logger=True)
            if batch_idx % 50 == 0 and type_losses:
                print(f"\n  📊 Per-Type Losses (Batch {batch_idx}):")
                for dtype, dtype_losses in type_losses.items():
                    loss_str = " | ".join([f"{k}: {v:.4f}" for k, v in dtype_losses.items() if k != 'total'])
                    print(f"    {dtype.upper():12s}: {loss_str} | Total: {dtype_losses['total']:.4f}")

        self._log_loss_skips("train")
        return total_loss

    @staticmethod
    def _exact_masked_block_accuracy(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        node_mask: torch.Tensor,
        batch: object,
    ) -> tuple[torch.Tensor, int]:
        """All-real-slot accuracy over masked residue/nucleotide blocks."""
        selected = torch.where(node_mask)[0]
        if selected.numel() == 0:
            return predictions.new_tensor(0.0, dtype=torch.float32), 0
        ownership = torch.stack(
            (batch.batch[selected].long(), batch.block_idx[selected].long()),
            dim=1,
        )
        unique_owners = torch.unique(ownership, dim=0, sorted=True)
        exact = []
        for owner in unique_owners:
            owner_nodes = selected[
                (ownership[:, 0] == owner[0])
                & (ownership[:, 1] == owner[1])
            ]
            exact.append(
                (predictions[owner_nodes] == targets[owner_nodes]).all()
            )
        values = torch.stack(exact).float()
        return values.mean(), int(values.numel())

    def _virtual_slot_context_audit(
        self,
        batch: object,
        batch_idx: int,
        correct_node_embeddings: torch.Tensor,
        correct_logits: torch.Tensor,
    ) -> dict:
        """Evaluate owner-context counterfactuals with identical weights/data.

        This is validation-only and intentionally changes only the post-ESA
        backbone readout relation. It answers two distinct questions:

        * nonzero logit delta: does owner routing reach the prediction head?
        * positive shuffled/removed CE increase: did training learn to use it?
        """
        settings = getattr(
            self.config, "geometry_neutral_virtual_slots", None
        ) or {}
        max_batches = int(settings.get("context_audit_batches", 0))
        if (
            max_batches <= 0
            or batch_idx >= max_batches
            or getattr(batch, "target_slot_mask", None) is None
        ):
            return {}

        target_slot_mask = batch.target_slot_mask.bool()
        target_real_mask = batch.target_real_slot_mask.bool()
        targets = batch.original_types.long()
        correct_logits = correct_logits.detach()
        correct_predictions = correct_logits.argmax(dim=-1)

        graph_types = self._graph_dtype_list(batch) or []
        domain_masks = {}
        for domain, accepted in (
            ("protein", {"pdb", "protein"}),
            ("rna", {"rna"}),
        ):
            graph_flags = torch.tensor(
                [str(value).lower() in accepted for value in graph_types],
                dtype=torch.bool,
                device=targets.device,
            )
            if graph_flags.numel():
                domain_masks[domain] = graph_flags[batch.batch.long()]

        audit = {}
        readout_view = SimpleNamespace(
            target_slot_mask=batch.target_slot_mask,
            slot_readout_edge_index=batch.slot_readout_edge_index,
        )
        for mode in ("shuffled", "removed"):
            alternate_nodes = PretrainingESAModel._inject_latent_slot_readouts(
                self,
                batch,
                readout_view,
                correct_node_embeddings,
                batch.domain_local_slot_ids,
                mode,
            )
            alternate_logits = self.pretraining_tasks.mlm_head(
                alternate_nodes
            ).detach()
            alternate_predictions = alternate_logits.argmax(dim=-1)

            all_support = int(target_slot_mask.sum().item())
            if all_support:
                audit[f"{mode}_all_slot_logit_delta"] = (
                    float(
                        (correct_logits[target_slot_mask]
                         - alternate_logits[target_slot_mask])
                        .abs()
                        .mean()
                        .item()
                    ),
                    all_support,
                )

            for domain, domain_mask in domain_masks.items():
                real_mask = target_real_mask & domain_mask
                real_support = int(real_mask.sum().item())
                if real_support == 0:
                    continue
                correct_ce = F.cross_entropy(
                    correct_logits[real_mask], targets[real_mask]
                )
                alternate_ce = F.cross_entropy(
                    alternate_logits[real_mask], targets[real_mask]
                )
                correct_accuracy = (
                    correct_predictions[real_mask] == targets[real_mask]
                ).float().mean()
                alternate_accuracy = (
                    alternate_predictions[real_mask] == targets[real_mask]
                ).float().mean()
                correct_exact, block_support = self._exact_masked_block_accuracy(
                    correct_predictions, targets, real_mask, batch
                )
                alternate_exact, _ = self._exact_masked_block_accuracy(
                    alternate_predictions, targets, real_mask, batch
                )

                audit[f"{domain}_{mode}_real_ce_increase"] = (
                    float((alternate_ce - correct_ce).item()),
                    real_support,
                )
                audit[f"{domain}_{mode}_real_accuracy_drop"] = (
                    float((correct_accuracy - alternate_accuracy).item()),
                    real_support,
                )
                audit[f"{domain}_{mode}_real_exact_block_drop"] = (
                    float((correct_exact - alternate_exact).item()),
                    block_support,
                )

        for name, (value, support) in audit.items():
            self.log(
                f"val_context_audit/{name}",
                value,
                on_step=False,
                on_epoch=True,
                logger=True,
                sync_dist=True,
                batch_size=max(support, 1),
            )
        return audit

    def validation_step(self, batch, batch_idx):
        self._ensure_mlm_attributes(batch, batch_idx=batch_idx, is_validation=True)
        self._ensure_masked_slot_template(batch)
        self._ensure_coord_denoising_attributes(batch)
        graph_embeddings, node_embeddings = self.forward(batch)
        losses, total_loss = self._compute_pretraining_losses(
            batch, graph_embeddings, node_embeddings, is_training=False
        )

        for task_name, loss_value in losses.items():
            self.log(f"val_{task_name}_loss", loss_value, on_epoch=True, logger=True, sync_dist=True)
        self.log("val_total_loss", total_loss, on_epoch=True, logger=True, sync_dist=True)

        if self.config.compute_per_type_losses:
            type_losses = self._compute_per_type_losses(
                batch, graph_embeddings, node_embeddings, is_training=False
            )
            for dtype, dtype_losses in type_losses.items():
                for task_name, loss_value in dtype_losses.items():
                    self.log(f"val_{dtype}_{task_name}_loss", loss_value, on_epoch=True, logger=True, sync_dist=True)
        self._log_loss_skips("val")

        outputs = {'loss': total_loss}
        outputs.update(self._evaluation_diagnostics(batch, batch_idx, losses, node_embeddings))
        if "mlm" in self.config.pretraining_tasks:
            # Domain metric callbacks consume these predictions immediately.
            # Reusing this forward avoids running the ESA backbone again in
            # each callback.
            mlm_logits = self.pretraining_tasks.mlm_head(node_embeddings)
            outputs['mlm_preds_atomic_num'] = (
                mlm_logits.argmax(dim=1).detach().cpu()
            )
            outputs['mlm_eval'] = self._masked_mlm_eval_outputs(batch, mlm_logits)
            outputs['virtual_slot_context_audit'] = (
                self._virtual_slot_context_audit(
                    batch,
                    batch_idx,
                    correct_node_embeddings=node_embeddings,
                    correct_logits=mlm_logits,
                )
            )
        return outputs

    def test_step(self, batch, batch_idx):
        self._ensure_mlm_attributes(batch, batch_idx=batch_idx, is_validation=True)
        self._ensure_masked_slot_template(batch)
        self._ensure_coord_denoising_attributes(batch)
        graph_embeddings, node_embeddings = self.forward(batch)
        losses, total_loss = self._compute_pretraining_losses(
            batch, graph_embeddings, node_embeddings, is_training=False
        )

        for task_name, loss_value in losses.items():
            self.log(f"test_{task_name}_loss", loss_value, on_epoch=True, logger=True, sync_dist=True)
        self.log("test_total_loss", total_loss, on_epoch=True, logger=True, sync_dist=True)

        if self.config.compute_per_type_losses:
            type_losses = self._compute_per_type_losses(
                batch, graph_embeddings, node_embeddings, is_training=False
            )
            for dtype, dtype_losses in type_losses.items():
                for task_name, loss_value in dtype_losses.items():
                    self.log(f"test_{dtype}_{task_name}_loss", loss_value, on_epoch=True, logger=True)
        self._log_loss_skips("test")

        outputs = {'loss': total_loss}
        outputs.update(self._evaluation_diagnostics(batch, batch_idx, losses, node_embeddings))
        if "mlm" in self.config.pretraining_tasks:
            mlm_logits = self.pretraining_tasks.mlm_head(node_embeddings)
            outputs['mlm_preds_atomic_num'] = (
                mlm_logits.argmax(dim=1).detach().cpu()
            )
            outputs['mlm_eval'] = self._masked_mlm_eval_outputs(batch, mlm_logits)
        return outputs

    # ------------------------------------------------------------------
    # Validation/test diagnostics for DomainMLMMetricsCallback. They read
    # tensors that the step already computed and never change a loss.
    # ------------------------------------------------------------------

    MLM_EVAL_TOP_K = 5

    @classmethod
    def _masked_mlm_eval_outputs(cls, batch, mlm_logits: torch.Tensor) -> dict:
        """Per masked atom: target, top-k classes, true-class log-prob, top-1 prob.

        Column 0 of ``topk`` is the argmax used by ``mlm_preds_atomic_num``;
        tied logits can otherwise make ``torch.topk`` order them differently.
        """
        if getattr(batch, 'mlm_mask', None) is None or getattr(batch, 'original_types', None) is None:
            raise ValueError("MLM evaluation outputs require batch.mlm_mask and batch.original_types")
        with torch.no_grad():
            node_index = torch.where(batch.mlm_mask.bool())[0]
            logits = mlm_logits.detach()[node_index].float()
            targets = batch.original_types[node_index].long()
            log_probs = F.log_softmax(logits, dim=-1)
            k = min(cls.MLM_EVAL_TOP_K, int(log_probs.size(-1)))
            top_log_probs, topk = log_probs.topk(k, dim=-1)
            argmax = logits.argmax(dim=-1)
            displaced = topk[:, :1].expand_as(topk)
            topk = torch.where(topk == argmax.unsqueeze(1), displaced, topk)
            topk[:, 0] = argmax
            return {
                'node_index': node_index.cpu(),
                'target': targets.cpu(),
                'topk': topk.cpu(),
                'target_log_prob': log_probs.gather(1, targets.unsqueeze(1)).squeeze(1).cpu(),
                'top1_prob': top_log_probs[:, 0].exp().cpu(),
            }

    def _evaluation_diagnostics(self, batch, batch_idx, losses, node_embeddings) -> dict:
        """Detached task losses plus the opt-in distance/embedding captures.

        The captures are armed by DomainMLMMetricsCallback and only taken in
        eval mode (Lightning's validation/test loops), never in training_step.
        """
        outputs = {
            'task_losses': {
                name: value.detach() if isinstance(value, torch.Tensor) else torch.tensor(float(value))
                for name, value in losses.items()
            },
        }
        distance = self.pretraining_tasks.pop_distance_diagnostics()
        if distance:
            outputs['distance_eval'] = distance
        sample_nodes = int(self.eval_embedding_sample_nodes)
        if sample_nodes > 0 and not self.training:
            visible = getattr(batch, 'active_node_mask', None)
            if visible is None:
                visible = torch.ones(node_embeddings.size(0), dtype=torch.bool, device=node_embeddings.device)
            mlm_mask = getattr(batch, 'mlm_mask', None)
            if mlm_mask is not None:
                visible = visible & ~mlm_mask.bool()
            candidates = torch.where(visible)[0].cpu()
            generator = torch.Generator(device='cpu')
            generator.manual_seed(int(getattr(self.config, 'seed', 0)) + int(batch_idx) * 100003)
            chosen = candidates[torch.randperm(candidates.numel(), generator=generator)[:sample_nodes]]
            chosen = chosen.sort().values
            outputs['embedding_sample'] = {
                'node_index': chosen,
                'embedding': node_embeddings.detach()[chosen.to(node_embeddings.device)].float().cpu(),
            }
        return outputs

    def on_before_optimizer_step(self, optimizer):
        # Lightning calls this hook before it clips, so the norm is the raw one.
        total_norm = gradient_norm_fp32(self.parameters())
        if total_norm is None:
            total_norm = torch.zeros((), dtype=torch.float32, device=self.device)
        self.last_grad_norm = total_norm.detach()
        self.log("grad_norm_before_clip", total_norm, on_step=True, logger=True, batch_size=1)
        trainer = self._trainer
        clip_val = getattr(trainer, "gradient_clip_val", None) if trainer is not None else None
        algorithm = getattr(trainer, "gradient_clip_algorithm", None) if trainer is not None else None
        if clip_val and (algorithm is None or algorithm == "norm"):
            clipped = (total_norm > float(clip_val)).float()
            self.last_grad_clipped = clipped.detach()
            self.log("grad_clipped", clipped, on_step=True, on_epoch=True, logger=True, batch_size=1)

    def configure_optimizers(self):
        optimizer = bnb.optim.AdamW8bit(
            self.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.optimiser_weight_decay,
        )
        interval = getattr(self.config, "lr_schedule_interval", "epoch")
        trainer = self.trainer if interval == "step" else None
        return [optimizer], [build_lr_scheduler(optimizer, self.config, trainer)]

    def get_embeddings(self, batch):
        """Get embeddings for downstream tasks (no gradient)."""
        with torch.no_grad():
            return self.forward(batch)

    def parameter_counts(self) -> Dict[str, int]:
        """Parameter count by role.

        ``downstream_encoder``: everything on the path to the node states that
        ``forward`` returns (atom encoder, node MLP and norm, ESA M/S layers); this is
        what downstream tasks use. ``pretraining_heads``: loss heads of the enabled
        tasks, plus the coordinate-denoising head that a config with 'P' always builds
        (core.pretraining_tasks.PretrainingTasks). ``graph_readout``: the PMA decoder and
        its projection, built only when
        layer_types contains 'P'; no loss reads it.
        """
        counts = {"downstream_encoder": 0, "pretraining_heads": 0, "graph_readout": 0}
        for name, parameter in self.named_parameters():
            if name.startswith(_GRAPH_READOUT_PREFIXES):
                role = "graph_readout"
            elif name.startswith("pretraining_tasks."):
                role = "pretraining_heads"
            else:
                role = "downstream_encoder"
            counts[role] += parameter.numel()
        counts["total"] = sum(counts.values())
        return counts


if __name__ == "__main__":
    config = create_pretraining_config()
    model = PretrainingESAModel(config)
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    print(f"Pretraining tasks: {config.pretraining_tasks}")
    print(f"Task weights: {config.task_weights}")
