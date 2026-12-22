"""Interrupted and resumed pretraining against an uninterrupted run (tiny real model, real data path, CPU).

``core.train_pretrain.train_universal_pretraining`` trains a W32 model of the production architecture family on the
four-domain test chunks with the production sampler (fixed ``epoch_num_batches``), callbacks, step LR schedule,
bf16-mixed precision and two validations per epoch. One run trains uninterrupted; a second one crashes in the middle
of epoch 2, after the resume checkpoint of epoch 1 and a mid-epoch ``last.ckpt``; further fits resume from those
checkpoints. Findings on the CPU:

* from the epoch-boundary checkpoint: weights, optimizer state, LR at every step, batch contents and counters are
  bit-identical to the uninterrupted run;
* the same resume without restoring the random state sees the same batches but other random draws (masking), so the
  weights differ;
* from the mid-epoch ``last.ckpt``: the rest of the interrupted epoch trains on the plan of an earlier epoch from its
  first batch (the sampler epoch is set in ``on_train_epoch_start``, which a mid-epoch restart skips), so batches and
  weights differ.
"""

import hashlib
import json
import shutil
from pathlib import Path

import pytest
import torch

from core import pretraining_model
from core import resume_checkpoint as rc
from core import train_pretrain as tp
from core.pretraining_config import create_pretraining_config, load_config_yaml

from test_evaluate_pretrain import _write_split

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "core" / "pretraining_config_multidomain_1m_coconut.yaml"
EPOCHS, BATCHES, CRASH_STEP = 3, 6, 10   # validation after batches 3 and 6 of an epoch; crash late in epoch 2


def tiny_values(data, epochs=EPOCHS):
    values = load_config_yaml(BASE)
    layers = len(values["layer_types"])
    values.update(hidden_dims=[32] * layers, num_heads=[4] * layers, graph_dim=32, mlp_hidden_size=64,
                  gaussian_kernels=16, num_workers=0, max_atoms_per_batch=400, use_wandb=False,
                  lr_schedule_interval="step", lr_warmup_fraction=0.25, early_stopping_patience=1000,
                  max_epochs=epochs, seed=7)
    values["multi_domain"]["atom_sampling"].update(epoch_atom_budget=1200, epoch_num_batches=BATCHES)
    for key, name in (("pdb", "protein"), ("rna", "rna"), ("unimol", "unimol"), ("metabolite", "coconut")):
        values["multi_domain"]["datasets"][key]["splits"] = {
            split: {"chunk_dir": str(data / f"{name}_{'val' if split == 'train' else split}"), "chunk_range": None}
            for split in ("train", "val", "test")}
    return values


class Crash(RuntimeError):
    pass


def _batch_signature(batch) -> str:
    digest = hashlib.sha256()
    for name in ("pos", "batch"):
        digest.update(getattr(batch, name).detach().float().cpu().numpy().tobytes())
    return digest.hexdigest()[:16]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    from conftest import sdpa_varlen
    import esa.mha_flash_varlen as flash_module

    tmp = tmp_path_factory.mktemp("resume")
    patch = pytest.MonkeyPatch()
    patch.setenv("MIND_INDEX_MAP_CACHE_DIR", str(tmp / "index_maps"))
    patch.setattr(flash_module, "flash_attn_varlen_func", sdpa_varlen)
    patch.setattr(pretraining_model.bnb.optim, "AdamW8bit", torch.optim.AdamW)   # the 8-bit optimizer needs CUDA
    patch.setattr(torch.cuda, "is_available", lambda: False)   # CPU test: train_pretrain picks the GPU when visible, and GPU training is not bit-reproducible
    threads = torch.get_num_threads()
    torch.set_num_threads(4)
    data = tmp / "data"
    data.mkdir()
    _write_split(data, "val", 0)
    _write_split(data, "test", 100)
    values = tiny_values(data)
    seen = {}
    model_cls = pretraining_model.PretrainingESAModel

    def fit(name, ckpt=None, crash_at=None, label=None):
        out = tmp / name
        out.mkdir(exist_ok=True)
        record = seen.setdefault(label or name, {"lr": {}, "batch": {}})
        before_step, training_step = model_cls.on_before_optimizer_step, model_cls.training_step

        def on_before_optimizer_step(self, optimizer):
            step = int(self.trainer.global_step)
            if crash_at is not None and step == crash_at:
                raise Crash(f"stop at step {step}")
            record["lr"][step] = optimizer.param_groups[0]["lr"]
            return before_step(self, optimizer)

        def step_with_signature(self, batch, batch_idx):
            record["batch"][int(self.trainer.global_step)] = _batch_signature(batch)
            return training_step(self, batch, batch_idx)
        patch.setattr(model_cls, "on_before_optimizer_step", on_before_optimizer_step)
        patch.setattr(model_cls, "training_step", step_with_signature)
        try:
            model, trainer = tp.train_universal_pretraining(
                create_pretraining_config(**values), "PDB", "", str(out), "p", "r", ckpt_path=ckpt,
                resume_every=1, resume_keep=2)
        finally:
            patch.setattr(model_cls, "on_before_optimizer_step", before_step)
            patch.setattr(model_cls, "training_step", training_step)
        return model, trainer, out

    try:
        result = {"tmp": tmp, "values": values, "seen": seen, "full": fit("full")}
        with pytest.raises(Crash):
            fit("crashed", crash_at=CRASH_STEP)
        crashed = tmp / "crashed"
        for name in ("last.ckpt", rc.resume_name(1)):
            shutil.copy(crashed / name, tmp / f"kept_{name}")
        result["crashed_files"] = sorted(path.name for path in crashed.iterdir() if path.is_file())
        result["resumed"] = fit("crashed", ckpt=str(crashed / rc.resume_name(1)), label="resumed")
        result["midepoch"] = fit("midepoch", ckpt=str(tmp / "kept_last.ckpt"))
        patch.setattr(rc, "restore_rng_state", lambda state: [])
        result["no_rng"] = fit("no_rng", ckpt=str(tmp / f"kept_{rc.resume_name(1)}"))
        yield result
    finally:
        torch.set_num_threads(threads)
        patch.undo()


def _optimizer_tensors(trainer):
    state = trainer.optimizers[0].state_dict()["state"]
    return {(pid, key): value for pid, entry in state.items() for key, value in entry.items()
            if torch.is_tensor(value)}


def _same_weights(a, b) -> bool:
    reference = b.state_dict()
    return all(torch.equal(value, reference[key]) for key, value in a.state_dict().items())


def test_resume_from_an_epoch_boundary_is_bit_identical_on_cpu(runs):
    full_model, full_trainer, _ = runs["full"]
    model, trainer, _ = runs["resumed"]
    assert full_trainer.global_step == trainer.global_step == EPOCHS * BATCHES
    assert full_trainer.current_epoch == trainer.current_epoch == EPOCHS
    assert _same_weights(model, full_model)
    full_opt, opt = _optimizer_tensors(full_trainer), _optimizer_tensors(trainer)
    assert full_opt.keys() == opt.keys() and all(torch.equal(opt[key], full_opt[key]) for key in opt)
    assert trainer.lr_scheduler_configs[0].scheduler.state_dict()["last_epoch"] == EPOCHS * BATCHES
    full, resumed = runs["seen"]["full"], runs["seen"]["resumed"]
    assert sorted(full["lr"]) == list(range(EPOCHS * BATCHES))
    assert sorted(resumed["lr"]) == list(range(BATCHES, EPOCHS * BATCHES))
    # initial, peak and last LR of the step schedule; the resumed fit uses the uninterrupted LR at every step
    lr = runs["values"]["lr"]
    assert full["lr"][0] < full["lr"][2] < lr and full["lr"][3] == pytest.approx(lr)   # warmup: 4 of 18 steps
    assert full["lr"][EPOCHS * BATCHES - 1] == pytest.approx(0.1 * lr)
    assert all(resumed["lr"][step] == full["lr"][step] for step in resumed["lr"])
    assert all(resumed["batch"][step] == full["batch"][step] for step in resumed["batch"])
    resume_state = model.trainer.callbacks
    assert any(getattr(callback, "restored", None) == ["python", "torch", "numpy"] for callback in resume_state)


def test_the_random_state_is_what_makes_the_resume_exact(runs):
    full_model, _, _ = runs["full"]
    model, trainer, _ = runs["no_rng"]
    assert trainer.global_step == EPOCHS * BATCHES
    full, other = runs["seen"]["full"], runs["seen"]["no_rng"]
    assert all(other["batch"][step] == full["batch"][step] for step in other["batch"])   # same data order
    assert all(other["lr"][step] == full["lr"][step] for step in other["lr"])
    assert not _same_weights(model, full_model)                                          # other random draws


def test_a_mid_epoch_resume_trains_on_other_batches(runs):
    full_model, _, _ = runs["full"]
    model, trainer, _ = runs["midepoch"]
    kept = torch.load(runs["tmp"] / "kept_last.ckpt", map_location="cpu", weights_only=False)
    completed, problems = rc.epoch_boundary(kept, BATCHES)
    assert kept["global_step"] == BATCHES + BATCHES // 2 and problems and "inside an epoch" in problems[0]
    assert trainer.global_step == EPOCHS * BATCHES
    full, other = runs["seen"]["full"], runs["seen"]["midepoch"]
    rest = range(kept["global_step"], 2 * BATCHES)
    # the rest of epoch 2 replays the first batches of the epoch-0 plan instead of the last batches of epoch 2
    assert [other["batch"][step] for step in rest] != [full["batch"][step] for step in rest]
    assert [other["batch"][step] for step in rest] == [full["batch"][step] for step in range(len(rest))]
    assert not _same_weights(model, full_model)


def test_resume_checkpoints_are_ready_marked_pruned_and_never_mid_epoch(runs):
    assert rc.resume_name(1) in runs["crashed_files"] and rc.ready_name(1) in runs["crashed_files"]
    _, _, out = runs["resumed"]
    names = sorted(path.name for path in out.glob("resume-epoch-*"))
    # epochs 1 and 2 are written (the final epoch is not a resume point); keep=2
    assert names == [rc.resume_name(1), rc.ready_name(1), rc.resume_name(2), rc.ready_name(2)]
    marker = json.loads((out / rc.ready_name(2)).read_text())
    assert marker["global_step"] == 2 * BATCHES and marker["completed_epochs"] == 2
    assert marker["sha256"] == rc.sha256_file(out / rc.resume_name(2))
    checkpoint = torch.load(out / rc.resume_name(2), map_location="cpu", weights_only=False)
    assert rc.epoch_boundary(checkpoint, BATCHES) == (2, [])
    assert checkpoint["callbacks"][rc.STATE_KEY]["global_step"] == 2 * BATCHES
    last = torch.load(out / "last.ckpt", map_location="cpu", weights_only=False)
    assert rc.epoch_boundary(last, BATCHES)[1]       # saved on the end-of-epoch validation, before the epoch ends
    assert [(item["completed_epochs"], item["kind"]) for item in rc.boundary_candidates(out)] == \
        [(2, "resume"), (1, "resume")]
    callback = rc.ResumeCheckpoint(out, every_n_epochs=1, keep=1)
    callback._prune()
    assert sorted(path.name for path in out.glob("resume-epoch-*")) == [rc.resume_name(2), rc.ready_name(2)]


def _inspect(runs, path, **overrides):
    from core.pretraining_model import PretrainingESAModel

    values = runs["values"]
    with torch.device("meta"):
        counts = PretrainingESAModel(create_pretraining_config(**values)).parameter_counts()
    kwargs = {"expected_values": values, "expected_counts": counts, "batches_per_epoch": BATCHES,
              "seed": values["seed"], "lr": values["lr"], "epochs": EPOCHS, "milestones": (), **overrides}
    return rc.inspect_resume_checkpoint(path, **kwargs)


def test_inspection_accepts_the_runs_own_boundary_checkpoint(runs):
    source = _inspect(runs, runs["tmp"] / f"kept_{rc.resume_name(1)}")
    assert source.hard == [] and source.soft == {} and source.rng_state
    assert (source.completed_epochs, source.global_step) == (1, BATCHES)
    assert source.sha256 == rc.sha256_file(runs["tmp"] / f"kept_{rc.resume_name(1)}")


def test_inspection_refuses_mid_epoch_short_targets_and_another_lr(runs):
    mid = _inspect(runs, runs["tmp"] / "kept_last.ckpt")
    assert any("inside an epoch" in problem for problem in mid.hard)
    boundary = runs["tmp"] / f"kept_{rc.resume_name(1)}"
    assert any("total target" in problem for problem in _inspect(runs, boundary, epochs=1).hard)
    other_lr = _inspect(runs, boundary, lr=runs["values"]["lr"] * 2)
    assert any("give LR=" in problem for problem in other_lr.hard)


def test_inspection_separates_soft_checks(runs):
    boundary = runs["tmp"] / f"kept_{rc.resume_name(1)}"
    seed = _inspect(runs, boundary, seed=8)
    assert seed.hard == [] and set(seed.soft) == {"seed"}
    longer = _inspect(runs, boundary, epochs=EPOCHS + 2)
    assert longer.hard == [] and set(longer.soft) == {"schedule_length"}
    assert "second update" in longer.soft["schedule_length"]
    values = {**runs["values"], "mlm_mask_ratio": 0.3}
    changed = _inspect(runs, boundary, expected_values=values)
    assert changed.hard == [] and set(changed.soft) == {"config"} and "mlm_mask_ratio" in changed.soft["config"]


def test_inspection_refuses_another_architecture_and_foreign_layouts(runs, tmp_path):
    boundary = runs["tmp"] / f"kept_{rc.resume_name(1)}"
    layers = len(runs["values"]["layer_types"])
    wider = {**runs["values"], "hidden_dims": [48] * layers, "graph_dim": 48}
    source = _inspect(runs, boundary, expected_values=wider)
    assert any("architecture differs" in p for p in source.hard) and any("state dict" in p for p in source.hard)
    checkpoint = torch.load(boundary, map_location="cpu", weights_only=False)
    weights_only = tmp_path / "weights.ckpt"
    torch.save({"state_dict": checkpoint["state_dict"], "hyper_parameters": checkpoint["hyper_parameters"]},
               weights_only)
    assert "not a full-state Lightning checkpoint" in _inspect(runs, weights_only).hard[0]
    epoch_schedule = tmp_path / "epoch_schedule.ckpt"
    torch.save({**checkpoint, "hyper_parameters": {"config": {**checkpoint["hyper_parameters"]["config"],
                                                              "lr_schedule_interval": "epoch"}}}, epoch_schedule)
    assert any("lr_schedule_interval 'epoch'" in p for p in _inspect(runs, epoch_schedule).hard)
    group = checkpoint["optimizer_states"][0]["param_groups"][0]
    foreign = {**checkpoint, "optimizer_states": [{**checkpoint["optimizer_states"][0],
                                                   "param_groups": [{**group, "momentum": 0.9}]}]}
    torch.save(foreign, tmp_path / "foreign.ckpt")
    assert any("another optimizer" in p for p in _inspect(runs, tmp_path / "foreign.ckpt").hard)
    legacy = {**checkpoint, "hyper_parameters": dict(checkpoint["hyper_parameters"]["config"])}
    torch.save(legacy, tmp_path / "legacy.ckpt")
    assert "legacy hyper-parameter layout" in _inspect(runs, tmp_path / "legacy.ckpt").hard[0]


def test_trainer_flags_and_callback_arguments():
    parser = tp.build_arg_parser()
    args = parser.parse_args(["--config-yaml-path", "c.yaml"])
    assert args.resume_every is None and args.resume_keep == 2
    args = parser.parse_args(["--config-yaml-path", "c.yaml", "--resume-every", "5", "--resume-keep", "3"])
    assert (args.resume_every, args.resume_keep) == (5, 3)
    for bad in (["--resume-every", "-1"], ["--resume-keep", "0"]):
        with pytest.raises(SystemExit):
            parser.parse_args(["--config-yaml-path", "c.yaml", *bad])
    for kwargs in ({"every_n_epochs": -1}, {"keep": 0}, {"every_n_epochs": 1.5}):
        with pytest.raises(ValueError):
            rc.ResumeCheckpoint("/unused", **kwargs)


def test_prune_keeps_the_newest_intact_pairs_when_the_newest_file_is_damaged(tmp_path):
    for epoch in (1, 2):
        path = tmp_path / rc.resume_name(epoch)
        path.write_bytes(b"x" * (10 + epoch))
        rc._write_json_atomic(tmp_path / rc.ready_name(epoch), {
            "checkpoint": rc.resume_name(epoch), "completed_epochs": epoch, "global_step": epoch,
            "bytes": path.stat().st_size, "sha256": rc.sha256_file(path)})
    (tmp_path / rc.resume_name(2)).write_bytes(b"damaged")           # the marked newest file changed afterwards
    rc.ResumeCheckpoint(tmp_path, every_n_epochs=1, keep=1)._prune()
    assert (tmp_path / rc.resume_name(1)).is_file() and (tmp_path / rc.ready_name(1)).is_file()
    assert (tmp_path / rc.resume_name(2)).is_file()                  # the damaged file stays for inspection


def test_inspection_refuses_a_change_of_the_coconut_geometry_hiding_in_either_direction(runs, tmp_path):
    boundary = runs["tmp"] / f"kept_{rc.resume_name(1)}"
    for hiding in ({"enabled": True, "bond_drop_max": 0.0}, {"enabled": True, "bond_drop_max": 0.5}):
        values = {**runs["values"], "coconut_masked_geometry_hiding": hiding}
        source = _inspect(runs, boundary, expected_values=values)
        assert any("coconut_masked_geometry_hiding" in problem and "cannot be changed" in problem
                   for problem in source.hard), source.hard
        assert "coconut_masked_geometry_hiding" not in source.soft.get("config", "")  # not a soft difference
    # a checkpoint that was trained with the feature cannot continue without it, or at another level
    checkpoint = torch.load(boundary, map_location="cpu", weights_only=False)
    trained = {"enabled": True, "bond_drop_max": 0.0}
    checkpoint["hyper_parameters"]["config"] = {**checkpoint["hyper_parameters"]["config"],
                                                "coconut_masked_geometry_hiding": trained}
    path = tmp_path / "hiding.ckpt"
    torch.save(checkpoint, path)
    assert any("cannot be changed" in problem for problem in _inspect(runs, path).hard)
    same = _inspect(runs, path, expected_values={**runs["values"], "coconut_masked_geometry_hiding": trained})
    assert not any("coconut_masked_geometry_hiding" in problem for problem in same.hard)
    # the same setting, written explicitly or left out, is no difference at all
    explicit_off = {**runs["values"], "coconut_masked_geometry_hiding": {"enabled": False, "bond_drop_max": 0.0}}
    assert _inspect(runs, boundary, expected_values=explicit_off).hard == []
