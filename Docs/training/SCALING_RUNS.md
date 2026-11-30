# Model-size scaling runs

One Make command trains a model of a given size, snapshots its milestone checkpoints and evaluates every
downstream task on them, with a random-init control. The code is [`core/scaling.py`](../../core/scaling.py); the
configs are `core/pretraining_config_scale_{6m,15m,30m}.yaml` (W256, W448 and W640, six layers M, S, M, S, M, S).

Training and evaluation are GPU workloads: start them yourself through Make, one GPU per training run. Every
command below can be checked first with `PLAN=1`, which prints the stages, the exact commands, the GPUs, the expected
parameter counts and (with `BENCH=`) an ETA, and starts and writes nothing.

## A 30M run in one command

```bash
# 1 GPU for training (GPU 3), 1 GPU for evaluation (GPU 5); check first
make scale-run SIZE=30m SEED=42 LR=0.00025 EPOCHS=100 TRAIN_GPU=3 EVAL_GPUS=5 PLAN=1
make scale-run SIZE=30m SEED=42 LR=0.00025 EPOCHS=100 TRAIN_GPU=3 EVAL_GPUS=5
```

Two seeds (2 GPUs for training, the same evaluation GPU for both; 3 GPUs in use at most, so at least one other GPU
must stay free):

```bash
make scale-run SIZE=30m SEED=42 LR=0.00025 EPOCHS=100 TRAIN_GPU=3 EVAL_GPUS=5
make scale-run SIZE=30m SEED=43 LR=0.00025 EPOCHS=100 TRAIN_GPU=4 EVAL_GPUS=5
```

The second evaluation waits until the first has released GPU 5. `LR` is the peak learning rate chosen by the pilot
(below). The run id defaults to `scale<size>_s<seed>_lr<lr>` (here `scale30m_s42_lr0.00025`); `RUN=<id>` sets
another one.

| Variable | Meaning | Default |
|---|---|---|
| `SIZE` | `6m`, `15m` or `30m` | required |
| `SEED`, `LR`, `EPOCHS` | `--seed`, `--lr` and `--max-epochs` of `core.train_pretrain` | required |
| `TRAIN_GPU` | one GPU index for the train stage | required with `train` |
| `EVAL_GPUS` | GPU indices for `downstream.run_all` (`--gpus`) | required with `eval` |
| `MILESTONES` | completed epochs to checkpoint, snapshot and evaluate, e.g. `"25 50 75"`; the final epoch is always one | final only |
| `EVAL_TASKS` | `all`, or a comma list (`molnet`, `npass`, `rnalig` stand for their groups) | `all` |
| `HEADS` | `linear`, `mlp`, `finetune` (comma list) | `linear,mlp,finetune` |
| `STAGES` | subset of `train,snapshot,eval` | all three |
| `RUN` | run id | `scale<size>_s<seed>_lr<lr>` |
| `EXPECTED` | expected data inventory; preflight runs `data_loading.verify_data` with it (as `make verify-data`) | no data check |
| `BENCH` | `make bench-steps` report; `PLAN=1` and `scale-status` print a `core.scale_eta` estimate | no estimate |
| `ALLOW_DIRTY` | `1` accepts uncommitted changes (recorded as `git_dirty` in `run.json`) | refused |
| `OUTPUTS_ROOT` | outputs root | `$MIND_OUTPUTS_ROOT` or `<repo>/outputs` |
| `MIND_GPU_LOCK_DIR` | directory of the GPU reservations (machine setting, `local.mk`) | `<outputs root>/scaling/gpu_locks` |

## What happens

**Preflight** (in the terminal, before anything starts; any failure refuses the launch):

- the size's config loads, passes the key check, and its `parameter_counts()` on the meta device equal the expected
  counts (30m: downstream encoder 30,760,154, pretraining heads 1,900,307, total 32,660,461);
- `tools/env_check.py` passes (the environment matches `environment/lock.txt`);
- with `EXPECTED=<yaml>`, `data_loading.verify_data` passes for the config, seed and epochs;
- the Git tree is clean (or `ALLOW_DIRTY=1`);
- the run directory is new, or it is the same run with the same parameter set and config (a resume), and no other
  process writes its training directory;
- the training GPU exists, has no compute process, uses less than 1 GiB, is not named in the `CUDA_VISIBLE_DEVICES`
  of a readable process environment, is not reserved by another run, and at least one other GPU stays idle and
  unreserved; the evaluation GPUs exist;
- `MIND_RESULTS_ROOT` is set (the Makefile sets it) when the eval stage is requested;
- free disk space covers the checkpoints plus a 20 GiB margin.

**Driver.** `make scale-run` then starts a driver process in its own session (closing the terminal does not stop
it) and returns when the driver reports its first stage. The driver log is
`logs/<MonthYear>/scale_<run>_<datetime>.log`. The stages run in order; a failed stage never starts the next one.

| Stage | What it does | Failed when |
|---|---|---|
| `train` | reserves the training GPU, starts `core.train_pretrain --config-yaml-path core/pretraining_config_scale_<size>.yaml --seed --max-epochs --lr --checkpoint-epochs <milestones> --output-dir <run>/train` in its own session with `CUDA_VISIBLE_DEVICES=<TRAIN_GPU>`, writes the run manifest, waits for it, releases the GPU | non-zero exit; a milestone checkpoint `epoch-NNN.ckpt` missing or holding another `global_step` than completed epochs x `epoch_num_batches`; a non-finite loss or gradient norm, or no validation loss, in the CSV log |
| `snapshot` | `downstream.common.registry.snapshot_model` for every milestone: `models/<run>_epoch<k>/` | a checkpoint missing or with an unplanned step count; a snapshot of that name with another sha256 (changed content is refused; the same sha256 is accepted unchanged) |
| `eval` | waits until every evaluation GPU is idle and unreserved with one other GPU free, reserves them, then runs `downstream.run_all --model <run>_epoch<final> --compare-to <run>_epoch<final>.random_init --tasks --heads --gpus` (the final snapshot and its random-init control, compared), then `downstream.run_all --model <run>_epoch<k>` for every other milestone | `run_all` exits non-zero (a failed or missing job; its summary lists them) |

`run_all` itself embeds, probes, fine-tunes, adds every result to the results ledger and writes the ledger report;
its logs are under `logs/<MonthYear>/ds_run_<model>_*`. Downstream seeds are the `run_all` default (0, 1, 2); the
random-init control uses the existing `RANDOM_INIT` mechanism and has no separate init seed.

## Files

```text
<outputs root>/scaling/runs/<run>/     (pilot runs: <outputs root>/scaling/pilot/<run>/)
    run.json              parameter set, config path / sha256 / resolved sha256 / parameter counts, git commit
    state.json            driver state: starting, training, snapshot, waiting_for_gpus, eval, done, failed (+ reason)
    driver.json           driver identity (pid, pgid, session, start time, boot id, PID namespace, host, uid, argv)
    manifest.json         run manifest: run id, command, config sha256, git commit, seed, lr, epochs, milestones,
                          expected steps, GPU index and UUID, worker identity, output directory, log path, start time
    active.json           identity of the process the driver waits for (trainer or run_all)
    stages/<stage>.json   done or failed, with the reason (stages/eval_<model>.json per evaluated model)
    train/                process.json, csv_logs/version_<n>/metrics.csv, epoch-NNN.ckpt, best and last checkpoints
<outputs root>/models/<run>_epoch<k>/  registry snapshots
<outputs root>/scaling/gpu_locks/<GPU UUID>.json   reservations, held from reservation until the stage ends
logs/<MonthYear>/scale_<run>_*.log     driver, trainer (scale_<run>_train_*) and run_all (scale_<run>_eval_*) output
```

Every run file is written to a temporary sibling and renamed; a reservation file is created exclusively under a
directory lock. A reservation names its owner (the driver); a
reservation whose owner is verified gone is replaced, one held by a process that cannot be verified from this host
is respected.

## Status, stop and resume

```bash
make scale-status RUN=scale30m_s42_lr0.00025 [BENCH=<bench-steps json>] [INTERVAL=5]
make scale-stop RUN=scale30m_s42_lr0.00025
```

`scale-status` prints the stage markers, the driver state, and a host-level check of the recorded processes: the
pid must exist with the recorded start time, process group, session, user and command line; the members of its
process group are listed with their state (`D` is alive, waiting for I/O); `nvidia-smi` shows which group member
holds a GPU (a member on a GPU other than the reserved one is flagged; data loading and CPU probes hold none); the log (and the CSV metrics, or the `run_all` job logs) must grow between two observations
`INTERVAL` seconds apart. It also prints the epoch, step and last validation loss from the CSV log and the remaining
time at the observed rate (and from `core.scale_eta` with `BENCH`). The verdict is one of `RUNNING`,
`ALIVE_NO_PROGRESS` (alive, no log growth in the interval), `NOT_RUNNING`, `FINISHED`, `FAILED` or
`UNVERIFIED` (the record comes from another host, boot or PID namespace, so liveness cannot be checked from here). <!-- main-ready: allow status verdict name -->
A reused pid is reported as another process, never as the run.

`scale-stop` is for the user to run. It re-verifies the identity of the active process group and of the driver,
refuses a record that does not match (another start time, command, group, user, host or namespace) or belongs to
another user, sends `SIGTERM` to the verified groups, waits up to 120 s, sends `SIGKILL` only to groups that still
verify, and reports group members that remain (with `D` state) and their GPU processes; it exits 1 if any remain.
The driver records the stage as failed.

Re-running `make scale-run` with the same parameters (or the same `RUN`) resumes: finished stages are skipped, a
failed `snapshot` or `eval` stage is retried (`run_all` skips finished jobs), and a different parameter set or a
changed resolved config is refused. A failed or interrupted `train` stage is not restarted in the same directory;
its output stays for inspection and a new `RUN` starts afresh. `STAGES=snapshot,eval` runs the later stages of a run
whose train stage is done.

## LR pilot

```bash
# 3 GPUs, one 10-epoch training-only run per learning rate; check first
make scale-pilot SIZE=30m LRS="0.000125 0.00025 0.0005" GPUS="1 2 3" EPOCHS=10 SEED=42 PLAN=1
make scale-pilot SIZE=30m LRS="0.000125 0.00025 0.0005" GPUS="1 2 3" EPOCHS=10 SEED=42
make scale-pilot-pick SIZE=30m SEED=42
```

`scale-pilot` runs the same preflight for every learning rate (all GPUs checked together, one must stay free),
then starts one driver per run with `STAGES=train`; each run has its own directory under `scaling/pilot/` and its
own manifest (`pilot30m_s42_lr<lr>`). `scale-pilot-pick` starts nothing: it requires a finished train stage for
every pilot run of the size and seed, ranks them with `core.scale_pilot_summary` (unflagged runs first, then the
final validation loss, then the lower learning rate, so ties go to the lower learning rate) and prints
`CHOSEN_LR <lr>`. It exits 1 when a run is unfinished or every run is flagged, and 3 when the chosen learning rate is
the smallest or largest of a grid of three or more (extend the grid).

## GPU rules

- One GPU per training run; `TRAIN_GPU` takes one index.
- Every reservation leaves at least one GPU idle and unreserved; a request that would take the last free GPU is
  refused (training) or waits (evaluation).
- Busy means a compute process, at least 1 GiB of used memory, a `CUDA_VISIBLE_DEVICES` assignment in a readable
  process environment, or a reservation of another run. Jobs started outside `core.scaling` hold no reservation;
  they count as busy once visible by one of the other signs.
- State the GPU count when handing a command to someone else (as in the examples above).

## Not automated

- The scaling statistics (seed means, scaling slopes, decision rules) beyond the `ledger_report` report that
  `run_all` writes.
- Resuming an interrupted training from `last.ckpt`; a new run starts from scratch.
- Choosing GPUs: indices are given explicitly; the eval stage only waits for the ones named.
- A separate random-init seed: each run evaluates its own random-init control of the final snapshot.
- Offline pretraining evaluation (`make eval-pretrain`) and the counterfactual sweep.
