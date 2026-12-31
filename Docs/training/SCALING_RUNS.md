# Model-size scaling runs

One Make command trains one model of a given size for the full number of epochs, snapshots its checkpoints and
evaluates every downstream task on the final snapshot, with a random-init control. Milestone snapshots are kept as files
and are evaluated only when `EVAL_SNAPSHOTS` selects them. The code is [`core/scaling.py`](../../core/scaling.py); the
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

Two seeds (2 GPUs for training, the same evaluation GPU for both; 3 GPUs in use at most; the keep-free rule only warns
when no GPU remains free):

```bash
make scale-run SIZE=30m SEED=42 LR=0.00025 EPOCHS=100 TRAIN_GPU=3 EVAL_GPUS=5
make scale-run SIZE=30m SEED=43 LR=0.00025 EPOCHS=100 TRAIN_GPU=4 EVAL_GPUS=5
```

Training and snapshots now, evaluation later (1 GPU; no `EVAL_GPUS` and no `MIND_RESULTS_ROOT` needed until the
eval stage runs; the second command repeats the parameter set and needs 1 evaluation GPU):

```bash
make scale-run SIZE=30m SEED=42 LR=0.00025 EPOCHS=100 TRAIN_GPU=3 STAGES=train,snapshot
make scale-run SIZE=30m SEED=42 LR=0.00025 EPOCHS=100 EVAL_GPUS=5 STAGES=eval
```

Parameters left out of a command for an existing run (`MILESTONES`, `EVAL_TASKS`, `HEADS`, `RI_FINETUNE_TASKS`, `CKPT`)
are taken from its `run.json`, so the commands above need no repetition of the milestones; `PLAN=1` lists what was taken.
A parameter that is given and differs from the record is refused, with the recorded and the requested value named.
The second evaluation waits until the first has released GPU 5. `LR` is the peak learning rate chosen by the pilot
(below). The run id defaults to `scale<size>_s<seed>_lr<lr>` (here `scale30m_s42_lr0.00025`); `RUN=<id>` sets
another one.

| Variable | Meaning | Default |
|---|---|---|
| `SIZE` | `6m`, `15m` or `30m` | required |
| `SEED`, `LR`, `EPOCHS` | `--seed`, `--lr` and `--max-epochs` of `core.train_pretrain` | required |
| `TRAIN_GPU` | one GPU index for the train stage | required with `train` |
| `EVAL_GPUS` | GPU indices for `downstream.run_all` (`--gpus`) | required with `eval` |
| `MILESTONES` | completed epochs to checkpoint and snapshot, e.g. `"25 50 75"`; the final epoch is always one | final only (an existing run: its record) |
| `EVAL_SNAPSHOTS` | milestone snapshots evaluated besides the final one: `final` (none), `all`, or epochs of the run's milestones (`"25 50"`); not part of the run parameter set; it applies to the jobs that have no finished marker yet (see Seeds); milestone snapshots get the probe heads (`linear`, `mlp`) unless `HEADS` is given in the command | `final` |
| `EVAL_RI_FINETUNE_TASKS` | eval-time scope of the random-init control's fine-tunes: `none` (no fine-tune job, three `run_all` invocations), a comma list, or `all`; default: the `RI_FINETUNE_TASKS` of the record; not part of the run parameter set; its requested and resolved value is printed by `PLAN=1` and the driver and recorded in the eval stage marker | the record |
| `EVAL_SEEDS` | seeds of `downstream.run_all --seeds` for every eval job, e.g. `0` or `0,1,2`; they are the seeds of the probes and of the fine-tunes (embeddings do not depend on them, except the per-seed splits of the `npass_*` tasks); not part of the run parameter set; requested seeds are recorded in the eval stage marker (`eval_seeds`) and the seeds each job ran with in `job_seeds` and in its own marker | `run_all` default (`0 1 2`) |
| `EVAL_TASKS` | `all`, or a comma list (`molnet`, `npass`, `rnalig` stand for their groups) | `all` (an existing run: its record) |
| `HEADS` | `linear`, `mlp`, `finetune` (comma list) | `linear,mlp,finetune` (an existing run: its record) |
| `RI_FINETUNE_TASKS` | tasks the random-init control fine-tunes (intersected with `EVAL_TASKS`; groups as in `EVAL_TASKS`); `all` fine-tunes every evaluated task, as the snapshot | `ec,go_mf,fold,mn_tox21,mn_toxcast,mn_muv,mn_esol,mn_qm7,mn_qm9` (an existing run: its record) |
| `STAGES` | subset of `train,snapshot,eval` | all three |
| `RUN` | run id | `scale<size>_s<seed>_lr<lr>` |
| `RUN_NAME` | W&B run name of the train stage (`core.train_pretrain --wandb-run-name`), `<YYMMDD>_<exp>_<arm>_<size>_s<seed>_ep<epochs>_<cur\|clean>`; not part of the run parameter set and not checked against `RUN`; give it again on a resume, otherwise the trainer uses the YAML name and logs a WARNING; recorded in `manifest.json` | the YAML `wandb_run_name` |
| `EXPECTED` | expected data inventory; preflight runs `data_loading.verify_data` with it (as `make verify-data`); a run created with one keeps it, and a train stage of that run is refused without it; the driver runs `verify_data` on it again under the run lock, so `EXPECTED` is passed on to it (no digest argument counts as proof) | no data check |
| `BENCH` | `make bench-steps` report; `PLAN=1` and `scale-status` print a `core.scale_eta` estimate | no estimate |
| `ALLOW_DIRTY` | `1` leaves out the preflight warning about uncommitted changes (recorded as `git_dirty` in `run.json` either way) | warning |
| `ALLOW_CODE_CHANGE` | no effect, accepted for existing commands: a snapshot or eval stage always continues on changed code, with a warning (see Commit record) | none |
| `CKPT` | full Lightning checkpoint to continue training from (a new run; `EPOCHS` is the total target) | from scratch |
| `FORCE` | `1` accepts the soft checks of `CKPT` (`seed`, `schedule_length`, `config`), never a hard one | refused |
| `RESUME` | `auto`: an interrupted train stage of the same run continues from its newest epoch-boundary checkpoint; `no`: refuse it | `auto` |
| `RESUME_EVERY` | completed epochs between resume checkpoints of the train stage (`0` = none) | `5` |
| `RESUME_KEEP` | resume checkpoints kept, newest first (milestones are never deleted) | `2` |
| `KEEP_FREE` | idle GPUs the repository GPU rule asks to leave free after a reservation; advisory: leaving fewer prints a warning and the launch continues, it never refuses | `1` |
| `OUTPUTS_ROOT` | outputs root | `$MIND_OUTPUTS_ROOT` or `<repo>/outputs` |
| `MIND_GPU_LOCK_DIR` | directory of the GPU reservations (machine setting, `local.mk`) | `<outputs root>/scaling/gpu_locks` |

## What happens

**Preflight** (in the terminal, before anything starts; any failure refuses the launch):

- the size's config loads, passes the key check, and its `parameter_counts()` on the meta device equal the expected
  counts (30m: downstream encoder 30,760,154, pretraining heads 1,900,307, total 32,660,461);
- `tools/env_check.py` passes (the environment matches `environment/lock.txt`);
- with `EXPECTED=<yaml>`, `data_loading.verify_data` passes for the config, seed and epochs;
- the Git state is readable; uncommitted changes give a warning, never a refusal;
- a snapshot or eval stage that started earlier on other code gives a warning, never a refusal (below);
- the run directory is new, or it is the same run with the same parameter set and config (a resume; parameters left
  out are taken from its record, an explicit one that differs is refused), and no other process writes its training
  directory;
- the resume source, when there is one (below), loads on the CPU and passes every check;
- the training GPU exists, has no compute process, uses less than 1 GiB, is not named in the `CUDA_VISIBLE_DEVICES`
  of a readable process environment, and is not reserved by another run; the evaluation GPUs exist. When the requested
  GPUs leave no other GPU idle and unreserved, the checks print a warning (advisory) and still pass;
- `MIND_RESULTS_ROOT` is set (the Makefile sets it) when the eval stage is requested;
- free disk space covers the checkpoints plus a 20 GiB margin.

**Commit record.** The snapshot and eval stages import code in new processes (every snapshot, every evaluation job). The
first start of such a stage writes the checkout commit to `stages/<stage>.pin.json`. A later start of the stage, and every
child process or snapshot inside it, compares the checkout commit, and whether the tree has uncommitted edits, with that record. On a difference the driver log gets a
`WARNING` with the old and new commit, the file takes the new commit and lists the change with its time under `repinned`,
and the stage continues; results of one stage can then come from more than one commit. The training stage has no such file
(its manifest records the commit of every attempt). The content of uncommitted edits is not compared. To keep a long
evaluation on one commit, start it from a separate clean worktree.

**Driver.** `make scale-run` then starts a driver process in its own session (closing the terminal does not stop
it) and returns when the driver reports its first stage. The driver log is
`logs/<MonthYear>/scale_<run>_<datetime>.log`. The stages run in order; a failed stage never starts the next one.

**Data verification phase.** A driver of a run bound to a data inventory first takes the run lock, writes the state
`verifying_data` (bound to its pid), and runs `data_loading.verify_data` on `EXPECTED` before it writes `starting` and
any stage. This can take minutes on large corpora; the verification has no time limit. While it runs, `scale-status`
shows the state `verifying_data`, the live driver and the verdict `DRIVER_ALIVE`; a state file written by an earlier
driver of the same run is never taken for the live driver's state. The verification sits inside the same cleanup scope
as the stages: a failing or missing `verify_data`, an unreadable `EXPECTED`, `SIGTERM` (`make scale-stop`) and `SIGINT`
all end as `state.json` `failed` with the reason, an ended-driver record and a released run lock, and nothing is
started. This holds for those events when they arrive once and after the driver has installed its handlers; four
limits are not repaired: the re-read of `run.json` after the run is claimed happens before the handler and the cleanup
scope, so a `KeyboardInterrupt` there leaves no ended-driver record (and the lock until the process exits); a second
`SIGTERM` during the lock release or while the training child is being terminated can cut the cleanup short; and a
`SIGINT` that the parent process set to ignore (`SIG_IGN`) is inherited and not changed by the driver. `make scale-run`
waits up to `--ready-timeout` (300 s) for the first state beyond `verifying_data` and `starting`; if the driver is
still verifying then, the command exits 0 and says that the data is not verified yet and no stage has started (it does
not report a verified inventory or a started training), and the driver keeps running. If the driver process has
already exited while the state is `starting` or `verifying_data`, or before it wrote any state, the command fails with
exit 1 and names that state; the same holds when the driver has exited while the state is any other non-terminal one
(`training`, `snapshot`, `waiting_for_gpus`, `eval`) at the time the command checks. Only a terminal `done` or `failed`
written by that driver is reported as its outcome. The command returns as soon as the driver is alive and its state is
beyond `verifying_data`; it does not watch the run afterwards, so a driver that dies later is found with `make
scale-status` (verdict `NOT_RUNNING`). A failure reported for a dead driver does not stop a training process that the
driver started in its own session: `make scale-status` shows whether one is still alive.

| Stage | What it does | Failed when |
|---|---|---|
| `train` | reserves the training GPU, starts `core.train_pretrain --config-yaml-path core/pretraining_config_scale_<size>.yaml --seed --max-epochs --lr --checkpoint-epochs <milestones> --output-dir <run>/train --resume-every --resume-keep [--ckpt-path <source>]` in its own session with `CUDA_VISIBLE_DEVICES=<TRAIN_GPU>`, marks the stage `running`, writes the run manifest, waits for it, releases the GPU | non-zero exit; a milestone checkpoint `epoch-NNN.ckpt` missing or holding another epoch or `global_step` than the completed epochs x `epoch_num_batches`; a non-finite loss or gradient norm, no validation loss, a CSV log that ends before the planned steps, or a last validation row older than the last planned step, in the CSV log |

A run whose size config sets `convergence_stopping` can end before `EPOCHS`: the stop rule leaves `convergence_stop.json` in `train/` and `epoch-<N>.ckpt` for the epoch it stopped after. The train stage then counts that ending as finished (not as a CSV log that ends early), checks the milestones up to that epoch and the final checkpoint, and records `stop_reason`, `stopped_after_epochs` and `stopped_at_step` in the stage marker; the snapshot and eval stages use the epoch the run stopped at as its final epoch. Epochs listed in `EVAL_SNAPSHOTS` that the run never reached are dropped with one `WARNING` in the driver log; the listed milestones that exist and the final snapshot are evaluated. `EPOCHS` stays the ceiling.
| `snapshot` | `downstream.common.registry.snapshot_model` for every milestone: `models/<run>_epoch<k>/` | a checkpoint missing or with an unplanned step count; a snapshot of that name with another sha256 (changed content is refused; the same sha256 is accepted unchanged) |
| `eval` | waits until every evaluation GPU is idle and unreserved, reserves them, then runs the job matrix below: the final snapshot, its random-init control and their comparison, plus `downstream.run_all --model <run>_epoch<k>` (probe heads) for the milestones `EVAL_SNAPSHOTS` selects; its marker records the evaluated snapshots and the random-init matrix | `run_all` exits non-zero (a failed or missing job; its summary lists them) |

**Evaluation job matrix.** The pretrained snapshots get every head on every evaluated task. The random-init control
(`<final>.random_init`) is probed on every evaluated task but fine-tuned only on `RI_FINETUNE_TASKS`, through four
`run_all` invocations, each with its own stage marker `stages/eval_<label>.json`:

| Label | `run_all` | `--tasks` | `--heads` |
|---|---|---|---|
| `<final>` | `--model <final>` | `EVAL_TASKS` | `HEADS` |
| `<final>.random_init.probe` | `--model <final>.random_init` | `EVAL_TASKS` | the probe heads of `HEADS` |
| `<final>.random_init.finetune` | `--model <final>.random_init` | `RI_FINETUNE_TASKS` within `EVAL_TASKS` | `finetune` |
| `<final>.compare` | `--model <final> --compare-to <final>.random_init` | `EVAL_TASKS` | the probe heads (everything is complete, so only the comparison and the ledger report run) |

The comparison lists the control's missing fine-tune cells as "only in B". Without a probe head the comparison runs
on the fine-tuned subset; without `finetune` in `HEADS`, or with `RI_FINETUNE_TASKS=all`, one
`run_all --model <final> --compare-to <final>.random_init` runs every head on both models. Unknown tasks and pair tasks
(`rnalig_*`, which cannot be fine-tuned) are refused. A run recorded without this parameter keeps `all`; repeating
such a run needs `RI_FINETUNE_TASKS=all`. `PLAN=1` prints the matrix and the fine-tune hours the control saves, from
task.yaml `finetune_seconds_per_epoch` x `finetune.epochs` x the three `run_all` seeds per task (the estimate
`run_all` orders its jobs by, not a measurement).

**Seeds.** `EVAL_SEEDS` is read once per eval job. A repeat of `make scale-run ... STAGES=eval` skips every job whose
stage marker (`stages/eval_<label>.json`) is done, so it does not add seeds or milestone snapshots to a finished
evaluation; a done job that ran with other seeds than the request is skipped with a warning naming its seeds. Extra seeds, extra milestone snapshots and the later random-init fine-tunes go through `make ds-run`
(`PLAN=1` of `scale-run` prints the lines): `run_all` skips every embedding that exists and every probe and fine-tune
seed whose `metrics.json` exists, so `make ds-run MODELS=<final> SEEDS="0 1 2" GPU=<ids>` trains seeds 1 and 2 only.
What such a repeat still does is cheap and CPU only: it re-reads the plan, adds the outputs to the ledger (idempotent),
and rewrites the comparison and the report. For the `npass_*` tasks, whose split is redrawn per seed, every new seed
also needs its own embeddings. For most tasks the ledger records the seeds each run was asked for, so a cell from seed 0
alone is not reported as missing seeds. The `npass_*` tasks differ: their expected seeds come from the protocol
settings, which always list seeds 0, 1 and 2, so a run of seed 0 alone shows `MISSING:seeds 1/3` in the cells of
those tasks (8 tasks x RMSE and MAE of the mlp probe = 16 cells). `PLAN=1` prints the number of fine-tune jobs of
the final snapshot and their estimated hours: one job per fine-tune unit: LBA has two fixed split jobs and each `npass_*`
task one per seed (34 jobs at one seed, 50 at three, on the full task list).

**Random-init scope.** The requested and resolved scope (tasks probed, tasks fine-tuned, tasks whose random-init
fine-tune is not run yet) is printed by `PLAN=1` and by the driver, and recorded as `random_init_matrix` in `run.json`
and in the eval stage marker. The remaining random-init fine-tunes are added later to the same ledger, without a new
`RUN`, by `make ds-run MODELS=<final>.random_init TASKS=<the tasks listed as not run yet> HEADS=finetune SEEDS="<seeds>"
GPU=<ids>` (`PLAN=1` prints that command with the task list and the seeds of the eval filled in; the seeds are always
written out, because `make ds-run` defaults to three). `EVAL_RI_FINETUNE_TASKS=none` leaves every random-init
fine-tune for that later command; the final snapshot is still fine-tuned and the control still probed on every task.

The eval stage declares the left-out fine-tunes of the control as planned out of scope by design: it writes the tasks
of `skipped_out_of_scope` to `planned_scope.yaml` in the ledger root (entry of `<final>.random_init`, protocol family
`finetune`, reason `random_init_finetune_not_scheduled`; the latest eval scope replaces the entry, an empty scope removes
it). The per-task tables of the ledger report then show such a cell as `planned out of scope by design`, with the
written reason of the catalog (`scope_reasons`) as a legend line, instead of `not run yet`; `ds-compare` lists it under
"Cells only in" with the same wording. A control column without a declaration still reads `not run yet`, and a result
of the cell always replaces the label. The report's expected-cell list covers the probe protocols only, so the
fine-tune cells are not listed in `missing_cells.md`; a declared probe cell is listed there under "Planned out of
scope by design" and counted neither as expected nor as missing. The reason states what was measured (a random-init
fine-tune that keeps the fixed feature standardisation can collapse on protein tasks, so the frozen probes are the
comparison to read) and what is not established (that the default task list is sufficient or was chosen independently
of the test splits, and whether the protein controls become sound at a lower encoder learning rate). A run whose
evaluation did not declare its scope is declared with
`python -m downstream.ledger_report declare-scope --model <final>.random_init --protocol-family finetune --tasks <tasks> --reason random_init_finetune_not_scheduled`.

**Summary report.** When the ledger root has a `comparisons.yaml`, the eval stage appends `<final>` and
`<final>.random_init` to its `summary_models` (once, other entries and keys kept, comments dropped) before the first job,
so `summary.md` (primary probe metric per task) and the per-task tables (linear, MLP and fine-tune blocks) show the
final snapshot of the run next to the other summary models and its control. Without that file the report already lists
every model of the ledger.

`run_all` itself embeds, probes, fine-tunes, adds every result to the results ledger and writes the ledger report;
its logs are under `logs/<MonthYear>/ds_run_<model>_*`. Downstream seeds are the `run_all` default (0, 1, 2); the
random-init control uses the existing `RANDOM_INIT` mechanism and has no separate init seed.

## Files

```text
<outputs root>/scaling/runs/<run>/     (pilot runs: <outputs root>/scaling/pilot/<run>/)
    run.json              parameter set, config path / sha256 / resolved sha256 / parameter counts, git commit,
                          sha256 of the EXPECTED data inventory (a later launch with another inventory, or a train stage without one, is refused)
    driver.lock           held (flock) by the one live driver of the run; a second driver exits at once
    state.json            driver state: verifying_data, starting, training, snapshot, waiting_for_gpus, eval, done, failed (+ reason)
    driver.json           driver identity (pid, pgid, session, start time, boot id, PID namespace, host, uid, argv)
    manifest.json         run manifest: run id, command, config sha256, git commit of this attempt (run_git_commit:
                          of the creation), seed, lr, epochs, milestones,
                          expected steps, first step of this attempt, csv_first_version (first CSV log directory of
                          this attempt), GPU index and UUID, worker identity, output
                          directory, log path, start time, source_checkpoint (CKPT) and resumes (one entry per resume:
                          kind, path, sha256, completed epochs, step, random state, forced checks, superseded files,
                          previous log and worker)
    active.json           identity of the process the driver waits for (trainer or run_all)
    stages/<stage>.json   done or failed, with the reason (stages/eval_<model>.json per evaluated model); the train
                          marker is running while the trainer runs
    train/                process.json, csv_logs/version_<n>/metrics.csv (one version per attempt), epoch-NNN.ckpt,
                          resume-epoch-NNN.ckpt with resume-epoch-NNN.ready.json, best and last checkpoints,
                          superseded/attempt-<n>/ (files of an interrupted attempt after its resume point)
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
`ALIVE_NO_PROGRESS` (alive, no log growth in the interval), `DRIVER_ALIVE` (the driver is alive and has no child
process: it verifies the data, takes a snapshot or waits for GPUs; the state line says which), `NOT_RUNNING`, `FINISHED`,
`FAILED` or `UNVERIFIED` (the record comes from another host, boot or PID namespace, so liveness cannot be checked from here). <!-- main-ready: allow status verdict name -->
A reused pid is reported as another process, never as the run.

`scale-stop` is for the user to run. It re-verifies the identity of the active process group and of the driver,
refuses a record that does not match (another start time, command, group, user, host or namespace) or belongs to
another user, sends `SIGTERM` to the verified groups, waits up to 120 s, sends `SIGKILL` only to groups that still
verify, and reports group members that remain (with `D` state) and their GPU processes; it exits 1 if any remain.
The driver records the stage as failed.

`scale-status` and `scale-stop` also list the resume lineage: the `CKPT` source, every resume of the manifest and the
epoch-boundary checkpoints a resume would start from (newest first).

Re-running `make scale-run` with the same parameters (or the same `RUN`) resumes: finished stages are skipped, a
failed `snapshot` or `eval` stage is retried (`run_all` skips finished jobs), and a different parameter set or a
changed resolved config is refused. Logging-only YAML keys (`use_wandb`, `wandb_project_name`, `wandb_run_name`, `num_workers`,
`log_every_n_steps`, `log_batch_statistics`, `batch_stats_log_frequency`) are not part of the config identity of a run
created by this code (`config.identity_sha256` in `run.json`); a run recorded before that key existed is compared by its
full resolved hash, so a logging edit still blocks it. Parameters left out are taken from the record. A failed or interrupted `train` stage continues from its newest epoch-boundary
checkpoint (next section). `STAGES=snapshot,eval` runs the later stages of a run whose train stage is done.

## Resume and continued training

```bash
# 1 GPU: resume a failed or interrupted run (same parameters; check first)
make scale-run SIZE=30m SEED=42 LR=0.00025 EPOCHS=100 TRAIN_GPU=3 EVAL_GPUS=5 PLAN=1
make scale-run SIZE=30m SEED=42 LR=0.00025 EPOCHS=100 TRAIN_GPU=3 EVAL_GPUS=5

# 1 GPU: continue an existing model to 150 epochs in total as a new run (the schedule length changes: FORCE=1)
make scale-run SIZE=30m SEED=42 LR=0.00025 EPOCHS=150 TRAIN_GPU=3 EVAL_GPUS=5 RUN=scale30m_s42_cont150 \
    CKPT=<outputs root>/scaling/runs/scale30m_s42_lr0.00025/train/epoch-100.ckpt FORCE=1 PLAN=1
```

`PLAN=1` prints the source checkpoint, its sha256, completed epochs and step, the epochs left, the trainer command
with `--ckpt-path` and, with `BENCH=`, the `core.scale_eta` estimate of the epochs left.

**Cut after the last checkpoint.** When a run stopped after `epoch-<EPOCHS>.ckpt` was written and before the train
stage was marked done, a repeat of the command checks that checkpoint and the CSV log (milestone epoch and step, final
validation of the run) and completes the stage without starting a trainer; if a check fails it falls back to the resume
rules below. Older milestones before a resume point are read, not only looked up: a wrong epoch or step blocks the resume.

**Resume points.** The train stage writes `resume-epoch-NNN.ckpt` after every `RESUME_EVERY` completed epochs (not
after the final epoch), to a temporary name and renamed, then `resume-epoch-NNN.ready.json` with its size and
sha256; it keeps the newest `RESUME_KEEP`. Milestone checkpoints `epoch-NNN.ckpt` are written at the same point of
the loop and are resume points too; they are never deleted. Lightning's `last.ckpt` and the best checkpoint are
written on validation, which runs twice per epoch, and are never used for a resume. A 30m checkpoint holds fp32
weights (32,660,461 x 4 B = 131 MB) and the 8-bit AdamW state (about 2 B per parameter, 65 MB): about 0.2 GB each
(an estimate from the parameter count, not a measured file); with `RESUME_KEEP=2` at most three exist at a time
(two kept plus one being written), about 0.6 GB. The disk preflight budgets 8 B per parameter for each of them.

**Automatic resume (`RESUME=auto`, same `RUN`).** When the train stage of the run failed or was interrupted
(stopped, killed, host restart), the preflight takes the newest epoch-boundary checkpoint of `<run>/train` (a ready
resume checkpoint or a milestone) and loads it on the CPU. It must pass every check below against the run's own
parameter set, with nothing forced, its sha256 must equal its ready marker, and the milestones before it must exist.
If the newest one fails, the resume is refused and an older checkpoint is not used in its place. Without any
epoch-boundary checkpoint the preflight says so; `RUN=<new id>` then starts from scratch (an existing run directory
is never overwritten). A train stage that ended before its trainer started (neither `train/` nor `manifest.json`
exists) has nothing to resume: the same command starts it again, from scratch or from `CKPT`. On an error, SIGTERM or
SIGINT before the trainer exists, the driver removes the empty `train/` and the `manifest.json` that this first attempt
created; once a trainer exists, or when an earlier attempt left files, nothing is removed. A driver killed with SIGKILL
(or a host failure) between the two cannot clean up, and the run then counts as interrupted. A train stage that failed on non-finite values is not resumed (it would replay the same
steps). The driver takes the run lock and resolves the resume plan again (a newer checkpoint written since the
preflight changes the plan, and a start from the old plan is refused: the driver writes the failed stage marker `stages/train.json` and `state.json` with the reason (and `driver.json` and `driver.lock` from taking the run lock), but no checkpoint is moved, `manifest.json` stays unchanged, no GPU is reserved and no trainer starts), checks the sha256, marks the train stage `running` again (later stages stay untouched), moves
`last.ckpt`, best checkpoints of later epochs, `.partial` files and unready resume checkpoints of the interrupted
attempt to `train/superseded/attempt-<n>/`, appends the resume to the manifest and starts the trainer with
`--ckpt-path`. The CSV log of the new attempt is a new `version_<n>`; the manifest, with `csv_first_version`, is
written before the trainer starts (a driver that dies right after the start has still bound the attempt, and the
manifest names the worker only once the start returned); rows that the interrupted attempt logged after the resume point stay in its version. The last step and the
terminal validation are read from the versions of the current attempt only: a validation of an earlier attempt does
not pass this one. `RESUME=no` refuses the interrupted run instead.

**Continuing from a given checkpoint (`CKPT`).** `CKPT` starts a new run that continues from any full-state
checkpoint whose architecture equals the selected size config; `EPOCHS` is the total target, so a checkpoint after
k epochs trains epochs k+1 to `EPOCHS` (`EPOCHS` <= k is refused, and so are `MILESTONES` at or before k). The path
is part of the parameter set; `run.json` records its sha256. The file is needed only when the train stage starts from it:
once the run has its own epoch-boundary checkpoint, a resume and the later stages work without it.

| Check | Kind | Refused when |
|---|---|---|
| full state | hard | `optimizer_states`, `lr_schedulers`, `loops`, `hyper_parameters`, `epoch` or `global_step` is missing |
| layout | hard | the hyper-parameters are not the nested `config` layout, or the saved config no longer builds |
| architecture | hard | width, heads, layers, MLP or other architecture fields differ; state-dict keys or shapes differ from the selected config; its parameter counts differ from the size's expected counts |
| optimizer | hard | not one optimizer with one parameter group over every parameter, or another optimizer type (other parameter-group fields than the 8-bit AdamW) |
| schedule family | hard | `lr_schedule_interval` differs, or the scheduler position differs from `global_step` |
| peak LR | hard | the scheduler's saved peak LR differs from `LR` (the restored scheduler would keep its own) |
| epoch boundary | hard | written inside an epoch, or `global_step` is not completed epochs x `epoch_num_batches` |
| `seed` | soft | the checkpoint's seed differs: later epochs follow the data order of the new seed; the restored random state, when the checkpoint holds one, continues the checkpoint's own stream for masking, dropout and random edges |
| `schedule_length` | soft | its run planned another number of epochs: the schedule is rebuilt for `EPOCHS`; the first update after the resume still uses the LR stored in the checkpoint and the new schedule applies from the second update (the preflight prints both values) |
| `config` | soft | other non-architecture config fields differ (data, masking, losses); the fields are listed |
| stop rule and LR schedule | hard | the checkpoint recorded a `convergence_stopping` rule and the selected config has another (or none); an open-ended `lr_schedule_mode` setting differs; a cosine checkpoint continues in an open-ended mode without `lr_switch_from_cosine: true`; an open-ended checkpoint returns to cosine (see the [training guide](TRAINING_GUIDE.md#stopping-on-convergence-and-open-ended-lr-schedules)) |

`FORCE=1` accepts the soft checks only and records them in `run.json` and the manifest. A checkpoint without the
random state of the resume callback (written before it existed) is accepted with a note.

**What is and is not bit-identical.** `tests/test_resume_determinism.py` trains a W32 model through the production
trainer path (sampler with a fixed `epoch_num_batches`, callbacks, step schedule, bf16-mixed, two validations per
epoch) on the CPU, interrupts it in the middle of an epoch and resumes:

- from an epoch-boundary checkpoint: weights, optimizer state, the LR of every step, batch contents and step
  counters equal the uninterrupted run exactly. The sampler rebuilds each epoch's plan from seed + epoch, and the
  checkpoint carries the Python, NumPy, torch and CUDA random states, restored at the start of the next epoch;
- the same resume without the random state: same batches and LRs, other masking draws, different weights;
- from the mid-epoch `last.ckpt`: Lightning restarts the train loader, and since the sampler epoch is set in
  `on_train_epoch_start`, which a mid-epoch restart skips, the rest of the epoch trains on the first batches of the
  epoch-0 plan; batches and weights differ.

Not covered: on a GPU, kernels are not deterministic (bf16 attention, atomic reductions), so even two uninterrupted
runs differ in the last bits; a resume reproduces the data order, the LR and the random streams, not the floating
point result. Loader workers (`num_workers > 0`) draw their seeds from the restored main-process generator; this was
not tested with workers. The 8-bit optimizer state of the production run (CUDA only) was not exercised by the CPU
test, which uses torch AdamW.

**Legacy checkpoints.** `PretrainingESAModel.on_load_checkpoint` migrates two older layouts for loading weights
(wrapper-named SAB keys; graph-readout and optional head tensors that the current model does not build, with the
optimizer entries renumbered for the shipped one-group layout). The pipeline accepts only checkpoints whose state
dict equals the selected config exactly, so such checkpoints are refused as `CKPT`; continuing them needs a
conversion outside the pipeline.

## LR pilot

```bash
# 3 GPUs, one 10-epoch training-only run per learning rate; check first
make scale-pilot SIZE=30m LRS="0.000125 0.00025 0.0005" GPUS="1 2 3" EPOCHS=10 SEED=42 PLAN=1
make scale-pilot SIZE=30m LRS="0.000125 0.00025 0.0005" GPUS="1 2 3" EPOCHS=10 SEED=42
make scale-pilot-pick SIZE=30m SEED=42
```

`scale-pilot` runs the same preflight for every learning rate (all GPUs checked together; leaving no GPU free only prints a warning),
then starts one driver per run with `STAGES=train`; each run has its own directory under `scaling/pilot/` and its
own manifest (`pilot30m_s42_lr<lr>`). `scale-pilot-pick` starts nothing: it requires a finished train stage for
every pilot run of the size and seed, requires one grid (same parameters, resolved config, batches per epoch and data
inventory besides the learning rate), ranks them with `core.scale_pilot_summary` (unflagged runs first, then the
final validation loss, then the lower learning rate, so ties go to the lower learning rate) and prints
`CHOSEN_LR <lr>`. It exits 1 when a run is unfinished or every run is flagged, and 3 when the chosen learning rate is
the smallest or largest of a grid of three or more (extend the grid).
A pilot run whose `manifest.json` lacks `csv_first_version` (a record written before the validation was tied to its
attempt) is refused by `scale-pilot-pick`, and a train stage cut after its terminal checkpoint is refused with the
same cause; such old pilot records cannot be used and are not migrated (guessing the attempt binding could accept a
validation of an earlier attempt), so run the pilot again under a new `RUN`.

## GPU rules

- One GPU per training run; `TRAIN_GPU` takes one index.
- A request that would take the last idle GPU is not refused: the pipeline warns and continues (see below).
- Busy means a compute process, at least 1 GiB of used memory, a `CUDA_VISIBLE_DEVICES` assignment in a readable
  process environment, or a reservation of another run. Jobs started outside `core.scaling` hold no reservation;
  they count as busy once visible by one of the other signs.
- The keep-free rule is advisory in the pipeline: when a launch would leave fewer than `KEEP_FREE` idle GPUs it prints
  a warning that names the shared-server GPU rule (in the plan, the preflight line of the GPUs and the evaluation, and
  once in the driver log) and continues, because the operator chose the GPUs. A preflight line says that a GPU stays free
  only when that holds. `KEEP_FREE=0`
  documents the one case the rule allows (a single remaining idle GPU while no other run of this user holds a GPU) and
  also warns when this user already holds a GPU. All other checks stay hard: the GPU must be idle, unreserved and free
  of other users' processes. The pipeline never signals a running training on its own; only `scale-stop`, started by
  the user, does.
- State the GPU count when handing a command to someone else (as in the examples above).

## Not automated

- The scaling statistics (seed means, scaling slopes, decision rules) beyond the `ledger_report` report that
  `run_all` writes.
- Resuming from a mid-epoch checkpoint (`last.ckpt`, best checkpoints); only epoch-boundary checkpoints are used.
- Choosing GPUs: indices are given explicitly; the eval stage only waits for the ones named.
- A separate random-init seed: each run evaluates its own random-init control of the final snapshot.
- Offline pretraining evaluation (`make eval-pretrain`) and the counterfactual sweep.
