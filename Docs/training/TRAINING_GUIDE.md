# MIND training guide

Training is started through the Makefile (`make train`). Run `make help` for the
full target list.

## Commands

```bash
make train CONFIG=f LOG=fast_check
make train CONFIG=m LOG=four_domain_run
make train GPU=6 CONFIG=m LOG=four_domain_run
make train CONFIG=pretraining_config_multidomain LOG=three_domain_40k
make train GPU=auto CONFIG=f LOG=fast_check
make train GPU=auto CONFIG=pretraining_config_multidomain_1m_coconut EPOCHS=100 SEED=42 LOG=md_1m_coconut_100ep
make test-unit
make status
make logs
```

`CONFIG=f` selects [`core/pretraining_config_fast.yaml`](../../core/pretraining_config_fast.yaml)
and `CONFIG=m` selects [`core/pretraining_config_multidomain_1m_coconut.yaml`](../../core/pretraining_config_multidomain_1m_coconut.yaml),
the four-domain configuration.
Any other value is a file name in `core/` without `.yaml`
(`CONFIG=pretraining_config_fast_1m_coconut`); the three-domain 40k baseline is
`CONFIG=pretraining_config_multidomain`.

Optional variables (see the header of the [Makefile](../../Makefile)):

| Variable | Effect |
|---|---|
| `GPU` | GPU index or `auto` (the GPU with the most free memory, at least `MIN_VRAM_MB`, default 15000) |
| `LOG` | log name prefix; the file is `logs/<MonthYear>/<LOG>_<datetime>.log` (fast configs add `fast`) |
| `EPOCHS` | overrides `max_epochs` of the config (`--max-epochs`); an epoch is a fixed budget, not a pass over the data ([Epochs, batches and steps](#epochs-batches-and-steps)) |
| `SEED` | overrides the config seed (`--seed`) |
| `CKPT` | resumes full checkpoint state (`--ckpt-path`); combine with a larger `EPOCHS`; a low-level path that does not check the schedule, optimizer or position against the run (`make scale-run` runs the checks of [SCALING_RUNS](SCALING_RUNS.md)); it refuses, before any data is opened or any record is written, a checkpoint whose corpus (presence and content digest of the exclusion manifest), `coconut_masked_geometry_hiding` or `protein_block_mlm_ratio_range` differs from the run's, a checkpoint that names a manifest but recorded no digest, and a requested peak LR (`LR`, `--lr`, or the config's `lr`) that differs from the peak LR stored with the checkpoint's scheduler (which would otherwise be silently ignored; the message names both values); a `SEED` or, for the cosine schedule, an `EPOCHS` other than the checkpoint's is refused when the checkpoint lies inside `OUTPUT_DIR` (the same run) and logged as a WARNING when it comes from another directory (a new run) |
| `RESUME` | `1` continues the newest intact epoch-boundary checkpoint of `OUTPUT_DIR` (`--resume-latest`); an error when there is none; not together with `CKPT`; repeat the `SEED` of the original launch, another value is refused; repeat `EPOCHS` too for the cosine schedule (its length), while for an open-ended (constant) schedule `EPOCHS` is only a ceiling and may change |
| `ALLOW_EXISTING_OUTPUT` | `1` starts from scratch into an `OUTPUT_DIR` that already holds checkpoints; new checkpoints can mix with the old ones |
| `MAX_ATOMS` | overrides `max_atoms_per_batch` (`--max-atoms-per-batch`) |
| `RUN_NAME` | W&B run name (`--wandb-run-name`), overriding `wandb_run_name` of the YAML; see [Logging and checkpoints](#logging-and-checkpoints) |
| `OUTPUT_DIR` | checkpoint directory; default `outputs/<LOG>_<datetime>`, unique per run |
| `PLAN` | `1` prints what the target would do and exits 0 (except `make stop`, see below) without starting, creating, writing or killing anything |

A launch into an output directory is refused (nothing starts, nothing is written) while another training process uses it
(a held lock file under `~/.local/state/mind/launch_locks`, or a live `core.train_pretrain` with that `--output-dir`) and
when the directory already holds `*.ckpt` files, unless the launch continues that run (`RESUME=1`, or `CKPT` inside the directory).

`make stop GPU=<n>` sends SIGTERM to your own training processes that were launched with exactly this `GPU` value (`GPU=1` does
not match `1,2` or `10`), waits up to 120 s and fails when none matches or one is still alive; `PLAN=1` only lists them.

`PLAN=1` works on every target that launches work, writes data or records, or signals a process: it prints the exact
command, GPU, inputs and log and output locations, runs only read-only checks (a bad argument or a destination that
already exists still fails), and exits 0 with no process started, no directory, log, lock or record created and nothing
killed. The one exception to "exits 0" is `make stop PLAN=1`: it signals nothing in either case, and its exit code is that
of `make stop` (0 when a training of yours matches the `GPU` value, non-zero when none matches: the guard script exits 1 and
`make` reports 2). `make train PLAN=1` also runs the CPU
batch-plan check of `make check-epoch-plan`. A target that neither launches nor writes (status, logs, the ledger readers, ...) has no plan mode. `tests/test_make_plan_dry_run.py` fails when a new target
is not covered.

The Make target chooses and prints the GPU, log path, output directory, config,
epoch override, and seed, then starts the run in the background. `make status`
and `make logs` are read-only inspection commands. The Makefile activates the
conda environment given by `MIND_CONDA_ENV`; override `MIND_CONDA_ENV`,
`CONDA_ROOT` and `MIND_HF_HOME` to point at your own environment and model cache.

## Configuration files

`core/` holds 23 YAML files: 4 three-domain files (`fast`, `multidomain`,
`multidomain_1m`, `multidomain_1m_unimol_hidden`), 4 four-domain files
(`multidomain_1m_coconut`, `fast_1m_coconut`, `multidomain_1m_coconut_unimol_hidden`,
`multidomain_1m_coconut_both_hidden`), 4 single-domain `*_only` files (`protein_only`,
`rna_only`, `unimol_only`, `coconut_only`) and 11 `scale_*` files (the width series `scale_6m`,
`scale_15m`, `scale_30m`, `scale_60m`, `scale_100m`, five variants of `scale_30m` and `scale_100m_unimol_v2`). All of them share one model and task
setup (6 layers M, S, M, S, M, S without the graph readout `P`, head dimension 16,
`pretraining_tasks` long-range distance, short-range distance and MLM,
`use_bfloat16: true`) and differ in data and sampling; the width is 256 except in `scale_15m` (448),
the `scale_30m` files (640), `scale_60m` (896) and the `scale_100m` files (1152).
The attention backend is `flash_varlen`, the only one supported; it is the code
default, so the YAMLs no longer set it. A YAML key that no config field or known
reader accepts is refused at start-up (a typo is an error, not ignored), and the
removed keys (`precision`, `fast_dev_run`, `use_hybrid_edges` and others that no code
read) must not be added back. Protein and RNA chunks are
edge-free fixed-slot chunks; UniMol and COCONUT chunks store radius-graph edges.

| YAML | Domains enabled | Data selection | Sampling and loader |
|---|---|---|---|
| `pretraining_config_multidomain.yaml` | protein (40k), UniMol, RNA (8,556-structure subset); metabolite off | protein chunks 0-9, UniMol chunks 0-9, all RNA chunks; one pooled random 80/10/10 split | natural full pass (`atom_sampling.enabled: false`), `max_atoms_per_batch: 6000`, `num_workers: 0`, 100 epochs |
| `pretraining_config_fast.yaml` (`CONFIG=f`) | same three domains | chunk 0 of each domain, 5k-structure RNA | budgeted epoch (700k atoms, 140 batches), 6,000 atoms, 3 epochs |
| `pretraining_config_multidomain_1m.yaml` | protein (1M), full RNA corpus, UniMol; COCONUT off | fixed `splits:` for all three (legacy UniMol prefix: list positions 0-197 train, 198 val, 199 test of the name-sorted chunk directories, not chunk numbers); `oversized_graphs: skip` for protein and RNA | budgeted virtual epochs (100M atoms, 6,400 batches, weights 65/15/20), 18,000 atoms, `num_workers: 0`, 100 epochs |
| `pretraining_config_multidomain_1m_coconut.yaml` (`CONFIG=m`) | **four domains**: protein (1M), RNA, UniMol, COCONUT | as above plus COCONUT from the `coconut_full_{train,val,test}` directories (all train chunks, validation chunk 0, test chunk 0) | budgeted virtual epochs (weights 55/15/20/10), 18,000 atoms, `num_workers: 8`, `esa_packed_rows: true`, 100 epochs |
| `pretraining_config_fast_1m_coconut.yaml` | four domains | protein (1M) chunk 0 of each split, RNA train chunks 0-1 (val and test chunk 0), UniMol chunk 0, COCONUT train chunks 0-1 (validation and test chunk 0) | budgeted (2.4M atoms, 160 batches, weights 55/15/20/10), 18,000 atoms, `num_workers: 8`, `esa_packed_rows: true`, 3 epochs |
| `pretraining_config_multidomain_1m_unimol_hidden.yaml`, `pretraining_config_multidomain_1m_coconut_unimol_hidden.yaml` | as `multidomain_1m` (three domains) and `multidomain_1m_coconut` (four domains) | children of those files (`base_config`); the only change is `unimol_masked_geometry_hiding.enabled: true` (masked UniMol atoms keep only bond topology) | as the parent: `num_workers: 0` and 8, 100 epochs |
| `pretraining_config_multidomain_1m_coconut_both_hidden.yaml` | four domains | child of `..._coconut_unimol_hidden` (`base_config`); the only change is `coconut_masked_geometry_hiding.enabled: true` (masked COCONUT atoms keep only their explicit bonds) | as the parent |
| `pretraining_config_scale_6m.yaml`, `pretraining_config_scale_15m.yaml`, `pretraining_config_scale_30m.yaml` | four domains | children of `multidomain_1m_coconut_unimol_hidden` (`base_config`, UniMol hiding on) that change only the width: 256 / 448 / 640 with 16 / 28 / 40 heads (encoder 5,056,730 / 15,180,506 / 30,760,154 parameters, as stated in the YAML headers) | as the parent, with `lr_schedule_interval: step` (warmup and decay per optimizer step), early stopping effectively off and milestone checkpoints; run through `make scale-run` ([SCALING_RUNS](SCALING_RUNS.md)) |
| `pretraining_config_scale_60m.yaml`, `pretraining_config_scale_100m.yaml` | four domains | children of `multidomain_1m_coconut_unimol_hidden` (`base_config`) that change only the width: 896 with 56 heads (encoder 60,019,930 parameters) and 1152 with 72 heads (encoder 98,979,034 parameters, as stated in the YAML headers); same schedule settings as the 6m / 15m / 30m files | as the parent, with `lr_schedule_interval: step`; the peak LR is not in the file and is passed with `TRAIN_ARGS="--lr ..."` (1/width and 1/sqrt(width) rules are in the YAML headers); run with `make train` (the `scale-run` driver knows only the 6m, 15m and 30m sizes) |
| `pretraining_config_scale_100m_unimol_v2.yaml` | four domains | child of `scale_100m` with one data change: UniMol train, validation and test read the `unimol_v2_full_{train,val,test}` build (per-graph ids, needed by `CORPUS=clean`) | as `scale_100m`; `--lr` is passed as for `scale_100m` |
| `pretraining_config_scale_30m_coconut_hidden.yaml`, `..._coconut_hidden_bonddrop.yaml`, `..._maskrange.yaml`, `..._open_ended.yaml`, `..._unimol_v2.yaml` | four domains | children of `scale_30m` (or of `scale_30m_coconut_hidden`) with one change each: COCONUT masked-geometry hiding level 1; level 2 (`bond_drop_max: 0.5`); protein mask ratio drawn per graph from `[0.15, 0.50]` in training; an open-ended LR schedule and stop rule for continuing a finished cosine checkpoint ([below](#stopping-on-convergence-and-open-ended-lr-schedules)); UniMol read from the `unimol_v2_full_{train,val,test}` build whose graphs carry ids (needed by `CORPUS=clean`) | as `scale_30m` |
| `pretraining_config_protein_only.yaml`, `pretraining_config_rna_only.yaml`, `pretraining_config_unimol_only.yaml`, `pretraining_config_coconut_only.yaml` | one domain each; the other three are switched off | children of `multidomain_1m_coconut` (`base_config`): same splits, model (width 256) and masking | one domain with weight 1, 6,400 batches per epoch (100M atoms; 96M for `protein_only`), 18,000 atoms, `num_workers: 8`, `esa_packed_rows: true`, 100 epochs (the Make examples use `EPOCHS=500`). The LBA and QM9 pretraining YAMLs and the `qm9` and `dna` config blocks were removed; the QM9 and LBA adapters remain, but QM9 data is unavailable |

The dataset paths in every YAML are placeholders for the authors' storage layout and must be edited
(see the [data pipeline](../data/DATA_PIPELINE.md)). The graph-local coordination
source (see below) is required for every COCONUT-enabled config (every four-domain file and `coconut_only`).
It is covered by the CPU contract tests; COCONUT runs complete on CUDA. A matched
learning comparison of the old and the graph-local coordination source has not been
run, so the effect of that change on learning is unmeasured.

## Multidomain epoch policy

`pretraining_config_multidomain.yaml` (the three-domain baseline, selected
with `CONFIG=pretraining_config_multidomain`) enables PDB, UniMol, and
23-slot RNA (8,556-structure subset); metabolite is disabled (QM9 and DNA have no config block). It requests a
natural full pass (`atom_sampling.enabled: false`); the 1M and fast configs set
`atom_sampling.enabled: true` and run budgeted virtual epochs (a fixed atom budget
split by `domain_weights` and a fixed batch count), not a pass over the corpus.
Metabolite (COCONUT) is enabled in every four-domain config (including the
`pretraining_config_scale_*` files) and in `coconut_only`; the three-domain configs keep it off.

A natural full pass is an intended policy, not proof that every run completed its
plan: the training loop can cache the initial dataloader batch count while the
sampler rebuilds a different-length plan at `set_epoch`. The sampler, the two epoch
policies, the splits and the per-domain graph-size limit are described in the
[data pipeline](../data/DATA_PIPELINE.md#loading-and-batching), together with how to
check a log (`Ready! ... batches created` against consumed batches and per-domain
totals) before calling a run full-pass.
The definitions of epoch, batch and step and the epoch-to-steps conversion are in
[Epochs, batches and steps](#epochs-batches-and-steps).

## Epochs, batches and steps

| Term | Meaning here |
|---|---|
| Batch | graphs packed whole, from all enabled domains, up to `max_atoms_per_batch` atoms (18,000 in the four-domain configs); the sampler plans the batches of an epoch in advance |
| Step | one optimizer step: one forward/backward pass on one batch (no gradient accumulation, `devices: 1`), so steps = batches. `global_step`, the `step` column of the CSV log and the `step-NNNNNNNN.ckpt` milestones count steps |
| Epoch | with `atom_sampling.enabled: true` (all 1M and fast configs): a fixed budget of `epoch_atom_budget` atoms in exactly `epoch_num_batches` batches. With `enabled: false` (the three-domain 40k baseline): one natural pass over the selected train graphs |
| Domain share | `domain_weights` divide the atom budget of an epoch between the domains; they apply to the epoch total, not to each batch, so the mix of a single batch varies |
| Planned visit | one selection of a train graph into the plan of an epoch |
| Pass | planned visits of a domain divided by its number of train graphs (mean visits per graph); coverage is the fraction of graphs visited at least once |

**Budget arithmetic** (`CONFIG=m` and the `pretraining_config_scale_*` configs): an epoch is 100,000,000 atoms
(`epoch_atom_budget`) in 6,400 batches (`epoch_num_batches`) with weights 55 / 15 / 20 / 10, that is 55 M protein,
15 M RNA, 20 M UniMol and 10 M COCONUT atoms. One epoch is therefore 6,400 steps and a batch holds 15,625 atoms on
average, below the 18,000 packing cap. Atoms are the `num_atoms` of the chunk metadata (the node count of the stored graph).
The sampler first packs the quota stream (about 6,085 batches in the plan logs, `natural=`) and then splits the
largest batches until the count is exactly 6,400 (`ImprovedDynamicBatchSampler._split_batches_to_fixed_count`);
a plan that needs more batches than the fixed count is refused. The count must stay constant because Lightning keeps
the batch count of its first epoch (see the [data pipeline](../data/DATA_PIPELINE.md#loading-and-batching)).
Neither number is a property of the data: 100 M atoms is about the size of an epoch of the 40k baseline and 6,400
batches is that plan plus a margin of about 5 %.

**Why passes differ by domain.** A domain is visited for its atom share, whatever the size of its corpus. In the
scale-30m plan (seed 42, 100 epochs; train graphs: protein 894,444, RNA 6,930, UniMol 18,465,899, COCONUT 4,447,230)
one epoch is 0.019 passes of protein, 1.05 of RNA, 0.040 of UniMol and 0.076 of COCONUT. Each epoch draws a new
shuffled chunk order per domain (seed plus epoch) and takes graphs from its start until the quota is full; no position
is carried to the next epoch (`cycle_to_quota` repeats a domain only inside an epoch, as for RNA, whose quota is
slightly above its whole train split). Visits are therefore drawn with replacement across epochs: a domain does not
reach full coverage when its passes reach 1.

| Epochs | Steps | Atoms | Protein passes | RNA passes | UniMol passes | COCONUT passes |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 64,000 | 1 G | 0.19 | 10.5 | 0.40 | 0.76 |
| 25 | 160,000 | 2.5 G | 0.48 | 26 | 1.0 | 1.9 |
| 50 | 320,000 | 5 G | 0.96 | 52.6 | 2.0 | 3.8 |
| 100 | 640,000 | 10 G | 1.92 | 105 | 4.05 | 7.6 |
| 150 | 960,000 | 15 G | 2.9 | 158 | 6.1 | 11.5 |
| 200 | 1,280,000 | 20 G | 3.8 | 210 | 8.1 | 15.3 |

Steps and atoms are exact for the fixed plan. The passes are planned visits of the train split, counted for the epochs
10, 50 and 100 from the sampler plan; the other epochs up to 100 follow the constant per-epoch rate, and 150 and 200
extend that rate (an expectation, not a measurement). Protein coverage was 16 %, 58 % and 84 % after 10, 50 and 100
epochs (at most 7 visits per graph); at that point 15.6 % of the protein graphs had never been planned, and the later
rows are expected to follow roughly `1 - exp(-passes)`. Counts for another config, seed or epoch number come from
`make seen-counts CONFIG=<config> SEED=<seed> EPOCHS=<n> OUT=<new directory>`
([counting visits](../data/DATA_PIPELINE.md#counting-how-often-each-dataset-and-example-is-seen)); they are plans, not
proof that the trainer consumed every planned batch.

**Reading other numbers.** The base `lr_schedule_interval` is `epoch` (one schedule step per epoch); the
`pretraining_config_scale_*` configs set `step`, so warmup (`lr_warmup_fraction`, 10 % of all steps, 64,000 at 100
epochs) and the cosine decay to 0.1x run per optimizer step over `max_epochs` x 6,400 steps. Validation runs
`1/val_check_interval` times per epoch (twice at 0.5), and `checkpoint_every_n_epochs` and the milestone checkpoints
count completed epochs (a validation every 3,200 steps at 0.5). Because an epoch is a budget, "100 epochs" does not tell
how much a model has seen: compare runs by total steps and atoms (and by passes per domain), and only when the epoch
settings of their configs are equal. Configs with another budget, weight set or batch cap (the table above lists them)
give a different number of steps and atoms for the same epoch count.

## Model and objectives

The entry point is [`core/train_pretrain.py`](../../core/train_pretrain.py). The
encoder, the ESA backbone, the three configured tasks (long-range distance,
short-range distance, MLM; weight `1.0` each, set by `pretraining_tasks` and
`task_weights`), the block masking and the virtual-target loss weight are described in
the [model overview](../architecture/MODEL_OVERVIEW.md); the geometry-neutral graph
view (which replaced the historical `masked_slot_template` experiment; no production YAML sets
that key any more) is in [virtual slots](../architecture/VIRTUAL_SLOTS.md).

## Logging and checkpoints

The configs use explicit W&B logging. Training prints the resolved logger before
model creation, records loss and per-domain metrics, and adds protein/RNA
per-atom callbacks. The geometry-neutral diagnostics are observational: context
counterfactuals and representation-gradient audits do not add losses.

Run names follow `<YYMMDD>_<exp>_<arm>_<size>_s<seed>_ep<epochs>_<cur|clean>`, for example
`261221_cleanctl_baseline_30m_s42_ep100_clean`. `RUN_NAME` (or `--wandb-run-name`) sets
the W&B name; without it the YAML `wandb_run_name` is used and a `WARNING` line is
printed, so runs of one config would otherwise share a name. The `WANDB_NAME` environment
variable is ignored. The W&B group and tags are read from `WANDB_RUN_GROUP` and
`WANDB_TAGS` in the launch environment (for example `WANDB_RUN_GROUP=cleanctl
WANDB_TAGS=30m,s42,ep100,clean,baseline`) and are printed with the logger line. A resumed
run starts a new W&B run; pass the same `RUN_NAME` to keep the name. The log and output
directory name is the same string without the date and corpus parts.

Validation cadence comes from `val_check_interval`; inspect the resolved value
in the config and interpret logs from older code carefully because earlier sampler lengths
could make fractional cadence misleading. A run is not evidence of a healthy
training process unless logs show finite losses, advancing epochs, and consumed
loader plans. A sampler line reporting `mode=full_pass` describes the plan; it
does not establish that Lightning consumed the whole plan.

## Stopping on convergence and open-ended LR schedules

Both features are off by default; a config that sets neither keeps the defaults (cosine schedule, the
loss-only `EarlyStopping` of `early_stopping_patience`, a run that ends at `max_epochs`).

**Stop rule** (`convergence_stopping`, [`core/convergence_stopping.py`](../../core/convergence_stopping.py)). The
rule watches several validation metrics and keeps the run going while any one of them still improves, so a loss that
has flattened does not stop a run whose accuracy is still rising. At the end of every epoch the watched values are
read, and at every evaluation epoch (a multiple of `window_epochs`, from `min_epochs` on, once two windows of epochs
exist) the mean of the last window is compared with the mean of the window before it. A metric improved when it moved
in its `mode` direction (`max` or `min`) by more than its `min_delta`. After `patience_windows` evaluations in a row in
which no metric improved, the run has converged. There is no epoch ceiling in the rule: `max_epochs` is the only
ceiling and may be set to a very large number.

```yaml
convergence_stopping:
  window_epochs: 10        # evaluation every 10 epochs, last 10 epochs against the 10 before
  min_epochs: 100          # no evaluation before this epoch
  patience_windows: 1
  metrics:                 # omit the list for the default one below
    - {name: val_protein_mlm/residue_identity_acc, mode: max, min_delta: 0.007}
    - {name: val_rna_mlm/nucleotide_identity_acc, mode: max, min_delta: 0.004}
    - {name: val_total_loss, mode: min, min_delta: 0.003}
```

Metric names are the validation names of the loggers: `val_total_loss` and `val_<domain>_total_loss` (read from the
trainer), and `val_<domain>_mlm/<metric>` of the per-domain callback (`residue_identity_acc`,
`nucleotide_identity_acc`, top-1 and others; that callback sends them to W&B only, the rule reads them in the
process). A name that no run step produces fails at the first epoch end with the list of available names; a domain that
is not enabled fails at fit start. The default thresholds are starting values (twice the half-epoch spread of each
metric in earlier runs), not tuned ones. The rule needs one process (the domain metrics are process-local).

Every epoch the callback prints one line (values, and at an evaluation the two window means, the improvement, the
threshold and the verdict) and writes `watch/<metric>` (value), `watch_window_mean/<metric>`,
`watch_improvement/<metric>` and `watch/stale_windows` to every logger, so the CSV log (`metrics.csv`) holds the
decision data offline. Setting `convergence_stopping` replaces the loss-only `EarlyStopping`.

When the rule ends the run it saves `epoch-<N>.ckpt` for the epoch it stopped after (unless that milestone exists) and
writes `convergence_stop.json` (reason, completed epochs, global step, last decision, decay window) into the output
directory; a run that reaches `max_epochs` writes the same record with reason `max_epochs`. The rule's state (window
history, patience counter, phase) is part of every checkpoint. A resume with another rule, or without the recorded
rule, is refused before any data is opened, by `make train CKPT=...` and by `make scale-run` alike. A checkpoint
written after the run stopped cannot be continued. The history starts empty when a checkpoint without it (an older
run) is continued, so the first evaluation needs two new windows.

**Open-ended LR schedules** (`lr_schedule_mode`, [`core/lr_schedule.py`](../../core/lr_schedule.py)). The default
`cosine` needs the run length in advance. The other two need none and require `lr_schedule_interval: step`:

| Mode | Behaviour | Required fields |
|---|---|---|
| `constant` | linear warmup over `lr_warmup_steps`, then `lr_stable_fraction` x `lr` for ever | `lr_warmup_steps` |
| `stable_decay` | the same plateau; a cosine decay from the plateau to `lr_decay_floor_fraction` x `lr` over `lr_decay_epochs` epochs starts when the stop rule converges or when the ceiling is `lr_decay_epochs` epochs away; the run ends when the decay ends | `lr_warmup_steps`, `lr_decay_epochs` |

With `stable_decay` and a stop rule, convergence starts the decay, and the decay's end stops the run. With
`stable_decay` and no stop rule only the ceiling starts the decay. The LR of the first update after the decay trigger
was already set; the decay shows from the next update. The decay start is stored with the scheduler state in every
checkpoint; the settings (`lr_stable_fraction`, `lr_decay_epochs`, ...) are not restored from it, and a resume with other
settings than the checkpoint's, or with another `lr_schedule_interval`, is refused before any data is opened. The warmup
must end before the decay can begin (at the ceiling or at the first possible convergence); otherwise the fit start refuses.
A switch ramp (below) must also end before the earliest possible end of the decay, otherwise the run could stop with the LR still above its floor; the fit start refuses that too and names `lr_switch_ramp_steps`, `lr_decay_epochs`, the ceiling and `convergence_stopping.min_epochs` as the settings to change.

**Continuing a cosine checkpoint in an open-ended mode.** A cosine run ends near 0.1x of the peak LR, so another mode
changes the LR at the resume step (the first update after a resume still uses the stored LR; the new level applies
from the second update). That change must be chosen: set `lr_switch_from_cosine: true`, otherwise the resume checks
and the fit start refuse. The LR before and after is printed at the fit start and listed in the resume checks.
`lr_switch_ramp_steps` spreads the change over that many steps, starting from the stored LR. `lr_stable_fraction: 0.1`
continues at the stored LR with no change. A checkpoint of an open-ended run cannot return to the cosine schedule.

## Counterfactual evaluation of masked COCONUT atoms

COCONUT masks an atom by setting its element token to 0; the atom's position, the radius
edges around it, the distances derived from them and its explicit bonds stay visible. A
masked-element accuracy near 1 therefore does not show that the element is inferred from the
molecule: it can be read from bond lengths or from valence. UniMol masked-geometry hiding
(`unimol_masked_geometry_hiding`) does not cover COCONUT; the opt-in training-time counterpart is
`coconut_masked_geometry_hiding` (next section). `make eval-counterfactual-coconut`
measures how much a frozen checkpoint depends on each channel, at evaluation time only (no
training change, nothing is added to any config):

| Condition | Mode | What the encoder and ESA receive for the masked atoms |
|---|---|---|
| (a) normal input | `none` | unchanged |
| (b) geometry hidden | `coconut_geometry_hidden` | position 0 (visible atoms centred on their own centroid), no radius edge, so no distance, RBF or neighbour-count feature; the explicit bonds stay (bond degree, bonded neighbours), and replace the radius edges in ESA |
| (b2) geometry and bonds hidden | `coconut_topology_hidden` | as (b), and the bonds of the masked atoms are dropped: only the mask token and the molecule-global S layers remain |
| (c) context control | `coconut_context_shuffle` | geometry, edges and bonds stay clean; the elements of the visible atoms are permuted within their graph (a masked token stays 0) |

```bash
make eval-counterfactual-coconut CKPT=<checkpoint> SPLIT=test SEED=0 GPU=<one id> \
     OUT_ROOT=<new directory> EVAL_CONFIG=pretraining_config_multidomain_1m_coconut
make eval-counterfactual-coconut ... PLAN=1     # CPU check of every mode, no GPU job
```

The sweep runs the four modes one after another on one GPU, detached. Each mode writes
`<OUT_ROOT>/<mode>/metrics.json` (`OUT_ROOT` must not exist: a real run creates it before the first mode, a `PLAN=1` run only checks it); its `counterfactual.coconut` block holds top-1/top-3
accuracy, cross-entropy, per-element recall and support, and `majority_baseline_top1`, the
accuracy of always answering the most frequent element (carbon). `EVAL_CONFIG` selects the
data split and masking protocol; use it for a checkpoint whose stored config names chunks that
no longer exist and to give two checkpoints identical masks. Graphs with explicit bonds are
required: a multi-atom COCONUT graph without a bond list stops the run with its `mol_id`.

Reading: (b) close to (a) means the masked atom's own geometry is not what the element is read
from; (b) collapsing means the checkpoint depends on that channel; (b2) separates valence from
the rest; (c) high together with (b) low is the signature of a geometry shortcut. A frozen
checkpoint never saw these inputs, so a drop also contains a distribution shift: a value far
below the element-frequency baseline is out-of-distribution, not a measured floor, and only a
model trained with the channel hidden shows what is learnable without it. The modes
corrupt encoder inputs only; the distance-loss values logged in the same run are computed on
corrupted inputs and are not comparable with the clean evaluation.

## Training with the COCONUT masked geometry hidden

`coconut_masked_geometry_hiding: {enabled, bond_drop_max}` (default off) trains with the view that
`coconut_geometry_hidden` builds at evaluation time: a masked COCONUT atom has position 0 (the visible
atoms are centred on their own centroid), no radius edge in the encoder or ESA edge lists, and keeps its
explicit bonds as binary ESA attention edges and as bond degree for the encoder. One function,
`core/coconut_geometry_hiding.py`, serves the training view and the counterfactual tool. Targets, the mask
and the clean `batch.pos` of the distance losses are untouched, and no parameter is added (old checkpoints
load). It requires the MLM task, node attention, invariant 3D features and an enabled COCONUT dataset.

* Level 1 (`bond_drop_max: 0.0`): the geometry hiding above.
* Level 2 (`bond_drop_max: p_max > 0`): in training each COCONUT graph also draws `p ~ U(0, p_max)` and
  drops every explicit bond of a masked atom with probability `p` (a dropped bond leaves both the ESA edges
  and the bond list, so the neighbour's bond degree falls too). The draws come from a seeded generator
  derived from the run's global RNG, so a resumed run continues them. Evaluation never drops bonds: a
  level-2 checkpoint is evaluated at level 1.

A loss or top-1 measured under hiding is not comparable with that of a model that sees the masked
geometry: the hidden task is harder by construction. Compare a hiding run with its matched control only
through an evaluation under one common condition (`--coconut-geometry-hiding on|off` of
`core/evaluate_pretrain.py`, `COCONUT_HIDING=on|off` in `make eval-pretrain`; the default `checkpoint`
uses the trained setting). Changing the key between a saved checkpoint and the requested config refuses a
resume. Configs: `pretraining_config_multidomain_1m_coconut_both_hidden` (four domains, both hidings on),
`pretraining_config_scale_30m_coconut_hidden` (level 1) and
`pretraining_config_scale_30m_coconut_hidden_bonddrop` (level 2, `bond_drop_max: 0.5`).

## Data and resource prerequisites

An enabled domain whose chunk directory has no chunks stops the run with an error
(it is no longer skipped with a warning); disable the domain in the YAML if you did
not prepare it. Every enabled chunk should have a matching metadata sidecar. A missing or unreadable
sidecar makes the default configs fail at start-up (atom-budget batching and
`max_graph_atoms` need it; details in the
[data pipeline](../data/DATA_PIPELINE.md#chunk-conversion-and-metadata)). The
`num_workers` value differs by config (0 for `fast`, `multidomain`, `multidomain_1m` and
`multidomain_1m_unimol_hidden`; 8 for the COCONUT-enabled four-domain configs, including `CONFIG=m`, and the four `*_only`
files, chosen for loader throughput);
chunks are loaded lazily. Lower `max_atoms_per_batch` if the selected GPU cannot hold
the configured graph mix.

Some graphs carry explicit bonds (`bond_edge_index`) and others do not (protein
graphs carry none); the encoder chooses the coordination
source per graph (`has_explicit_bonds`, see the
[model overview](../architecture/MODEL_OVERVIEW.md)), so a graph never mixes the two
sources inside a mixed batch. CPU contract tests cover this. Limitations: the
CUDA-only unit tests are skipped on machines without a GPU, and the effect of the
per-graph source on learning has not been measured by a matched comparison.

Before the first training run in a fresh worktree, run the focused tests
(`make test-unit`), then a short `make train CONFIG=f` run.
