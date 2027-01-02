# ===================================================================
# MIND Training Makefile
# ===================================================================
# Usage:
#   make train GPU=6 CONFIG=m                  # four-domain run, default log
#   make train GPU=6 CONFIG=f                  # fast test
#   make train GPU=6 CONFIG=m LOG=my_run       # custom log name
#   make train GPU=auto CONFIG=f               # auto-pick least used GPU
#   make train GPU=6 CONFIG=m OUTPUT_DIR=<dir> RESUME=1   # continue the newest intact checkpoint of <dir>
#
# CONFIG shortcuts:
#   m  = pretraining_config_multidomain_1m_coconut.yaml   (four domains)
#   f  = pretraining_config_fast.yaml
#   (or pass full filename without .yaml)
#
# Defaults: GPU=auto, CONFIG=m, LOG=train_<config>
# Machine-specific settings (MIND_CONDA_ENV, CONDA_ROOT, MIND_DATA_ROOT, MIND_MODELS_ROOT, MIND_HF_HOME,
# MIND_RESULTS_ROOT) go in an untracked local.mk next to this file, or in $XDG_CONFIG_HOME/mind/local.mk
# (default ~/.config/mind/local.mk) for all checkouts; the first file wins, and environment variables and
# command-line assignments win over both. Write the values with ?=.
# ===================================================================

SHELL := /bin/bash
-include local.mk
-include $(or $(XDG_CONFIG_HOME),$(HOME)/.config)/mind/local.mk
# Conda environment (name or prefix) activated before each command; empty = the calling shell's environment.
MIND_CONDA_ENV ?=
CONDA_ROOT ?= $(shell conda info --base 2>/dev/null)
# Data, baseline weights and results live outside Git. Configs name data paths as ${MIND_DATA_ROOT}/...
MIND_DATA_ROOT ?= $(CURDIR)/datasets
MIND_MODELS_ROOT ?= $(CURDIR)/models
MIND_RESULTS_ROOT ?= $(CURDIR)/results
# Hugging Face home exported to every command; empty = Hugging Face's own default.
MIND_HF_HOME ?=
export MIND_DATA_ROOT MIND_MODELS_ROOT
HF_EXPORTS := $(if $(strip $(MIND_HF_HOME)),HF_HOME="$(MIND_HF_HOME)" HUGGINGFACE_HUB_CACHE="$(MIND_HF_HOME)/hub" TRANSFORMERS_CACHE="$(MIND_HF_HOME)/hub",)
CONDA_RUN := $(if $(strip $(MIND_CONDA_ENV)),source "$(CONDA_ROOT)/etc/profile.d/conda.sh" && conda activate "$(MIND_CONDA_ENV)" && export PATH="$(MIND_CONDA_ENV)/bin:$$PATH" $(HF_EXPORTS) &&,$(if $(HF_EXPORTS),export $(HF_EXPORTS) &&,))

GPU ?= auto
CONFIG ?= m
LOG ?=
EPOCHS ?=
SEED ?=
CKPT ?=
MAX_ATOMS ?=
# Extra core.train_pretrain flags, e.g. TRAIN_ARGS="--lr 0.00025 --checkpoint-epochs 25 75"
TRAIN_ARGS ?=
# W&B run name <YYMMDD>_<exp>_<arm>_<size>_s<seed>_ep<epochs>_<cur|clean> (--wandb-run-name); unset keeps the YAML name and warns.
# Group and tags come from WANDB_RUN_GROUP and WANDB_TAGS in the environment.
RUN_NAME ?=
PYTEST_ARGS ?= tests --ignore=tests/test_multigpu_training.py
# CORPUS=clean skips the graphs listed in the exclusion manifest CORPUS_MANIFEST (a machine-specific path: local.mk or
# the command line; no default) in train, check-epoch-plan, eval-pretrain, eval-counterfactual and eval-counterfactual-coconut.
# CORPUS=current changes nothing. ds-run COUNTERFACTUAL=1 refuses CORPUS=clean (it has no exclusion option).
CORPUS ?= current
CORPUS_MANIFEST ?=
# Optional pin for a clean control: the SHA-256 of the audited manifest. The run then refuses any other manifest and
# any manifest that records no downstream reference scope equal to the current downstream tasks.
CORPUS_MANIFEST_SHA256 ?=
CORPUS_TARGETS := train check-epoch-plan eval-pretrain eval-counterfactual eval-counterfactual-coconut
CORPUS_UNSUPPORTED := scale-run scale-pilot bench-steps seen-counts
CORPUS_ARGS :=
empty :=
space := $(empty) $(empty)
ifneq ($(filter $(CORPUS_TARGETS) $(CORPUS_UNSUPPORTED),$(MAKECMDGOALS)),)
  ifeq ($(CORPUS),clean)
    ifeq ($(strip $(CORPUS_MANIFEST)),)
      $(error CORPUS=clean needs CORPUS_MANIFEST=<manifest json>)
    endif
    ifeq ($(shell test -f "$(CORPUS_MANIFEST)" && echo yes),)
      $(error CORPUS_MANIFEST is not a file: $(CORPUS_MANIFEST))
    endif
    ifneq ($(filter $(CORPUS_UNSUPPORTED),$(MAKECMDGOALS)),)
      $(error CORPUS=clean is not supported by $(filter $(CORPUS_UNSUPPORTED),$(MAKECMDGOALS)))
    endif
    CORPUS_ARGS := $(space)--corpus-exclusions "$(CORPUS_MANIFEST)"
    ifneq ($(strip $(CORPUS_MANIFEST_SHA256)),)
      CORPUS_ARGS += --corpus-exclusions-sha256 "$(strip $(CORPUS_MANIFEST_SHA256))"
    endif
  else ifneq ($(CORPUS),current)
    $(error CORPUS must be current or clean, not "$(CORPUS)")
  endif
  ifneq ($(CORPUS),clean)
    ifneq ($(strip $(CORPUS_MANIFEST_SHA256)),)
      $(error CORPUS_MANIFEST_SHA256 needs CORPUS=clean)
    endif
  endif
endif
# ds-run COUNTERFACTUAL=1 also runs the pretraining evaluator, which reads the pretraining corpus, but ds-run has no
# exclusion option: CORPUS=clean there is refused before anything starts. Plain ds-run (downstream data only) ignores CORPUS.
ifneq ($(filter ds-run,$(MAKECMDGOALS)),)
  ifeq ($(CORPUS)|$(COUNTERFACTUAL),clean|1)
    $(error CORPUS=clean is not supported by ds-run COUNTERFACTUAL=1: the counterfactual sweep would read the unfiltered corpus; use eval-counterfactual with CORPUS=clean)
  endif
endif

ifneq ($(strip $(EPOCHS)),)
  TRAIN_EPOCH_ARGS := --max-epochs $(EPOCHS)
endif
ifneq ($(strip $(EPOCHS)),)
  VERIFY_EPOCH_ARGS := --epochs $(EPOCHS)
endif
ifneq ($(strip $(SEED)),)
  TRAIN_SEED_ARGS := --seed $(SEED)
endif
ifneq ($(strip $(RUN_NAME)),)
  TRAIN_RUN_NAME_ARGS := --wandb-run-name "$(strip $(RUN_NAME))"
endif
ifneq ($(strip $(CKPT)),)
  TRAIN_CKPT_ARGS := --ckpt-path "$(CKPT)"
endif
ifneq ($(strip $(MAX_ATOMS)),)
  TRAIN_MAX_ATOMS_ARGS := --max-atoms-per-batch $(MAX_ATOMS)
endif
# core/launch_guard.py: RESUME=1 continues the newest intact epoch-boundary checkpoint of OUTPUT_DIR (an error when there is none;
# not together with CKPT); CKPT inside OUTPUT_DIR also continues that run. ALLOW_EXISTING_OUTPUT=1 starts from scratch into a
# directory that holds checkpoints (new ones can mix with the old).
ifeq ($(strip $(RESUME)),1)
  TRAIN_RESUME_ARGS := --resume-latest
endif
TRAIN_RESUME_TEXT = $(if $(strip $(TRAIN_RESUME_ARGS)),newest intact checkpoint of OUTPUT_DIR,$(if $(strip $(CKPT)),$(CKPT),no))
ifeq ($(strip $(ALLOW_EXISTING_OUTPUT)),1)
  TRAIN_EXISTING_ARGS := --allow-existing-output
endif

# Map single-letter shortcuts to full config names
ifeq ($(CONFIG),m)
  CONFIG_FILE := core/pretraining_config_multidomain_1m_coconut.yaml
  CONFIG_TAG := multidomain_1m_coconut
  CONFIG_IS_FAST := 0
else ifeq ($(CONFIG),f)
  CONFIG_FILE := core/pretraining_config_fast.yaml
  CONFIG_TAG := fast
  CONFIG_IS_FAST := 1
else
  CONFIG_FILE := core/$(CONFIG).yaml
  CONFIG_TAG := $(CONFIG)
  CONFIG_IS_FAST := 0
endif

# Log directory: logs/<MonthYear>/
LOG_MONTH_DIR := logs/$(shell date +%B%Y)

# Log filename: <name><datetime>.log or <name>fast<datetime>.log
_LOG_DATETIME := $(shell date +%Y%m%d_%H%M%S)
ifeq ($(LOG),)
  _LOG_BASE := $(CONFIG_TAG)
else
  _LOG_BASE := $(LOG)
endif
ifeq ($(CONFIG_IS_FAST),1)
  LOG_FILE := $(LOG_MONTH_DIR)/$(_LOG_BASE)fast_$(_LOG_DATETIME).log
else
  LOG_FILE := $(LOG_MONTH_DIR)/$(_LOG_BASE)_$(_LOG_DATETIME).log
endif

# The directory name carries the second-resolution timestamp, so concurrent launches need distinct LOG names. An explicit
# OUTPUT_DIR is guarded (core/launch_guard.py): a live writer or existing checkpoints refuse the launch (RESUME=1 continues, ALLOW_EXISTING_OUTPUT=1 overrides).
# Single-domain configs (pretraining_config_<domain>_only) write under outputs/<domain>_only/.
RUN_GROUP := $(if $(filter pretraining_config_%_only,$(CONFIG)),$(patsubst pretraining_config_%,%,$(CONFIG))/,)
OUTPUT_DIR ?= outputs/$(RUN_GROUP)$(_LOG_BASE)_$(_LOG_DATETIME)

MIN_VRAM_MB ?= 15000

# Resolve GPU: if "auto", pick GPU with most free memory (must have >= MIN_VRAM_MB free)
RESOLVED_GPU = $(shell if [ "$(GPU)" = "auto" ]; then \
	best=$$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | \
		awk -F', ' '$$2 >= $(MIN_VRAM_MB) {print $$1, $$2}' | sort -k2 -rn | head -1 | cut -d' ' -f1); \
	if [ -z "$$best" ]; then echo "NONE"; else echo "$$best"; fi; \
	else echo "$(GPU)"; fi)

# PLAN=1 on any target that launches work, writes data or records, or signals a process: print what it would do and
# exit 0 without starting, creating, writing or killing anything (read-only checks still run, a bad argument still fails).
# The exception is `make stop PLAN=1`: it signals nothing and exits non-zero (make reports 2) when no training matches.
# PLAN_ON is non-empty under PLAN=1. PLAN_SH quotes a command for printf; PLAN_ECHO prints a line in plan mode only;
# RUN_OR_PLAN runs $(1) or, in plan mode, prints it; MKLOG makes the log directory outside plan mode.
PLAN_ON := $(filter 1,$(PLAN))
PLAN_SH = $(subst ','\'',$(1))
PLAN_ECHO = $(if $(PLAN_ON),@printf '%s\n' '$(call PLAN_SH,$(1))',)
RUN_OR_PLAN = $(if $(PLAN_ON),@printf '%s\n' 'PLAN=1 $@: would run: $(call PLAN_SH,$(1))',$(1))
MKLOG = $(if $(PLAN_ON),,@mkdir -p $(LOG_MONTH_DIR))
# Detached launch (DS_DETACH below): $(1) = log, $(2) = command; plan mode prints both. Plan-only read-only lines: the
# entries already under a destination prefix $(1), and the size of the inputs $(1).
DS_LAUNCH = $(if $(PLAN_ON),@printf '%s\n' 'PLAN=1 $@: log $(1)' 'would run: $(call PLAN_SH,$(2))',$(call DS_DETACH,$(1),$(2)))
PLAN_DEST = $(if $(PLAN_ON),@printf 'PLAN=1 %s: %s existing entries under %s_*\n' "$@" "$$(ls -d "$(1)"_* 2>/dev/null | wc -l)" "$(1)",)
PLAN_SIZE = $(if $(PLAN_ON),@du -shL $(1) 2>/dev/null | sed 's|^|PLAN=1 $@: input size |',)

# ===================================================================
# Data Processing
# ===================================================================
# Raw protein/RNA structures -> edge-free fixed-slot chunks
# (data_loading/build_edge_free_chunks.py). No defaults and no overwrite: the
# destination must be new and every argument is explicit. Runs detached.
#   make build-edge-free DOMAIN=protein MANIFEST=<csv> RAW_DIR=<dir> \
#        DEST_PREFIX=<new prefix> CHUNK_SIZE=4000 WORKERS=32
#   Optional: SPLIT_GROUP=pdb-entry (RNA), BUILD_ARGS="--no-split --chunks 0"
#
# Raw COCONUT 3D SDF (or a zip that contains it) -> recorded, resumable stored-edge chunks
# (data_loading/build_coconut.py): filters with per-reason counts, molecule-level
# train/val/test, failures with ids, manifest, final completeness check. DEST_PREFIX must be
# new (an interrupted run with identical settings resumes). Check later with
# python -m data_loading.build_coconut --verify-only --dest-prefix <prefix>
# Runs detached; the log is <LOG_MONTH_DIR>/build_coconut_<date>_<time>.log.
#   make build-coconut INPUT=<coconut.sdf|coconut.zip> DEST_PREFIX=<new prefix> WORKERS=32
#   Optional: BUILD_ARGS="--chunk-size 5000 --max-records 20000"
#
# Raw Uni-Mol LMDB shards -> recorded chunks (data_loading/build_unimol.py); detached, no overwrite.
#   make build-unimol INPUT="<train.lmdb> [<valid.lmdb>]" DEST_PREFIX=<new prefix> WORKERS=32
#   Optional: BUILD_ARGS="--chunk-size 20000 --max-records 20000"
# First N samples of existing chunks vs. rebuilt from the shards (detached):
#   make compare-unimol INPUT=<lmdb ...> CHUNKS=<chunk dir ...> NUM=100 REPORT=<new json>
# ===================================================================

WORKERS ?= 32
SPLIT_GROUP ?= id

.PHONY: train bench-steps test-unit env-check stop status logs help build-edge-free rna-prepare build-coconut build-unimol compare-unimol check-epoch-plan verify-data seen-counts eval-pretrain eval-counterfactual eval-counterfactual-coconut pilot-summary scale-eta \
	scale-run scale-status scale-stop scale-pilot scale-pilot-pick

PLAN_EPOCHS ?= 5

test-unit:
	$(CONDA_RUN) python -m pytest -q $(PYTEST_ARGS)

# Compare the active environment with environment/lock.txt (CPU, read-only); ENV_CHECK_ARGS="--warn|--import-check".
env-check:
	$(CONDA_RUN) CUDA_VISIBLE_DEVICES="" python tools/env_check.py $(ENV_CHECK_ARGS)

# Natural batch plan of the first PLAN_EPOCHS epochs from chunk metadata (CPU, reads only);
# fails when a fixed epoch_num_batches would be exceeded. Run it before a long run.
# The full output goes to logs/<MonthYear>/check_epoch_plan_*.log; the terminal gets the
# PLAN_SUMMARY line and the log path (plus the log tail on failure).
check-epoch-plan:
	@mkdir -p $(LOG_MONTH_DIR); \
	plan_log=$(LOG_MONTH_DIR)/check_epoch_plan_$(CONFIG_TAG)_$(_LOG_DATETIME).log; \
	$(CONDA_RUN) CUDA_VISIBLE_DEVICES="" WANDB_MODE=disabled nice -n 19 python -m core.check_epoch_plan \
		--config-yaml-path $(CONFIG_FILE) --epochs $(PLAN_EPOCHS) $(TRAIN_SEED_ARGS)$(CORPUS_ARGS) > $$plan_log 2>&1; \
	rc=$$?; \
	grep -E '^PLAN_SUMMARY: ' $$plan_log; \
	if [ $$rc -ne 0 ]; then tail -n 20 $$plan_log >&2; fi; \
	echo "log: $$plan_log"; \
	exit $$rc

# Check the config's training data against an expected inventory (CPU, metadata only, read-only):
# EXPECTED=<yaml>, or WRITE_EXPECTED=<new yaml> to record this machine's inventory; REPORT=<new json>;
# VERIFY_ARGS="--hash --check-payload --workers N" (hashing reads every chunk file: run it detached).
verify-data:
	@test -n "$(EXPECTED)" -o -n "$(WRITE_EXPECTED)" || { echo "ERROR: set EXPECTED=<yaml> (or WRITE_EXPECTED=<new yaml>)"; exit 1; }
	@mkdir -p $(LOG_MONTH_DIR); \
	verify_log=$(LOG_MONTH_DIR)/verify_data_$(CONFIG_TAG)_$(_LOG_DATETIME).log; \
	$(CONDA_RUN) CUDA_VISIBLE_DEVICES="" WANDB_MODE=disabled nice -n 19 python -m data_loading.verify_data \
		--config-yaml-path $(CONFIG_FILE) $(if $(EXPECTED),--expected "$(EXPECTED)") \
		$(if $(WRITE_EXPECTED),--write-expected "$(WRITE_EXPECTED)") $(if $(REPORT),--report "$(REPORT)") \
		$(TRAIN_SEED_ARGS) $(VERIFY_EPOCH_ARGS) $(VERIFY_ARGS) > $$verify_log 2>&1; \
	rc=$$?; \
	grep -E '^(FINDING|VERIFY_SUMMARY)' $$verify_log; \
	if [ $$rc -ne 0 ]; then grep -E '^FAIL' $$verify_log >&2; fi; \
	echo "log: $$verify_log"; \
	exit $$rc

# Planned visits per dataset and per example over a config's train epochs (CPU, metadata only, detached):
# OUT=<new dir> (required); CONFIG, SEED, EPOCHS as for train; SEEN_ARGS="--every 10 --mol-ids". Summary: <OUT>/summary.json.
seen-counts:
	@test -n "$(OUT)" || { echo "ERROR: set OUT=<new dir>"; exit 1; }
	$(if $(PLAN_ON),@test -z "$$(ls -A "$(OUT)" 2>/dev/null)" || { echo "ERROR: OUT is not empty: $(OUT) (use a new directory)"; exit 1; },)
	$(MKLOG)
	@$(call DS_LAUNCH,$(LOG_MONTH_DIR)/seen_counts_$(CONFIG_TAG)_$(_LOG_DATETIME).log,$(CONDA_RUN) CUDA_VISIBLE_DEVICES="" WANDB_MODE=disabled nice -n 10 python -u -m core.seen_counts --config-yaml-path $(CONFIG_FILE) $(TRAIN_SEED_ARGS) $(TRAIN_EPOCH_ARGS) --out-dir "$(OUT)" $(SEEN_ARGS))

# The worker command of train (the redirect to the log follows in the recipe); PLAN=1 prints it instead of starting it.
define TRAIN_WORKER
CUDA_VISIBLE_DEVICES=$(RESOLVED_GPU) nohup python -m core.train_pretrain \
	--config-yaml-path $(CONFIG_FILE) \
	$(TRAIN_EXISTING_ARGS) $(TRAIN_RESUME_ARGS) \
	$(TRAIN_EPOCH_ARGS) \
	$(TRAIN_SEED_ARGS) \
	$(TRAIN_CKPT_ARGS) \
	$(TRAIN_MAX_ATOMS_ARGS) \
	$(TRAIN_RUN_NAME_ARGS) \
	$(TRAIN_ARGS)$(CORPUS_ARGS) \
	--output-dir "$(OUTPUT_DIR)"
endef
TRAIN_CMD = $(CONDA_RUN) $(TRAIN_WORKER)

train:
	@if [ "$(RESOLVED_GPU)" = "NONE" ]; then \
		echo "ERROR: No GPU with >= $(MIN_VRAM_MB) MB free VRAM found."; \
		echo "Available GPUs:"; \
		nvidia-smi --query-gpu=index,memory.free,memory.total --format=csv,noheader 2>/dev/null; \
		echo ""; \
		echo "Use GPU=<number> to force a specific GPU, or wait for one to free up."; \
		exit 1; \
	fi
	@echo "=== MIND Training ==="
	@echo "  GPU:    $(RESOLVED_GPU) $(if $(filter auto,$(GPU)),(auto-selected))"
	@echo "  Config: $(CONFIG_FILE)"
	@echo "  Epochs: $(if $(strip $(EPOCHS)),$(EPOCHS),config default)"
	@echo "  Seed:   $(if $(strip $(SEED)),$(SEED),config default)"
	@echo "  Resume: $(TRAIN_RESUME_TEXT)"
	@echo "  Atoms:  $(if $(strip $(MAX_ATOMS)),$(MAX_ATOMS),config default)"
	@echo "  Log:    $(LOG_FILE)"
	@echo "  Output: $(OUTPUT_DIR)"
	@echo "====================="
	$(MKLOG)
	@case "$(strip $(RESUME))" in ""|0|no|1) ;; *) echo "ERROR: make train takes RESUME=1 only (got '$(RESUME)')"; exit 1;; esac
	@test -z "$(TRAIN_RESUME_ARGS)" -o -z "$(strip $(CKPT)$(TRAIN_EXISTING_ARGS))" || { echo "ERROR: RESUME=1 replaces CKPT and ALLOW_EXISTING_OUTPUT; give only one"; exit 1; }
	@$(CONDA_RUN) CUDA_VISIBLE_DEVICES="" python -I core/launch_guard.py check --output-dir "$(OUTPUT_DIR)" \
		$(if $(strip $(CKPT)),--ckpt-path "$(CKPT)",) $(if $(TRAIN_EXISTING_ARGS),--allow-existing,) $(if $(TRAIN_RESUME_ARGS),--resume,)$(if $(PLAN_ON), --read-only,)
ifeq ($(PLAN_ON),)
	$(CONDA_RUN) { $(TRAIN_WORKER) \
		> $(LOG_FILE) 2>&1 & } && echo "PID: $$!"
	@echo "Follow: tail -f $(LOG_FILE)"
else
	@test -f "$(CONFIG_FILE)" || { echo "ERROR: config file not found: $(CONFIG_FILE)"; exit 1; }
	@printf '%s\n' 'PLAN=1 train: nothing is started; run name: $(call PLAN_SH,$(or $(strip $(RUN_NAME)),YAML default))' 'would run: $(call PLAN_SH,$(TRAIN_CMD)) > $(LOG_FILE) 2>&1 &'
	@out=$$($(CONDA_RUN) CUDA_VISIBLE_DEVICES="" WANDB_MODE=disabled nice -n 19 python -m core.check_epoch_plan \
		--config-yaml-path $(CONFIG_FILE) --epochs $(PLAN_EPOCHS) $(TRAIN_SEED_ARGS)$(CORPUS_ARGS) 2>&1); rc=$$?; \
	printf '%s\n' "$$out" | grep -E '^PLAN_SUMMARY: '; if [ $$rc -ne 0 ]; then printf '%s\n' "$$out" | tail -n 20 >&2; fi; exit $$rc
endif

# Step-time and memory benchmark of a config on one GPU (detached); REPORT and OUT must be new paths.
#   make bench-steps GPU=<id> CONFIG=pretraining_config_scale_30m [STEPS=100] REPORT=<new json> OUT=<new dir>
BENCH_CMD = $(CONDA_RUN) CUDA_VISIBLE_DEVICES=$(GPU) setsid nohup python -u -m core.benchmark_pretraining_steps \
	--config $(CONFIG_FILE) --steps $(or $(strip $(STEPS)),100) --output-dir "$(OUT)" --report "$(REPORT)" \
	> $(LOG_MONTH_DIR)/bench_steps_$(_LOG_DATETIME).log 2>&1 < /dev/null &

bench-steps:
	@test -n "$(GPU)" -a -n "$(REPORT)" -a -n "$(OUT)" || { echo "ERROR: set GPU, REPORT and OUT (new paths)"; exit 1; }
	$(if $(PLAN_ON),@test -f "$(CONFIG_FILE)" -a ! -e "$(REPORT)" -a ! -e "$(OUT)" || { echo "ERROR: CONFIG_FILE must exist and REPORT and OUT must be new paths"; exit 1; },)
	$(MKLOG)
	$(call RUN_OR_PLAN,$(BENCH_CMD))

# Table of finished or running pretraining runs from their CSV metrics (CPU, read-only): RUNS="<output dir> ...".
pilot-summary:
	@test -n "$(strip $(RUNS))" || { echo "ERROR: set RUNS=\"<output dir> <output dir>\""; exit 1; }
	$(CONDA_RUN) CUDA_VISIBLE_DEVICES="" python -m core.scale_pilot_summary $(foreach run,$(RUNS),--run "$(run)")

# Hours and days per run and for the two-seed series from a bench-steps report (CPU, read-only).
scale-eta:
	@test -n "$(REPORT)" || { echo "ERROR: set REPORT=<bench-steps json>"; exit 1; }
	$(CONDA_RUN) CUDA_VISIBLE_DEVICES="" python -m core.scale_eta --report "$(REPORT)" \
		--epochs $(or $(strip $(EPOCHS)),100) --gpus $(or $(strip $(GPUS)),2)

# Scaling runs (core/scaling.py, Docs/training/SCALING_RUNS.md): preflight, then a detached driver that runs
# train -> snapshot -> eval for one run; one GPU per training run. PLAN=1 prints stages and commands, writes nothing.
#   make scale-run SIZE=30m SEED=42 LR=<lr> EPOCHS=100 TRAIN_GPU=<id> EVAL_GPUS=<ids> [MILESTONES="25 50 75"]
#        [EVAL_SNAPSHOTS=final|all|<epochs>] [EVAL_SEEDS=0,1,2] [EVAL_RI_FINETUNE_TASKS=none|<tasks>|all]
#        [EVAL_TASKS=all] [HEADS=linear,mlp,finetune] [RUN=<id>] [RUN_NAME=<W&B run name>]
#        [STAGES=train,snapshot,eval] [EXPECTED=<yaml>]
#        [BENCH=<bench-steps json>] [ALLOW_DIRTY=1] [ALLOW_CODE_CHANGE=1] [PLAN=1] [CKPT=<full checkpoint>] [FORCE=1] [RESUME=auto|no]
#        [RESUME_EVERY=5] [RESUME_KEEP=2] [KEEP_FREE=1 (advisory: warns, never refuses)] [RI_FINETUNE_TASKS=<tasks the random-init control fine-tunes>|all]
#   make scale-status RUN=<id> [BENCH=<json>] [INTERVAL=<s>]   make scale-stop RUN=<id>
#   make scale-pilot SIZE=30m LRS="<lr> <lr> <lr>" GPUS="<id> <id> <id>" EPOCHS=10 SEED=42 [PLAN=1]
#   make scale-pilot-pick SIZE=30m [SEED=42]
# GPU reservations live under <outputs root>/scaling/gpu_locks unless MIND_GPU_LOCK_DIR names a shared directory.
MIND_GPU_LOCK_DIR ?=
# Parameters left out stay unset: a new run uses the defaults, an existing run its recorded values.
SCALE_HEADS = $(if $(filter file undefined,$(origin HEADS)),,--heads $(HEADS))
SCALE_COMMON = --log-dir $(LOG_MONTH_DIR) $(if $(strip $(OUTPUTS_ROOT)),--outputs-root "$(OUTPUTS_ROOT)",) \
	$(if $(strip $(MIND_GPU_LOCK_DIR)),--lock-dir "$(MIND_GPU_LOCK_DIR)",)
SCALE_LAUNCH_ARGS = $(if $(strip $(EXPECTED)),--expected "$(EXPECTED)",) $(if $(strip $(BENCH)),--bench "$(BENCH)",) \
	$(if $(filter 1,$(ALLOW_DIRTY)),--allow-dirty,) $(if $(filter 1,$(ALLOW_CODE_CHANGE)),--allow-code-change,) \
	$(if $(filter 1,$(PLAN)),--plan,) \
	$(if $(strip $(KEEP_FREE)),--keep-free $(KEEP_FREE),)
# CKPT continues training from a full checkpoint (EPOCHS = total target); RESUME=auto continues an interrupted run.
SCALE_RESUME_ARGS = $(if $(strip $(CKPT)),--ckpt "$(CKPT)",) $(if $(filter 1,$(FORCE)),--force,) \
	$(if $(strip $(RESUME)),--resume $(RESUME),) $(if $(strip $(RESUME_EVERY)),--resume-every $(RESUME_EVERY),) \
	$(if $(strip $(RESUME_KEEP)),--resume-keep $(RESUME_KEEP),)
SCALE_CMD = $(CONDA_RUN) $(LEDGER_ENV) python -m core.scaling

scale-run:
	@test -n "$(SIZE)" -a -n "$(SEED)" -a -n "$(LR)" -a -n "$(EPOCHS)" || { echo "ERROR: set SIZE, SEED, LR and EPOCHS"; exit 1; }
	$(SCALE_CMD) run --size $(SIZE) --seed $(SEED) --lr $(LR) --epochs $(EPOCHS) \
		$(if $(strip $(TRAIN_GPU)),--train-gpu $(TRAIN_GPU),) $(if $(strip $(EVAL_GPUS)),--eval-gpus $(EVAL_GPUS),) \
		$(if $(strip $(MILESTONES)),--milestones "$(MILESTONES)",) $(if $(strip $(EVAL_TASKS)),--eval-tasks "$(EVAL_TASKS)",) \
		$(SCALE_HEADS) $(if $(strip $(EVAL_SNAPSHOTS)),--eval-snapshots "$(EVAL_SNAPSHOTS)",) \
		$(if $(strip $(EVAL_SEEDS)),--eval-seeds "$(EVAL_SEEDS)",) \
		$(if $(strip $(EVAL_RI_FINETUNE_TASKS)),--eval-ri-finetune-tasks "$(EVAL_RI_FINETUNE_TASKS)",) \
		$(if $(strip $(RUN)),--run "$(RUN)",) $(if $(strip $(RUN_NAME)),--wandb-run-name "$(strip $(RUN_NAME))",) \
		$(if $(strip $(STAGES)),--stages $(STAGES),) \
		$(if $(strip $(RI_FINETUNE_TASKS)),--ri-finetune-tasks "$(RI_FINETUNE_TASKS)",) $(SCALE_RESUME_ARGS) $(SCALE_LAUNCH_ARGS) $(SCALE_COMMON)

# Liveness is verified on the host (process identity, GPU PID, log progress over two observations).
scale-status:
	@test -n "$(RUN)" || { echo "ERROR: set RUN=<run id>"; exit 1; }
	$(SCALE_CMD) status --run "$(RUN)" $(if $(strip $(BENCH)),--bench "$(BENCH)",) \
		$(if $(strip $(INTERVAL)),--interval $(INTERVAL),) $(SCALE_COMMON)

# Re-verifies the recorded process groups right before every signal; refuses stale or ambiguous records.
scale-stop:
	@test -n "$(RUN)" || { echo "ERROR: set RUN=<run id>"; exit 1; }
	$(SCALE_CMD) stop --run "$(RUN)" $(SCALE_COMMON)$(if $(PLAN_ON), --plan,)

scale-pilot:
	@test -n "$(SIZE)" -a -n "$(SEED)" -a -n "$(EPOCHS)" -a -n "$(strip $(LRS))" -a -n "$(strip $(GPUS))" || \
		{ echo "ERROR: set SIZE, SEED, EPOCHS, LRS and GPUS (one GPU per learning rate)"; exit 1; }
	$(SCALE_CMD) pilot --size $(SIZE) --seed $(SEED) --epochs $(EPOCHS) --lrs $(LRS) --gpus $(GPUS) \
		$(SCALE_LAUNCH_ARGS) $(SCALE_COMMON)

# Ranks finished pilot runs (core.scale_pilot_summary) and prints CHOSEN_LR; starts nothing.
scale-pilot-pick:
	@test -n "$(SIZE)" || { echo "ERROR: set SIZE"; exit 1; }
	$(SCALE_CMD) pilot-pick --size $(SIZE) $(if $(strip $(SEED)),--seed $(SEED),) $(SCALE_COMMON)

# SIGTERM to this user's core.train_pretrain processes whose CUDA_VISIBLE_DEVICES equals GPU; fails when none matches or one
# is still alive after the wait. PLAN=1 only lists them.
stop:
	@$(CONDA_RUN) CUDA_VISIBLE_DEVICES="" python -I core/launch_guard.py stop --gpu "$(GPU)" $(if $(filter 1,$(PLAN)),--plan,)

status:
	@echo "=== MIND Training (all users) ==="
	@ps -eo user:12,pid,etime,args | grep '[t]rain_pretrain\|core[./]train' | grep -v grep || echo "  (no MIND training running)"
	@echo ""
	@echo "=== MIND Downstream / Evaluation (all users) ==="
	@out=$$(ps -eo user:12,pid,etime,args | grep '[d]ownstream\.\(embed\|probe\|finetune\|report\)\|[c]ore\.evaluate_pretrain' | \
		sed -E 's/--threads [0-9]+ //' | cut -c1-150); \
		[ -n "$$out" ] && echo "$$out" || echo "  (none)"
	@echo ""
	@echo "=== MIND Data Processing (all users) ==="
	@ps -eo user:12,pid,args | grep '[c]ache_to_pyg\|create_chunk' | grep -v grep | \
		awk '{print $$1}' | sort | uniq -c | \
		awk '{printf "  %s: %d worker processes\n", $$2, $$1}' || echo "  (none)"
	@echo ""
	@echo "=== GPU Usage ==="
	@nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || true
	@echo ""
	@echo "=== GPU Processes ==="
	@nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_gpu_memory --format=csv,noheader 2>/dev/null | \
		while IFS=, read bus pid mem; do \
		bus=$$(echo $$bus | tr -d ' '); pid=$$(echo $$pid | tr -d ' '); \
		usr=$$(ps -o user= -p $$pid 2>/dev/null | tr -d ' '); \
		gpuidx=$$(nvidia-smi --query-gpu=index,gpu_bus_id --format=csv,noheader 2>/dev/null | \
			grep -F "$$bus" | head -1 | cut -d, -f1 | tr -d ' '); \
		printf "  GPU %-2s | %-14s | PID %-8s |%s\n" "$${gpuidx:-?}" "$${usr:-?}" "$$pid" "$$mem"; \
	done 2>/dev/null || true

BUILD_EF_CMD = $(CONDA_RUN) setsid nohup python -u -m data_loading.build_edge_free_chunks \
	--domain $(DOMAIN) --manifest "$(MANIFEST)" --raw-dir "$(RAW_DIR)" \
	--dest-prefix "$(DEST_PREFIX)" --chunk-size $(CHUNK_SIZE) --workers $(WORKERS) \
	--split-group $(SPLIT_GROUP) $(BUILD_ARGS) \
	> $(LOG_MONTH_DIR)/build_$(DOMAIN)_$(_LOG_DATETIME).log 2>&1 < /dev/null &

build-edge-free:
	@test -n "$(DOMAIN)" -a -n "$(MANIFEST)" -a -n "$(RAW_DIR)" -a -n "$(DEST_PREFIX)" -a -n "$(CHUNK_SIZE)" || { \
		echo "ERROR: set DOMAIN (protein|rna), MANIFEST, RAW_DIR, DEST_PREFIX and CHUNK_SIZE"; exit 1; }
	@echo "=== MIND edge-free chunk build ==="
	@echo "  Domain: $(DOMAIN)   Manifest: $(MANIFEST)"
	@echo "  Raw:    $(RAW_DIR)"
	@echo "  Dest:   $(DEST_PREFIX)_*   Chunk size: $(CHUNK_SIZE)   Workers: $(WORKERS)"
	@echo "  Log:    $(LOG_MONTH_DIR)/build_$(DOMAIN)_$(_LOG_DATETIME).log"
	$(if $(PLAN_ON),@test -f "$(MANIFEST)" -a -d "$(RAW_DIR)" || { echo "ERROR: MANIFEST must be a file and RAW_DIR a directory"; exit 1; },)
	$(if $(PLAN_ON),@printf 'PLAN=1 %s: manifest rows %s\n' "$@" "$$(wc -l < "$(MANIFEST)")",)
	$(call PLAN_DEST,$(DEST_PREFIX))
	$(MKLOG)
	$(call RUN_OR_PLAN,$(BUILD_EF_CMD))
	$(if $(PLAN_ON),,@echo "Follow: tail -f $(LOG_MONTH_DIR)/build_$(DOMAIN)_$(_LOG_DATETIME).log")

# RNA3DB release -> <DEST>/raw_structures + manifest_rna.csv (download, extract, manifest; CPU, detached).
# DEST must be new; RESUME=1 continues an interrupted run of the same RELEASE and re-verifies a finished one
# (exit 0, nothing overwritten; a manifest that does not match the inputs fails). The log ends with EXIT_CODE.
#   make rna-prepare RELEASE=2025-10 DEST=<new dir> [WORKERS=24] [RESUME=1]
# Then chunk it (not chained):
#   make build-edge-free DOMAIN=rna MANIFEST=<DEST>/manifest_rna.csv RAW_DIR=<DEST>/raw_structures \
#        DEST_PREFIX=<new prefix> CHUNK_SIZE=200 SPLIT_GROUP=pdb-entry WORKERS=24
RNA_PREPARE_CMD = $(CONDA_RUN) python -u data/rna/download_rna3db.py --release $(RELEASE) --out-dir "$(DEST)" $(if $(filter 1,$(RESUME)),--resume,) && python -u data/rna/create_rna_manifest.py --prepared-dir "$(DEST)" --workers $(WORKERS) $(if $(filter 1,$(RESUME)),--verify-existing,)
rna-prepare:
	@test -n "$(RELEASE)" -a -n "$(DEST)" || { echo "ERROR: set RELEASE (2024-01|2024-04|2024-12|2025-10|2026-01) and DEST (new directory)"; exit 1; }
	@test "$(RESUME)" = 1 -o ! -e "$(DEST)" || { echo "ERROR: $(DEST) exists; use a new DEST, or RESUME=1 to continue an earlier run"; exit 1; }
	$(MKLOG)
	$(call DS_LAUNCH,$(LOG_MONTH_DIR)/rna_prepare_$(_LOG_DATETIME).log,$(RNA_PREPARE_CMD))

BUILD_COCONUT_CMD = $(CONDA_RUN) setsid nohup python -u -m data_loading.build_coconut \
	--input "$(INPUT)" --dest-prefix "$(DEST_PREFIX)" --workers $(WORKERS) $(BUILD_ARGS) \
	> $(LOG_MONTH_DIR)/build_coconut_$(_LOG_DATETIME).log 2>&1 < /dev/null &

build-coconut:
	@test -n "$(INPUT)" -a -n "$(DEST_PREFIX)" || { echo "ERROR: set INPUT (SDF or zip) and DEST_PREFIX"; exit 1; }
	$(if $(PLAN_ON),@test -f "$(INPUT)" || { echo "ERROR: INPUT is not a file: $(INPUT)"; exit 1; },)
	$(call PLAN_SIZE,"$(INPUT)")
	$(call PLAN_DEST,$(DEST_PREFIX))
	$(MKLOG)
	$(call RUN_OR_PLAN,$(BUILD_COCONUT_CMD))

BUILD_UNIMOL_CMD = $(CONDA_RUN) setsid nohup python -u -m data_loading.build_unimol \
	--input $(INPUT) --dest-prefix "$(DEST_PREFIX)" --workers $(WORKERS) $(BUILD_ARGS) \
	> $(LOG_MONTH_DIR)/build_unimol_$(_LOG_DATETIME).log 2>&1 < /dev/null &

build-unimol:
	@test -n "$(INPUT)" -a -n "$(DEST_PREFIX)" || { echo "ERROR: set INPUT (LMDB shards) and DEST_PREFIX"; exit 1; }
	$(if $(PLAN_ON),@for f in $(INPUT); do test -e "$$f" || { echo "ERROR: INPUT does not exist: $$f"; exit 1; }; done,)
	$(call PLAN_SIZE,$(INPUT))
	$(call PLAN_DEST,$(DEST_PREFIX))
	$(MKLOG)
	$(call RUN_OR_PLAN,$(BUILD_UNIMOL_CMD))

NUM ?= 100
COMPARE_UNIMOL_CMD = $(CONDA_RUN) setsid nohup python -u -m data_loading.compare_unimol_chunks \
	--input $(INPUT) --chunk-dir $(CHUNKS) --num-molecules $(NUM) --report "$(REPORT)" \
	> $(LOG_MONTH_DIR)/compare_unimol_$(_LOG_DATETIME).log 2>&1 < /dev/null &

compare-unimol:
	@test -n "$(INPUT)" -a -n "$(CHUNKS)" -a -n "$(REPORT)" || { echo "ERROR: set INPUT, CHUNKS and REPORT (new json)"; exit 1; }
	$(if $(PLAN_ON),@for f in $(INPUT) $(CHUNKS); do test -e "$$f" || { echo "ERROR: path does not exist: $$f"; exit 1; }; done; test ! -e "$(REPORT)" || { echo "ERROR: REPORT exists: $(REPORT) (use a new file)"; exit 1; },)
	$(MKLOG)
	$(call RUN_OR_PLAN,$(COMPARE_UNIMOL_CMD))

# Offline evaluation of a frozen checkpoint (GPU workload, user-started). Masks and the batch
# plan depend only on the data selection, split and seed, so checkpoints evaluated with the same
# EVAL_CONFIG see identical masks. OUT must be a new directory.
#   make eval-pretrain CKPT=<ckpt> SPLIT=test SEED=0 GPU=<id> OUT=<new dir> \
#        [EVAL_CONFIG=pretraining_config_multidomain_1m_coconut] [DOMAINS=protein,rna] [MAX_BATCHES=N]
#        [COUNTERFACTUAL=<mode> [CF_SIGMA=<Angstrom>]] [HIDING=on BOND_THRESHOLD=2.1 | HIDING=off] [COCONUT_HIDING=on|off]
# HIDING overrides the checkpoint's UniMol masked-geometry hiding for the evaluation only (default: checkpoint).
# COCONUT_HIDING does the same for the COCONUT masked-geometry hiding (on = level 1: geometry hidden, bonds kept).
# COUNTERFACTUAL (core/counterfactual_eval.py) corrupts what the encoder/ESA see of the
# masked UniMol atoms, evaluation only: masked_pos_noise (CF_SIGMA, default 1.0), masked_pos_random,
# masked_dist_shuffle, esa_edges_remove, esa_edges_shuffle, masked_edges_remove. Unset/none = unchanged.
EVAL_HIDING_ARGS = $(if $(strip $(HIDING)),--unimol-geometry-hiding $(HIDING),) \
	$(if $(strip $(BOND_THRESHOLD)),--unimol-bond-threshold $(BOND_THRESHOLD),) \
	$(if $(strip $(COCONUT_HIDING)),--coconut-geometry-hiding $(COCONUT_HIDING),)
# PLAN=1 runs the evaluator's own CPU plan (checkpoint layout, output path, data plan) and starts no GPU job.
EVAL_PRETRAIN_ARGS = --threads $(DS_THREADS) \
	--ckpt "$(CKPT)" --split $(SPLIT) --seed $(or $(SEED),0) --output-dir "$(OUT)" --device cuda:0 \
	$(if $(strip $(EVAL_CONFIG)),--config-yaml-path core/$(EVAL_CONFIG).yaml,) \
	$(if $(strip $(DOMAINS)),--domains $(DOMAINS),) $(if $(strip $(MAX_BATCHES)),--max-batches $(MAX_BATCHES),) \
	$(if $(strip $(COUNTERFACTUAL)),--counterfactual $(COUNTERFACTUAL),) \
	$(if $(strip $(CF_SIGMA)),--counterfactual-sigma $(CF_SIGMA),) $(EVAL_HIDING_ARGS)$(CORPUS_ARGS)
EVAL_PRETRAIN_CMD = $(CONDA_RUN) $(DS_ENV) CUDA_VISIBLE_DEVICES=$(RESOLVED_GPU) nohup python -u -m core.evaluate_pretrain $(EVAL_PRETRAIN_ARGS)
eval-pretrain:
	@test -n "$(CKPT)" -a -n "$(SPLIT)" -a -n "$(OUT)" || { echo "ERROR: set CKPT, SPLIT and OUT"; exit 1; }
	@if [ "$(RESOLVED_GPU)" = "NONE" ]; then echo "ERROR: No GPU with >= $(MIN_VRAM_MB) MB free VRAM found."; exit 1; fi
ifeq ($(PLAN_ON),)
	@mkdir -p $(LOG_MONTH_DIR)
	$(EVAL_PRETRAIN_CMD) \
		> $(LOG_MONTH_DIR)/eval_pretrain_$(SPLIT)_$(_LOG_DATETIME).log 2>&1 &
	@echo "GPU: $(RESOLVED_GPU)   Log: $(LOG_MONTH_DIR)/eval_pretrain_$(SPLIT)_$(_LOG_DATETIME).log"
else
	@printf '%s\n' 'PLAN=1 eval-pretrain: GPU=$(RESOLVED_GPU) log $(LOG_MONTH_DIR)/eval_pretrain_$(SPLIT)_$(_LOG_DATETIME).log' 'would run: $(call PLAN_SH,$(EVAL_PRETRAIN_CMD))'
	$(CONDA_RUN) $(DS_ENV) CUDA_VISIBLE_DEVICES="" python -u -m core.evaluate_pretrain $(EVAL_PRETRAIN_ARGS) --plan
endif

# UniMol counterfactual sweep on one frozen checkpoint (GPU workload, user-started).
# Runs the modes one after another in one detached shell on one GPU; each writes OUT_ROOT/<mode>/
# (OUT_ROOT must not exist). The loop stops at the first failing mode.
#   make eval-counterfactual CKPT=<ckpt> SPLIT=test SEED=0 GPU=<id> OUT_ROOT=<new dir> \
#        [CF_MODES="none masked_pos_noise ..."] [DOMAINS=unimol] [MAX_BATCHES=N] [HIDING=on BOND_THRESHOLD=2.1]
CF_MODES ?= none masked_pos_noise masked_pos_random masked_dist_shuffle esa_edges_remove esa_edges_shuffle masked_edges_remove
# OUT_ROOT must be new: a counterfactual sweep refuses an existing root, and a real run reserves it (mkdir without -p fails
# when it exists) before anything starts; a PLAN=1 run only checks and creates nothing.
CF_OUT_RESERVE = mkdir -p "$$(dirname "$(OUT_ROOT)")" && { mkdir "$(OUT_ROOT)" 2>/dev/null || \
	{ echo "ERROR: OUT_ROOT exists or cannot be created: $(OUT_ROOT) (use a new directory)"; exit 1; }; }
CF_OUT_CHECK = test ! -e "$(OUT_ROOT)" || { echo "ERROR: OUT_ROOT exists: $(OUT_ROOT) (use a new directory)"; exit 1; }
# $(1) = extra evaluate_pretrain flags (PLAN=1 adds --plan and runs the loop on the CPU).
CF_UNIMOL_LOOP = set -e; for mode in $(CF_MODES); do \
	echo "=== counterfactual $$mode ==="; \
	python -u -m core.evaluate_pretrain --threads $(DS_THREADS) --ckpt "$(CKPT)" --split $(SPLIT) \
		--seed $(or $(SEED),0) --output-dir "$(OUT_ROOT)/$$mode" --device cuda:0 \
		--domains $(or $(DOMAINS),unimol) --counterfactual $$mode \
		$(if $(strip $(EVAL_CONFIG)),--config-yaml-path core/$(EVAL_CONFIG).yaml,) \
		$(if $(strip $(MAX_BATCHES)),--max-batches $(MAX_BATCHES),) $(EVAL_HIDING_ARGS)$(CORPUS_ARGS)$(1); \
	done
eval-counterfactual:
	@test -n "$(CKPT)" -a -n "$(SPLIT)" -a -n "$(OUT_ROOT)" || { echo "ERROR: set CKPT, SPLIT and OUT_ROOT"; exit 1; }
	@if [ "$(RESOLVED_GPU)" = "NONE" ]; then echo "ERROR: No GPU with >= $(MIN_VRAM_MB) MB free VRAM found."; exit 1; fi
ifeq ($(PLAN_ON),)
	@$(CF_OUT_RESERVE)
	@mkdir -p $(LOG_MONTH_DIR)
	$(CONDA_RUN) $(DS_ENV) CUDA_VISIBLE_DEVICES=$(RESOLVED_GPU) nohup bash -c '$(CF_UNIMOL_LOOP)' > $(LOG_MONTH_DIR)/eval_counterfactual_$(SPLIT)_$(_LOG_DATETIME).log 2>&1 &
	@echo "GPU: $(RESOLVED_GPU)   Modes: $(CF_MODES)   Log: $(LOG_MONTH_DIR)/eval_counterfactual_$(SPLIT)_$(_LOG_DATETIME).log"
else
	@$(CF_OUT_CHECK)
	@printf '%s\n' 'PLAN=1 eval-counterfactual: GPU=$(RESOLVED_GPU) modes $(CF_MODES) log $(LOG_MONTH_DIR)/eval_counterfactual_$(SPLIT)_$(_LOG_DATETIME).log'
	$(CONDA_RUN) $(DS_ENV) CUDA_VISIBLE_DEVICES="" bash -c '$(call CF_UNIMOL_LOOP, --plan)'
endif

# COCONUT counterfactual sweep on one frozen checkpoint (GPU workload, user-started; core/coconut_counterfactual.py).
# Runs the modes one after another in one detached shell on one GPU; each writes OUT_ROOT/<mode>/ (OUT_ROOT must not exist),
# the log ends with MODE_EXIT_CODE lines and EXIT_CODE. none is the normal input; the other modes hide one
# channel of the masked atoms (geometry, then geometry and bonds) or shuffle the visible elements (control).
#   make eval-counterfactual-coconut CKPT=<ckpt> SPLIT=test SEED=0 GPU=<id> OUT_ROOT=<new dir> \
#        [EVAL_CONFIG=pretraining_config_multidomain_1m_coconut] [CF_MODES_COCONUT="none ..."] [MAX_BATCHES=N] [COCONUT_HIDING=on|off] [PLAN=1]
# PLAN=1 checks every mode on the CPU in the terminal (checkpoint, output path, domains, split batch plan) and starts no GPU job.
# A checkpoint whose stored config names COCONUT chunks that no longer exist needs EVAL_CONFIG (data selection only).
CF_MODES_COCONUT ?= none coconut_geometry_hidden coconut_topology_hidden coconut_context_shuffle
# $(1) = CUDA_VISIBLE_DEVICES value, $(2) = extra evaluate_pretrain flags.
CF_COCONUT_LOOP = rc=0; for mode in $(CF_MODES_COCONUT); do echo "=== counterfactual $$mode"; \
	$(DS_ENV) CUDA_VISIBLE_DEVICES="$(1)" python -u -m core.evaluate_pretrain --threads $(DS_THREADS) --ckpt "$(CKPT)" \
		--split $(SPLIT) --seed $(or $(SEED),0) --output-dir "$(OUT_ROOT)/$$mode" --device cuda:0 --domains coconut \
		--counterfactual $$mode $(if $(strip $(EVAL_CONFIG)),--config-yaml-path core/$(EVAL_CONFIG).yaml,) \
		$(if $(strip $(MAX_BATCHES)),--max-batches $(MAX_BATCHES),) $(EVAL_HIDING_ARGS)$(CORPUS_ARGS) $(2); \
	c=$$?; echo "MODE_EXIT_CODE $$mode=$$c"; [ $$c -eq 0 ] || rc=1; done; [ $$rc -eq 0 ]
eval-counterfactual-coconut:
	@test -n "$(CKPT)" -a -n "$(SPLIT)" -a -n "$(OUT_ROOT)" || { echo "ERROR: set CKPT, SPLIT and OUT_ROOT"; exit 1; }
	@test -f "$(CKPT)" || { echo "ERROR: CKPT is not a file: $(CKPT)"; exit 1; }
ifeq ($(filter 1,$(PLAN)),)
	@if [ "$(RESOLVED_GPU)" = "NONE" ]; then echo "ERROR: No GPU with >= $(MIN_VRAM_MB) MB free VRAM found."; exit 1; fi
	@$(CF_OUT_RESERVE)
	@mkdir -p $(LOG_MONTH_DIR)
	$(call DS_DETACH,$(LOG_MONTH_DIR)/eval_counterfactual_coconut_$(SPLIT)_$(_LOG_DATETIME).log,$(CONDA_RUN) $(call CF_COCONUT_LOOP,$(RESOLVED_GPU),))
else
	@$(CF_OUT_CHECK)
	$(CONDA_RUN) $(call CF_COCONUT_LOOP,,--plan)
endif

# ===================================================================
# Downstream evaluation (downstream/README.md)
# ===================================================================
# Data steps write under $(MIND_DATA_ROOT)/downstream/ (task.yaml data_root/source_root); run them
# only on an explicit decision. embed and finetune are GPU workloads, probe trains small heads on CPU; all three
# are user-started. Snapshots, embeddings and results go under outputs/ (MIND_OUTPUTS_ROOT
# overrides it). Download sizes are approximate (GiB).
#   make ds-snapshot CKPT=<ckpt> NAME=<snapshot> [ALIAS=current_best]
#   make ds-prepare [TASKS=all|molnet|ec,go_mf,..] [EXCLUDE="reaction mn_pcba"] [WORKERS=N] [PLAN=1] [FOREGROUND=1]
#        all downloads, then all processing, of the selected tasks in one detached run (see the commands below for one
#        task); archives shared by several tasks are fetched once, finished steps are re-verified and skipped, an
#        unavailable source is listed (an error only when named). PLAN=1 prints sizes, disk need and problems and exits.
#   make ds-download TASK=ec            (0.96 GiB; TorchDrug EnzymeCommission.zip, md5 pinned)
#   make ds-process TASK=ec WORKERS=16
#   make ds-download TASK=lba           (1.05 GiB for both split tags, 0.53 GiB each; md5 and size pinned)
#   make ds-process TASK=lba [TAGS="identity30 identity60"]
#   make ds-download TASK=rsr           (1.27 GiB ATOM3D RNA structure ranking; md5 and size pinned, sha256 recorded on the first run)
#   make ds-validate TASK=rsr           ds-process TASK=rsr WORKERS=8      (validate converts 20 models per split, read-only)
#   make ds-download TASK=go_mf         (1.58 GiB; the three GO branches share one download and one processed file;
#   make ds-validate TASK=go_mf          ds-process TASK=go_mf WORKERS=16 builds all of them; validate is read-only)
#   make ds-download TASK=fold          (0.62 GiB; GearNet Fold3D, Zenodo 7593591; md5 and size pinned)
#   make ds-validate TASK=fold          ds-process TASK=fold WORKERS=16     (probe: one accuracy per test split)
#   make ds-download TASK=reaction      (size not published; IEConv ProtFunct Google Drive archive: the first
#   make ds-validate TASK=reaction       download stops until archive_sha256/archive_bytes are pinned in task.yaml)
#   make ds-download TASK=ss_q3 [SS_ARGS=--records-only]   (CB513 Q3/Q8, shared by ss_q3 and ss_q8: 0.23 GiB archive, then one RCSB
#   make ds-validate TASK=ss_q3         mmCIF per PDB entry, rate limited, resumable; --records-only stops before them)
#   make ds-process TASK=ss_q3 WORKERS=16 [SS_ARGS="--max-failed-fraction 0.4"]   (one processed directory for ss_q3 and ss_q8)
#   make ds-fetch-models BASELINES="esm2_t33_650M_UR50D saprot_650m_pdb"   (baseline weights into MIND_MODELS_ROOT;
#                                        about 0.03 GiB for esm2_t6_8M up to about 11 GiB for the 3B model, see
#                                        downstream/baselines/registry.yaml; revisions and md5 are pinned)
#   make ds-leakage LEAK_TASK=go REFERENCE=protein_1m NAMESPACE=pdb_chain PROVENANCE=<task dir>/provenance.json \
#        QUERIES="valid=<dir>/splits/valid.txt test=<dir>/splits/test.txt" [ID_MAP=<pdb_chain->uniprot tsv>]
#   make ds-download TASK=mn_esol       (3.5 GiB; one Uni-Mol archive for all 15 MoleculeNet tasks, url/size/md5/sha256
#                                        pinned in molnet/task.yaml; an archive already in place is checked, not fetched)
#   make ds-process TASK=mn_esol        (MoleculeNet mn_bbbp|bace|clintox|tox21|toxcast|sider|hiv|pcba|muv|esol|freesolv|lipo|qm7|qm8|qm9;
#   make ds-validate TASK=mn_esol        validate reads and checks without writing; probe/report work as for the other tasks)
#   make ds-download TASK=npass_ptp1b   (0.46 MiB CSV of the NaFM Figshare release, shared by the 8 NPASS tasks; size,
#                                        md5 and sha256 pinned in npass/task.yaml; a file already in place is checked)
#   make ds-process TASK=npass_ptp1b    (NPASS npass_ptp1b|ache|cox2|hivrt|tyrosinase|cyp3a4|mrp4|cox1, or TASK=npass for all 8;
#   make ds-validate TASK=npass          RDKit conformers on the CPU, one split per seed 0 1 2; validate checks without writing)
#   make ds-download TASK=rnalig_robin  (1.36 GiB GerNA-Bind release, one archive for rnalig_robin and rnalig_biosensor; read once,
#                                        only CSVs, fasta, relaxed PDBs and logs are extracted, pickles never)
#   make ds-process TASK=rnalig_robin   (or rnalig_biosensor, TASK=rnalig for both; CPU, WORKERS processes for the ligand
#   make ds-validate TASK=rnalig         conformers; validate reads and checks without writing and prints the pins)
#   make ds-download TASK=thermostability  (2 FLIP files, the AFDB human proteome tar (4.8 GiB, resumable parts) and the AFDB models
#   make ds-process TASK=thermostability    it lacks one by one, rate limited; pins in thermostability/task.yaml; ds-validate is read-only)
#   make ds-embed TASK=ec MODEL=<snapshot|alias|esm2_t6_8M_UR50D|saprot_650m_pdb> GPU=<id> [RANDOM_INIT=1]
#   make ds-probe TASK=ec MODEL_ID=<id> HEAD=linear|mlp [POOLING=mean_residues] [SEEDS="0 1 2"]
#     (a random-init control: MODEL_ID=<snapshot>.random_init RANDOM_INIT=1; pair tasks require the flag)
#   make ds-finetune TASK=ec MODEL=<snapshot> GPU=<id> [RANDOM_INIT=1] [SEEDS="0 1 2"] [OUTPUTS_ROOT=<dir>]
#        (one GPU; every task kind; settings from the task.yaml finetune block, FT_ARGS="--epochs 2" overrides them;
#        PLAN=1 prints the plan and writes nothing)
#   make ds-report TASK=ec
# LBA adds SPLIT_TAG=identity30|identity60 and REPRESENTATION=joint|separate to
# ds-embed and ds-probe (ds-finetune takes SPLIT_TAG only; it is joint-only).
# RNA-ligand pair tasks have four fixed splits (SPLIT_TAG=random|rna|mol|both): ds-embed and ds-probe need SPLIT_TAG, the
#   probe protocol is mlp_probe.<tag>; fine-tuning of pair tasks is not implemented. ds-run runs the four tags itself.
# NPASS has one split per seed (SPLIT_TAG=seed<k> is the split of run seed k): ds-embed needs SPLIT_TAG; ds-probe and
# ds-finetune derive it from SEEDS; ds-run and ds-ecfp run every tag of SEEDS.
# Results ledger (append-only JSONL + generated reports under MIND_RESULTS_ROOT, outside Git; CPU only;
# reads outputs, never writes them; ds-report is separate and unchanged):
#   make ds-ledger-add OUTPUTS_ROOT=<outputs root> [EVAL_DIRS="<eval dir> ..."]   (re-running adds nothing new)
#   make ds-ledger-annotate SELECT="task=ec data_revision=<rev>" STATUS=superseded REASON="..." [REPLACED_BY=<rev>]
#   make ds-ledger-report [MODELS="<a> <b>"]   make ds-summary   make ds-missing   make ds-ledger-verify
#   make ds-compare A=<model> B=<model> [TASKS="ec lba"] [BOOTSTRAP=1000] [COMPARE_WORKERS=<n>]
#        (TASKS writes <A>__vs__<B>__tasks-<tasks>.* and leaves the all-task files alone; workers: cores of one compare, default min(16, usable))
#   make ds-ledger-recompute MODEL=<model> CONTROL=<model with macro AUPR> DATA_REVISION=<rev> [TASK=ec] [DRY_RUN=1]
#        (macro AUPR a probe did not record, from its saved predictions.npz; four checks, nothing written on failure)
# MODELS defaults to summary_models in $(MIND_RESULTS_ROOT)/comparisons.yaml, else every model of the ledger.
# One command for one MIND model (downstream/run_all.py; GPU embeds, CPU probes, GPU fine-tuning; user-started):
#   make ds-run MODEL=<snapshot | path/to.ckpt> [NAME=<snapshot name, required with a ckpt>] [TASKS=all|molnet|ec,go_mf,...]
#        GPU=2,3 [PER_GPU=1] [HEADS=linear,mlp[,finetune]] [FT_PER_GPU=1] [PROBE_JOBS=1] [RANDOM_INIT=1]
#        [OUTPUTS_ROOT=<dir>] [PLAN=1]   (MODELS="a b a.random_init" instead of MODEL: one model after another)
#        [COMPARE_TO=<snapshot[.random_init],...> [BOOTSTRAP=1000]] [COUNTERFACTUAL=1 [CF_MODES=...] [EVAL_CONFIG=...]]
#   snapshot (ckpt) -> embeds on the GPUs (every model) -> [counterfactual sweep] -> probes (SEEDS) ->
#   [HEADS with finetune: fine-tune jobs (SEEDS), FT_PER_GPU per GPU] -> ledger add ->
#   final metrics + missing cells per model -> ds-compare A=<each COMPARE_TO> B=MODEL -> ledger report.
#   HEADS=finetune alone skips the embeddings and probes. Seeds whose metrics.json exists are skipped. Fine-tune jobs
#   run longest first, FT_PER_GPU per GPU; every finished probe/fine-tune job is added to the ledger at once.
#   PLAN=1 prints what would run and writes nothing. ds-run, ds-probe and ds-finetune run detached (setsid + nohup:
#   closing the terminal does not stop them; the log ends with EXIT_CODE=<n>; make ds-status lists the logs);
#   FOREGROUND=1 runs them in the terminal. TASKS=molnet stands for the 15 mn_* tasks, TASKS=npass for the 8 npass_* tasks, TASKS=rnalig for the 2 rnalig_* tasks (they may be combined: molnet,ec).
# ECFP4 fingerprint baseline of the MoleculeNet and NPASS tasks (downstream/baselines/ecfp.py; CPU only, no checkpoint):
#   make ds-ecfp [TASKS=all|molnet|npass|mn_bbbp,mn_esol,...] [VARIANT=probe|tuned|both] [HEADS=linear,mlp] [PROBE_JOBS=1]
#        [OUTPUTS_ROOT=<dir>] [PLAN=1] [NO_LEDGER=1] [FOREGROUND=1]
#   fingerprints (RDKit, radius 2, 2048 bits) -> VARIANT=probe: model ecfp4, the MIND probe code (SEEDS) | tuned: model
#   ecfp4_tuned, scikit-learn logistic / ridge tuned on validation, seed 0 | both (default); finished work is skipped ->
#   ledger add + report. Add the models to summary_models of comparisons.yaml to see them in summary.md.
#   Runs detached like ds-run (EXIT_CODE in the log); DS_THREADS sets the threads of each probe process.
# Probe pooling / hyperparameter sweeps on cached embeddings (downstream/probe_sweep.py; CPU, detached, never the ledger):
#   make ds-probe-sweep MODEL_ID=<snapshot> EMBEDDINGS_ROOT=<shared outputs root, read only> SWEEP_ROOT=<new dir>
#        [EXPERIMENT=pooling|sweep|both] [SWEEP_TASKS=ec,go_mf,fold,lba,mn_esol] [SWEEP_SEEDS=0] [PROBE_JOBS=1] [PLAN=1]
# ===================================================================

TASK ?= ec
HEAD ?= linear
SEEDS ?= 0 1 2
POOLING ?=
# CPU threads per downstream/eval process (unbounded torch threads slow down other jobs on a shared machine)
DS_THREADS ?= 8
DS_ENV := OMP_NUM_THREADS=$(DS_THREADS) OPENBLAS_NUM_THREADS=$(DS_THREADS) MKL_NUM_THREADS=$(DS_THREADS)
DS_LOG = $(LOG_MONTH_DIR)/ds_$(TASK)_$(1)_$(_LOG_DATETIME).log
# Long ds-* jobs (ds-probe, ds-finetune, ds-run) run in their own session (setsid + nohup, no terminal): closing the SSH/terminal
# connection does not stop them. $(1) = log, $(2) = command; the log ends with EXIT_CODE=<n> of the command
# (non-zero when the Python step fails). FOREGROUND=1 runs the job in the terminal instead.
# The terminal prints only the log path; follow the job with `make ds-status`.
DS_DETACH = log=$(1); echo "Log: $$log"; \
	setsid nohup bash -c '$(2); code=$$?; echo "EXIT_CODE=$$code"; exit $$code' > $$log 2>&1 < /dev/null &
DS_RANDOM_INIT_ARGS := $(if $(filter 1,$(RANDOM_INIT)),--random-init,)
# Fine-tune overrides of task.yaml (--epochs, --lr-encoder, --patience), recorded in config.json; no single quotes.
FT_ARGS ?=
# Baseline weights: the Hugging Face cache of MIND_HF_HOME, else the one fetch_models fills under MIND_MODELS_ROOT.
DS_HF_ARGS := $(if $(filter esm2_% saprot_%,$(MODEL)),--hf-cache-dir $(or $(strip $(MIND_HF_HOME)),$(MIND_MODELS_ROOT)/huggingface)/hub,)
# LBA-only selectors; empty for every other task so their CLIs never see them.
SPLIT_TAG ?=
REPRESENTATION ?=
TAGS ?=
DS_SPLIT_TAG_ARGS := $(if $(strip $(SPLIT_TAG)),--split-tag $(SPLIT_TAG),)
DS_LBA_ARGS := $(DS_SPLIT_TAG_ARGS) $(if $(strip $(REPRESENTATION)),--representation $(REPRESENTATION),)
# ec prepare parallelizes structure parsing with --workers; lba reads one LMDB
# sequentially and only bounds its torch threads.
# GO branches (go_mf, go_bp, go_cc) share one prepare module.
# MoleculeNet tasks (mn_*) share the molnet prepare module, which takes --task and reads the LMDB files serially.
# NPASS tasks (npass_*, or npass for all eight) share the npass prepare module, which takes --task too.
# Secondary structure (ss_q3, ss_q8) shares the ss prepare module; SS_ARGS passes --records-only (download) or
# --max-failed-fraction F (process).
# RNA-ligand tasks (rnalig_*, or rnalig for both) share the rnalig prepare module (--task; process also takes --workers).
DS_PREPARE_MODULE = $(if $(filter go_%,$(TASK)),go,$(if $(filter mn_%,$(TASK)),molnet,$(if $(filter npass npass_%,$(TASK)),npass,$(if $(filter rnalig rnalig_%,$(TASK)),rnalig,$(if $(filter ss_%,$(TASK)),ss,$(TASK))))))
DS_MOLNET_ARGS = $(if $(filter mn_% npass npass_% rnalig rnalig_%,$(TASK)),--task $(TASK),)
DS_PROCESS_ARGS = $(if $(filter rnalig rnalig_%,$(TASK)),$(DS_MOLNET_ARGS) --workers $(WORKERS),$(if $(filter mn_% npass npass_%,$(TASK)),$(DS_MOLNET_ARGS),$(if $(filter lba,$(TASK)),--threads $(DS_THREADS) $(if $(strip $(TAGS)),--tags $(TAGS),),--workers $(WORKERS) $(if $(filter ss_%,$(TASK)),$(SS_ARGS),))))
DS_DOWNLOAD_ARGS = $(if $(filter mn_% npass_% rnalig_%,$(TASK)),$(DS_MOLNET_ARGS),$(if $(filter lba,$(TASK)),--threads $(DS_THREADS) $(if $(strip $(TAGS)),--tags $(TAGS),),$(if $(filter ss_%,$(TASK)),$(SS_ARGS),)))

.PHONY: ds-snapshot ds-prepare ds-fetch-models ds-download ds-process ds-validate ds-leakage ds-embed ds-probe ds-finetune ds-report test-downstream \
	ds-ledger-add ds-ledger-annotate ds-ledger-report ds-summary ds-missing ds-compare ds-ledger-verify ds-ledger-recompute \
	ds-run ds-ecfp ds-probe-sweep ds-status

DS_SNAPSHOT_CMD = $(CONDA_RUN) python -m downstream.common.registry snapshot "$(CKPT)" "$(NAME)"
DS_ALIAS_CMD = $(CONDA_RUN) python -m downstream.common.registry alias "$(ALIAS)" "$(NAME)" --repoint

ds-snapshot:
	@test -n "$(CKPT)" -a -n "$(NAME)" || { echo "ERROR: set CKPT and NAME"; exit 1; }
	$(if $(PLAN_ON),@test -f "$(CKPT)" || { echo "ERROR: CKPT is not a file: $(CKPT)"; exit 1; },)
	$(call RUN_OR_PLAN,$(DS_SNAPSHOT_CMD))
	$(if $(strip $(ALIAS)),$(call RUN_OR_PLAN,$(DS_ALIAS_CMD)),)

# `set -o pipefail`: without it the pipeline exit status is tee's (always 0) and a failed prepare/probe looks like success.
# The plan runs in the terminal first (a problem stops make); the run itself is detached like ds-run.
DS_PREPARE_CMD = python -u -m downstream.prepare_all --tasks "$(or $(strip $(TASKS)),all)" --exclude "$(EXCLUDE)" \
	--workers $(WORKERS) --threads $(DS_THREADS)

ds-prepare:
	$(CONDA_RUN) $(DS_ENV) CUDA_VISIBLE_DEVICES="" $(DS_PREPARE_CMD) --plan
ifeq ($(filter 1,$(PLAN)),)
	@mkdir -p $(LOG_MONTH_DIR)
ifeq ($(FOREGROUND),1)
	set -o pipefail; $(CONDA_RUN) $(DS_ENV) $(DS_PREPARE_CMD) 2>&1 | tee $(LOG_MONTH_DIR)/ds_prepare_$(_LOG_DATETIME).log
else
	$(call DS_DETACH,$(LOG_MONTH_DIR)/ds_prepare_$(_LOG_DATETIME)_$$$$.log,$(CONDA_RUN) $(DS_ENV) $(DS_PREPARE_CMD))
endif
endif

# PLAN=1 prints the step command and runs downstream.prepare_all --plan for TASK (sizes, disk need, problems; writes nothing).
DS_PREPARE_STEP_CMD = $(CONDA_RUN) $(DS_ENV) CUDA_VISIBLE_DEVICES="" python -u -m downstream.tasks.$(DS_PREPARE_MODULE).prepare $(patsubst ds-%,%,$@) \
	$(if $(filter ds-process,$@),$(DS_PROCESS_ARGS),$(DS_DOWNLOAD_ARGS))
ds-download ds-process:
ifeq ($(PLAN_ON),)
	@mkdir -p $(LOG_MONTH_DIR)
	set -o pipefail; $(DS_PREPARE_STEP_CMD) 2>&1 | tee $(call DS_LOG,$(patsubst ds-%,%,$@))
else
	@printf '%s\n' 'PLAN=1 $@: log $(call DS_LOG,$(patsubst ds-%,%,$@))' 'would run: $(call PLAN_SH,$(DS_PREPARE_STEP_CMD))'
	$(CONDA_RUN) $(DS_ENV) CUDA_VISIBLE_DEVICES="" python -u -m downstream.prepare_all --tasks "$(TASK)" --plan
endif

# Downloads the pinned baseline models of downstream/baselines/registry.yaml (network; writes under MIND_MODELS_ROOT).
DS_FETCH_CMD = $(CONDA_RUN) python -u -m downstream.baselines.fetch_models --root "$(MIND_MODELS_ROOT)" $(if $(filter all,$(BASELINES)),--all,--models $(BASELINES))
ds-fetch-models:
	@test -n "$(strip $(BASELINES))" || { echo "ERROR: set BASELINES=\"<name> ...\" (names in downstream/baselines/registry.yaml) or BASELINES=all"; exit 1; }
	$(call PLAN_ECHO,PLAN=1 $@: network download into $(MIND_MODELS_ROOT); sizes are listed in downstream/baselines/registry.yaml)
	$(call RUN_OR_PLAN,$(DS_FETCH_CMD))

# Read-only: re-checks labels and split lists against task.yaml (go, fold, reaction).
ds-validate:
	$(CONDA_RUN) $(DS_ENV) CUDA_VISIBLE_DEVICES="" python -u -m downstream.tasks.$(DS_PREPARE_MODULE).prepare validate $(DS_MOLNET_ARGS)

# Leakage registry: compares task split ids with a pretraining reference (CPU, read-only on the references;
# appends a record to the task's provenance.json and writes a per-id TSV next to it).
DS_LEAKAGE_CMD = $(CONDA_RUN) $(DS_ENV) CUDA_VISIBLE_DEVICES="" python -u -m downstream.common.leakage --task "$(LEAK_TASK)" \
	--reference "$(REFERENCE)" --query-namespace "$(NAMESPACE)" --provenance "$(PROVENANCE)" \
	$(foreach q,$(QUERIES),--query $(q)) $(if $(strip $(ID_MAP)),--id-map $(ID_MAP),)
ds-leakage:
	@test -n "$(LEAK_TASK)" -a -n "$(REFERENCE)" -a -n "$(NAMESPACE)" -a -n "$(PROVENANCE)" -a -n "$(QUERIES)" || \
		{ echo "ERROR: set LEAK_TASK, REFERENCE, NAMESPACE, PROVENANCE and QUERIES"; exit 1; }
	$(call PLAN_ECHO,PLAN=1 $@: would append a record to $(PROVENANCE) and write a per-id TSV next to it)
	$(call RUN_OR_PLAN,$(DS_LEAKAGE_CMD))

DS_EMBED_CMD = $(CONDA_RUN) $(DS_ENV) CUDA_VISIBLE_DEVICES=$(RESOLVED_GPU) nohup python -u -m downstream.$(patsubst ds-%,%,$@) \
	--threads $(DS_THREADS) --task $(TASK) --model "$(MODEL)" --device cuda:0 $(DS_RANDOM_INIT_ARGS) \
	$(DS_HF_ARGS) $(DS_LBA_ARGS) \
	> $(call DS_LOG,$(patsubst ds-%,%,$@)) 2>&1 &
ds-embed:
	@test -n "$(MODEL)" || { echo "ERROR: set MODEL (snapshot name, alias or ESM-2 name)"; exit 1; }
	@if [ "$(RESOLVED_GPU)" = "NONE" ]; then echo "ERROR: No GPU with >= $(MIN_VRAM_MB) MB free VRAM found."; exit 1; fi
	$(MKLOG)
	$(call RUN_OR_PLAN,$(DS_EMBED_CMD))
	@echo "GPU: $(RESOLVED_GPU)   Log: $(call DS_LOG,$(patsubst ds-%,%,$@))"

# One GPU per fine-tune job (GPU=<one id> or auto). PLAN=1 prints the plan on the CPU (no GPU, no directory) and exits 0.
DS_FINETUNE_ARGS = -m downstream.finetune --threads $(DS_THREADS) --task $(TASK) --model "$(MODEL)" --device cuda:0 \
	$(DS_RANDOM_INIT_ARGS) --seeds $(SEEDS) $(DS_SPLIT_TAG_ARGS) $(if $(strip $(OUTPUTS_ROOT)),--outputs-root "$(OUTPUTS_ROOT)",) $(FT_ARGS)
DS_FINETUNE_CMD = $(CONDA_RUN) $(DS_ENV) CUDA_VISIBLE_DEVICES=$(RESOLVED_GPU) python -u $(DS_FINETUNE_ARGS)

ds-finetune:
	@test -n "$(MODEL)" || { echo "ERROR: set MODEL (snapshot name or alias)"; exit 1; }
	@case "$(RESOLVED_GPU)" in NONE) echo "ERROR: No GPU with >= $(MIN_VRAM_MB) MB free VRAM found."; exit 1;; \
		*,*) echo "ERROR: ds-finetune uses one GPU; set GPU=<one id>"; exit 1;; esac
ifeq ($(filter 1,$(PLAN)),)
	@mkdir -p $(LOG_MONTH_DIR)
	@echo "GPU: $(RESOLVED_GPU)"
ifeq ($(FOREGROUND),1)
	set -o pipefail; $(DS_FINETUNE_CMD) 2>&1 | tee $(call DS_LOG,finetune)
else
	$(call DS_DETACH,$(call DS_LOG,finetune),$(DS_FINETUNE_CMD))
endif
else
	@echo "ds-finetune PLAN=1: GPU=$(RESOLVED_GPU) seeds=$(SEEDS)"
	@echo "log: $(call DS_LOG,finetune)"
	@printf '%s\n' 'command: $(call PLAN_SH,$(DS_FINETUNE_CMD))'
	$(CONDA_RUN) $(DS_ENV) CUDA_VISIBLE_DEVICES="" python -u $(DS_FINETUNE_ARGS) --plan
endif

DS_PROBE_CMD = $(CONDA_RUN) $(DS_ENV) CUDA_VISIBLE_DEVICES="" python -u -m downstream.probe --threads $(DS_THREADS) \
	--task $(TASK) --model-id "$(MODEL_ID)" --head $(HEAD) --seeds $(SEEDS) $(if $(strip $(POOLING)),--pooling $(POOLING),) \
	$(DS_RANDOM_INIT_ARGS) $(DS_LBA_ARGS)

ds-probe:
	@test -n "$(MODEL_ID)" || { echo "ERROR: set MODEL_ID (snapshot, <snapshot>.random_init or ESM-2 name)"; exit 1; }
ifeq ($(PLAN_ON),)
	@mkdir -p $(LOG_MONTH_DIR)
ifeq ($(FOREGROUND),1)
	set -o pipefail; $(DS_PROBE_CMD) 2>&1 | tee $(call DS_LOG,probe_$(HEAD))
else
	$(call DS_DETACH,$(call DS_LOG,probe_$(HEAD)),$(DS_PROBE_CMD))
endif
else
	@printf '%s\n' 'PLAN=1 ds-probe: head=$(HEAD) seeds=$(SEEDS) log $(call DS_LOG,probe_$(HEAD))' 'would run: $(call PLAN_SH,$(DS_PROBE_CMD))'
endif

ds-report:
	$(call RUN_OR_PLAN,$(CONDA_RUN) python -m downstream.report --task $(TASK))

BOOTSTRAP ?= 1000
LEDGER_ENV = MIND_RESULTS_ROOT="$(MIND_RESULTS_ROOT)" CUDA_VISIBLE_DEVICES="" $(DS_ENV)
LEDGER_MODELS_ARGS = $(if $(strip $(MODELS)),--models $(MODELS),)
# PLAN=1 on a ledger writer: every check runs and the record that would be appended is printed; nothing is written.
LEDGER_PLAN_ARG = $(if $(PLAN_ON), --plan,)

ds-ledger-add:
	@test -n "$(strip $(OUTPUTS_ROOT)$(EVAL_DIRS))" || { echo "ERROR: set OUTPUTS_ROOT=<outputs root> and/or EVAL_DIRS=\"<eval dir> ...\""; exit 1; }
	$(CONDA_RUN) $(LEDGER_ENV) python -m downstream.ledger add $(if $(strip $(OUTPUTS_ROOT)),--outputs-root "$(OUTPUTS_ROOT)",) \
		$(foreach d,$(EVAL_DIRS),--eval-dir "$(d)")$(LEDGER_PLAN_ARG)

ds-ledger-annotate:
	@test -n "$(SELECT)" -a -n "$(STATUS)" -a -n "$(REASON)" || { echo "ERROR: set SELECT, STATUS and REASON"; exit 1; }
	$(CONDA_RUN) $(LEDGER_ENV) python -m downstream.ledger annotate --select "$(SELECT)" --status $(STATUS) --reason "$(REASON)" \
		$(if $(strip $(REPLACED_BY)),--replaced-by "$(REPLACED_BY)",)$(LEDGER_PLAN_ARG)

ds-ledger-report:
	$(call RUN_OR_PLAN,$(CONDA_RUN) $(LEDGER_ENV) python -m downstream.ledger_report report $(LEDGER_MODELS_ARGS))

ds-summary ds-missing:
	$(call RUN_OR_PLAN,$(CONDA_RUN) $(LEDGER_ENV) python -m downstream.ledger_report $(patsubst ds-%,%,$@) $(LEDGER_MODELS_ARGS))

DS_COMPARE_CMD = $(CONDA_RUN) $(LEDGER_ENV) python -m downstream.ledger_compare --a "$(A)" --b "$(B)" --bootstrap $(BOOTSTRAP) \
	$(if $(strip $(COMPARE_WORKERS)),--workers $(COMPARE_WORKERS),) $(if $(strip $(TASKS)),--tasks $(TASKS),)
ds-compare:
	@test -n "$(A)" -a -n "$(B)" || { echo "ERROR: set A and B (model keys as in the ledger)"; exit 1; }
	$(call RUN_OR_PLAN,$(DS_COMPARE_CMD))

ds-ledger-verify:
	$(CONDA_RUN) $(LEDGER_ENV) python -m downstream.ledger verify

ds-ledger-recompute:
	@test -n "$(MODEL)" -a -n "$(CONTROL)" -a -n "$(DATA_REVISION)" || { echo "ERROR: set MODEL, CONTROL and DATA_REVISION"; exit 1; }
	$(CONDA_RUN) $(LEDGER_ENV) python -m downstream.ledger recompute-macro-aupr --task $(TASK) --model "$(MODEL)" \
		--control "$(CONTROL)" --data-revision "$(DATA_REVISION)" $(if $(strip $(POOLING)),--pooling $(POOLING),) \
		$(if $(filter 1,$(DRY_RUN) $(PLAN)),--dry-run,)

HEADS ?= linear,mlp
PER_GPU ?= 1
PROBE_JOBS ?= 1
# Concurrent fine-tune jobs per GPU (separate processes and output directories; ledger adds stay sequential).
FT_PER_GPU ?= 1
# TASKS=molnet / npass / rnalig stand for the 15 MoleculeNet / 8 NPASS / 2 RNA-ligand tasks (downstream.tasks.MOLNET_TASKS / NPASS_TASKS / RNALIG_TASKS; a test keeps the lists equal).
MOLNET_TASKS := mn_bbbp,mn_bace,mn_clintox,mn_tox21,mn_toxcast,mn_sider,mn_hiv,mn_pcba,mn_muv,mn_esol,mn_freesolv,mn_lipo,mn_qm7,mn_qm8,mn_qm9
NPASS_TASKS := npass_ptp1b,npass_ache,npass_cox2,npass_hivrt,npass_tyrosinase,npass_cyp3a4,npass_mrp4,npass_cox1
RNALIG_TASKS := rnalig_robin,rnalig_biosensor
_comma := ,
_space := $(subst ,, )
DS_RUN_TASKS = $(subst $(_space),$(_comma),$(strip $(foreach t,$(subst $(_comma), ,$(or $(strip $(TASKS)),all)),\
	$(if $(filter molnet,$(t)),$(MOLNET_TASKS),$(if $(filter npass,$(t)),$(NPASS_TASKS),$(if $(filter rnalig,$(t)),$(RNALIG_TASKS),$(t)))))))
# $(1) = the model (MODEL, or each entry of MODELS).
DS_RUN_CMD = python -u -m downstream.run_all --model "$(1)" $(if $(strip $(NAME)),--name "$(NAME)",) \
	--tasks $(DS_RUN_TASKS) --gpus "$(GPU)" --per-gpu $(PER_GPU) --heads $(HEADS) --seeds $(SEEDS) \
	--probe-jobs $(PROBE_JOBS) --threads $(DS_THREADS) --log-root $(LOG_MONTH_DIR) --ft-per-gpu $(FT_PER_GPU) \
	$(DS_RANDOM_INIT_ARGS) \
	$(if $(strip $(OUTPUTS_ROOT)),--outputs-root "$(OUTPUTS_ROOT)",) \
	$(if $(strip $(COMPARE_TO)),--compare-to "$(COMPARE_TO)" --bootstrap $(BOOTSTRAP),) \
	$(if $(filter 1,$(COUNTERFACTUAL)),--counterfactual --cf-split $(or $(CF_SPLIT),test) --cf-seed $(or $(SEED),0) \
		--cf-domains $(or $(DOMAINS),unimol) --cf-modes $(CF_MODES) \
		$(if $(strip $(EVAL_CONFIG)),--cf-eval-config core/$(EVAL_CONFIG).yaml,),) \
	$(if $(filter 1,$(PLAN)),--plan,)

# MODELS="a b a.random_init": the models one after another in one command and one log (a failing model does not stop
# the next); each prints MODEL_EXIT_CODE <model>=<n>, the last line is EXIT_CODE (non-zero if any model failed).
DS_RUN_MODELS = rc=0; for m in $(MODELS); do echo "=== ds-run MODEL=$$m"; $(LEDGER_ENV) $(call DS_RUN_CMD,$$m); \
	c=$$?; echo "MODEL_EXIT_CODE $$m=$$c"; [ $$c -eq 0 ] || rc=1; done; [ $$rc -eq 0 ]
DS_RUN_ANY = $(if $(strip $(MODELS)),$(DS_RUN_MODELS),$(LEDGER_ENV) $(call DS_RUN_CMD,$(MODEL)))

# Detached by default (DETACH=1 is accepted and changes nothing); PLAN=1 and FOREGROUND=1 run in the terminal.
ds-run:
	@test -n "$(MODEL)$(MODELS)" -a -z "$(and $(MODEL),$(MODELS))" || { echo "ERROR: set MODEL (snapshot name or .ckpt path; a path also needs NAME) or MODELS=\"a b ...\" (snapshot names), not both"; exit 1; }
	@test -z "$(and $(MODELS),$(NAME))" || { echo "ERROR: NAME goes with MODEL=<ckpt path>, not with MODELS"; exit 1; }
ifeq ($(filter 1,$(PLAN) $(FOREGROUND)),)
	@mkdir -p $(LOG_MONTH_DIR)
	$(call DS_DETACH,$(LOG_MONTH_DIR)/ds_run_$(_LOG_DATETIME)_$$$$.log,$(CONDA_RUN) $(DS_RUN_ANY))
else
	$(CONDA_RUN) $(DS_RUN_ANY)
endif

VARIANT ?= both
DS_ECFP_CMD = python -u -m downstream.baselines.ecfp --tasks $(DS_RUN_TASKS) --heads $(HEADS) --seeds $(SEEDS) --models $(VARIANT) \
	--jobs $(PROBE_JOBS) --threads $(DS_THREADS) --log-root $(LOG_MONTH_DIR) \
	$(if $(strip $(OUTPUTS_ROOT)),--outputs-root "$(OUTPUTS_ROOT)",) $(if $(filter 1,$(NO_LEDGER)),--no-ledger,) \
	$(if $(filter 1,$(PLAN)),--plan,)

ds-ecfp:
ifeq ($(filter 1,$(PLAN) $(FOREGROUND)),)
	@mkdir -p $(LOG_MONTH_DIR)
	$(call DS_DETACH,$(LOG_MONTH_DIR)/ds_ecfp_$(_LOG_DATETIME)_$$$$.log,$(CONDA_RUN) $(LEDGER_ENV) $(DS_ECFP_CMD))
else
	$(CONDA_RUN) $(LEDGER_ENV) $(DS_ECFP_CMD)
endif

# Pooling and probe-hyperparameter sweeps on cached embeddings (downstream/probe_sweep.py; CPU, detached like ds-run).
# Reads EMBEDDINGS_ROOT (the shared outputs root, read only), writes only under SWEEP_ROOT (a new directory, refused if it is
# the embeddings root, the default outputs root or already an outputs root) and never touches the results ledger.
EXPERIMENT ?= both
SWEEP_TASKS ?= ec,go_mf,fold,lba,mn_esol
SWEEP_SEEDS ?= 0
DS_SWEEP_CMD = python -u -m downstream.probe_sweep --model-id "$(MODEL_ID)" --embeddings-root "$(EMBEDDINGS_ROOT)" \
	--outputs-root "$(SWEEP_ROOT)" --experiment $(EXPERIMENT) --tasks $(SWEEP_TASKS) --seeds $(SWEEP_SEEDS) --jobs $(PROBE_JOBS) \
	--threads $(DS_THREADS) --log-root $(LOG_MONTH_DIR) $(if $(filter 1,$(PLAN)),--plan,)

ds-probe-sweep:
	@test -n "$(MODEL_ID)" -a -n "$(EMBEDDINGS_ROOT)" -a -n "$(SWEEP_ROOT)" || { echo "ERROR: set MODEL_ID, EMBEDDINGS_ROOT and SWEEP_ROOT"; exit 1; }
ifeq ($(filter 1,$(PLAN) $(FOREGROUND)),)
	@mkdir -p $(LOG_MONTH_DIR)
	$(call DS_DETACH,$(LOG_MONTH_DIR)/ds_probe_sweep_$(_LOG_DATETIME)_$$$$.log,$(CONDA_RUN) $(DS_ENV) CUDA_VISIBLE_DEVICES="" $(DS_SWEEP_CMD))
else
	$(CONDA_RUN) $(DS_ENV) CUDA_VISIBLE_DEVICES="" $(DS_SWEEP_CMD)
endif

# Newest ds_*.log files of this month with their EXIT_CODE line. No EXIT_CODE: still running, killed, or a
# foreground log; check the process (make status) before concluding anything.
ds-status:
	@ls -t $(LOG_MONTH_DIR)/ds_*.log 2>/dev/null | head -$(or $(N),15) | while read -r f; do \
		code=$$(grep -a '^EXIT_CODE=' "$$f" | tail -1); \
		echo "$${code:-no EXIT_CODE (may still be running; check with make status)}  $$f  (last write $$(date -r "$$f" '+%F %T'))"; \
	done

test-downstream:
	$(CONDA_RUN) CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_downstream_*.py

logs:
	@find logs/ -name "*.log" -printf "%T@ %p\n" 2>/dev/null | sort -rn | head -10 | awk '{print $$2}' || echo "No log files found."

help:
	@echo "MIND Commands:"
	@echo "  PLAN=1 on any launching, writing or killing target prints what it would do and exits 0 (make stop PLAN=1: non-zero when no training matches); nothing is started or written."
	@echo ""
	@echo "  Training:"
	@echo "    make train CONFIG=m LOG=run1         Four-domain training (multidomain_1m_coconut)"
	@echo "    make train CONFIG=f                  Fast sanity check"
	@echo "    make train CONFIG=f EPOCHS=1         Override config epoch count"
	@echo "    make train CONFIG=f SEED=43          Independent seeded run"
	@echo "    make train CONFIG=m CKPT=path EPOCHS=101  Resume full checkpoint state"
	@echo "    make train CONFIG=m MAX_ATOMS=18000      Override dynamic atom budget"
	@echo "    make train CONFIG=m RUN_NAME=<YYMMDD>_<exp>_<arm>_<size>_s<seed>_ep<epochs>_<cur|clean>  W&B run name"
	@echo "    make train CONFIG=pretraining_config_scale_30m TRAIN_ARGS=\"--lr 0.00025\"  Extra train_pretrain flags"
	@echo "    make bench-steps GPU=<id> CONFIG=<cfg> REPORT=<new json> OUT=<new dir>  Step-time benchmark (GPU, detached)"
	@echo "    make scale-eta REPORT=<bench-steps json> [EPOCHS=100] [GPUS=2]  Hours/days per run and for the two-seed series (CPU)"
	@echo "    make pilot-summary RUNS=\"<output dir> <output dir>\"  Validation loss, grad norm and flags per run from csv_logs (CPU)"
	@echo "    make scale-run SIZE=30m SEED=42 LR=<lr> EPOCHS=100 TRAIN_GPU=<id> EVAL_GPUS=<ids> [PLAN=1]  Train, snapshot, evaluate (detached)"
	@echo "    make scale-run ... CKPT=<full ckpt> | RUN=<interrupted run>  Continue from a checkpoint / resume (RESUME=auto)"
	@echo "    make scale-status RUN=<id> / scale-stop RUN=<id>  Verified state of a scaling run / stop it"
	@echo "    make scale-pilot SIZE=30m LRS=\"<lr> ..\" GPUS=\"<id> ..\" EPOCHS=10 SEED=42  One pilot per LR; scale-pilot-pick SIZE=30m"
	@echo "    make train CONFIG=pretraining_config_protein_only EPOCHS=500 SEED=42  Protein-only (outputs/protein_only/)"
	@echo "    make check-epoch-plan CONFIG=pretraining_config_protein_only  Epoch plan fits epoch_num_batches?"
	@echo "    make seen-counts OUT=<new dir> [CONFIG=<config>] [SEED=42] [EPOCHS=100]  Planned visits per dataset and example (CPU, detached)"
	@echo "    make verify-data EXPECTED=<yaml> [CONFIG=<config>] [REPORT=<new json>]  Training data matches the expected inventory? (CPU)"
	@echo "    make train CONFIG=m CORPUS=clean CORPUS_MANIFEST=<json>  Skip the manifest's graphs (also check-epoch-plan, eval-pretrain)"
	@echo "    ... CORPUS_MANIFEST_SHA256=<digest>                      Clean control: refuse any other manifest or an unrecorded scope"
	@echo "    make test-unit                       Run the complete unit-test suite"
	@echo "    make env-check [ENV_CHECK_ARGS=--warn]  Compare the active environment with environment/lock.txt (CPU)"
	@echo "    make eval-pretrain CKPT=<ckpt> SPLIT=test GPU=<id> OUT=<new dir>  Offline checkpoint eval (GPU)"
	@echo "    make eval-counterfactual CKPT=<ckpt> SPLIT=test GPU=<id> OUT_ROOT=<new dir>  UniMol counterfactual sweep (GPU)"
	@echo "    make eval-counterfactual-coconut CKPT=<ckpt> SPLIT=test GPU=<id> OUT_ROOT=<new dir> [PLAN=1]  COCONUT counterfactual sweep (GPU)"
	@echo ""
	@echo "  Downstream (see downstream/README.md):"
	@echo "    make ds-prepare [TASKS=all|molnet|ec,..] [EXCLUDE=\"reaction mn_pcba\"] [WORKERS=N] [PLAN=1]"
	@echo "                                         Download + process the data of the selected tasks (CPU, network, detached)"
	@echo "    make ds-run MODEL=<snapshot|ckpt> [NAME=<name>] GPU=<ids> [TASKS=all|molnet|npass|rnalig|ec,go_mf,..] [PLAN=1]"
	@echo "                                         Embed + probe + ledger for one model (GPU, detached)"
	@echo "                                         HEADS=linear,mlp,finetune adds fine-tuning; HEADS=finetune alone skips the probes"
	@echo "    make ds-ecfp [TASKS=all|molnet|npass|mn_bbbp,..] [PLAN=1]   ECFP4 fingerprint baselines of the MoleculeNet and NPASS tasks (CPU, detached)"
	@echo "    make ds-probe-sweep MODEL_ID=<snapshot> EMBEDDINGS_ROOT=<outputs root> SWEEP_ROOT=<new dir> [PLAN=1]   Pooling / probe-setting sweeps on cached embeddings (CPU, detached)"
	@echo "    make ds-status                       Recent ds-* logs with their EXIT_CODE"
	@echo "    make ds-snapshot CKPT=<ckpt> NAME=<snapshot> ALIAS=current_best"
	@echo "    make ds-download TASK=ec / ds-process TASK=ec WORKERS=16   (data, explicit decision)"
	@echo "    make ds-validate TASK=go_mf          Re-check downloaded labels/splits (read-only)"
	@echo "    MoleculeNet: make ds-download TASK=mn_bbbp (one archive for all mn_* tasks)"
	@echo "         make ds-process TASK=mn_<bbbp|bace|clintox|tox21|toxcast|sider|hiv|pcba|muv|esol|freesolv|lipo|qm7|qm8|qm9>"
	@echo "    RNA-ligand: make ds-download TASK=rnalig_robin (one archive for both); make ds-process TASK=rnalig (CPU)"
	@echo "         make ds-embed TASK=rnalig_robin MODEL=<snapshot> GPU=<id> SPLIT_TAG=random|rna|mol|both   (probe: SPLIT_TAG too)"
	@echo "    NPASS: make ds-download TASK=npass_ptp1b (one CSV for all npass_* tasks)"
	@echo "         make ds-process TASK=npass_<ptp1b|ache|cox2|hivrt|tyrosinase|cyp3a4|mrp4|cox1> (or TASK=npass for all 8; one split per seed)"
	@echo "         make ds-embed TASK=npass_ptp1b MODEL=<snapshot> GPU=<id> SPLIT_TAG=seed0   (per-seed split; probe and finetune use SEEDS)"
	@echo "    make ds-embed TASK=ec MODEL=<snapshot> GPU=<id> [RANDOM_INIT=1]   (GPU)"
	@echo "    make ds-probe TASK=ec MODEL_ID=<id> HEAD=linear|mlp"
	@echo "    make ds-finetune TASK=ec MODEL=<snapshot> GPU=<id> [RANDOM_INIT=1] [PLAN=1]   (one GPU, long; every task)"
	@echo "    make ds-report TASK=ec / make test-downstream"
	@echo "    make ds-ledger-add OUTPUTS_ROOT=<dir> / ds-ledger-report / ds-compare A=<m> B=<m>   (results ledger, CPU)"
	@echo "    make ds-ledger-annotate SELECT=.. STATUS=.. REASON=..   Mark ledger rows superseded/caveat (CPU)"
	@echo "    make ds-ledger-verify / ds-summary / ds-missing   Check the ledger; summary and missing-cell reports"
	@echo "    make ds-ledger-recompute MODEL=<m> CONTROL=<m> DATA_REVISION=<rev>   Recompute macro AUPR from predictions"
	@echo "    make ds-leakage LEAK_TASK=go REFERENCE=<name> ...   Record split/pretraining overlap (see Makefile header)"
	@echo "    make ds-fetch-models BASELINES=\"<name> ...\"|all   Download pinned baseline weights into MIND_MODELS_ROOT"
	@echo "    LBA: make ds-download TASK=lba / ds-process TASK=lba"
	@echo "         make ds-embed TASK=lba MODEL=<snapshot> GPU=<id> [SPLIT_TAG=identity30] [REPRESENTATION=joint]"
	@echo "         make ds-probe TASK=lba MODEL_ID=<id> HEAD=mlp [SPLIT_TAG=identity30] [REPRESENTATION=joint]"
	@echo "    RSR: make ds-download|ds-validate|ds-process TASK=rsr WORKERS=8   (RNA; then ds-embed/ds-probe/ds-finetune TASK=rsr)"
	@echo "    SS:  make ds-download TASK=ss_q3 [SS_ARGS=--records-only] / ds-process TASK=ss_q3 (ss_q8 shares the data; CB513 Q3/Q8)"
	@echo "    make stop GPU=6 [PLAN=1]             Stop your training on GPU 6 (PLAN=1 only lists it)"
	@echo "    make status                          Show all processes + GPUs"
	@echo "    make logs                            List recent log files"
	@echo ""
	@echo "  Data Processing:"
	@echo "    make build-edge-free DOMAIN=protein MANIFEST=.. RAW_DIR=.. DEST_PREFIX=.. CHUNK_SIZE=4000"
	@echo "                                         Raw -> edge-free chunks (detached, no defaults)"
	@echo "    make rna-prepare RELEASE=2025-10 DEST=<new dir> [WORKERS=24] [RESUME=1]"
	@echo "                                         RNA3DB release -> raw_structures + manifest (detached, CPU)"
	@echo "    make build-coconut INPUT=<sdf|zip> DEST_PREFIX=.. WORKERS=32"
	@echo "                                         Raw COCONUT SDF -> recorded chunks (detached, no overwrite)"
	@echo "    make build-unimol INPUT=\"<train.lmdb> [<valid.lmdb>]\" DEST_PREFIX=.. WORKERS=32"
	@echo "                                         Raw Uni-Mol LMDB -> recorded chunks (detached, no overwrite)"
	@echo "    make compare-unimol INPUT=<lmdb> CHUNKS=<chunk dirs> NUM=100 REPORT=<new json>"
	@echo "                                         First N chunk samples vs. rebuilt from the LMDB (detached)"
	@echo ""
	@echo "  CONFIG shortcuts: m=multidomain_1m_coconut, f=fast"
