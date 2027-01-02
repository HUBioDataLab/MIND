# Downstream evaluation

Frozen-encoder probes, fine-tuning, a random-init control and ESM-2 baselines
for MIND encoders.

| Task | Kind | Data | Primary metric |
|---|---|---|---|
| `ec` | multi-label, 538 EC terms | DeepFRI/GearNet split, 15,550 / 1,729 / 1,919 chains, test cutoffs 30/40/50/70/95 % | Fmax (higher) |
| `go_mf` / `go_bp` / `go_cc` | multi-label, 489 / 1,943 / 320 GO terms | DeepFRI nrPDB-GO split as packaged by TorchDrug (Zenodo 6622158 GeneOntology.zip), test cutoffs 30/40/50/70/95 % | Fmax (higher) |
| `fold` | multi-class, 1,195 SCOPe 1.75 folds | GearNet Fold3D (Zenodo 7593591, fold3d.zip, CC BY 4.0), 12,312 / 736 / 718 / 1,272 / 1,254 (train / valid / test_fold / test_family / test_superfamily) | accuracy, one per test split |
| `reaction` | multi-class, 384 EC numbers | IEConv ProtFunct (github.com/phermosilla/IEConv_proteins, Google Drive archive), 29,215 / 2,562 / 5,651 | accuracy |
| `ss_q3` / `ss_q8` | per-residue multi-class, 3 (helix / strand / coil) / 8 (DSSP) classes | TAPE / PEER release of the NetSurfP-2.0 data (S3 `secondary_structure.tar.gz`), train 8,678 / valid 2,170, test CB513 513 / TS115 115 / CASP12 21 chains, mapped to RCSB structures | per-residue accuracy (Q3 / Q8) on CB513, macro-F1, coverage |
| `thermostability` | regression, melting temperature Tm in degrees Celsius | FLIP Human-cell split of the Meltome Atlas (HepG2; github.com/J-SNACKKB/FLIP, `splits/meltome`): 5,149 / 643 / 1,366 rows (train / valid / test), 7,115 distinct UniProt accessions, structures from AlphaFold DB (v6) | Spearman rho (higher); Pearson r, RMSE and MAE in degrees Celsius |
| `lba` | regression, pK | ATOM3D LBA (PDBbind 2019 refined, 4,463 complexes), 30 % split 3507/466/490, 60 % split 3563/448/452 | RMSE (lower) |
| `rsr` | ranking regression, RMSD of 3D RNA models | ATOM3D RNA Structure Ranking (Zenodo 4961085, candidates split by time): FARFAR2-Puzzles models of 21 RNA-Puzzles, 12,479 / 4,000 / 4,000 models (train / val / test; 13 / 4 / 4 puzzles) | mean per-puzzle Spearman (higher) |
| `mn_bbbp` ... `mn_qm9` (15 MoleculeNet tasks) | `multilabel_masked` (BBBP, BACE, ClinTox, Tox21, ToxCast, SIDER, HIV, PCBA, MUV) or `multitarget_regression` (ESOL, FreeSolv, Lipo, QM7, QM8, QM9) | Uni-Mol LMDB release, scaffold split as shipped; first conformer, hydrogens dropped, no cropping | ROC-AUC + PRC-AUC (classification); RMSE + MAE (regression; primary: RMSE for ESOL/FreeSolv/Lipo, MAE for QM7/QM8/QM9; QM9 has three targets, HOMO, LUMO and gap, in Hartree) |
| `npass_ptp1b`, `npass_ache`, `npass_cox2`, `npass_hivrt`, `npass_tyrosinase`, `npass_cyp3a4`, `npass_mrp4`, `npass_cox1` (8 NPASS tasks) | `multitarget_regression`, one target | NaFM data release (Figshare 10.6084/m9.figshare.28980254.v1, `regression_data.csv`; license not stated by the source, verify before redistribution), 612 / 341 / 189 (paper: 190) / 186 / 186 / 178 / 177 / 140 molecules; random 80/10/10 split of the NaFM reference code, one per seed (0, 1, 2); RDKit ETKDGv3 + MMFF94 conformer, hydrogens dropped | RMSE (primary) + MAE |
| `rnalig_robin`, `rnalig_biosensor` | `pair_classification`, one 0/1 label per (RNA, ligand) pair | GerNA-Bind release (Zenodo 17770641, `data.tar.gz`, CC-BY-4.0 record): Robin 26 RNAs x 1,908 ligands, 46,557 pairs; Biosensor 191 RNAs x 89 ligands, 16,999 pairs; four shipped splits per data set (random, RNA, mol, both), RNA graphs from the RhoFold+ models of the release | pooled test ROC-AUC (higher), PRC-AUC extra |

## Quick use

Two locations are set outside the code: `MIND_DATA_ROOT` (where task data is downloaded and processed, laid out as
`<MIND_DATA_ROOT>/downstream/<task>/...`) and `MIND_RESULTS_ROOT` (the results ledger and all generated reports). Pass
them as environment variables or as Make variables, or keep them in an untracked `local.mk` (see the Makefile header).
Baseline weights (ESM-2, SaProt) are fetched with `make ds-fetch-models BASELINES="<name> ..."` into `MIND_MODELS_ROOT`.

```bash
make ds-prepare [TASKS=all|molnet|ec,go_mf,...] [EXCLUDE="reaction mn_pcba"] [PLAN=1]   # all data steps in one run
make ds-download TASK=<task>                 # one task: fetch and verify the source data (CPU, network)
make ds-process TASK=<task>                  # one task: build the processed files (CPU)
make ds-run MODEL=<snapshot | path/to.ckpt> NAME=<snapshot> GPU=0 PLAN=1   # print the plan, write nothing
make ds-run MODEL=<snapshot | path/to.ckpt> NAME=<snapshot> GPU=0 TASKS=mn_bbbp,mn_bace
make ds-status                               # state of this month's ds_* logs
```

`ds-run` embeds, probes, adds the results to the ledger and regenerates the reports. Results are stored under
`$MIND_RESULTS_ROOT/reports`: `summary.md` (primary metric per task and head, counts of missing cells),
`missing_cells.md` and `missing_cells.csv` (every missing cell with its category and the command that fills it),
`tasks/<task>.md|csv` (every metric the catalog requires, such as ROC-AUC and PRC-AUC or RMSE and MAE) and
`timeline/<task>.md|csv`. Details are in "One command per model" below.

## Pipeline

| Step | Command | Kind |
|---|---|---|
| download | `python -m downstream.tasks.<task>.prepare download` | data processing, CPU, network |
| process | `python -m downstream.tasks.ec.prepare process --workers 16` / `...lba.prepare process --threads 8` | data processing, CPU |
| snapshot | `python -m downstream.common.registry snapshot <ckpt> <name>` and `... alias current_best <name>` | file copy, CPU |
| embed | `python -m downstream.embed --task <task> --model <snapshot> [--random-init]` | GPU inference |
| ESM-2 | `python -m downstream.embed --task ec --model esm2_t12_35M_UR50D --hf-cache-dir DIR` | GPU inference |
| Foldseek 3Di | `python -m downstream.baselines.foldseek_3di --task ec --foldseek BIN --threads 16` | data processing, CPU |
| SaProt | `python -m downstream.embed --task ec --model saprot_650m_pdb --hf-cache-dir DIR` | GPU inference |
| probe | `python -m downstream.probe --task <task> --model-id <id> --head linear\|mlp [--pooling P] [--random-init]` (`--random-init` for a `<snapshot>.random_init` id; pair tasks take the init mode from this flag only) | CPU training |
| fine-tune | `python -m downstream.finetune --task <task> --model <snapshot> [--random-init]` | GPU training, one GPU |
| report | `python -m downstream.report --task <task>` | CPU |
| ledger | `python -m downstream.ledger add --outputs-root DIR`, `downstream.ledger_report report`, `downstream.ledger_compare --a A --b B` | CPU, writes only under `$MIND_RESULTS_ROOT` |

For `lba`, `embed`, `probe` and `finetune` also take `--split-tag identity30|identity60`;
`embed` and `probe` additionally take `--representation joint|separate`. Each
combination writes its own embeddings and results directory.

The `npass_*` tasks have one split per seed: the tag `seed<k>` is the split of run seed `k` (and the model
initialization uses seed `k` too). `embed` needs `--split-tag seed<k>` (embeddings `<tag>.<split>`); `probe` and
`finetune` take the tag from each seed in `--seeds` (an explicit `--split-tag` must agree with it); `ds-run` and
`ds-ecfp` schedule one job per tag.

Training-like steps (embed, probe, fine-tune) are user-run through Make targets.

### Fine-tuning

`downstream.finetune` trains encoder and head together for every task kind, with the probe's loss, validation score and
evaluation function (`downstream.probe.evaluate_task`), so a `finetune` row in the results ledger carries the same
metrics as the probe rows of that task (EC/GO Fmax per identity cutoff and AUPRs, GO's IC-binned AUPR, Fold/Reaction
accuracy per test split, LBA RMSE/Pearson/Spearman, RSR per-puzzle and global Spearman/Pearson, MoleculeNet ROC-AUC/PRC-AUC or RMSE/MAE with the QC subsets).
MoleculeNet classification uses BCE over the labelled cells only (NaN = missing); MoleculeNet regression standardizes
the targets with train statistics and reports errors in the original units. Settings come from the `finetune` block of
each `task.yaml` (`downstream/finetune_settings.py` resolves them): AdamW, `lr_encoder` (pretrained encoder) below
`lr_head`; gradients clipped to `grad_clip_norm` 0.5 (the pretraining value); `--random-init` trains the same
architecture from untrained weights (seeded with the run seed) with `lr_encoder_random_init`; `epochs` epochs
(`patience: null`), the epoch with the best validation score is kept and evaluated on the test split(s); seeds 0, 1, 2.
As in the probe, the head reads pooled features standardized with the train mean / std, taken once from the initial
encoder and kept as fixed head buffers (saved in `head.pt`). A batch holds at most `max_atoms_per_batch` graph nodes
and, for MoleculeNet, at most `max_samples_per_batch` 32 molecules (the per-process batch of the Uni-Mol recipe;
without it a 15,000-node budget packs hundreds of molecules into one step). MoleculeNet per-dataset changes live in
`finetune_overrides` of its task.yaml (PCBA: 20 epochs; the others keep 50). Validation and test scoring use
deterministic CUDA kernels, training does not. `run.log` gives the train and validation seconds of every epoch and
notes when the best epoch is the last one (the arm may still have been improving). `--lr-encoder`, `--lr-head`,
`--weight-decay`, `--mlp-dropout`, `--pooling` (one of the task's `embedding.poolings`), `--epochs`, `--patience`,
`--lr-schedule {constant,cosine,plateau}` and `--warmup-ratio` override the file and are recorded in `config.json`
(the schedule keys only when they differ from the default constant lr without warmup, so older records still match); ds-run reports seeds trained with overrides as other settings, so
use a separate `OUTPUTS_ROOT` for such trial runs.
Learning-rate schedules (`downstream/lr_schedule.py`, off by default) scale the encoder and head rates together:
`--warmup-ratio r` ramps linearly from 0 to the peak over `r` of the planned optimizer steps; `cosine` then decays the rate
to 0.1x of the peak at the last planned step; `plateau` halves it (factor 0.5, patience 3 epochs, minimum 1e-6) when the
validation score that selects the best epoch has not improved, stepped once per epoch after validation (not combinable
with warmup). Planned steps = `epochs` x steps per epoch, counted before training with the epoch-0 batching; an early stop
does not shorten the plan. `run.log` prints the rates each epoch starts with.
All requested seeds are checked before training, and `metrics.json` is written last and atomically (it marks a
finished seed). One process uses one GPU; there is no multi-GPU path. `make ds-finetune TASK=<task> MODEL=<snapshot> GPU=<id> [RANDOM_INIT=1] [SEEDS="0 1 2"]
[OUTPUTS_ROOT=<dir>] [FT_ARGS="--epochs 2"]` runs one task detached; `make ds-run ... HEADS=linear,mlp,finetune` (or
`HEADS=finetune`) runs it for every task (below).

### MoleculeNet (`mn_*`)

`make ds-download TASK=mn_esol` fetches the Uni-Mol MoleculeNet archive (size and checksums pinned in
`downstream/tasks/molnet/task.yaml`, verified after the download) and extracts it; all 15 tasks share one archive.
`make ds-process TASK=mn_esol` (and `ds-validate`, a read-only dry run) reads the extracted Uni-Mol LMDB files. Output: `<source_root>/<task>/processed/<revision>/{train,valid,test}.pt` plus `qc_<split>.json/.tsv`
and a `provenance.json`. Rules (`downstream/tasks/molnet/task.yaml`): first of the 11 conformers; hydrogens dropped;
no atom-count cropping; molecules are never dropped for chemistry reasons but flagged and counted (flat conformers,
rare elements mapped to id 119, one heavy atom, no heavy atom, more than 256 heavy atoms). A molecule left with no
heavy atom is kept but cannot be embedded: loading its graph raises. Missing classification labels (-1 in the LMDB) become
NaN with a mask. Coordinates are stored in Angstrom: every dataset declares the unit of its LMDB coordinates in
`task.yaml` (`coordinate_unit`, no default; QM7 stores Bohr and is converted by 0.529177210903), and processing stops
when the median nearest-neighbour distance of a split is outside `plausible_median_nn_angstrom` (1.0-2.0; the real
sets give 1.37-1.46; QM9 stores Angstrom and gives 1.42-1.43), naming the task. QM7 is processed revision `v2` (the other 14 stay `v1`); a QM7 `v1` file is
refused at load time. The ligand graph is the one of the LBA "separate" ligand path (`dataset_type="unimol"`, 5 A radius, 64
neighbours). The probe trains a masked BCE head (classification) or a masked MSE head on train-standardized targets
(regression), selects the epoch by the primary metric and also reports the QC-flagged subsets of the test set.
`downstream.finetune` fine-tunes both kinds with the same losses and metrics. Embedding with a MIND checkpoint requires CUDA and a checkpoint trained with
`geometry_neutral_virtual_slots` (protein flag set).

### RNA-ligand binding (`rnalig_*`)

Binding specificity of the Robin and Biosensor data sets of the GerNA-Bind release: is a given RNA / small molecule pair a
binder. `make ds-download TASK=rnalig_robin` fetches the pinned archive once for both tasks (size, md5 and sha256 pinned in
`downstream/tasks/rnalig/task.yaml`). A new download is written to `data.tar.gz.partial` under a lock file and gets its final
name only after the pins verify. The archive is read in one streaming pass that extracts only the CSVs, fasta, relaxed PDB
models and logs into a staging directory, together with `MANIFEST.json` (size and sha256 of every extracted file, read from the
verified archive) and `archive_members.tsv` (what was skipped); one rename publishes the staging directory as
`<source_root>/raw/extracted`. Every other archive member, the pickles in particular, is neither extracted nor loaded. An
existing tree is checked against its manifest (rebuilt from the archive when only the manifest is missing, and the tree must
then match it file by file), and `validate` and `process` verify the tree against the manifest first, so edited CSVs or models
fail even when every count and split axis still holds. `download --recover` (`python -m downstream.tasks.rnalig.prepare download
--task rnalig_robin --recover`) removes the leftovers of an interrupted download or extraction. `make ds-validate TASK=rnalig_robin`
is the read-only check (CSV schema and labels, identical pair sets of the random / RNA / mol files, `both` a subset, the RNA
axis disjoint in the `rna` and `both` splits and the ligand axis disjoint in `mol` and `both`, fasta, model-vs-fasta
sequence, RNA completeness, SMILES); a data set whose counts are not pinned prints the block to paste into task.yaml and
`process` refuses to run before. `make ds-process TASK=rnalig` writes
`<data_root>/processed/entities/<revision>/{rna,ligand}.pt` (one compact RNA graph per RNA and one RDKit ETKDGv3 + MMFF94
conformer per SMILES, hydrogens dropped, all fragments kept, a failed embedding kept as flat 2-D coordinates and counted) and
per split tag `processed/<tag>/<revision>/{train,valid,test}.pt` (indices and labels), with `qc_<split>.json/.tsv`.

Limits of the ligand input: the conformer is the NPASS routine (ETKDGv3 seed 0, one thread, MMFF94; a molecule without MMFF
parameters keeps the ETKDG geometry and a not-converged optimization keeps the coordinates it stopped at), and the fragments
of a salt share one spatial graph, so their relative placement is arbitrary conformer geometry; whether results depend on
it was not measured.

The CSV `rna` column is the sequence (the id comes from the fasta) and the ligand is its SMILES. RNA structures are
single-sequence RhoFold+ predictions and ligands are one conformer each: there is no complex, so the task tests whether the
pooled RNA and ligand embeddings carry binding information, not binding geometry. Each pair is embedded as `[r, l, r*l]`
(pooled RNA vector, pooled ligand vector, their product; the distinct RNA and ligand graphs of a split are encoded once each).
`embed` and `probe` take `--split-tag random|rna|mol|both` (required); the protocol of a result is `<head>_probe.<tag>`;
`ds-run` schedules the four tags. Before a head is fitted, `probe` ties every embedding file to the processed split it claims
to come from (task, checkpoint, split tag, split, processed file hash, entity-file hashes, and pair ids, labels and both entity
index arrays equal to the processed split, in order), requires no pair shared by two splits and the entity axes disjoint that
the tag promises; `ds-run` applies the same sidecar checks before it reuses an embedding, and the ledger refuses results whose
split tag, protocol and embedding records disagree. Fine-tuning of pair tasks is not implemented: naming such a task together
with the `finetune` head is an error, and `TASKS=all` with `finetune` skips the pair units with an "unsupported mode" line.

The split tags are the shipped ones; their names are not guarantees beyond the checked axes. The `random` tag is not pair-random:
in Robin, the validation split has 1 of 394 ligand ids (1 of 7,449 pairs) in train, while 80.4 % of the test pairs have a
ligand that occurs in train (1,506 of 1,896 test ligands) and every RNA occurs in train; Biosensor `random` is the mirror
image on the RNA axis (1 of 39 validation RNAs in train, 153 of 191 test RNAs, 79.2 % of the test pairs). The `rna`, `mol` and
`both` tags keep the named axes disjoint across all three splits (checked at `validate`); the homology and fingerprint thresholds
behind them are not documented, and the other axis is shared between the splits.

Reading the numbers: the headline is the pooled test ROC-AUC over all pairs of a split (PRC-AUC is an extra; it depends on the
class balance, which differs between splits). Every probe result also stores four prior baselines under `test.subsets`: the
train positive rate of the pair's RNA (`baseline_rna_rate`) and of its ligand (`baseline_ligand_rate`), each with its count of
unseen test pairs (an entity absent from train gets the global train rate), and the same head on `l` or `r` alone
(`baseline_ligand_only`, `baseline_rna_only`). They need no structure; they are required cells of the catalog (a baseline that
cannot be scored carries its reason), appear next to the headline in `summary.md` and in the task tables, and `make ds-report
TASK=rnalig_robin` prints them in the same row as the model's ROC-AUC. Robin has 26 RNAs, so on the random and mol splits an
RNA-identity lookup already scores about 0.64; Biosensor has 89 ligands, and the ligand frequency prior alone scores 0.84 on
`random` and 0.78 on `rna`. Confidence intervals and `ds-compare` bootstraps over pairs are not valid (pairs share RNAs and
ligands); the comparison reports no bootstrap interval for these tasks. Literature rows are RiboSphere's reproductions of each
baseline (end-to-end training with the authors' recipes, seed count not reported, different protocol), shown beside the
results of the matching split tag; the Robin release counts differ from the paper text (46,557 pairs and 1,908 ligands against
46,052 and 1,893), so equal split names do not make the test populations the same.

`downstream/common/sequence_leakage.py` screens the RNA sequences against the pretraining RNA chains (data audit, run on request).
`--mode exhaustive` (default) aligns every query against every chain (guarantee: the score-optimal local alignment of each pair
is checked against the identity and coverage thresholds); `--mode heuristic` prefilters by shared k-mers and reports
`no_hit_detected` with its parameters, which is weaker than "unseen". The plan rows must be the positions of each chunk exactly
once and carry the chunk's own ids.

### NPASS (`npass_*`)

Eight natural-product bioactivity regressions of the NaFM paper (Table 2). `make ds-download TASK=npass_ptp1b` fetches
the 0.46 MiB `regression_data.csv` (url, size, md5, sha256 and row count pinned in `downstream/tasks/npass/task.yaml`; a
difference stops the run) into `<source_root>/raw`, shared by the eight tasks. `make ds-process TASK=npass_ptp1b` (or
`TASK=npass` for all eight; `ds-validate` is the read-only dry run) selects the rows of the target id, splits them with
the NaFM reference code's rule (`np.random.default_rng(seed).permutation`, `round(0.8 n)` / `round(0.1 n)` / rest) once for
each seed 0, 1, 2 (split tags `seed0`, `seed1`, `seed2`), builds one
RDKit ETKDGv3 conformer with explicit hydrogens and seed 0 per molecule (shared by the tags), MMFF94-optimizes it and
drops the hydrogens. Output:
`<source_root>/<task>/processed/<tag>/v1/{train,valid,test}.pt`, `qc_<split>.json/.tsv`, `provenance.json` (a record per tag;
`--tags` selects tags, an existing file is never overwritten and the call raises before writing anything). Every processed split
must have exactly the size the rule gives for the target's row count, and the three splits of a tag must partition the rows. The payload and loader
are the MoleculeNet ones, so `embed`, `probe`, `finetune` and the ECFP4 baselines (`make ds-ecfp TASKS=npass`) apply
unchanged; `TASKS=npass` selects the family in `ds-run`.

Every molecule is kept. One whose embedding fails (also after a retry with random start coordinates) gets flat 2-D
coordinates, the flag `all_conformers_flat`, and is counted and listed in `qc_<split>.json` / `.tsv`; the test subsets
report it separately. MMFF outcomes (converged, not converged, no parameters) are counted. The counts must equal the
pinned ones: 7 targets equal the paper's Table 2, COX-2 has 189 molecules in the release against 190 in the paper (the
cause is not documented; `count_note`).

What the primary sources fix and what they do not (details in the `task.yaml` header): the data file, the per-target
counts and the reference code's random 80/10/10 split are established; the reference code draws the split from the run
seed, and so does the benchmark here: seed `k` trains and tests on the split of tag `seed<k>`, and the results of the three
seeds are the three repeats of a cell (the ledger groups the tags into one setting, `split_replicates` in the catalog), so the
standard deviation includes split-to-split variance as in the paper's repeats. The paired bootstrap of `ds-compare` is
undefined for these tasks (the test molecules differ between seeds); the report says so. The unit and transform of `activity_value`, the NPASS activity type and filtering behind the file, the paper's seed
list and the split of its Table 2 are not stated anywhere (the paper says only "three random seeds"); errors are therefore
in the unit of that column. The paper's seed list is unknown (here 0, 1, 2), so the draws can differ from the paper's, and literature numbers
are comparable in protocol shape only (our probe or fine-tune recipe, conformer graphs).

### Thermostability (`thermostability`)

Melting temperature of a human protein (Tm, degrees Celsius), the thermostability benchmark of SaProt. `make ds-download
TASK=thermostability` fetches two pinned FLIP files (commit, size and sha256 in `downstream/tasks/thermostability/task.yaml`;
a difference stops the run) into `<source_root>/raw/flip`, reads `splits/human_cell.csv` (columns `sequence`, `target`, `set`,
`validation`; the rows flagged `validation` are the valid split) and gives every row its UniProt accession from the Meltome FASTA
(header `<accession>_<run name> MELTING_POINT=<Tm>`), matched by sequence and Tm; a row with no or two accessions raises. It
writes `splits/<split>.tsv` and then fetches `AF-<accession>-F1-model_v6.pdb` of every accession from AlphaFold DB under
`raw/afdb`: resumable, at most 3 requests per second over all workers (every worker pauses after an HTTP 429), one line per
accession in `fetch_manifest.jsonl` (url, sha256, size, `Last-Modified`, `ETag`, one-letter model sequence, mean pLDDT).
An accession with HTTP 404 (no AFDB model) is a counted drop; other failures above `qc.max_download_failure_fraction`
exit 1 and are retried on the next run. The file server refuses the default HTTP client agent, so the fetcher sends its own.
`make ds-validate TASK=thermostability` re-checks pins, split tables, manifest and file hashes without writing.

`make ds-process TASK=thermostability` builds `<data_root>/processed/<revision>/{train,valid,test}.pt` with the EC code path
(14-slot protein graph, missing-atom policy of `task.yaml`). Rows keep FLIP's counts; an accession in several rows gets the
sample ids `<accession>__1`, `<accession>__2`. Nothing is dropped silently: a protein with no AFDB model, one whose model
sequence differs from the Meltome sequence (selenocysteine, an updated UniProt sequence, a fragment model of a protein over
2,700 residues) and every processing failure get a status and reason in `qc_<split>.tsv` / `.json`, and a split above
`qc.max_failed_chain_fraction` (or without any kept protein) is not written. A protein longer than 1,024 residues (the
pretraining cap) is cut into contiguous equal windows of at most 1,024 residues (`length_policy: crop_windows`); its
embedding is the residue-weighted mean of the window embeddings and fine-tuning gives every window the protein's label.
About 14 % of the FLIP rows are longer than 1,024 residues; `skip` would drop exactly those proteins, so it is not used.

The head and fine-tuning fit Tm standardized with the train mean and std (`standardize_targets: true`, opt-in; LBA keeps its raw pK
targets); predictions, RMSE and MAE are in degrees Celsius, the epoch is chosen by the validation RMSE and the headline is
the test Spearman rho. `make ds-leakage LEAK_TASK=thermostability REFERENCE=protein_1m NAMESPACE=uniprot ...` compares the
accessions with the AFDB pretraining plan (the ids are UniProt accessions, so no map is needed); the pretraining set holds one
representative per sequence cluster, so a homologous or identical sequence under another accession is not found by id. The
checked-in sequence screen (`downstream/common/sequence_leakage.py`) is RNA-only.

Which split the literature uses: the rows above are the FLIP split. The SaProt paper reports the FLIP Human-cell split
restricted to proteins with a structure (5,056 / 639 / 1,336 as train / valid / test per its appendix; these counts were not
re-checked here). The later Hugging Face release of SaProt (`SaProtHub/Dataset-Thermostability-FLIP`, 6,722 proteins with an
AlphaFold model) is a separate set re-split 5,310 / 706 / 706 at 70 % structure similarity; its test proteins are not the FLIP
test proteins. Which of the two sets produced a given SaProt README number is not established here, so the literature rows in
`downstream/report.py` are not directly comparable with MIND's rows. A row marked `unchecked` there takes its number from the
paper table and not from the README; the label covers the source of the number only, not its split or protocol.

SaProt (`saprot_650m_pdb`, `saprot_650m_af2`, `saprot_35m_af2`) sees the residues
MIND kept, one `<AA><3Di>` token each; the 3Di state comes from Foldseek on the
same structure file, aligned to the kept residues without mismatches (rules in
`downstream/baselines/foldseek_3di.py`). Residues MIND masks for an incomplete
sidechain, and residues without a Foldseek state, get SaProt's unknown-structure
letter `#`; the amino acid is kept. The 3Di cache lives in `<data_root>/foldseek_3di_<processed_revision>/`
and is valid for that processed revision only.

## Contracts

- `downstream/tasks/ec/task.yaml` must name a missing-atom policy explicitly
  (`missing_atoms`); processing stops if it is absent or unknown.
  See `downstream/common/missing_atoms.py` for `strict`,
  `drop_residue_missing_backbone` + `mask` / `drop_chain_if_fraction_above`.
- Experimental structures never reach `ProteinAdapter` unchecked: its 14-slot
  routine pads a missing sidechain atom with V and shifts later atoms into wrong
  slots. (Its raw-file entry, `convert_to_universal`, used by the pretraining
  builders, refuses any incomplete or unknown residue with a `ValueError`.)
  Incomplete residues are masked like a pretraining MLM block (all 14 slots,
  mask token 0, sidechain slots latent) or the chain is dropped.
- `block_idx` of a chain graph is the residue's position in the parsed chain, so a
  residue dropped for a missing backbone atom leaves a gap and Tier-1 sequence edges
  join only true sequence neighbours. Processed files built before this rule (no
  `block_index` in the schema `source`) are refused at load time.
- Graphs are built with the training functions (`_standardize_residue_to_14_atoms`,
  `_universal_to_pyg`, `preposition_visible_virtuals`, edge-free encode/decode,
  `attach_runtime_template_metadata`, protein random edges under a fixed per-chain seed).
- Only the ESA node states are used; a PMA graph embedding (checkpoints with a `P` layer) is untrained.
  Pooling covers real atoms the encoder saw with their true type
  (`active_node_mask & ~mlm_mask`): `mean_atoms`, `ca`, `mean_residues`.
- Chains longer than 1024 residues are skipped and recorded (`length_policy: skip`)
  or split into contiguous windows (`crop_windows`).
- Each processed split has a per-chain QC table (`qc_<split>.tsv`) and summary
  (`qc_<split>.json`); above `qc.max_failed_chain_fraction` the split is not written
  and the command exits 1.

## Layout

Data (outside Git): `<data_root>/downstream/<task>/<modality>/{raw,processed,splits,provenance.json}`.
`processed_revision` in `task.yaml` (EC and GO: `v3`; Fold, Reaction and MoleculeNet QM7: `v2`) is appended to the processed
directory name. EC/GO v2 reads PDB chain ids of two or three characters, which the unsuffixed revision dropped as
`parse_error`; EC/GO v3 and Fold/Reaction v2 keep the sequence gap of dropped residues in `block_idx` (schema
`source.block_index`), and the earlier directories are refused at load time. Embedding paths carry no data revision,
so `ds-run` reports an embedding built from another processed directory as an error instead of skipping it: embed a
new revision under a new `OUTPUTS_ROOT`. Every `process`
run appends its own record (command, config/input/output sha256, QC summaries) to `provenance.json`.
EC test chains missing from `test_cutoffs.csv` raise, except the documented `test_cutoff_unlisted_chains`.

Models and results (under `outputs/`, or `$MIND_OUTPUTS_ROOT`):

```
models/<snapshot>/{model.ckpt,card.json,hparams.json}   read-only copy, sha256 in card
models/<alias> -> <snapshot>                            e.g. current_best
downstream/<task>/<model_id>/embeddings/<split>.{npz,json}
downstream/<task>/<model_id>/<protocol>.<pooling>/seed<k>/{metrics.json,predictions.npz,head.pt,run.log,config.json}
```

`model_id` is the snapshot name, `<snapshot>.random_init` for the untrained
control, or the ESM-2 / SaProt name. Literature EC numbers in the report are fine-tuned
results under other protocols and are labelled as such.

The untrained control is built from the snapshot's saved config with a fixed seed, so its path names no weights.
Each of its embedding records holds `init_fingerprint`, the sha256 of the initial state dict
(`downstream.common.encoder.init_fingerprint`). `embed` refuses to add a split next to records with another (or no)
fingerprint, `run_all` reports such a cache as an error, and the probe and the ledger refuse splits that disagree.
A fine-tune records the fingerprint of its starting weights in `config.json`. Each ledger row stores it as
`init_fingerprint` (null for pretrained, baseline and evaluation rows). The ledger refuses a frozen-probe control
whose embedding splits disagree on snapshot or init seed, or whose model id is not `<snapshot>.random_init[_s<seed>]`
for them. The reports do not average the random-init rows of one model in one setting when, for the same snapshot,
checkpoint and init seed (each fine-tune seed has its own init seed), two fingerprints occur or a fingerprint occurs
next to rows that record none: each cell of that model shows `UNAVAILABLE:mixed-init-weights` with the reason in a
footnote, and the summary, missing-cell list and `ledger_compare` mark that cell only. A random-init row without the
field lists `init_fingerprint` under missing provenance (†); cells whose rows all lack it keep their mean. Mark the
rows of all but one encoder superseded with `ledger annotate` (selector `init_fingerprint=<value>`, or
`source_metrics_path=<file>` for rows without one). Saved configs that contain
the graph readout layer 'P' keep the initial weights earlier code built for the same seed (see
`Docs/architecture/MODEL_OVERVIEW.md`), so their existing complete caches remain valid.


## LBA (ATOM3D ligand binding affinity)

Target: pK = -log10(Kd or Ki) of a protein-ligand complex. Source: Zenodo record
4914718, md5-pinned in `downstream/tasks/lba/task.yaml`. The LMDB values are
gzip-compressed JSON with `to_dict(orient="split")` DataFrames, read with the
`lmdb` package only; the `atom3d` package is not a dependency. An LMDB's real
length is its `num_examples` key: `stat()["entries"]` is three too large because
of the `id_to_idx` / `num_examples` / `serialization_format` metadata keys.

### Representation

`joint` (default) is the ATOM3D setting: one graph with the pocket and the
ligand, `dataset_type="protein"` so `build_geometry_neutral_graph_view` removes
the visible V padding and rebuilds the radius graph over **every** node of the
graph. That rebuild is what produces the protein-ligand interface edges; the
stored edges are CA-only and cross none of them. Protein and ligand are told
apart by `entity_idx` (0 / 1) and by their node features: pocket atoms sit in
14-slot residue blocks and receive domain-local slot ids 1..14, while each
ligand atom is its own block and therefore receives slot id 0 ("no reliable
fixed slot"), the embedding's padding index. The encoder does **not** read
`entity_idx`; it is used by the LBA poolings and by the QC.

`separate` encodes the pocket (`dataset_type="protein"`) and the ligand
(`dataset_type="unimol"`, radius edges, `pos_code="sm"`) as two graphs and
concatenates the pooled vectors. It has no interface edges, so the gap to
`joint` measures how much the model uses the interaction. Probe-only;
fine-tuning is `joint` only.

### Contracts

- Pocket = every standard residue with at least one atom within 6 A of a ligand
  atom, kept **in full**. Hydrogens count for the contact test and are never
  stored as nodes; that reproduces ATOM3D's own `atoms_pocket` residue set
  exactly. Whole residues mean the 14-slot adapter never shifts atoms into
  wrong slots, so the cutoff itself needs no masking.
- The 600-atom cap counts real heavy atoms (pocket + ligand) and drops whole
  residues farthest-first; it never splits a residue and never truncates the
  ligand. It does not bind on this dataset (max 458 real atoms measured).
- Block ids are sequence-faithful (`chain_ordinal * 1_000_000 + residue index in
  that chain`), so Tier-1 CA edges only join real sequence neighbours and never
  cross chains.
- No explicit ligand bonds. `resolve_bond_sources` reports explicit bonds per
  *graph*, so attaching them would make `_compute_chemical_coordination` drop
  the <=1.85 A distance proxy for every pocket atom too. Pretraining has no
  explicit bonds for proteins or for UniMol, so the proxy is the in-distribution
  choice. `ligand.bonds: explicit` is refused by the config loader.
- Missing atoms use the EC policy: residues missing a backbone atom are dropped,
  a residue with an incomplete sidechain keeps its backbone and has its whole
  14-slot block masked.
- Regression, not multi-label: the head outputs one value, the loss is MSE
  (`probe.loss`, `huber` available), early stopping minimizes validation RMSE,
  and the report prints RMSE / Pearson r / Spearman rho. The shared
  `validation_score` helper returns a higher-is-better number for both kinds
  (`-RMSE` for LBA), so one early-stopping rule covers EC and LBA.


## RSR (ATOM3D RNA structure ranking)

Target: all-atom RMSD (Angstrom) of a candidate 3D model of an RNA to its experimental structure; the task ranks the
candidates of a puzzle. Source: Zenodo record 4961085, `RSR-candidates-split-by-time.tar.gz` (1,269,970,448 bytes, md5
pinned in `downstream/tasks/rsr/task.yaml` from the record API, plus the record's README, LICENSE_SA and split-index
files). Zenodo gives md5 only: `download` records the sha256 of every file in `provenance.json` on the first run and
refuses a later run whose file differs. The LMDB layout is read like LBA's (gzip + JSON or msgpack, `to_dict(orient="split")`
frames, no `atom3d` dependency, pickle refused), but the archive's folder names are not documented, so the three LMDBs
are located by name (`train`, `val`, `test` holding `data.mdb`) and exactly one set must exist.

- Split: ATOM3D's temporal split by puzzle (the models of a puzzle never cross splits). `expected_counts` 12,479 / 4,000 /
  4,000 are the line counts of the record's index files; `download` and `process` compare them with the LMDB
  `num_examples` and stop on a difference. 13 x 1000 would be 13,000 training models: some training puzzle(s) have fewer
  than 1000, per-puzzle counts are in `qc_<split>.json`. The paper text calls the validation puzzles "14-17 (excluding
  16)" (three), the record has four (4,000 models); processing follows the record and `expected_puzzles` (13 / 4 / 4).
- Graph: the RNA training adapter's own 23-slot routine (`downstream/common/rna_graph.py`, a parallel of the protein
  `graph_builder`): hydrogens, the listed placeholder atoms and non-blank/`A` alternate locations are skipped, atom names go through the adapter's
  legacy aliases, residues must be A/C/G/U. Per model, counted in `qc_<split>.tsv`: nucleotides with an incomplete
  backbone (the 5' end has no phosphate; kept, a quarantined block as in pretraining), missing base atoms (not repaired:
  the base slots take the real atoms in priority order and the rest become V at C1', so atoms behind a gap move to an
  earlier slot, as in pretraining), removed unexpected atoms, dropped terminal OP3. A model that cannot be converted
  (unsupported residue, duplicated atom names, bad RMSD, no/mixed puzzle, too few nucleotides) is a counted failure with its
  reason; above `qc.max_failed_structure_fraction`, `qc.max_incomplete_base_fraction`, a puzzle count other than expected or
  a puzzle with no usable model the split is not written and the command exits 1. Puzzle overlap between processed
  splits exits 1. RNA graphs have no random edges, so embeddings do not depend on the seed.
- Ids are `<puzzle>/<LMDB index>`; the puzzle is the first element of the LMDB `id` (the text of a tuple `(puzzle, model)`, e.g. `rna_puzzle_14_bound`; the atoms' `ensemble` column is the model's file name, not the puzzle). The raw
  LMDB id is kept in the QC table and the processed file.
- Metrics (`downstream/common/metrics.py: evaluate_ranking_regression`): per puzzle Spearman and Pearson, averaged over the
  puzzles (`mean_per_puzzle`), and pooled over all models (`global`); `mean_per_puzzle` also has the mean top-1 loss
  (true RMSD of the model ranked first minus the best true RMSD of its puzzle; ATOM3D does not report it) and the
  per-puzzle lists; `global` also RMSE and MAE. A puzzle with an undefined correlation makes that mean `null` with the
  reason, never a mean over the rest. The ledger cells are `(test, mean_per_puzzle|global, spearman_rho|pearson_r)`, the
  same names as the literature file.
- Probe: the head reads the pooled embedding (`mean_atoms`), MSE on the RMSD standardized with train statistics (scores
  are mapped back to Angstrom), epoch selection by the validation mean per-puzzle Spearman. Fine-tuning
  (`downstream.finetune`) uses the same loss, selection and metrics; `finetune.lr_encoder` is 1e-4 (small-task recipe), the
  random-init arm 3e-4. Embedding needs a checkpoint trained with `geometry_neutral_virtual_slots` for RNA (`rna: true`);
  `ds-run` runs `rsr` only for models whose card lists the `rna` domain.
- Commands: `make ds-download TASK=rsr`, `make ds-validate TASK=rsr` (converts 20 models per split, writes nothing),
  `make ds-process TASK=rsr WORKERS=8`; embed / probe / fine-tune take `--task rsr`.
- Read on the real data: json serialization, `scores.rms`, LMDB counts equal the index files; 21 puzzles (13 / 4 / 4;
  `rna_puzzle_2_hack` has 479 models, all others 1000). Rosetta placeholder atoms RPA1/RPA2/RPB1/RPB2 (empty element, 0-7
  per model, no RNA atoms) are removed and counted as `placeholder_atoms_removed`; no other unknown atoms occur.

## GO (go_mf, go_bp, go_cc)

One task family, three tasks, one processed file per split holding all three label matrices
(`downstream/tasks/go/`; `task.yaml` is the single config, `mf.py`/`bp.py`/`cc.py` select the branch).

- Source: Zenodo record 6622158, `GeneOntology.zip` (md5 and size pinned in `task.yaml`), the same record that
  holds EC's archive. Shared raw data lives once in `<data_root>/downstream/deepfri/raw/`;
  splits, processed files and `provenance.json` are task-specific under `deepfri/go/`.
- Annotation file: per ontology a 4-row block (terms, names) in the order MF, BP, CC, then one row per chain.
  `read_go_annotations` rejects any deviation (header text, GO id shape, duplicate terms or chains, term
  counts, terms outside the branch's list).
- Chains with no term in a branch are excluded from that branch's train/valid/test
  (`unannotated_policy: exclude`, counts in `GoProcessedSplit.report`). The CAFA Fmax in
  `downstream/common/metrics.py` raises on a protein without a true term; TorchDrug instead keeps them as
  all-zero rows, so GearNet-style numbers can differ slightly. `keep_zero_rows` is refused by the loader.
- Missing atoms: same policy and code path as EC (`process_entry`); the adapter's V-padding/slot shift for a
  missing sidechain atom (see Contracts) is never reached with an incomplete residue.
- Commands: `make ds-download TASK=go_mf`, `make ds-validate TASK=go_mf` (read-only),
  `make ds-process TASK=go_mf WORKERS=16`; embed/probe/finetune take `--task go_mf|go_bp|go_cc`.

## Leakage registry

`downstream/common/leakage.py` + `downstream/leakage_references.yaml` compare the ids of a task's splits with the
pretraining plans (protein 1M plan, protein 40k manifest, RNA full plan) and write a `leakage` record into the
task's `provenance.json` plus a per-id TSV. Categories: `seen_train`, `seen_val` (used for checkpoint
selection), `seen_test` (pretraining hold-out), `unseen`, `unmapped`. PDB ids against the AFDB (UniProt) set are
refused unless a `pdb_chain -> uniprot` map is given; it never reports "0 leaked" for incomparable namespaces.
Id matching does not detect homologs. `make ds-leakage ...` (see the Makefile header).


## Secondary structure (ss_q3, ss_q8)

`downstream/tasks/ss/` (`task.yaml`, `dataset.py`, `mapping.py`, `tape_lmdb.py`, `structures.py`, `prepare.py`); one data directory,
one download and one processed directory serve both tasks.

- Protocol (the TAPE / PEER one): train and valid from Klausen et al. (NetSurfP-2.0), described there as 25 % identity filtered
  against the test sets; tests CB513, TS115, CASP12; per-residue accuracy. The splits are used as published, and the published
  splits are not fully disjoint: chain 1tii-C (53 residues, 36 of them evaluated here) is in train and in CB513 with an identical
  sequence, and TS115 and CASP12 share four chains (5j4a-A, 5j4a-B, 5j5v-C, 5kkp-A). The CB513 scores (the primary cell of ss_q3
  and ss_q8) therefore include one training chain; the ledger catalog prints this note beside them. `prepare.py` groups release
  ids by the structure chain they name (`1abc-A`, `1ABC_A` and a CB513 region `1abc-A#2` are one chain; an id that does not parse
  is compared as an exact string), records every overlap in `download` and `validate` with the sequence-identical region pairs,
  and refuses any chain shared by train and valid before it writes the records.
- Labels are the release's own: `ss8` index 0..7 is DSSP `GHIBESTL`, `ss3` is helix {G,H,I} / strand {B,E} / coil {S,T,L}; the
  code checks `ss3 == collapse(ss8)` for every chain and never recomputes DSSP.
  The TAPE LMDB values are pickles of numpy arrays: `tape_lmdb.py` unpickles with an allow-list of four numpy globals.
- Structure mapping (`mapping.py`): each chain id `<pdb>-<chain>` is fetched from RCSB (`files.rcsb.org/download/<ID>.cif.gz`,
  current coordinates, author chain id), its standard residues are aligned to the dataset sequence (global, end gaps free, `X` neutral)
  and the dataset label is put on every structure residue with an identical amino acid. A chain with identity below
  `alignment.min_identity` or aligned fraction below `alignment.min_aligned_fraction` is dropped and counted. Every dataset residue
  ends in exactly one bucket (`evaluated`, `not_in_structure_flagged_unresolved`, `not_in_structure_unflagged`,
  `sequence_mismatch`, `dropped_missing_backbone`, `chain_not_processed`); the sum is checked. Unlabelled structure residues stay in
  the graph as context. Residues with a missing backbone atom are dropped and incomplete sidechains masked as in EC; a chain longer
  than 1024 residues becomes contiguous windows.
- Coverage is part of every result: `qc_<split>.json` and `<seed dir>/coverage.json`, and each test block of `metrics.json` holds
  `residue_coverage`, `chain_coverage`, `literature_residues`, `literature_chains`. Accuracy and macro-F1 are over the evaluated
  residues only, so a coverage below 1 is a SUBSET of the literature set (the log line says so).
  `accuracy_all_residues_coil_fallback` has the literature's denominator and counts every residue that could not be evaluated as
  predicted coil: the release labels unresolved residues coil (`ss8` 7, `valid_mask` 1.0), whereas NetSurfP-2.0 treats them as
  unlabelled and does not score them.
- Residue vector (`downstream.common.encoder.residue_states`): the CA node state after ESA. Geometry-neutral encoding keeps N, CA, C
  of every residue as real ESA nodes even when its sidechain block is masked, so every residue has one; `mean_backbone` (mean of N,
  CA, C) is the alternative. A residue of a masked block carries a state computed from mask-token backbone nodes; those labelled rows
  are counted in the embedding record (`labelled_rows_in_masked_blocks`).
- Probe: embeddings hold one row per labelled residue (`downstream.embed`, MIND snapshots only); the probe is the Fold one (cross
  entropy, validation accuracy, train-standardized features) with residues as rows. Fine-tuning (`downstream.finetune`): cross
  entropy over the labelled residues of each batch, the head reads every residue's CA state, encoder LR 1e-4, epoch chosen by
  validation accuracy. Both tasks embed separately (two embedding sets of the same residues).
- Commands: `make ds-download TASK=ss_q3 SS_ARGS=--records-only` (archive + id census, no structures), then `make ds-download TASK=ss_q3`
  (structures, resumable, 4 requests per second), `make ds-validate TASK=ss_q3`, `make ds-process TASK=ss_q3 WORKERS=16`.
  A split with more than `qc.max_failed_chain_fraction` unusable chains is not written (`SS_ARGS="--max-failed-fraction 0.4"` accepts more).

## Fold and Reaction (multiclass)

`downstream/tasks/{fold,reaction}/` (`task.yaml`, `dataset.py`, `prepare.py`) on top of `downstream/tasks/multiclass.py`.

- Structures are the archives' own `.hdf5` files (`structure_io.read_hdf5_chain`, needs `h5py`, which is required to process Fold and Reaction). Atom elements come from atom names; `atom_types` is not used. Chains go through the EC/GO code path
  (`process_entry` + missing-atom policy), so a CA-only domain is dropped and counted, never kept. `ProcessedSplit.report`
  and `qc_<split>.json` carry listed / kept / dropped counts.
- Source notes and pinned checksums are at the top of each `task.yaml`. Reaction's Google Drive archive has no published
  size or md5: `download` stops until `archive_sha256` / `archive_bytes` are pinned after reviewing `provenance.json`.
- Probe: cross-entropy head, validation accuracy, one accuracy per test split in `metrics.json`; `downstream.report`
  adds the GearNet-paper literature rows. Fine-tuning uses the same loss and reports the same blocks.
- Commands: `make ds-download|ds-validate|ds-process TASK=fold` (same for `reaction`).
- Leakage: Fold ids are SCOPe domain ids (`scop_domain`, no map to the AFDB UniProt reference, so the tool refuses);
  Reaction ids are `4xi6.A` (`pdb_chain`, needs `--id-map`). See `queries:` in `leakage_references.yaml`.

## Results ledger

`downstream/ledger.py`, `ledger_report.py`, `ledger_compare.py`; the required-metric catalog is
`downstream/ledger_catalog.yaml` (every metric a reference paper reports for a task; uncomputed ones are marked
`code: missing` and appear as NO-CODE; currently none).

Metrics added for the catalog's former NO-CODE cells (all in `downstream/common/metrics.py`, written to `metrics.json` by
the probe): EC/GO `coverage` (fraction of test proteins with at least one term scored at or above the Fmax threshold;
DeepFRI's own threshold for its legend number is not stated); GO `ic_binned_macro_aupr` (label-centric AUPR over terms
with IC > 5, plus `..._ic_gt10` for IC > 10, with the term counts; IC = -log2(train frequency) because DeepFRI's UniProt-GOA
table is not available, thresholds in `go/task.yaml`); Fold/Reaction `weighted_f1` (per-class F1 weighted by class support,
PEER Table 5). Runs written before these metrics lack them (`MISSING:metric-not-in-file`); `coverage` and `weighted_f1` can be
recomputed from `predictions.npz`, `ic_binned_macro_aupr` additionally needs the train labels (the probe's `embeddings/train.npz`).

What goes where: Git holds only the code (the three modules, the catalog, the Make targets and the tests). The ledger
data and every generated report stay outside Git under `$MIND_RESULTS_ROOT` (Python has no default; the Makefile passes
its `MIND_RESULTS_ROOT`), as does `literature/literature.csv`; committing the code never commits a result.

Std: ledger reports and comparisons use the sample std over run seeds (ddof=1, undefined for one seed), while
`downstream.report` (`ds-report`) keeps ddof=0, so the same seeds can show two different std values.

- `ledger/measurements.jsonl`: one row per model x run seed x (eval split, subset, metric), with checkpoint sha256,
  training card fields (epoch, `selection_rule`), data revision and processed-file sha256, protocol and its settings
  hash, the probe's own commit (`config.json` `run`; older runs list `run_git` in `missing_provenance`).
  `models.jsonl`, `annotations.jsonl` (superseded / invalid / caveat / smoke / valid), `ingests.jsonl`.
- Append-only: `MANIFEST.json` holds each file's line count and sha256; an edit outside the module stops every
  write and `verify`. Writes hold an exclusive `flock`. Re-ingesting a file (same metrics and config sha256) adds nothing.
  One model name with two checkpoint hashes is an error; so is one name recorded as both a pretrained model and a
  random-init control. Both refusals (ingest and report, and the `ds-run` plan) are global. Ingest and report name the
  source metrics files of both kinds; the `ds-run` plan names only the files the ledger already holds for the colliding
  name, because the new run has no metrics file yet. Each list shows the first three files in sorted order and the count
  of the others.
- Reports (`reports/`, regenerated): `tasks/<task>.md|csv` (one "Setting" section per comparable setting: protocol,
  pooling, data revision and fingerprint, settings hash; superseded rows excluded), `timeline/<task>.md|csv` (all
  statuses), `summary.md` (primary metric per task, counts of required / computed / missing cells),
  `missing_cells.md|csv` (each missing cell with its category and the command that fills it). Literature comes from
  `<root>/literature/literature.csv` (local) and is shown in its own column, unit and protocol.
  Stale-file cleanup: when this checkout's catalog lacks a task of the ledger, `tasks/<task>.md|csv` and
  `timeline/<task>.md|csv` of earlier runs are removed only if they are proven generated output (the markdown title
  line or CSV header the generator writes first; an empty CSV); a file with that name that does not start so is kept
  with a warning, a symlink at that name is unlinked without touching its target, and a symlinked `reports/`,
  `tasks/` or `timeline/` directory is refused. `reports/tasks` and `reports/timeline` are therefore a reserved
  namespace of this tool.
- Planned scope: `<root>/planned_scope.yaml` (`schema_version: 1`, a `planned_out_of_scope` list of entries with
  `model`, `protocol_family` (`frozen_probe` or `finetune`), `tasks` and `reason`) declares cells that are absent by design.
  `reason` is a key of `scope_reasons` in `ledger_catalog.yaml`, where the written reason lives. A declared cell without
  any result reads `planned out of scope by design` in the task tables, `summary.md` and `ds-compare` ("Cells only in"),
  with the reason as a legend line; it is listed in its own section of `missing_cells.md` and is neither missing nor
  expected. A declaration says the family was not scheduled for the model and task, so it holds only while the model has no
  ledger row of any status (superseded, invalid, smoke, old data revision) for that task and family. Once one exists, no
  cell of it reads planned: a cell with a result of its own reads `OLD-REVISION-ONLY` and the others are real absences
  (`MISSING:metric-not-in-file`, `not in <side>`). The task tables read `OLD-REVISION-ONLY`, `ds-compare` reads `OLD-REVISION-ONLY in <side> (no valid result;
  status ...)` and `lookup` reports the same category (one shared decision, `absence_of_valid_cell`). Partial
  (`MISSING:seeds`), undefined and unavailable cells, and every cell of an undeclared model, task or family, are reported
  with their own status; a valid result replaces the label. Declarations are written under the ledger's root lock. The file is checked on
  every report: a wrong shape, a family other than the two, an unknown reason key or a repeated (model, family) is an
  error (a task this checkout does not know is kept without effect). Write it with
  `python -m downstream.ledger_report declare-scope --model <m> --protocol-family <f> --tasks <t> ... --reason <key>`
  (replaces the entry of the model and family; no task removes it); the scaling evaluation stage does this for the
  random-init fine-tunes it leaves out (`Docs/training/SCALING_RUNS.md`).
- `ledger_compare`: cell-by-cell A vs B with probe-seed std, a paired bootstrap interval over `predictions.npz` (chains
  aligned by id, which must be unique in each file; each seed's predictions must reproduce the ledger value) and the
  unmeasured pretraining-seed noise
  stated in a warning box, plus the expected number of chance "differences". Per-residue tasks are the only exception to
  unique ids: the catalog marks `ss_q3` and `ss_q8` with `sample_unit: residue` (one `predictions.npz` row per residue,
  the chain id repeats) and only then may an id repeat. Rows are paired by the unique key (chain id,
  `<split>_residue_index`) and the bootstrap resamples residues, not chains. The residue index (the residue's position
  among the kept structure residues of its chain) is stored by `embed.py` (`residue_index` in the embeddings file),
  `probe.py` and `finetune.py` (`test_residue_index`, `ts115_residue_index`, `casp12_residue_index`). A `predictions.npz` written without it carries only the chain id per residue: two residues
  of one chain with the same label can be swapped in one file without any change of the id sequence, the labels or the
  accuracy, so the order cannot be verified from the file, and the comparison gives the point estimates and the seed
  std but no paired interval (reason in the report: "legacy per-residue predictions.npz"). Re-running the probe or fine-tune of
  a model (`embed` first for the probe) writes the index; a legacy file is never rewritten.
  Every row of a compared cell must be in
  the catalog unit; `LEGACY_UNIT_LABELS` in `ledger_compare.py` lists the stored labels read as a catalog unit
  (`mn_qm9` MAE/RMSE rows labelled `native` hold Hartree values), in the comparison only.
  Output: `reports/compare/<A>__vs__<B>.md|csv` for a run over all tasks; a run restricted with `TASKS=...` writes
  `<A>__vs__<B>__tasks-<task>-<task>.md|csv` (sorted task names; a hash for long lists), so it can never replace the
  all-task files of the pair. Speed: per-target ROC-AUC
  and PRC-AUC of the multi-target tasks (ToxCast, PCBA, Tox21, MUV, SIDER) are computed for all resamples at once from
  integer resample weights over the scores sorted once per target (ties handled as in scikit-learn); the random
  resample indices, the decision rule and the files are unchanged, and the interval equals the earlier per-resample
  scikit-learn computation to about 1e-15 (`tests/test_downstream_ledger_compare.py`). `COMPARE_WORKERS=N`
  (`--workers N`) lets one comparison use N processes (one core each) for the per-target work of the large tasks; the
  default is min(16, usable cores), the maximum is the number of usable cores, and the result agrees to floating-point rounding (about 1e-16) whatever the number.
  The command prints the worker count it uses.
- Commands: `make ds-ledger-add OUTPUTS_ROOT=<dir> [EVAL_DIRS=...]`, `ds-ledger-annotate`, `ds-ledger-report`,
  `ds-summary`, `ds-missing`, `ds-compare A=<model> B=<model>`, `ds-ledger-verify`. `ds-report` is unchanged.
  Report models: `MODELS=...`, else `summary_models` in `<root>/comparisons.yaml`, else every model of the ledger;
  a listed model the ledger has never seen appears as `MISSING:model-not-in-ledger`, never skipped.
- `make ds-ledger-recompute MODEL=<m> CONTROL=<m2> DATA_REVISION=<rev> [TASK=ec] [DRY_RUN=1]`: adds the macro AUPR a
  frozen probe did not record (EC/GO), computed from each seed's `predictions.npz` with the probe's own function. It
  writes nothing unless the metrics files are unchanged since ingestion, fmax and pair AUPR are reproduced exactly,
  the CONTROL model's recorded macro AUPR is reproduced by the same formula, and no macro AUPR row exists yet. New
  rows name their source in `recomputed_from` and stay in the "Setting" section of the file they come from.
- Pretraining-overlap subsets (`downstream/ledger_subsets.py`, CPU, nothing is re-run): rescores the saved test
  predictions of the rows the report shows on the test targets (RSR puzzles, RNAs of RNA-ligand pairs) that have no
  pretraining chain at sequence identity >= `--level` in any pretraining split, according to an exhaustive
  `downstream.common.sequence_leakage` screen of the targets against the models' pretraining plan. The screen must be
  `exhaustive` and carry `min_coverage` in (0, 1], its `levels`, the query count and the corpus record (`plan`, `chains`,
  `chains_by_split`: counts add up, hits name only splits of that corpus); a screen missing any of these, or a model whose
  card lacks the RNA domain, is refused. Which corpus a model was trained on is not recorded in the ledger: the user picks
  the screen that matches the models' pretraining plan, and the corpus record is copied into every row:

  ```bash
  MIND_RESULTS_ROOT=<results root> CUDA_VISIBLE_DEVICES="" python -m downstream.ledger_subsets --task rsr \
      --audit <screen.json> --level 0.8 --models <model> <model> <random-init control> \
      --control <random-init control> --output-dir <new dir> [--n-boot 2000] [--rng-seed 0] [--dry-run]
  ```

  Queries `test|<puzzle>|...` (RSR) and `Robin|<rna>` / `Biosensor|<rna>` (RNA-ligand) name the targets
  (`--query-prefix` overrides). Rows go to the eval split `test_nonoverlap_ge<100 x level>` with the same metrics as the
  full test split; each names its predictions file as source and its parent `metrics.json`, audit sha256, rule and
  kept/removed targets in `rescored_subset`, and sits in the parent's "Setting" section marked ◊ (footnote with the
  subset), never in a full-set cell; `ledger_compare` gives these cells no interval. The command first computes
  everything; a refusal (a parent changed since ingestion, predictions that do not reproduce the recorded full-test values
  and per-puzzle record, a target missing from the screen, an empty subset, a bad screen, or stored rows of the eval split
  that are incomplete or differ from the new ones) happens before the output directory or the ledger is touched. A
  parent whose rows of the eval split are all stored and identical is skipped, so a repeat is idempotent and, after new
  parents were ingested, appends only theirs; the summary always covers all sources and states how many rows were new.
  Only a concurrent writer that stores conflicting rows between the check and the append can still leave a summary
  without the matching rows (the append repeats the check under the ledger lock and raises). The 95 % intervals (per seed in
  the row context; seed means and model minus control in `<output dir>/summary.md|json`) resample candidate structures
  within each kept puzzle (RSR), or test pairs and, as the cluster interval, whole RNAs (RNA-ligand). The heads were
  trained and selected on the full train and validation splits; only the test targets are restricted. The models'
  pretraining plan decides which screen applies.

### Paper tables (`downstream/paper_tables.py`)

`python -m downstream.paper_tables --spec <spec.yaml> --out <dir> [--results-root <root>] [--tables id,id]
[--allow-gaps] [--require-clean-code]` (CPU only; reads the ledger, the literature file and the compare reports, writes
only into `--out`) builds paper tables from the ledger so that no number is typed by hand. It reuses the cell logic of
`ledger_report` (settings, probe-seed statistics, missing-cell categories) and the reports of `ledger_compare`.
The spec (YAML, names ledger models, kept outside Git; format in the module docstring) lists column groups, one ledger
model per pretraining seed, and tables of five kinds: `cells` (tasks x groups, frozen probe or fine-tune), `range_rule`
(candidate against the spread of a reference group: BETTER / INSIDE / WORSE, an ordinal count and not a significance
test), `compare` (decision counts of the paired-bootstrap reports; a report whose pair has rows newer than the report, or
a changed catalog or annotation set, is refused as stale), `literature` (best published value beside ours, never a
like-for-like claim) and `models` (checkpoint inventory).

- A group value is the mean over pretraining seeds of the per-seed means over probe seeds; the spread is the sample std
  across pretraining seeds and appears only for groups with two or more. The spread over probe seeds alone is never shown as
  a seed spread (it stays in `<id>_long.csv`).
- A cell without a complete ledger result (missing, fewer seeds than expected, a probe seed with an undefined value,
  rows in different settings, ambiguous settings) is a gap. An undeclared gap stops the run and writes nothing; a gap
  declared in `known_gaps` is printed as "n/r" with its reason. A known gap declares only a cell without any result
  (`MISSING:not-run`, `embedding-only`, `model-not-in-ledger`); to declare a partial, undefined or other cell name it with
  `category: <prefix or list of prefixes>` (for example `MISSING:seeds`). `--allow-gaps` writes a draft: every table gets a
  visible DRAFT row, the manifest says `draft: true` and `DRAFT_INCOMPLETE.txt` lists the gaps.
- All models of one row are read in one setting (data revision, protocol settings hash, evaluated files, pooling) in every
  table kind that combines rows (`cells`, `range_rule`, `compare`); a row in two settings is a `SETTING-DIFFERS` gap.
  `setting_pins` (a hash prefix per task, or per task and group) picks one of several settings of a model and the cell
  names the settings it chose among, with the other values; a column whose model has only another setting is shown with
  its setting named and is not dropped.
- Caveats: a ledger caveat on a cell marks it with the double dagger in every table kind (cells, range rule, compare,
  literature), together with the caveat text. The spec key `caveat_tasks: {<task>: <text>}` names tasks with a known
  pretraining overlap; a cell of such a task whose model was trained on a corpus without target exclusion and has no ledger
  caveat gets the mark "caveat expected, annotation missing" (the models and tasks are also listed in the manifest and on
  stderr). The corpus of a column is derived from the model card (`--corpus-exclusions` in the training arguments); a group
  label that says "clean" is refused, a column of a target-excluded corpus is labelled "target-excluded-corpus control", and
  a group that mixes corpora is an error. `task_notes` are row notes for all columns.
- The output folder: the files of this tool's previous run (listed in its manifest) are removed, any other file in it is
  refused, and names in that manifest that are not plain file names make the folder refused. The files are written to a
  temporary folder next to the output folder and moved in only after every table and the manifest were written, so an error
  while building or writing leaves the output folder as it was. `--tables` with an unknown id is an error.
- Every run writes `manifest.json`: code commit (and tag when the commit has one), ledger file hashes and their
  combined hash, catalog, spec, literature, compare-report, `planned_scope.yaml` and `comparisons.yaml` hashes, and the hash
  of each output. Identical inputs give byte-identical files. `--require-clean-code` refuses a dirty checkout; a paper run
  uses a tagged commit.

## One command for the data (`make ds-prepare`)

```bash
make ds-prepare PLAN=1                                  # plan, sizes, disk check; writes nothing
make ds-prepare                                         # every registered task, detached
make ds-prepare TASKS=molnet EXCLUDE="mn_pcba" WORKERS=16
make ds-prepare TASKS=ec,go_mf,fold FOREGROUND=1        # in the terminal
```

`TASKS` takes `all`, a family (`molnet`, `go`, ...) or task names; `EXCLUDE` removes names or families again (an unknown
name is refused). The tasks come from `downstream.tasks.TASKS`, so a task registered the same way (module
`downstream.tasks.<family>.*` plus a `prepare` CLI with `download` and `process`) is included without a change to the
command. A prepare module declares its pinned archives and outputs in `download_spec(config)` and its extra CLI
arguments in `cli_args(...)` (`downstream/common/prepare_spec.py`); `disk_estimate_gib` in task.yaml feeds the disk
estimate.

* Plan: tasks that use the same archive share one `download` step (the 15 MoleculeNet tasks, the three GO
  branches), tasks that write the same processed directory share one `process` step; all downloads run before any
  processing. `make` prints the plan (steps, states, archive size in GiB, estimated disk need, free space) in the
  terminal first and stops on a problem; the run itself is detached and writes one log under `logs/<MonthYear>/`
  (`ds_prepare_*.log`) that ends with `EXIT_CODE=<n>` (`make ds-status`).
* Idempotent: a finished step is re-verified, not redone. Archives are checked against their pinned size and
  checksums; processed split files against the sha256 recorded in `provenance.json` (without a record only their
  existence is checked, and the log says so). Re-running on a finished tree writes nothing. If every processed
  directory of a task exists, its raw download is reported as not needed and is not fetched again.
* Never overwritten: a `<archive>.partial` file, an archive of the wrong size, or a processed directory with only some
  of its split files is a plan error that names the path; nothing runs until you remove or move it.
* Unavailable sources: a task whose download cannot be fetched (today `reaction`: the Google Drive link returns
  HTTP 404; task.yaml `download_unavailable`) is listed as `unavailable` and skipped under `all`/a family, and is an
  error (exit 2, nothing runs) when named in `TASKS`.
* Failure: a failing step is reported and the steps that do not depend on it go on; the exit code is 1 and the
  summary lists what failed or was skipped. Exit code 0 without the expected outputs also counts as a failure.
* `ds-run` stops with `no processed data ... make ds-prepare TASKS=<task>` for a task without processed files.

## One command per model (`make ds-run`)

`downstream/run_all.py`: `make ds-run MODEL=<snapshot | path/to.ckpt> [NAME=<snapshot>] [TASKS=all|ec,go_mf,...]
GPU=2,3 [PER_GPU=1] [HEADS=linear,mlp] [PROBE_JOBS=1] [RANDOM_INIT=1] [OUTPUTS_ROOT=<dir>] [PLAN=1]
[COMPARE_TO=<snapshot[.random_init],...>] [BOOTSTRAP=1000] [COUNTERFACTUAL=1 [CF_MODES="..."] [EVAL_CONFIG=<config>]]
[FOREGROUND=1]`.
A checkpoint path is first snapshotted as NAME (a NAME that already names another checkpoint, in the snapshot
store or in the ledger, stops the run). Then one embedding job per task on the GPUs (at most PER_GPU per GPU; splits
already embedded are skipped), then, after every embedding job has ended, the probes on CPU (SEEDS; seeds already
done are skipped), `ledger add`, and a table of the primary metric per task and head plus the missing required
cells. `all` is EC, GO, Fold, LBA (identity30 and identity60, joint), RSR, the 15 MoleculeNet and the 8 NPASS tasks (`TASKS=molnet`, `TASKS=npass`);
Reaction only when named. A task outside the model's pretraining domains (protein needs `pdb`, RSR `rna`, MoleculeNet and NPASS `unimol`) is skipped
and listed under `all`, refused when named. A failing job is reported with its log and the others continue; the
run ends with the list of what is missing and exit code 1. `PLAN=1` prints what would run (and recorded embedding
times of other models, when there are any) and writes nothing. Logs and `summary.md` go to
`logs/<Month><Year>/ds_run_<model>_<stamp>_<pid>/`.

- `HEADS=linear,mlp,finetune` adds fine-tuning: after the probes, one `downstream.finetune` job per task (SEEDS),
  at most `FT_PER_GPU` jobs per GPU (default 1; PER_GPU applies to embeddings only), the longest first (estimate:
  task.yaml `finetune_seconds_per_epoch` x epochs x seeds), each next job on the first free slot. Rows are tagged
  `protocol_family=finetune`, `protocol_id=finetune` (LBA `finetune.<split_tag>.joint`). A seed counts as done only
  when its `metrics.json` exists and its `config.json` records the current task.yaml settings and processed directory;
  otherwise the task is reported as an error ("use a new OUTPUTS_ROOT"), never silently skipped or overwritten.
  `HEADS=finetune` alone skips the embeddings and probes; a fine-tune problem never blocks the probes.
  `RANDOM_INIT=1`, `MODEL=<snapshot>.random_init` and `COMPARE_TO=<snapshot>.random_init` fine-tune the untrained
  control the same way.
- After every finished probe or fine-tune job, ds-run adds the outputs root to the ledger (one add at a time;
  `ledger add` skips files already ingested), so an interrupted multi-day run keeps what finished.
- `MODELS="a b a.random_init"` (instead of MODEL) runs ds-run for each model one after another in one detached
  command and one log; each model ends with `MODEL_EXIT_CODE <model>=<n>`, the log with `EXIT_CODE`.

- `COMPARE_TO=a,b.random_init`: every listed model goes through the same tasks, heads and seeds (what is complete
  is skipped; `.random_init` is the RANDOM_INIT=1 control of that snapshot), gets its own table, and at the end
  `ds-compare A=<each> B=MODEL` runs (BOOTSTRAP resamples). The last step of every ds-run is the ledger report
  (`make ds-ledger-report`: `tasks/`, `timeline/`, `summary.md`, `missing_cells.*` under `$MIND_RESULTS_ROOT/reports`).
- `COUNTERFACTUAL=1` (MODEL must be a `.ckpt` path): the `make eval-counterfactual` sweep (same arguments; CF_MODES,
  SEED, DOMAINS=unimol, EVAL_CONFIG) on the snapshot copy, one mode per GPU job after the embeddings, written to
  `<outputs root>/eval/cf_<NAME>_<stamp>/<mode>` and added to the ledger. A failing mode is listed, the others go on.
- Example (one model, two references, all tasks, two GPUs):
  `make ds-run MODEL=/path/to/best-checkpoint.ckpt NAME=<new snapshot> OUTPUTS_ROOT=<outputs root> GPU=2,3
  COMPARE_TO=<reference snapshot>,<reference snapshot>.random_init` (first with `PLAN=1`).

**Every long ds-* job keeps running when the terminal or SSH connection closes.** `ds-run`, `ds-ecfp`, `ds-probe` and `ds-finetune` start in
their own session (`setsid nohup`, no terminal) and return at once with the log path; the log's last line is
`EXIT_CODE=<n>` of the Python command (non-zero when it failed). `make ds-status [N=15]`
lists this month's `ds_*.log` files with that line (no line: still running or killed; check the process with
`make status`). `FOREGROUND=1` runs them in the terminal (`| tee`); `PLAN=1` always runs in the terminal.
`ds-finetune` is detached the same way. `ds-embed`, `eval-pretrain` and `eval-counterfactual` run as `nohup ... &`. Short CPU steps
(`ds-snapshot`, `ds-report`, `ds-ledger-*`, `ds-compare`, `ds-summary`, `ds-missing`) and the data steps
(`ds-download`/`ds-process`/`ds-validate`/`ds-leakage`) stay in the foreground.

## ECFP4 fingerprint baselines (`make ds-ecfp`)

`downstream/baselines/ecfp.py` and `ecfp_tuned.py`: two baselines for the 15 MoleculeNet and the 8 NPASS tasks on the same features, the
Morgan fingerprint (radius 2 = ECFP4, 2048 bits, RDKit `rdFingerprintGenerator`) of the SMILES stored in the processed
splits, and on the same split (Uni-Mol scaffold split; NPASS: the random split of each seed, probes and fits per seed tag). CPU only, no checkpoint.

| model id | protocol | what it is | seeds |
|---|---|---|---|
| `ecfp4` | `linear_probe`, `mlp_probe` | the MIND probe (`downstream.probe`: same heads, masked losses, validation-metric epoch selection, `task.yaml` probe settings) with the fingerprint as the feature | 0-2 |
| `ecfp4_tuned` | `sklearn_tuned` | scikit-learn `LogisticRegression` (liblinear; grid C in 0.01, 0.1, 1; 0.05, 0.5 from 30,000 train molecules) or `Ridge` (alpha in 0.1 ... 1000) per target, the parameter chosen on the validation split by the primary metric, test scored once, no feature scaling, no subsampling | 0 only (the fit is deterministic); NPASS: one fit per seed's split, the tag's seed |

```bash
make ds-ecfp PLAN=1                                   # what would run; writes nothing
make ds-ecfp TASKS=all [VARIANT=probe|tuned|both] [HEADS=linear,mlp] [SEEDS="0 1 2"] [PROBE_JOBS=2] [DS_THREADS=8] [OUTPUTS_ROOT=<dir>]
```

Per task: fingerprints -> `<outputs>/downstream/<task>/ecfp4/embeddings/<split>.{npz,json}` (pooling name
`ecfp4_bits2048`; the json holds the RDKit version, radius, size and variant), then the probes (VARIANT `probe` or `both`)
for the seeds without a `metrics.json`, and the tuned fit (VARIANT `tuned` or `both`, default `both`) whose files go to
`<outputs>/downstream/<task>/ecfp4_tuned/sklearn_tuned.ecfp4_bits2048/seed0/` (the same `metrics.json`, `predictions.npz`,
`config.json`, `run.log`; the config holds the grid, the chosen value, the library versions and the embedding records of
`ecfp4`), then `ledger add` and the ledger reports of `$MIND_RESULTS_ROOT`. Detached like `ds-run` (log ends with
`EXIT_CODE=<n>`; `NO_LEDGER=1` stops before the ledger, `FOREGROUND=1` runs in the terminal). A SMILES RDKit cannot parse
fails the task (it is never replaced by an all-zero row); a rerun with another fingerprint definition into the same outputs
root is refused. `--feature counts` (count vector) and `--n-bits N` are available on the module's command line.
`PROBE_JOBS` processes run at a time (largest tasks first); `DS_THREADS` is the thread count of a probe and the number of
worker processes that fit the targets of a tuned model.

The probe baseline does not standardize the fingerprint with train statistics (`downstream.probe --feature-scaling none`),
because a bit set in one train molecule would become a value of about 40 and a bit never set in train 1e6 when a test
molecule has it. `downstream.probe` and the ledger refuse a fingerprint that is standardized and an embedding that is not.

Ledger and reports: rows have `model_key` `ecfp4` or `ecfp4_tuned`, `model_kind` `fingerprint_baseline`, no checkpoint
hash, and an `input_feature` field (fingerprint definition and feature scaling). The catalog's `fingerprint_baselines` entries
list the task families a baseline is required on (`molecule_property`), so `missing_cells` and `summary.md` never ask for
it on EC, GO, Fold, Reaction or LBA (`n/a`); `ecfp4_tuned` is required and summarized under its own protocol
`sklearn_tuned`. In the task tables and in `ds-compare` the probe baseline `ecfp4` sits in the same setting as the encoder
probes (the report maps its pooling to the catalog's `table_pooling`, `mean_atoms`; a footnote names the real input);
`ecfp4_tuned` has its own setting because its protocol differs, so `ds-compare` lists its cells as only in one model instead of
comparing it. Add the models to `summary_models` of `<root>/comparisons.yaml` to give them a column in `summary.md`.

## Probe pooling and hyperparameter sweeps (`make ds-probe-sweep`)

`downstream/probe_sweep.py` runs `downstream.probe` repeatedly on cached embeddings (CPU only) to compare poolings and probe
settings. It never writes next to the default protocol cells and never touches the results ledger.

`downstream.probe` has opt-in overrides of the task.yaml `probe` block: `--lr`, `--weight-decay`, `--mlp-hidden` (an integer
or `in_dim`, the width of the input features), `--mlp-dropout` and `--head-variant relu|hf_tanh` (`hf_tanh` =
Dropout-Linear(in,in)-Tanh-Dropout-Linear, the Hugging Face classification-head layout; it needs `--mlp-hidden in_dim`).
The mlp-only flags are refused with `--head linear`, and all overrides are refused for the RNA-ligand pair tasks. Without
an override nothing changes (the head, the seeds and the recorded config are those of a run without the flags). With
one, the run needs `--embeddings-root` (where the cached embeddings are read) and an explicit `--outputs-root` that is
neither the embeddings root, nor the default outputs root, nor inside either. `config.json` records the resolved values
under `probe` and the typed ones under `probe_overrides`; `downstream.ledger` refuses a result whose config carries
`probe_overrides` (a sweep setting has no protocol id of its own, and the whole `ingest` call is rejected before anything is
written). `--embeddings-root` alone (default settings) is also allowed and requires `--outputs-root`.

```bash
make ds-probe-sweep MODEL_ID=<snapshot> EMBEDDINGS_ROOT=<outputs root with the embeddings, read only> \
    SWEEP_ROOT=<new directory> PLAN=1             # prints the job list and an estimate; writes nothing
make ds-probe-sweep MODEL_ID=<snapshot> EMBEDDINGS_ROOT=<...> SWEEP_ROOT=<...> \
    [EXPERIMENT=pooling|sweep|both] [SWEEP_TASKS=ec,go_mf,fold,lba,mn_esol] [SWEEP_SEEDS=0] [PROBE_JOBS=1] [DS_THREADS=8]
```

* `pooling`: for each task, the poolings it caches (`mean_atoms`, `ca`, `mean_residues`, plus the task default, e.g.
  `concat_pocket_ligand` for LBA) with the linear and the mlp head; tasks that cache one pooling only are skipped.
* `sweep`: the mlp head at the task's default pooling, the task.yaml baseline and then one factor at a time: hidden width 32
  and `in_dim` (baseline 512), dropout 0 and 0.5 (baseline 0.2), lr 3e-4 and 3e-3 (baseline 1e-3), weight decay 1e-2 (baseline
  1e-4), plus two variants: `peer` (hidden = input width, dropout 0) and `hf_tanh` (dropout 0.1). A linear head
  (`--sweep-heads linear,mlp`) only takes the baseline, lr and weight-decay settings.
* Every setting has its own outputs root `<SWEEP_ROOT>/<experiment>/<setting id>/`, so the usual layout
  (`downstream/<task>/<model>/<protocol>.<pooling>/seed<k>/`) is kept inside it. The driver refuses a sweep root that is the
  embeddings root, the default outputs root, inside either, inside `$MIND_RESULTS_ROOT`, or that already holds `downstream/` or
  `models/`. Embeddings are read through `--embeddings-root`; nothing is copied or linked.
* Selection uses the validation metric only (Fmax, accuracy, ROC-AUC higher; RMSE or MAE lower), the mean over the seeds, per
  task and head. `SELECTION.md` (and `selection.json`) show the test metrics of the selected setting only; a group with a
  missing setting is reported as incomplete and nothing is selected in it. The `metrics.json` of the other settings still
  hold their test numbers and must not be used to choose. A setting whose `metrics.json` exist for every seed is skipped,
  so an interrupted sweep resumes, but only if the result was produced from the current inputs: its `config.json` must
  record the resolved `probe` settings the setting resolves to now, and the SHA-256 of every embedding file must equal the
  current file (`sweep_inputs.json` next to `metrics.json`, written by the driver after the probe finished; an older result
  falls back to the `embedding_sha256` of the sidecars copied into `config.json`). A result of other inputs is stale: it
  counts as missing, the group is incomplete and nothing is selected, `SELECTION.md` lists it under "INPUTS DIFFER", and the
  next run renames its seed directory to `seed<k>.stale_<time>` before the probe runs again (nothing is deleted). A legacy
  result that records nothing to compare is accepted with a WARNING and listed as unverified in the report.
* Detached like `ds-run` (log `logs/<MonthYear>/ds_probe_sweep_*.log` ends with `EXIT_CODE=<n>`; `FOREGROUND=1` runs in
  the terminal). Random-init controls and the per-residue, ranking, pair and per-seed-split tasks are not supported.
