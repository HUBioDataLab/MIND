"""Results ledger core: flattening, append-only storage, integrity and identity checks.

Synthetic output trees only (``ledger_helpers``); each test uses its own temporary results root.
"""

from __future__ import annotations

import json
import multiprocessing
from pathlib import Path

import pytest

from downstream import ledger
from ledger_helpers import (
    EMBED_GIT, RUN_GIT, SHA_A, SHA_B, card, ec_metrics, fold_metrics, lba_block, lba_metrics,
    molnet_cls_metrics, molnet_reg_metrics, write_embeddings_only, write_finetune, write_probe,
)


def _rows(root, **where):
    rows = ledger.read_records(root, "measurements")
    return [r for r in rows if all(r.get(k) == v for k, v in where.items())]


def _tree(tmp_path):
    outputs = tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    for seed in (0, 1, 2):
        write_probe(outputs, ec_metrics("model_a", seed, 0.50 + 0.01 * seed))
        write_probe(outputs, fold_metrics("model_a", seed), splits=("train", "valid", "test_fold", "test_superfamily",
                                                                   "test_family"))
        write_probe(outputs, lba_metrics("model_a", seed, 1.5), splits=("train", "val", "test"))
        write_probe(outputs, molnet_cls_metrics("model_a", seed, 0.8))
        write_probe(outputs, molnet_reg_metrics("model_a", seed, 1.0))
    return outputs


# -- T9: the results root never defaults silently ---------------------------------------------------------

def test_results_root_requires_the_environment_variable(monkeypatch, tmp_path):
    monkeypatch.delenv(ledger.ENV_VAR, raising=False)
    with pytest.raises(ledger.LedgerError, match=ledger.ENV_VAR):
        ledger.results_root()
    monkeypatch.setenv(ledger.ENV_VAR, str(tmp_path / "r"))
    assert ledger.results_root() == tmp_path / "r"
    assert ledger.results_root(tmp_path / "x") == tmp_path / "x"


# -- T1: every kind flattens into one row per (seed, eval split, subset, metric) -----------------------------

def test_ingest_flattens_every_kind_with_provenance(tmp_path):
    root, outputs = tmp_path / "results", _tree(tmp_path)
    summary = ledger.ingest(root, outputs_root=outputs, command="test")
    assert summary["files_seen"] == 15 and summary["files_skipped_same_sha"] == 0
    row, = _rows(root, task="ec", eval_split="test", subset="cutoff_30", metric="fmax", run_seed=1)
    assert row["value"] == pytest.approx(0.41)
    assert row["model_key"] == "model_a" and row["model_sha256"] == SHA_A and row["model_kind"] == "mind"
    assert row["protocol_family"] == "frozen_probe" and row["head"] == "mlp" and row["protocol_id"] == "mlp_probe"
    assert row["pooling"] == "mean_atoms" and row["data_revision"] == "rev_v2"
    assert row["eval_processed_sha256"].startswith("rev_v2-test")
    assert row["n_samples"] == 2 and row["direction"] == "higher" and row["unit"] == "fraction"
    assert row["code_git_embed"] == [EMBED_GIT] and row["code_git_run"] == RUN_GIT
    assert row["train_epoch"] == 98 and "best-checkpoint" in row["selection_rule"]
    assert row["schema_version"] == ledger.SCHEMA_VERSION and row["expected_seeds"] == [0, 1, 2]
    primary, = _rows(root, task="ec", eval_split="test", subset="all", metric="fmax", run_seed=0)
    assert primary["is_primary"] and primary["is_catalog_metric"]
    # LBA: 4 catalog metrics on val and test per seed; split tag lives in the protocol id
    assert len(_rows(root, task="lba", run_seed=0)) == 8
    assert {r["protocol_id"] for r in _rows(root, task="lba")} == {"mlp_probe.identity30.joint"}
    assert _rows(root, task="lba", metric="rmse", eval_split="test", run_seed=0)[0]["unit"] == "pK"
    # Fold: the Avg. over the three test sets is derived per seed and says so
    avg, = _rows(root, task="fold", eval_split="test_avg", metric="accuracy", run_seed=2)
    assert avg["value"] == pytest.approx(0.4) and avg["derived_from"].startswith("mean of")
    # MoleculeNet: undefined subsets keep their reason, list fields never become metrics
    flat = _rows(root, task="mn_bace", subset="flat_conformers", run_seed=0)
    assert {r["metric"] for r in flat} == {"roc_auc", "prc_auc"}
    assert all(r["value"] is None and r["undefined_reason"] == "every task is single-class" for r in flat)
    assert not _rows(root, metric="per_task")
    assert len(_rows(root, task="mn_esol", run_seed=0)) == 4


def test_finetune_rows_record_their_protocol_and_missing_data_revision(tmp_path):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    write_finetune(outputs, ec_metrics("model_a", 0, 0.6, protocol="finetune"))
    write_finetune(outputs, ec_metrics("model_a.random_init", 1, 0.4, protocol="finetune"), processed=False,
                   random_init=True)
    ledger.ingest(root, outputs_root=outputs, command="test")
    tuned, = _rows(root, model_key="model_a", metric="fmax", eval_split="test", subset="all")
    assert tuned["protocol_family"] == "finetune" and tuned["data_revision"] == "rev_v2"
    assert tuned["code_git_run"] == RUN_GIT and "data_revision" not in tuned["missing_provenance"]
    control, = _rows(root, model_key="model_a.random_init", metric="fmax", eval_split="test", subset="all")
    assert control["model_kind"] == "mind_random_init" and control["init_seed"] == 1
    assert control["data_revision"] is None and "data_revision" in control["missing_provenance"]


# -- T2: re-ingesting the same files adds nothing -------------------------------------------------------------

def test_second_ingest_adds_no_rows_and_logs_both_runs(tmp_path):
    root, outputs = tmp_path / "results", _tree(tmp_path)
    first = ledger.ingest(root, outputs_root=outputs, command="test")
    second = ledger.ingest(root, outputs_root=outputs, command="test")
    assert first["rows_added"] > 0 and second["rows_added"] == 0 and second["files_skipped_same_sha"] == 15
    assert len(ledger.read_records(root, "ingests")) == 2
    assert len(ledger.read_records(root, "models")) == 1


# -- T3: history cannot be edited behind the ledger's back ---------------------------------------------------

def test_edited_history_stops_appends_and_verify(tmp_path):
    root, outputs = tmp_path / "results", _tree(tmp_path)
    ledger.ingest(root, outputs_root=outputs, command="test")
    path = root / "ledger" / "measurements.jsonl"
    text = path.read_text()
    path.write_text(text.replace('"value": 0.5', '"value": 0.9', 1))
    with pytest.raises(ledger.LedgerError, match="measurements.jsonl"):
        ledger.verify(root)
    with pytest.raises(ledger.LedgerError, match="measurements.jsonl"):
        ledger.annotate(root, {"task": "ec"}, "caveat", "x")


def test_lines_appended_outside_the_ledger_are_refused(tmp_path):
    root, outputs = tmp_path / "results", _tree(tmp_path)
    ledger.ingest(root, outputs_root=outputs, command="test")
    with open(root / "ledger" / "annotations.jsonl", "a") as handle:
        handle.write('{"status": "invalid"}\n')
    with pytest.raises(ledger.LedgerError, match="annotations.jsonl"):
        ledger.verify(root)


# -- T4: one model name, one checkpoint ---------------------------------------------------------------------

def test_same_model_name_with_another_checkpoint_is_refused(tmp_path):
    root = tmp_path / "results"
    first, second = tmp_path / "o1", tmp_path / "o2"
    card(first, "model_a", SHA_A)
    write_probe(first, ec_metrics("model_a", 0, 0.5))
    card(second, "model_a", SHA_B)
    write_probe(second, ec_metrics("model_a", 0, 0.5), sha=SHA_B)
    ledger.ingest(root, outputs_root=first, command="test")
    before = len(ledger.read_records(root, "measurements"))
    with pytest.raises(ledger.LedgerError, match="model_a.*sha256"):
        ledger.ingest(root, outputs_root=second, command="test")
    assert len(ledger.read_records(root, "measurements")) == before


def test_card_and_embedding_checkpoints_must_agree(tmp_path):
    outputs = tmp_path / "outputs"
    card(outputs, "model_a", SHA_B)
    write_probe(outputs, ec_metrics("model_a", 0, 0.5), sha=SHA_A)
    with pytest.raises(ledger.LedgerError, match="card"):
        ledger.ingest(tmp_path / "results", outputs_root=outputs, command="test")


def test_random_init_control_shares_the_template_sha_without_conflict(tmp_path):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    write_probe(outputs, ec_metrics("model_a", 0, 0.5))
    write_probe(outputs, ec_metrics("model_a.random_init", 0, 0.3), random_init=True)
    ledger.ingest(root, outputs_root=outputs, command="test")
    kinds = {(r["model_key"], r["model_kind"]) for r in ledger.read_records(root, "measurements")}
    assert kinds == {("model_a", "mind"), ("model_a.random_init", "mind_random_init")}


def test_random_init_probe_whose_splits_have_different_initial_weights_is_an_error(tmp_path):
    outputs = tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    out = write_probe(outputs, ec_metrics("model_a.random_init", 0, 0.3), random_init=True)
    config = json.loads((out / "config.json").read_text())
    for split, weights in zip(("train", "valid", "test"), ("a", "a", "b")):
        config["embeddings"][split]["init_fingerprint"] = weights
    (out / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="different random-init weights"):
        ledger.ingest(tmp_path / "results", outputs_root=outputs, command="test")


@pytest.mark.parametrize("edit,message", [
    (lambda c: c["embeddings"]["test"].update(init_seed=3), "init seeds"),
    (lambda c: [record.update(init_seed=3) for record in c["embeddings"].values()], "has model id 'model_a.random_init_s3'"),
    (lambda c: c["embeddings"]["test"].update(snapshot="model_b"), "name snapshots"),
    (lambda c: [record.update(snapshot="model_b") for record in c["embeddings"].values()], "has model id 'model_b.random_init'"),
    (lambda c: [record.update(init_seed=None) for record in c["embeddings"].values()], "init seeds"),
])
def test_random_init_probe_must_agree_on_template_and_init_seed_with_its_model_id(tmp_path, edit, message):
    outputs = tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    out = write_probe(outputs, ec_metrics("model_a.random_init", 0, 0.3), random_init=True, init_fingerprint="p" * 64)
    config = json.loads((out / "config.json").read_text())
    edit(config)
    (out / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match=message):
        ledger.ingest(tmp_path / "results", outputs_root=outputs, command="test")


def test_random_init_probe_with_a_seeded_model_id_records_its_init_seed(tmp_path):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    write_probe(outputs, ec_metrics("model_a.random_init_s4", 0, 0.3), random_init=True, init_seed=4,
                init_fingerprint="p" * 64)
    ledger.ingest(root, outputs_root=outputs, command="test")
    rows = ledger.read_records(root, "measurements")
    assert {(r["template_model_key"], r["init_seed"]) for r in rows} == {("model_a", 4)}


def test_ledger_suffix_matches_the_registry_suffix():
    from downstream.common.registry import RANDOM_INIT_SUFFIX

    assert ledger.RANDOM_INIT_ID_SUFFIX == RANDOM_INIT_SUFFIX


def test_rows_store_the_fingerprint_of_the_random_init_weights(tmp_path):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    write_probe(outputs, ec_metrics("model_a", 0, 0.5))
    write_probe(outputs, ec_metrics("model_a.random_init", 0, 0.3), random_init=True, init_fingerprint="p" * 64)
    write_probe(outputs, molnet_cls_metrics("model_a.random_init", 0, 0.6), random_init=True)  # recorded none
    for seed in (0, 1):  # each fine-tune seed starts from the weights of its own init seed
        write_finetune(outputs, ec_metrics("model_a.random_init", seed, 0.4, protocol="finetune"), random_init=True,
                       init_fingerprint=f"{seed}" * 64)
    write_finetune(outputs, ec_metrics("model_a", 0, 0.6, protocol="finetune"))
    ledger.ingest(root, outputs_root=outputs, command="test")
    found = {(r["task"], r["model_key"], r["protocol_family"], r["init_seed"], r["init_fingerprint"])
             for r in ledger.read_records(root, "measurements")}
    assert found == {("ec", "model_a", "frozen_probe", None, None), ("ec", "model_a", "finetune", None, None),
                     ("ec", "model_a.random_init", "frozen_probe", 0, "p" * 64),
                     ("mn_bace", "model_a.random_init", "frozen_probe", 0, None),
                     ("ec", "model_a.random_init", "finetune", 0, "0" * 64),
                     ("ec", "model_a.random_init", "finetune", 1, "1" * 64)}


# -- T5 / T6: malformed inputs fail loudly ----------------------------------------------------------------

def test_missing_value_without_a_reason_is_an_error(tmp_path):
    outputs = tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    metrics = ec_metrics("model_a", 0, 0.5)
    metrics["test"]["all"]["pair_aupr"] = None
    path = write_probe(outputs, metrics) / "metrics.json"
    with pytest.raises(ValueError, match=f"pair_aupr.*{path}"):
        ledger.ingest(tmp_path / "results", outputs_root=outputs, command="test")


def test_undefined_correlation_keeps_its_reason(tmp_path):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    metrics = lba_metrics("model_a", 0, 1.5)
    metrics["test"]["all"] = lba_block(1.5, pearson=None, reason="constant_prediction")
    write_probe(outputs, metrics, splits=("train", "val", "test"))
    ledger.ingest(root, outputs_root=outputs, command="test")
    row, = _rows(root, eval_split="test", metric="pearson_r")
    assert row["value"] is None and row["undefined_reason"] == "constant_prediction"
    assert _rows(root, eval_split="test", metric="rmse")[0]["value"] == 1.5


def test_unknown_kind_and_unknown_field_are_errors(tmp_path):
    outputs = tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    metrics = ec_metrics("model_a", 0, 0.5)
    metrics["kind"] = "ranking"
    write_probe(outputs, metrics)
    with pytest.raises(ValueError, match="kind 'ranking'"):
        ledger.ingest(tmp_path / "r1", outputs_root=outputs, command="test")
    metrics = ec_metrics("model_a", 0, 0.5)
    metrics["test"]["all"]["histogram"] = {"a": 1}
    write_probe(outputs, metrics)
    with pytest.raises(ValueError, match="histogram"):
        ledger.ingest(tmp_path / "r2", outputs_root=outputs, command="test")


def test_legacy_file_without_kind_takes_the_catalog_kind_visibly(tmp_path):
    """Older EC probes wrote no ``kind``; the catalog kind is used and the gap is listed."""
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    metrics = ec_metrics("model_a", 0, 0.5)
    del metrics["kind"]
    write_probe(outputs, metrics)
    ledger.ingest(root, outputs_root=outputs, command="test")
    row = _rows(root, metric="fmax", eval_split="test", subset="all")[0]
    assert row["kind"] == "multilabel" and "kind" in row["missing_provenance"]


def test_metrics_outside_the_catalog_are_kept_and_marked(tmp_path):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    write_probe(outputs, ec_metrics("model_a", 0, 0.5))
    ledger.ingest(root, outputs_root=outputs, command="test")
    extra, = _rows(root, eval_split="test", subset="all", metric="subset_accuracy@0.5")
    assert extra["is_catalog_metric"] is False and extra["value"] == 0.1


# -- T6b: a task of another checkout in the shared outputs root must not block the ingest of the others ------------

def _foreign_task_file(outputs, task="futuretask", model_id="model_a"):
    metrics = {**ec_metrics(model_id, 0, 0.5), "task": task}
    return write_probe(outputs, metrics) / "metrics.json"


def test_result_of_a_task_outside_the_catalog_is_listed_and_the_known_files_are_ingested(tmp_path):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    write_probe(outputs, ec_metrics("model_a", 0, 0.5))
    foreign = _foreign_task_file(outputs)
    record = ledger.ingest(root, outputs_root=outputs, command="test")
    assert record["files_seen"] == 1 and record["rows_added"] > 0
    assert record["files_unknown_task"] == [str(foreign)]
    assert {row["task"] for row in _rows(root)} == {"ec"}
    again = ledger.ingest(root, outputs_root=outputs, command="test")  # still visible, still nothing added
    assert again["rows_added"] == 0 and again["files_unknown_task"] == [str(foreign)]


def test_command_line_warns_for_each_file_of_an_unknown_task(tmp_path, capsys):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    write_probe(outputs, ec_metrics("model_a", 0, 0.5))
    foreign = _foreign_task_file(outputs)
    assert ledger.main(["--results-root", str(root), "add", "--outputs-root", str(outputs)]) == 0
    captured = capsys.readouterr()
    assert "not in the ledger catalog" in captured.err and str(foreign) in captured.err
    assert json.loads(captured.out)["files_unknown_task"] == [str(foreign)]


def test_file_of_an_unknown_task_is_ingested_once_the_catalog_knows_it(tmp_path):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    write_probe(outputs, ec_metrics("model_a", 0, 0.5))
    _foreign_task_file(outputs)
    ledger.ingest(root, outputs_root=outputs, command="test")
    catalog = ledger.load_catalog()
    catalog["tasks"]["futuretask"] = catalog["tasks"]["ec"]
    record = ledger.ingest(root, outputs_root=outputs, command="test", catalog=catalog)
    assert record["files_unknown_task"] == [] and record["rows_added"] > 0
    assert {row["task"] for row in _rows(root)} == {"ec", "futuretask"}


def test_metrics_naming_an_unknown_task_in_a_known_task_folder_stay_an_error_naming_the_file(tmp_path):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    path = write_probe(outputs, ec_metrics("model_a", 0, 0.5)) / "metrics.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "task": "futuretask"}))
    with pytest.raises(ValueError, match=r"futuretask.*not in the ledger catalog") as error:
        ledger.ingest(root, outputs_root=outputs, command="test")
    assert str(path) in str(error.value)


# -- T7: concurrent writers never interleave or lose lines ---------------------------------------------------

def _append_many(root, worker):
    for i in range(40):
        ledger.append_records(root, "ingests", [{"worker": worker, "i": i, "pad": "x" * 2000}])


def test_parallel_appends_keep_the_ledger_consistent(tmp_path):
    root = tmp_path / "results"
    context = multiprocessing.get_context("fork")
    workers = [context.Process(target=_append_many, args=(root, w)) for w in range(3)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
        assert worker.exitcode == 0
    records = ledger.read_records(root, "ingests")
    assert len(records) == 120 and len({(r["worker"], r["i"]) for r in records}) == 120
    ledger.verify(root)


# -- T8: the run's own commit is never borrowed from the embedding step ---------------------------------------

def test_missing_probe_commit_is_listed_not_copied(tmp_path):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    write_probe(outputs, ec_metrics("model_a", 0, 0.5), run_git=None)
    ledger.ingest(root, outputs_root=outputs, command="test")
    row = _rows(root, metric="fmax", eval_split="test", subset="all")[0]
    assert row["code_git_run"] is None and "run_git" in row["missing_provenance"]
    assert row["code_git_embed"] == [EMBED_GIT]
    assert "train_config_sha256" in row["missing_provenance"]  # cards carry no training config hash


# -- models, selection rule, baselines ---------------------------------------------------------------------

def test_model_card_selection_rule_comes_from_the_card(tmp_path):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    card(outputs, "model_a_last", SHA_B, best=False, epoch=28)
    write_probe(outputs, ec_metrics("model_a", 0, 0.5))
    write_probe(outputs, ec_metrics("model_a_last", 0, 0.5), sha=SHA_B)
    ledger.ingest(root, outputs_root=outputs, command="test")
    models = {m["model_key"]: m for m in ledger.read_records(root, "models")}
    assert models["model_a"]["selection_rule"].startswith("best-checkpoint by val_total_loss")
    assert models["model_a_last"]["selection_rule"].startswith("not the ModelCheckpoint best")
    assert models["model_a"]["sha256"] == SHA_A and models["model_a"]["epoch"] == 98


def test_hf_baseline_is_identified_by_revision(tmp_path):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    write_probe(outputs, ec_metrics("esm2_t6_8M_UR50D", 0, 0.7, pooling="mean_residues"), hf=True)
    ledger.ingest(root, outputs_root=outputs, command="test")
    row = _rows(root, metric="fmax", eval_split="test", subset="all")[0]
    assert row["model_kind"] == "hf_baseline" and row["model_sha256"] is None
    assert row["hf_revision"] == "c731040fcd8d73dceaa04b0a8e6329b345b0f5df"


def test_embedding_only_sets_are_recorded_for_the_missing_report(tmp_path):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    write_embeddings_only(outputs, "go_cc", "model_a")
    summary = ledger.ingest(root, outputs_root=outputs, command="test")
    assert summary["rows_added"] == 0
    ingest, = ledger.read_records(root, "ingests")
    assert {"task": "go_cc", "model_key": "model_a", "splits": ["test", "train", "valid"]} in ingest["embedding_sets"]


# -- pretraining evaluations ---------------------------------------------------------------------------------

def _eval_dir(path, *, counterfactual=None, hiding=None, exclusions="absent", ce=0.2):
    path.mkdir(parents=True)
    provenance = {"checkpoint": {"path": "/m/model.ckpt", "sha256": SHA_A, "epoch": 98},
                  "git": {"commit": RUN_GIT, "dirty": True}, "split": "test", "seed": 0,
                  "masking_protocol": {"mlm_mask_ratio": 0.15}}
    if hiding is not None:
        provenance["unimol_masked_geometry_hiding"] = hiding
    if exclusions != "absent":
        provenance["corpus_exclusions"] = exclusions
    summary = {"n_masked": 100, "top1_acc_real": 0.9, "top3_acc_real": 0.99, "ce_real": ce, "ece_real": 0.01,
               "top1_acc_virtual": None}
    metrics = {"provenance": provenance, "plan": {}, "losses": {}, "mask_digest": {},
               "domain_mlm": {"protein": {"batches": 3, "summary": summary},
                              "unimol": {"batches": 3, "summary": summary}}}
    if counterfactual:
        provenance["counterfactual"] = {"mode": counterfactual, "domains": ["unimol"]}
        metrics["counterfactual"] = {"mode": counterfactual}
    (path / "metrics.json").write_text(json.dumps(metrics))
    return path


def test_pretraining_and_counterfactual_evals_are_separate_tasks(tmp_path):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    plain = _eval_dir(tmp_path / "eval" / "model_a_test")
    noise = _eval_dir(tmp_path / "eval" / "cf" / "masked_pos_noise", counterfactual="masked_pos_noise")
    ledger.ingest(root, outputs_root=outputs, eval_dirs=[plain, noise], command="test")
    top1, = _rows(root, task="pretrain_eval", subset="protein", metric="top1_acc_real")
    assert top1["value"] == 0.9 and top1["model_sha256"] == SHA_A and top1["code_git_run"] == RUN_GIT + "+dirty"
    cf = _rows(root, task="counterfactual", subset="unimol", metric="top1_acc_real")
    assert len(cf) == 1 and cf[0]["protocol_id"] == "masked_pos_noise"
    assert top1["protocol_settings_sha256"] != cf[0]["protocol_settings_sha256"]


def test_eval_settings_carry_the_effective_geometry_hiding(tmp_path):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    on = {"enabled": True, "bond_threshold_angstrom": 2.1}
    off = {"enabled": False, "bond_threshold_angstrom": None}
    dirs = {
        "legacy": _eval_dir(tmp_path / "e" / "legacy", counterfactual="none"),  # metrics.json written before the record
        "forced_on": _eval_dir(tmp_path / "e" / "forced_on", counterfactual="none",
                               hiding={"source": "on", "checkpoint": off, "effective": on}),
        "trained_on": _eval_dir(tmp_path / "e" / "trained_on", counterfactual="none",
                                hiding={"source": "checkpoint", "checkpoint": on, "effective": on}),
        "off": _eval_dir(tmp_path / "e" / "off", counterfactual="none",
                         hiding={"source": "checkpoint", "checkpoint": off, "effective": off}),
    }
    ledger.ingest(root, outputs_root=outputs, eval_dirs=list(dirs.values()), command="test")
    sha = {}
    for row in _rows(root, task="counterfactual", subset="unimol", metric="top1_acc_real"):
        name = Path(row["source_metrics_path"]).parent.name
        sha[name] = row["protocol_settings_sha256"]
    assert set(sha) == set(dirs)
    # the same effective condition shares one settings hash, whatever the source of the flag
    assert sha["forced_on"] == sha["trained_on"]
    assert sha["off"] != sha["forced_on"]
    # a legacy file keeps the hash it had before the record existed
    legacy_settings = {"masking_protocol": {"mlm_mask_ratio": 0.15}, "counterfactual": {"mode": "none", "domains": ["unimol"]},
                       "domains": None}
    assert sha["legacy"] == ledger.sha256_json(legacy_settings)


DIGEST_A, DIGEST_B = "a" * 64, "b" * 64
# settings hash of a plain evaluation written before the exclusion record existed (recorded value, must not change)
LEGACY_PLAIN_EVAL_SETTINGS_SHA = "a2805c956204fe242760cffd96b8b7a83bdd7e18998259b14329e2032669705d"


def _exclusion(digest, path="/m/manifest.json"):
    return {"manifest": path, "sha256": digest, "requested_ids_by_domain": {"unimol": 3}}


def _settings_sha_by_dir(tmp_path, dirs):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    ledger.ingest(root, outputs_root=outputs, eval_dirs=list(dirs.values()), command="test")
    return root, {Path(r["source_metrics_path"]).parent.name: r["protocol_settings_sha256"]
                  for r in _rows(root, task="pretrain_eval", subset="unimol", metric="ce_real")}


def test_eval_settings_are_identified_by_the_exclusion_manifest_content_not_its_path(tmp_path):
    dirs = {name: _eval_dir(tmp_path / "e" / name, exclusions=exclusions) for name, exclusions in {
        "absent": "absent", "null": None, "clean_a": _exclusion(DIGEST_A), "clean_a_moved": _exclusion(DIGEST_A, "/other/dir/m.json"),
        "clean_b": _exclusion(DIGEST_B)}.items()}
    _, sha = _settings_sha_by_dir(tmp_path, dirs)
    assert set(sha) == set(dirs)
    assert sha["absent"] == sha["null"] == LEGACY_PLAIN_EVAL_SETTINGS_SHA  # no manifest: the hash of every earlier evaluation
    assert sha["clean_a"] == sha["clean_a_moved"]  # same content at another path is the same protocol
    assert len({sha["absent"], sha["clean_a"], sha["clean_b"]}) == 3  # unfiltered, manifest A and manifest B are three cells


def test_current_and_clean_evaluations_of_one_checkpoint_are_separate_report_sections(tmp_path):
    from downstream import ledger_report
    dirs = {"current": _eval_dir(tmp_path / "e" / "current", ce=0.2),
            "clean": _eval_dir(tmp_path / "e" / "clean", exclusions=_exclusion(DIGEST_A), ce=0.7)}
    root, _ = _settings_sha_by_dir(tmp_path, dirs)
    sections = ledger_report.sections(ledger_report.load_state(root), "pretrain_eval")
    assert len(sections) == 2
    for section in sections:
        assert not section["older"]  # neither evaluation replaces the other as a refreshed cell
        ce = [r["value"] for r in section["rows"] if r["subset"] == "unimol" and r["metric"] == "ce_real"]
        assert len(ce) == 1
    assert sorted(r["value"] for s in sections for r in s["rows"] if r["subset"] == "unimol" and r["metric"] == "ce_real") == [0.2, 0.7]


@pytest.mark.parametrize("record", [{"manifest": "/m.json"}, {"sha256": None}, {"sha256": ""}, {"sha256": "abc"},
                                    {"sha256": "A" * 64}, {"sha256": 7}, "/m.json", []])
def test_an_exclusion_record_without_a_content_digest_is_refused(tmp_path, record):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    bad = _eval_dir(tmp_path / "e" / "bad", exclusions=record)
    with pytest.raises(ValueError, match="corpus_exclusions has no 64-hex content 'sha256'"):
        ledger.ingest(root, outputs_root=outputs, eval_dirs=[bad], command="test")
    assert ledger.read_records(root, "measurements") == []


# -- annotations -------------------------------------------------------------------------------------------

def test_annotations_select_rows_and_the_latest_status_wins(tmp_path):
    root, outputs = tmp_path / "results", _tree(tmp_path)
    ledger.ingest(root, outputs_root=outputs, command="test")
    ledger.annotate(root, {"task": "ec", "data_revision": "rev_v2"}, "superseded", "test set changed",
                    replaced_by="rev_v3")
    ledger.annotate(root, {"task": "ec", "run_seed": 0}, "caveat", "seed 0 odd")
    rows = ledger.apply_annotations(ledger.read_records(root, "measurements"),
                                    ledger.read_records(root, "annotations"))
    ec0 = [r for r in rows if r["task"] == "ec" and r["run_seed"] == 0]
    assert all(r["status"] == "superseded" and r["caveats"] == ["seed 0 odd"] for r in ec0)
    assert all(r["status"] == "valid" for r in rows if r["task"] == "lba")
    ledger.annotate(root, {"task": "ec"}, "valid", "restored")
    rows = ledger.apply_annotations(ledger.read_records(root, "measurements"),
                                    ledger.read_records(root, "annotations"))
    assert all(r["status"] == "valid" for r in rows if r["task"] == "ec")


@pytest.mark.parametrize("selector, status, message", [
    ({"task": "nope"}, "superseded", "matches no measurement"),
    ({"tsk": "ec"}, "superseded", "unknown selector field"),
    ({"task": "ec"}, "deleted", "status"),
    ({}, "superseded", "empty selector"),
])
def test_bad_annotations_are_refused(tmp_path, selector, status, message):
    root, outputs = tmp_path / "results", _tree(tmp_path)
    ledger.ingest(root, outputs_root=outputs, command="test")
    with pytest.raises(ledger.LedgerError, match=message):
        ledger.annotate(root, selector, status, "reason")
    assert ledger.read_records(root, "annotations") == []


def test_a_pretrained_model_named_like_a_random_init_control_is_refused(tmp_path):
    """One key must not hold a pretrained row and a random-init control row, even with the same template sha."""
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    card(outputs, "model_a.random_init", SHA_A)
    write_probe(outputs, ec_metrics("model_a.random_init", 0, 0.2))                      # pretrained, named like a control
    write_probe(outputs, ec_metrics("model_a.random_init", 1, 0.8), random_init=True)    # the control of model_a
    with pytest.raises(ledger.LedgerError, match="recorded as both"):
        ledger.ingest(root, outputs_root=outputs, command="test")


def test_the_refusal_of_a_shared_key_names_the_colliding_files_of_both_kinds(tmp_path):
    root, outputs = tmp_path / "results", tmp_path / "outputs"
    card(outputs, "model_a", SHA_A)
    card(outputs, "model_a.random_init", SHA_A)
    pretrained = [write_probe(outputs, ec_metrics("model_a.random_init", seed, 0.2)) for seed in (0, 1)]
    controls = [write_probe(outputs, ec_metrics("model_a.random_init", seed, 0.8), random_init=True)
                for seed in (2, 3, 4, 5, 6)]
    with pytest.raises(ledger.LedgerError) as caught:
        ledger.ingest(root, outputs_root=outputs, command="test")
    text = str(caught.value)
    assert "recorded as both 'mind'" in text and "'mind_random_init'" in text
    for folder in pretrained:  # every file of the two-file side
        assert str((folder / "metrics.json").resolve()) in text
    assert sum(str((folder / "metrics.json").resolve()) in text for folder in controls) == 3  # the first three, sorted
    assert "and 2 more" in text
    assert ledger.read_records(root, "measurements") == []  # still refused, nothing appended


def test_metrics_files_lists_the_files_of_one_model_and_kind():
    rows = [{"model_key": "m", "model_kind": "mind", "source_metrics_path": "/x/b.json"},
            {"model_key": "m", "model_kind": "mind", "source_metrics_path": "/x/a.json"},
            {"model_key": "m", "model_kind": "mind_random_init", "source_metrics_path": "/y/c.json"},
            {"model_key": "n", "model_kind": "mind", "source_metrics_path": "/z/d.json"}]
    assert ledger.metrics_files(rows, "m", "mind") == "/x/a.json, /x/b.json"
    assert ledger.metrics_files(rows, "m") == "/x/a.json, /x/b.json, /y/c.json"
    assert ledger.metrics_files(rows, "m", "mind", limit=1) == "/x/a.json and 1 more"
    assert ledger.metrics_files(rows, "none") == "no file recorded"


def test_the_pretraining_seed_comes_from_the_saved_config_before_the_logged_command(tmp_path):
    folder = tmp_path / "snap"
    folder.mkdir()
    logged = {"wandb_runs": {"r": {"args": ["--seed", "7"]}}}
    assert ledger._train_seed(logged, folder / "card.json") == 7                  # no hparams.json: logged command
    (folder / "hparams.json").write_text(json.dumps({"seed": 43}))
    assert ledger._train_seed(logged, folder / "card.json") == 43                 # resolved config wins
    assert ledger._train_seed({}, folder / "card.json") == 43                     # scaling snapshots log no command
    (folder / "hparams.json").write_text(json.dumps({"lr": 1}))
    assert ledger._train_seed({}, folder / "card.json") is None


# -- PLAN=1: the checks run, the record is returned, nothing is created or written ---------------------------------

def _files(path):
    return sorted(str(p.relative_to(path)) for p in path.rglob("*")) if path.exists() else None


def test_an_ingest_plan_returns_the_record_and_writes_nothing(tmp_path):
    outputs = _tree(tmp_path)
    root = tmp_path / "results"
    planned = ledger.ingest(root, outputs_root=outputs, command="test", plan=True)
    assert planned["rows_added"] > 0 and planned["files_seen"] > 0
    assert not root.exists()  # no ledger directory, no lock file
    real = ledger.ingest(root, outputs_root=outputs, command="test")
    assert real["rows_added"] == planned["rows_added"] and real["models_added"] == planned["models_added"]
    before = _files(root)
    again = ledger.ingest(root, outputs_root=outputs, command="test", plan=True)
    assert again["rows_added"] == 0 and _files(root) == before


def test_an_annotation_plan_checks_and_returns_the_record_without_appending(tmp_path):
    outputs = _tree(tmp_path)
    root = tmp_path / "results"
    ledger.ingest(root, outputs_root=outputs, command="test")
    before = {name: len(ledger.read_records(root, name)) for name in ledger.LEDGER_FILES}
    files = _files(root)
    record = ledger.annotate(root, {"task": "ec"}, "superseded", "plan only", plan=True)
    assert record["status"] == "superseded" and record["rows_matched_at_creation"] > 0
    assert {name: len(ledger.read_records(root, name)) for name in ledger.LEDGER_FILES} == before
    assert _files(root) == files
    with pytest.raises(ledger.LedgerError, match="matches no measurement"):
        ledger.annotate(root, {"task": "no_such_task"}, "superseded", "plan only", plan=True)
    with pytest.raises(ledger.LedgerError, match="unknown selector field"):
        ledger.annotate(tmp_path / "empty", {"task": "ec"}, "superseded", "plan only", plan=True)
    assert not (tmp_path / "empty").exists()
