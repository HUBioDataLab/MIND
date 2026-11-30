"""Sequence screen of downstream RNAs against the pretraining chains (synthetic references and chunks; the real corpus is
never read)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.data.collate import collate

from downstream.common import rna_graph as rg

from downstream.common import sequence_leakage as sl

RNG = np.random.default_rng(7)


def random_rna(length: int) -> str:
    return "".join(RNG.choice(list("ACGU"), size=length))


def mutate(sequence: str, positions) -> str:
    swap = {"A": "C", "C": "G", "G": "U", "U": "A"}
    letters = list(sequence)
    for position in positions:
        letters[position] = swap[letters[position]]
    return "".join(letters)


@pytest.fixture(scope="module")
def corpus():
    chains = {f"c{i}": random_rna(int(RNG.integers(60, 140))) for i in range(40)}
    return chains


@pytest.fixture(scope="module")
def reference(corpus):
    splits = ["train"] * 20 + ["val"] * 10 + ["test"] * 10
    return sl.reference_from_records([(name, seq, split) for (name, seq), split in zip(corpus.items(), splits)], kmer=6)


def test_exact_substring_and_near_matches_are_found_with_their_splits(corpus, reference):
    train_chain, val_chain, test_chain = corpus["c3"], corpus["c25"], corpus["c35"]
    queries = {
        "exact_train": train_chain,
        "inside_val": val_chain[10:50],
        "ten_percent_off_test": mutate(test_chain[:60], range(0, 60, 10)),
        "thirty_percent_off_train": mutate(corpus["c5"][:60], range(0, 60, 3)),
        "random": random_rna(70),
    }
    summary, rows = sl.screen(queries, reference)
    by_query = {row["query"]: row for row in rows}
    assert summary["queries"] == 5 and summary["reference_chains"] == 40
    assert by_query["exact_train"]["exact_matches"] == 1 and by_query["exact_train"]["splits_by_level"]["1.00"] == ["train"]
    assert by_query["inside_val"]["contained_in"] == 1 and by_query["inside_val"]["splits_by_level"]["1.00"] == ["val"]
    near = by_query["ten_percent_off_test"]
    assert near["splits_by_level"]["1.00"] == [] and near["splits_by_level"]["0.90"] == ["test"]
    assert near["best_chain"] == "c35" and 0.85 <= near["best_identity"] < 1.0 and near["best_coverage"] >= 0.9
    far = by_query["thirty_percent_off_train"]
    assert far["splits_by_level"]["0.90"] == [] and far["splits_by_level"]["0.70"] in (["train"], [])
    assert by_query["random"]["splits_by_level"]["0.90"] == [] and by_query["random"]["best_identity"] in (None,) or (
        by_query["random"]["best_identity"] < 0.9)
    counts = summary["counts_by_level"]["0.90"]
    assert counts["seen_train"] == 1 and counts["seen_val"] == 1 and counts["seen_test"] == 1 and counts[sl.UNSEEN] == 2
    assert sum(counts.values()) == 5


def test_short_queries_are_scanned_against_every_chain(reference, corpus):
    short = corpus["c30"][20:30]                      # 10 nt: five 6-mers, below the k-mer route
    summary, rows = sl.screen({"short": short, "long": corpus["c30"][:60]}, reference,
                                 mode="heuristic")
    by_query = {row["query"]: row for row in rows}
    assert by_query["short"]["prefilter"] == "full_scan" and by_query["short"]["candidates"] == 40
    assert by_query["long"]["prefilter"] == "kmer" and by_query["long"]["candidates"] < 40
    assert by_query["short"]["splits_by_level"]["1.00"] == ["test"] and summary["prefilter_routes"] == {"full_scan": 1, "kmer": 1}
    assert summary["mode"] == "heuristic" and summary["screening_parameters"]["kmer"] == 6


def test_category_precedence_is_train_then_val_then_test():
    assert sl.category(["test", "val"]) == "seen_val" and sl.category(["val", "train"]) == "seen_train"
    assert sl.category(["test"]) == "seen_test" and sl.category([]) == "no_hit_detected"


@pytest.mark.parametrize("queries,message", [({}, "no query sequence"), ({"a": ""}, "empty sequence"),
                                             ({"a": "ACGX"}, "outside A, C, G, U"),
                                             ({"a": "ACGTU"}, "mixes T and U")])
def test_invalid_queries_raise(reference, queries, message):
    with pytest.raises(sl.SequenceLeakageError, match=message):
        sl.screen(queries, reference)


def test_invalid_references_and_settings_raise(corpus):
    with pytest.raises(sl.SequenceLeakageError, match="same positive number"):
        sl.reference_from_records([])
    with pytest.raises(sl.SequenceLeakageError, match="duplicated chain ids"):
        sl.reference_from_records([("a", "ACGUACGU", "train"), ("a", "ACGUACGU", "val")])
    with pytest.raises(sl.SequenceLeakageError, match="unknown pretraining splits"):
        sl.reference_from_records([("a", "ACGUACGU", "holdout")])
    with pytest.raises(sl.SequenceLeakageError, match="empty sequence"):
        sl.reference_from_records([("a", "", "train")])
    reference = sl.reference_from_records([("a", "ACGUACGUACGU", "train")])
    with pytest.raises(sl.SequenceLeakageError, match="levels and min_coverage"):
        sl.screen({"q": "ACGUACGU"}, reference, levels=[1.5])
    with pytest.raises(sl.SequenceLeakageError, match="kmer"):
        sl.Reference(["a"], ["ACGU"], ["train"], kmer=1)


def test_chain_sequence_counts_non_acgu_blocks():
    assert sl.chain_sequence(["A", "c", "G", "U"]) == ("ACGU", 0)
    assert sl.chain_sequence(["A", "5MU", "N"]) == ("ANN", 2)
    with pytest.raises(sl.SequenceLeakageError, match="without blocks"):
        sl.chain_sequence([])


def write_chunks(root: Path, chains: dict, layout: dict) -> Path:
    """A plan CSV and collated chunks in the layout of the edge-free corpus (``block_symbols`` per block)."""
    plan = root / "toy_edgefree_plan.csv"
    rows = []
    for (split, chunk), names in layout.items():
        samples = [Data(z=torch.ones(len(chains[n]), dtype=torch.uint8), block_symbols=list(chains[n]), mol_id=n)
                   for n in names]
        data, slices, _ = collate(Data, data_list=samples, increment=False, add_batch=False)
        name = f"toy_edgefree_{split}_chunk_{chunk:03d}"
        target = root / name / "processed"
        target.mkdir(parents=True)
        torch.save((data, slices, rg.edge_free_schema({"builder": "test"})), target / f"{name}_edgefree_v1.pt")
        rows += [(n, split, chunk, i) for i, n in enumerate(names)]
    with open(plan, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "split", "chunk", "position"])
        writer.writerows(rows)
    return plan


def test_reference_from_chunks_reads_block_symbols_in_plan_order(tmp_path):
    chains = {"1abc_A": "GGCAUCGAUCG", "1abc_B": "CCGAUGGCAUU", "2xyz_A": "AUGCCAUUGGC", "3pqr_A": "UGGCNCAUGCC"}
    plan = write_chunks(tmp_path, chains, {("train", 0): ["1abc_A", "1abc_B"], ("train", 1): ["2xyz_A"], ("val", 0): ["3pqr_A"]})
    reference, audit = sl.reference_from_chunks(plan, kmer=4)
    assert reference.ids == ["1abc_A", "1abc_B", "2xyz_A", "3pqr_A"] and reference.splits == ["train", "train", "train", "val"]
    assert reference.sequences[0] == "GGCAUCGAUCG" and reference.sequences[3] == "UGGCNCAUGCC"
    assert audit["chunks_read"] == 3 and audit["chains"] == 4 and audit["blocks_not_acgu_written_as_n"] == 1
    assert audit["chains_by_split"] == {"train": 3, "val": 1}


def test_reference_from_chunks_refuses_inconsistent_plans(tmp_path):
    chains = {"a": "GGCAUCGAUCG", "b": "CCGAUGGCAUU"}
    plan = write_chunks(tmp_path, chains, {("train", 0): ["a", "b"]})
    text = plan.read_text()
    plan.write_text(text.replace("b,train,0,1", "b,train,0,5"))
    with pytest.raises(sl.SequenceLeakageError, match="once each"):
        sl.reference_from_chunks(plan)
    plan.write_text(text + "c,train,0,2\n")
    with pytest.raises(sl.SequenceLeakageError, match="the plan lists 3"):
        sl.reference_from_chunks(plan)
    plan.write_text(text.replace("train", "holdout"))
    with pytest.raises(sl.SequenceLeakageError, match="unknown splits"):
        sl.reference_from_chunks(plan)
    plan.write_text(text.replace("b,train,0,1", "a,train,0,1"))
    with pytest.raises(sl.SequenceLeakageError, match="duplicated ids"):
        sl.reference_from_chunks(plan)
    plan.write_text("id,split\na,train\n")
    with pytest.raises(sl.SequenceLeakageError, match="missing columns"):
        sl.reference_from_chunks(plan)
    plan.write_text(text.replace("train,0,", "train,3,"))
    with pytest.raises(FileNotFoundError):
        sl.reference_from_chunks(plan)


def test_cli_writes_a_report_with_counts_and_refuses_to_overwrite(tmp_path, corpus):
    chains = {name: seq for name, seq in list(corpus.items())[:6]}
    plan = write_chunks(tmp_path / "corpus", chains, {("train", 0): list(chains)[:4], ("test", 0): list(chains)[4:]}) \
        if (tmp_path / "corpus").mkdir() is None else None
    fasta = tmp_path / "queries.fasta"
    fasta.write_text(f">same extra words\n{chains['c1']}\n>unrelated\n{random_rna(80)}\n")
    provenance = tmp_path / "provenance.json"
    argv = ["--task", "toy", "--query-fasta", str(fasta), "--plan", str(plan), "--output-dir", str(tmp_path / "out"),
            "--provenance", str(provenance)]
    assert sl.main(argv) == 0
    report = json.loads((tmp_path / "out" / "sequence_leakage_toy.json").read_text())
    assert report["summary"]["queries"] == 2 and report["summary"]["reference_chains"] == 6
    assert report["summary"]["counts_by_level"]["1.00"]["seen_train"] == 1 and report["summary"]["counts_by_level"]["1.00"][sl.UNSEEN] == 1
    assert report["reference"]["chunks_read"] == 2 and "caveat" in report["summary"]
    lines = (tmp_path / "out" / "sequence_leakage_toy.tsv").read_text().splitlines()
    assert lines[0].split("\t")[0] == "query" and lines[1].startswith("same\t")
    assert json.loads(provenance.read_text())["runs"][0]["kind"] == "sequence_leakage"
    with pytest.raises(FileExistsError):
        sl.main(argv)
    fasta.write_text(">a\nACGU\n>a\nACGU\n")
    with pytest.raises(sl.SequenceLeakageError, match="duplicated query id"):
        sl.read_query_fasta(fasta)


def test_queries_written_with_t_are_read_as_rna(reference, corpus):
    query = corpus["c3"].replace("U", "T")
    summary, rows = sl.screen({"dna_alphabet": query}, reference)
    assert rows[0]["exact_matches"] == 1 and rows[0]["splits_by_level"]["1.00"] == ["train"]


def dispersed(sequence: str, every: int) -> str:
    return mutate(sequence, range(0, len(sequence), every))


def test_exhaustive_mode_finds_dispersed_mismatches_the_prefilter_cannot_see():
    """About 80 % identity at full coverage with a mismatch every fifth base: no 6-mer survives, so the k-mer route
    has no candidate, while the exhaustive default aligns every chain."""
    chain = random_rna(100)
    query = dispersed(chain, 5)
    reference = sl.reference_from_records([("hit", chain, "train")] + [(f"other{i}", random_rna(100), "val") for i in range(5)])
    exhaustive, rows = sl.screen({"q": query}, reference)
    heuristic, heuristic_rows = sl.screen({"q": query}, reference, mode="heuristic", min_shared=10)
    assert exhaustive["mode"] == "exhaustive" and "every chain" in exhaustive["screening_parameters"]
    assert rows[0]["best_chain"] == "hit" and rows[0]["best_identity"] == pytest.approx(0.8, abs=0.03)
    assert rows[0]["splits_by_level"]["0.80"] == ["train"] and exhaustive["counts_by_level"]["0.80"]["seen_train"] == 1
    assert rows[0]["aligned"] == 6 and rows[0]["prefilter"] == "exhaustive"
    assert heuristic_rows[0]["candidates"] == 0 and heuristic_rows[0]["aligned"] == 0
    assert heuristic_rows[0]["best_chain"] is None and heuristic_rows[0]["splits_by_level"]["0.80"] == []
    assert heuristic["counts_by_level"]["0.80"][sl.UNSEEN] == 1 and sl.UNSEEN == "no_hit_detected"
    assert heuristic["screening_parameters"] == {"kmer": 6, "min_shared": 10, "full_scan_below": 20}
    assert "not examined" in heuristic["guarantee"] and "every chain was aligned" in exhaustive["guarantee"]
    assert "no_hit_detected is not proof of absence" in exhaustive["caveat"]


def test_a_short_exact_stretch_is_found_at_a_low_coverage_threshold():
    core = random_rna(25)
    chains = [("a", random_rna(37) + core + random_rna(38), "train"), ("b", random_rna(100), "val")]
    reference = sl.reference_from_records(chains)
    query = random_rna(37) + core + random_rna(38)
    summary, rows = sl.screen({"q": query}, reference, levels=[1.0], min_coverage=0.25)
    assert rows[0]["best_identity"] == 1.0 and rows[0]["best_coverage"] == pytest.approx(0.25, abs=0.01)
    assert rows[0]["splits_by_level"]["1.00"] == ["train"]
    default, default_rows = sl.screen({"q": query}, reference, levels=[1.0])
    assert default_rows[0]["splits_by_level"]["1.00"] == []          # coverage 0.25 < the default 0.9


def test_exact_and_substring_hits_do_not_depend_on_the_prefilter():
    chain = random_rna(80)
    reference = sl.reference_from_records([("a", chain, "test")] + [(f"o{i}", random_rna(80), "val") for i in range(3)])
    query = chain[10:25]                                              # 15 nt: few k-mers, inside chain a
    for mode in sl.MODES:
        _, rows = sl.screen({"q": query, "e": chain}, reference, mode=mode, full_scan_below=1, min_shared=50)
        assert {r["query"]: (r["contained_in"], r["exact_matches"]) for r in rows} == {"q": (1, 0), "e": (0, 1)}
    with pytest.raises(sl.SequenceLeakageError, match="mode must be"):
        sl.screen({"q": query}, reference, mode="fast")


def test_plan_rows_must_be_one_chunk_entry_each(tmp_path):
    chains = {"a": "GGCAUCGAUCG", "b": "CCGAUGGCAUU", "c": "AUGCCAUUGGC"}
    plan = write_chunks(tmp_path, chains, {("train", 0): ["a", "b"], ("val", 0): ["c"]})
    text = plan.read_text()
    plan.write_text(text.replace("b,train,0,1", "b,train,0,0"))
    with pytest.raises(sl.SequenceLeakageError, match="positions 0..1 once each"):
        sl.reference_from_chunks(plan)
    plan.write_text(text.replace("a,train,0,0", "b,train,0,0").replace("b,train,0,1", "a,train,0,1"))
    with pytest.raises(sl.SequenceLeakageError, match="plan id 'b' at position 0 is 'a'"):
        sl.reference_from_chunks(plan)
    plan.write_text(text)
    reference, _ = sl.reference_from_chunks(plan)
    assert reference.ids == ["a", "b", "c"]


def test_first_alignment_is_read_when_optimal_alignments_are_astronomically_many():
    query = ("A" * 20 + "CG") * 60
    chain = ("A" * 19 + "CG") * 60
    found = sl.best_local_alignment(sl._aligner(), query, chain)
    assert found is not None and found["score"] > 1000 and 0.9 < found["identity"] <= 1.0
    assert sl.best_local_alignment(sl._aligner(), "A", "C") is None


def test_distinct_levels_keep_distinct_report_keys_and_colliding_levels_are_refused():
    chain = "ACGUACGUAC" * 3
    reference = sl.reference_from_records([("c1", chain, "train")], kmer=4)
    queries = {"q": "ACGUACGUACGUACGUACGUACGAACGU"}
    summary, rows = sl.screen(queries, reference, levels=[0.801, 0.804, 0.9, 1.0])
    assert summary["levels"] == ["0.801", "0.804", "0.90", "1.00"]
    assert set(summary["counts_by_level"]) == set(summary["levels"]) == set(rows[0]["splits_by_level"])
    assert sl.level_key(0.8) == "0.80"
    with pytest.raises(sl.SequenceLeakageError, match="collide"):
        sl.screen(queries, reference, levels=[0.8, 0.80])


@pytest.mark.parametrize("level, key", [(1e-5, "1e-05"), (1.5e-5, "1.5e-05"), (0.0001, "0.0001"), (0.8, "0.80"),
                                        (0.95, "0.95"), (1.0, "1.00"), (0.801, "0.801")])
def test_level_keys_keep_exponent_forms_and_parse_back(level, key):
    assert sl.level_key(level) == key
    assert float(key) == level


def test_tiny_positive_level_screens_and_reports_under_its_exponent_key():
    reference = sl.reference_from_records([("c1", "ACGUACGUAC" * 3, "train")], kmer=4)
    summary, rows = sl.screen({"q": "ACGUACGUACGUACGU"}, reference, levels=[1e-5, 0.8])
    assert summary["levels"] == ["1e-05", "0.80"]
    assert rows[0]["splits_by_level"] == {"1e-05": ["train"], "0.80": ["train"]}
    assert summary["counts_by_level"]["1e-05"]["seen_train"] == 1
