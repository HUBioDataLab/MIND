"""Thermostability task (FLIP Human-cell, Meltome Atlas, AFDB structures).

Synthetic inputs only (no network, no real archive): the FLIP files are tiny zips built in ``tmp_path``, AFDB models are
written with the PDB helpers and the HTTP session of the fetcher is a fake.
"""

import hashlib
import json
import zipfile

import numpy as np
import pytest
import yaml

from downstream import ledger, probe, report, run_all
from downstream.common import leakage
from downstream.common.structure_io import THREE_TO_ONE
from downstream.tasks import KINDS, TASKS, load_task
from downstream.tasks.thermostability import dataset as thermo
from downstream.tasks.thermostability import prepare as thermo_prepare
from downstream.tasks.thermostability import structures
from downstream_helpers import chain_of, pdb_text

ONE_TO_THREE = {one: three for three, one in THREE_TO_ONE.items()}


# ---------------------------------------------------------------------------
# Config and registration
# ---------------------------------------------------------------------------

def test_checked_in_yaml_pins_the_flip_human_cell_numbers_and_is_registered():
    config = thermo.load_task_config()
    assert "thermostability" in TASKS and load_task("thermostability").KIND == "regression"
    assert thermo.KIND in KINDS and config["kind"] == "regression"
    assert config["expected_row_counts"] == {"train": 5149, "valid": 643, "test": 1366}
    assert sum(config["expected_row_counts"].values()) == 7158 and config["expected_distinct_accessions"] == 7115
    assert config["metric"] == "spearman_rho" and config["standardize_targets"] is True
    assert config["max_residues"] == 1024 and config["length_policy"] == "crop_windows"
    source = config["sources"]["flip_human_cell"]
    assert len(source["commit"]) == 40 and all(len(f["sha256"]) == 64 for f in source["files"].values())
    assert source["run_name"] == "HepG2"
    assert thermo.processed_dir(config).name == "flip_human_cell_dropbb_masksc_crop_windows1024_v1"
    assert config["data_root"].endswith("downstream/thermostability/protein")


def test_config_loader_rejects_bad_decisions(tmp_path):
    data = yaml.safe_load(thermo.TASK_YAML.read_text())
    for change, message in (
        ({"standardize_targets": False}, "standardize_targets must be true"),
        ({"length_policy": "truncate"}, "length_policy must be one of"),
        ({"splits": ["train", "test"]}, "splits must be"),
        ({"kind": "multiclass"}, "task/kind must be"),
        ({"source": "elsewhere"}, "is not configured under sources"),
    ):
        path = tmp_path / "task.yaml"
        path.write_text(yaml.safe_dump({**data, **change}))
        with pytest.raises(ValueError, match=message):
            thermo.load_task_config(path)
    del data["missing_atoms"]
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="missing required keys"):
        thermo.load_task_config(path)


def test_catalog_run_all_and_leakage_registry_know_the_task():
    catalog = ledger.load_catalog()
    spec = catalog["tasks"]["thermostability"]
    assert spec["kind"] == "regression" and spec["target_unit"] == "degrees_celsius"
    assert spec["primary"]["metric"] == "spearman_rho"
    assert {cell["metric"] for cell in spec["required"]} == {"spearman_rho", "pearson_r", "rmse", "mae"}
    units, explicit = run_all.expand_tasks("thermostability", catalog)
    assert [u.task for u in units] == ["thermostability"] and explicit
    assert "thermostability" in run_all.ALL_TASKS
    description = run_all.describe_task(units[0])
    assert description["modality"] == "protein" and description["kind"] == "regression"
    assert set(description["processed"]) == {"train", "valid", "test"}
    query = leakage.load_task_queries()["thermostability"]
    assert query["namespace"] == "uniprot" and "protein_1m" in query["compare_with"]


# ---------------------------------------------------------------------------
# FLIP rows, accessions, split tables
# ---------------------------------------------------------------------------

def flip_csv(rows):
    lines = ["sequence,target,set,validation"]
    lines += [f"{seq},{tm!r},{part},{flag}" for seq, tm, part, flag in rows]
    return "\n".join(lines) + "\n"


def fasta(records):
    return "".join(f">{name} MELTING_POINT={tm!r}\n{seq}\n" for name, seq, tm in records)


FLIP = [  # sequence, Tm, set, validation
    ("MKVLA", 41.5, "train", "False"), ("GGHHK", 45.25, "train", "True"), ("MKVLAW", 50.0, "test", "False"),
    ("UKKRR", 55.5, "train", "False"), ("MKVLA", 43.0, "train", "False"),  # same sequence twice: same protein
]
MELTOME = [  # name, sequence, Tm
    ("P11111_HepG2", "MKVLA", 41.5), ("P11111_HepG2", "MKVLA", 43.0), ("Q22222_HepG2", "GGHHK", 45.25),
    ("P33333_HepG2", "MKVLAW", 50.0), ("P44444_HepG2", "UKKRR", 55.5),
    ("P11111_Jurkat", "MKVLA", 41.5), ("P99999_Jurkat", "GGHHK", 45.25),  # another cell line: ignored
]


def write_archives(tmp_path, flip=FLIP, meltome=MELTOME):
    splits = tmp_path / "splits.zip"
    with zipfile.ZipFile(splits, "w") as handle:
        handle.writestr("splits/human_cell.csv", flip_csv(flip))
    sequences = tmp_path / "seq.zip"
    with zipfile.ZipFile(sequences, "w") as handle:
        handle.writestr("full_dataset_sequences.fasta", fasta(meltome))
    return splits, sequences


def rows_of(tmp_path, flip=FLIP, meltome=MELTOME):
    splits, sequences = write_archives(tmp_path, flip, meltome)
    rows = thermo.read_flip_rows(splits, "splits/human_cell.csv")
    return thermo.assign_accessions(rows, thermo.read_meltome_fasta(sequences, "full_dataset_sequences.fasta", "HepG2"))


def test_flip_rows_get_split_names_and_accessions_from_the_matching_run_only(tmp_path):
    rows = rows_of(tmp_path)
    assert [r["split"] for r in rows] == ["train", "valid", "test", "train", "train"]
    assert [r["accession"] for r in rows] == ["P11111", "Q22222", "P33333", "P44444", "P11111"]
    assert thermo.sample_ids(rows) == ["P11111__1", "Q22222", "P33333", "P44444", "P11111__2"]  # a repeated accession is numbered


def test_flip_reading_fails_loud(tmp_path):
    splits, sequences = write_archives(tmp_path)
    with zipfile.ZipFile(splits, "w") as handle:
        handle.writestr("splits/human_cell.csv", "sequence,target,set\nAAA,1.0,train\n")
    with pytest.raises(ValueError, match="columns"):
        thermo.read_flip_rows(splits, "splits/human_cell.csv")
    for bad_row, message in ((("AXA", 41.0, "train", "False"), "letters outside"), (("AAA", 41.0, "dev", "False"), "unexpected set"),
                             (("AAA", 41.0, "test", "True"), "test row flagged")):
        with zipfile.ZipFile(splits, "w") as handle:
            handle.writestr("splits/human_cell.csv", flip_csv([bad_row]))
        with pytest.raises(ValueError, match=message):
            thermo.read_flip_rows(splits, "splits/human_cell.csv")
    with pytest.raises(ValueError, match="no record of run 'K562'"):
        thermo.read_meltome_fasta(sequences, "full_dataset_sequences.fasta", "K562")


def test_an_unmatched_or_ambiguous_row_raises(tmp_path):
    flip = [("MKVLA", 41.5, "train", "False")]
    with pytest.raises(ValueError, match="0 Meltome accessions"):
        rows_of(tmp_path, flip=[("MKVLA", 41.6, "train", "False")])  # Tm differs
    with pytest.raises(ValueError, match="2 Meltome accessions"):
        rows_of(tmp_path, flip=flip, meltome=MELTOME + [("R55555_HepG2", "MKVLA", 41.5)])


def test_check_rows_enforces_counts_split_disjointness_and_tm_range(tmp_path):
    config = thermo.load_task_config()
    rows = rows_of(tmp_path)
    config.update(expected_row_counts={"train": 3, "valid": 1, "test": 1}, expected_distinct_accessions=4,
                  tm_range_celsius=[40.0, 60.0])
    assert thermo.check_rows(config, rows) == {"rows": {"train": 3, "valid": 1, "test": 1}, "distinct_accessions": 4,
                                               "accessions_in_several_rows": 1}
    with pytest.raises(ValueError, match="row counts"):
        thermo.check_rows({**config, "expected_row_counts": {"train": 4, "valid": 1, "test": 1}}, rows)
    with pytest.raises(ValueError, match="distinct accessions"):
        thermo.check_rows({**config, "expected_distinct_accessions": 5}, rows)
    with pytest.raises(ValueError, match="Tm values outside"):
        thermo.check_rows({**config, "tm_range_celsius": [40.0, 50.0]}, rows)
    crossing = [dict(r) for r in rows]
    crossing[2]["accession"] = "Q22222"  # the same accession in valid and test
    with pytest.raises(ValueError, match="in both valid and test"):
        thermo.check_rows({**config, "expected_distinct_accessions": 3}, crossing)


def make_config(tmp_path, **changes):
    config = thermo.load_task_config(data_root=tmp_path / "thermo")
    config.update({"expected_row_counts": {"train": 3, "valid": 1, "test": 1}, "expected_distinct_accessions": 4,
                   "tm_range_celsius": [40.0, 60.0], **changes})
    return config


def test_split_tables_are_written_once_and_read_back_strictly(tmp_path):
    config = make_config(tmp_path)
    rows = rows_of(tmp_path)
    assert thermo.write_split_tables(config, rows) == {"train": 3, "valid": 1, "test": 1}
    thermo.write_split_tables(config, rows)  # same content: idempotent
    train = thermo.read_split_table(thermo.task_paths(config)["splits"] / "train.tsv")
    assert [(r["id"], r["tm"]) for r in train] == [("P11111__1", 41.5), ("P44444", 55.5), ("P11111__2", 43.0)]
    changed = [dict(r) for r in rows]
    changed[0]["tm"] = 41.75
    with pytest.raises(FileExistsError, match="different content"):
        thermo.write_split_tables(config, changed)
    path = thermo.task_paths(config)["splits"] / "valid.tsv"
    path.write_text("id\taccession\ttm_celsius\tsequence\nQ22222\tQ22222\t45.25\n")
    with pytest.raises(ValueError, match="non-empty cells"):
        thermo.read_split_table(path)
    path.write_text("id\taccession\ttm_celsius\tsequence\nA\tA\t1.0\tMK\nA\tA\t2.0\tMK\n")
    with pytest.raises(ValueError, match="duplicate sample ids"):
        thermo.read_split_table(path)


# ---------------------------------------------------------------------------
# AFDB fetcher
# ---------------------------------------------------------------------------

def afdb_text(sequence, *, plddt=90.0):
    names = [ONE_TO_THREE.get(letter, "SEC") for letter in sequence]
    seqres = [f"SEQRES{i // 13 + 1:>4} A{len(names):>5}  " + " ".join(names[i:i + 13]) for i in range(0, len(names), 13)]
    body = pdb_text({"A": chain_of([n for n in names if n != "SEC"])}).replace(" 20.00 ", f"{plddt:>6.2f} ")
    return "\n".join(seqres) + "\n" + body


def test_parse_model_reads_sequence_and_plddt_and_rejects_unreadable_models():
    sequence, plddt = structures.parse_model(afdb_text("MKVLAW", plddt=80.0))
    assert sequence == "MKVLAW" and plddt == pytest.approx(80.0)
    with pytest.raises(ValueError, match="no SEQRES or CA"):
        structures.parse_model("HEADER nothing\n")
    with pytest.raises(ValueError, match="outside the 20 standard"):
        structures.parse_model(afdb_text("MKV").replace("MET", "XYZ"))
    with pytest.raises(ValueError, match="SEQRES residues but"):
        structures.parse_model(afdb_text("MKVLAW").replace("SEQRES   1 A    6  MET", "SEQRES   1 A    6  MET MET"))


class FakeResponse:
    def __init__(self, status, text=""):
        self.status_code, self.headers, self.text = status, {"Last-Modified": "x", "ETag": "y"}, text

    def iter_content(self, size):
        yield self.text.encode()


class FakeSession:
    def __init__(self, answers):
        self.answers, self.calls, self.agents = answers, [], []

    def get(self, url, **kwargs):
        self.calls.append(url)
        self.agents.append(kwargs["headers"]["User-Agent"])
        answer = self.answers[url.split("AF-")[1].split("-")[0]]
        return answer.pop(0) if isinstance(answer, list) else answer


URL = "https://example.org/AF-{accession}-F1-model_v{version}.pdb"


def fetch(tmp_path, accessions, answers, **kwargs):
    session = FakeSession(answers)
    counts = structures.fetch_models(accessions, tmp_path / "afdb", url_template=URL, version=6, session=session,
                                     sleep=lambda seconds: None, clock=lambda: 0.0, rate=1000.0, **kwargs)
    return counts, session


def test_fetch_records_ok_not_found_and_errors_and_resumes(tmp_path):
    answers = {"P11111": FakeResponse(200, afdb_text("MKVLA")), "Q22222": FakeResponse(404),
               "P33333": FakeResponse(500)}
    counts, session = fetch(tmp_path, ["P11111", "Q22222", "P33333", "P11111"], answers, retries=1)
    assert counts == {"ok": 1, "not_found": 1, "error": 1, "already_present": 0}
    assert set(session.agents) == {structures.USER_AGENT}  # the file server refuses the default agent
    manifest = structures.read_manifest(tmp_path / "afdb")
    assert manifest["P11111"]["sequence"] == "MKVLA" and manifest["P11111"]["bytes"] > 0
    assert len(manifest["P11111"]["sha256"]) == 64 and manifest["P11111"]["mean_plddt"] == 90.0
    assert manifest["Q22222"]["status"] == "not_found" and "HTTP 500" in manifest["P33333"]["error"]
    # second run: the file is kept, the 404 is not asked again, the error is retried and now succeeds
    answers = {"P11111": FakeResponse(500), "Q22222": FakeResponse(500), "P33333": FakeResponse(200, afdb_text("GGHHK"))}
    counts, session = fetch(tmp_path, ["P11111", "Q22222", "P33333"], answers, retries=0)
    assert counts == {"ok": 1, "not_found": 1, "error": 0, "already_present": 1}
    assert [c.split("AF-")[1][:6] for c in session.calls] == ["P33333"]
    records = structures.verify_present(["P11111", "P33333"], tmp_path / "afdb", 6)
    assert records["P33333"]["status"] == "ok"
    (tmp_path / "afdb" / structures.model_name("P11111", 6)).write_text("tampered")
    with pytest.raises(RuntimeError, match="differs from the manifest"):
        structures.verify_present(["P11111"], tmp_path / "afdb", 6)


def test_fetch_waits_after_http_429_and_succeeds_on_retry(tmp_path):
    waited = []
    answers = {"P11111": [FakeResponse(429), FakeResponse(200, afdb_text("MKVLA"))]}
    session = FakeSession(answers)
    clock = {"now": 0.0}
    counts = structures.fetch_models(["P11111"], tmp_path / "afdb", url_template=URL, version=6, session=session,
                                     sleep=lambda seconds: waited.append(seconds), clock=lambda: clock["now"], rate=1000.0,
                                     workers=1, retries=2)
    assert counts["ok"] == 1 and len(session.calls) == 2
    assert waited and max(waited) >= structures.RATE_LIMIT_PAUSE - 1  # the limiter held the next request back


def test_fetch_refuses_untrusted_files_and_malformed_accessions(tmp_path):
    directory = tmp_path / "afdb"
    directory.mkdir()
    (directory / structures.model_name("P11111", 6)).write_text("x")
    with pytest.raises(RuntimeError, match="no matching ok line"):
        fetch(tmp_path, ["P11111"], {"P11111": FakeResponse(200, afdb_text("MKVLA"))})
    with pytest.raises(ValueError, match="malformed UniProt accessions"):
        fetch(tmp_path, ["p1/../x"], {})
    (directory / "AF-Q22222-F1-model_v6.pdb.partial").write_text("half")
    counts, _ = fetch(tmp_path, ["Q22222"], {"Q22222": FakeResponse(404)})
    assert counts["not_found"] == 1 and not list(directory.glob("*.partial"))


def test_a_same_size_edit_of_a_fetched_model_is_refused_at_fetch_and_at_processing(tmp_path):
    counts, _ = fetch(tmp_path, ["P11111"], {"P11111": FakeResponse(200, afdb_text("MKVLA"))})
    assert counts["ok"] == 1
    model = tmp_path / "afdb" / structures.model_name("P11111", 6)
    original = model.read_text()
    edited = original.replace("ATOM      1", "ATOM      2", 1)
    assert edited != original and len(edited) == len(original)
    model.write_text(edited)  # same size, different content
    with pytest.raises(RuntimeError, match="differs from the manifest"):
        fetch(tmp_path, ["P11111"], {})
    config = make_processed_config(tmp_path / "proc", ROWS)
    write_afdb(config)
    path = thermo.afdb_path(config, "P11111")
    path.write_text(path.read_text().replace("ATOM      1", "ATOM      2", 1))
    with pytest.raises(RuntimeError, match="differs from the manifest"):
        thermo.build_processed(config, splits=["train"], workers=1)
    assert not (thermo.processed_dir(config) / "train.pt").exists()


class RangeSession:
    """Serves byte ranges of ``content``; ``broken`` part numbers answer 200 or a short body once."""

    def __init__(self, content, *, short_once=()):
        self.content, self.short_once, self.requests = content, set(short_once), []

    def get(self, url, headers=None, **kwargs):
        start, end = (int(x) for x in headers["Range"].split("=")[1].split("-"))
        self.requests.append((start, end))
        body = self.content[start:end + 1]
        if start in self.short_once:
            self.short_once.discard(start)
            body = body[:-1]
        return FakeBytes(206, body)


class FakeBytes:
    def __init__(self, status, body):
        self.status_code, self.body = status, body

    def iter_content(self, size):
        yield self.body


def test_ranged_archive_download_resumes_per_part_and_verifies_the_pins(tmp_path):
    import hashlib

    content = bytes(range(256)) * 40  # 10,240 bytes
    pins = {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    dest = tmp_path / "raw" / "archive.tar"
    dest.parent.mkdir()
    session = RangeSession(content, short_once=[4096])
    with pytest.raises(RuntimeError, match="came back with"):
        structures.download_ranged("https://example.org/a.tar", dest, part_bytes=4096, workers=1, session=session, **pins)
    assert not dest.exists() and sorted(p.name for p in dest.with_name("archive.tar.parts").iterdir()) == ["00000", "00002"]
    session.requests.clear()
    record = structures.download_ranged("https://example.org/a.tar", dest, part_bytes=4096, workers=2, session=session, **pins)
    assert record["downloaded"] and dest.read_bytes() == content and not dest.with_name("archive.tar.parts").exists()
    assert session.requests == [(4096, 8191)]  # the finished parts were not fetched again
    assert not structures.download_ranged("https://example.org/a.tar", dest, session=session, **pins)["downloaded"]
    bad = tmp_path / "bad.tar"
    with pytest.raises(RuntimeError, match="differ from the pins.*kept for inspection"):
        structures.download_ranged("https://example.org/b.tar", bad, part_bytes=4096, session=RangeSession(content),
                                   size=len(content), sha256="0" * 64)
    assert bad.exists()


def test_models_are_extracted_from_the_proteome_archive_with_manifest_lines(tmp_path):
    import gzip
    import io
    import tarfile

    archive = tmp_path / "proteome.tar"
    with tarfile.open(archive, "w") as tar:
        for accession, sequence in (("P11111", "MKVLA"), ("P99999", "GGHHK"), ("P33333", "MKVLAW")):
            for suffix, payload in (("cif.gz", b"data_x"), ("pdb.gz", gzip.compress(afdb_text(sequence).encode()))):
                info = tarfile.TarInfo(f"AF-{accession}-F1-model_v6.{suffix}")
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
    directory = tmp_path / "afdb"
    counts = structures.extract_models(archive, ["P11111", "P33333", "Q22222"], directory, version=6,
                                       archive_url="https://example.org/p.tar", archive_sha256="a" * 64)
    assert counts == {"ok": 2, "already_present": 0, "absent": 1}  # Q22222 is not in the archive; P99999 is not wanted
    manifest = structures.read_manifest(directory)
    assert sorted(manifest) == ["P11111", "P33333"] and manifest["P33333"]["sequence"] == "MKVLAW"
    assert manifest["P11111"]["source"] == "proteome_archive" and manifest["P11111"]["archive_sha256"] == "a" * 64
    assert manifest["P11111"]["url"] == "https://example.org/p.tar#AF-P11111-F1-model_v6.pdb.gz"
    assert (directory / structures.model_name("P33333", 6)).read_text().startswith("SEQRES")
    again = structures.extract_models(archive, ["P11111", "P33333", "Q22222"], directory, version=6,
                                      archive_url="https://example.org/p.tar", archive_sha256="a" * 64)
    assert again == {"ok": 0, "already_present": 2, "absent": 1}
    # the per-file fetcher accepts what the archive step wrote (size and ok status) and fetches only the rest
    counts, session = fetch(tmp_path, ["P11111", "Q22222"], {"Q22222": FakeResponse(404)})
    assert counts == {"ok": 0, "not_found": 1, "error": 0, "already_present": 1}


# ---------------------------------------------------------------------------
# Download step pins and processing
# ---------------------------------------------------------------------------

def test_pinned_download_checks_size_and_sha256_and_keeps_a_bad_file(tmp_path, monkeypatch):
    import hashlib

    content = b"abc"
    entry = {"bytes": 3, "sha256": hashlib.sha256(content).hexdigest()}
    monkeypatch.setattr(thermo_prepare.requests, "get", lambda *a, **k: FakeStream(content))
    record = thermo_prepare._fetch_pinned("https://example.org/f", tmp_path / "f.bin", entry)
    assert record["downloaded"] and record["sha256"] == entry["sha256"]
    assert not thermo_prepare._fetch_pinned("https://example.org/f", tmp_path / "f.bin", entry)["downloaded"]
    with pytest.raises(RuntimeError, match="differ from the pins"):
        thermo_prepare._fetch_pinned("https://example.org/g", tmp_path / "g.bin", {**entry, "sha256": "0" * 64})
    assert (tmp_path / "g.bin").exists()  # kept for inspection, never silently replaced


class FakeStream:
    status_code = 200

    def __init__(self, content):
        self.content = content

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_content(self, size):
        yield self.content


SEQUENCES = {"P11111": "MKVLAGSTMK", "Q22222": "GGHHKAGSTW", "P33333": "MKVLAWGSTAAGG" + "ST" * 6,
             "P44444": "UKKRRKKRRK", "P55555": "KKRRKKRRKG"}


def write_afdb(config, *, sequences=SEQUENCES, mismatch=(), missing=()):
    """AFDB models plus manifest lines; ``mismatch`` accessions get a manifest sequence that differs from the model's,
    ``missing`` ones a 404 line, and U is written as C (the PDB helper has no selenocysteine)."""
    directory = thermo.task_paths(config)["afdb"]
    directory.mkdir(parents=True, exist_ok=True)
    lines = []
    for accession, sequence in sequences.items():
        record = {"accession": accession, "url": URL.format(accession=accession, version=6)}
        if accession in missing:
            lines.append({**record, "status": "not_found", "http_status": 404})
            continue
        path = directory / structures.model_name(accession, 6)
        path.write_text(afdb_text(sequence.replace("U", "C")))
        stored = "MKV" if accession in mismatch else sequence
        lines.append({**record, "status": "ok", "bytes": path.stat().st_size,
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "sequence": stored, "mean_plddt": 90.0})
    (directory / structures.MANIFEST).write_text("".join(json.dumps(line) + "\n" for line in lines))


def make_processed_config(tmp_path, rows, *, limit=0.5, distinct=4):
    config = make_config(tmp_path, max_residues=10, min_residues=2, expected_distinct_accessions=distinct)
    config["qc"] = {**config["qc"], "max_failed_chain_fraction": limit}
    full = [{"row": n, "sequence": SEQUENCES[acc], "tm": tm, "split": split, "accession": acc}
            for n, (acc, tm, split) in enumerate(rows)]
    thermo.write_split_tables(config, full)
    return config


ROWS = [("P11111", 41.5, "train"), ("Q22222", 45.25, "train"), ("P11111", 43.0, "train"), ("P33333", 50.0, "valid"),
        ("P55555", 55.5, "test")]
DROP_ROWS = [("P11111", 41.5, "train"), ("Q22222", 45.25, "train"), ("P44444", 43.0, "train"), ("P33333", 50.0, "valid"),
             ("P55555", 55.5, "test")]


def test_processing_keeps_labels_in_celsius_windows_long_proteins_and_counts_every_drop(tmp_path):
    config = make_processed_config(tmp_path, ROWS)
    write_afdb(config)
    assert thermo.build_processed(config, splits=list(config["splits"]), workers=1) == 0
    out = thermo.processed_dir(config)
    train = thermo.ProcessedSplit(out / "train.pt")
    assert train.chains == ["P11111__1", "Q22222", "P11111__2"]
    assert train.labels.dtype == np.float32 and train.labels.tolist() == [[41.5], [45.25], [43.0]]
    assert train.sequences[1] == SEQUENCES["Q22222"]
    assert train.report == {"listed_chains": 3, "kept_chains": 3, "dropped_chains": 0}
    assert len(train) == 3 and train.sample_chain.tolist() == [0, 1, 2]
    valid = thermo.ProcessedSplit(out / "valid.pt")  # 25 residues, max_residues 10: three contiguous windows, none dropped
    assert valid.chains == ["P33333"] and len(valid) == 3 and valid.sample_residues.sum().item() == 25
    assert valid.sample_chain.tolist() == [0, 0, 0] and valid.labels.tolist() == [[50.0]]
    assert valid.chain_embeddings(np.arange(6, dtype=np.float32).reshape(3, 2)).shape == (1, 2)
    qc = json.loads((out / "qc_valid.json").read_text())
    assert qc["proteins_in_several_windows"] == 1 and qc["max_windows"] == 3 and qc["status"] == {"ok": 1}
    table = (out / "qc_train.tsv").read_text().splitlines()
    assert table[0].split("\t")[-2:] == ["accession", "mean_plddt"] and len(table) == 4
    with pytest.raises(FileExistsError):
        thermo.build_processed(config, splits=["train"], workers=1)


def test_missing_model_sequence_mismatch_and_selenocysteine_are_dropped_and_listed(tmp_path):
    config = make_processed_config(tmp_path, DROP_ROWS, limit=1.0, distinct=5)
    write_afdb(config, mismatch=("Q22222",), missing=("P55555",))
    assert thermo.build_processed(config, splits=["train", "valid"], workers=1) == 0
    out = thermo.processed_dir(config)
    qc = json.loads((out / "qc_train.json").read_text())
    assert qc["status"] == {"ok": 1, "dropped": 2} and qc["reasons"] == {"sequence_mismatch": 2}
    reasons = {line.split("\t")[0]: line.split("\t")[3] for line in (out / "qc_train.tsv").read_text().splitlines()[1:]}
    assert reasons["Q22222"] == "sequence_mismatch: AFDB model has 3 residues, Meltome sequence 10"
    assert reasons["P44444"].startswith("sequence_mismatch")  # the model's residue is not the U of the Meltome sequence
    train = thermo.ProcessedSplit(out / "train.pt")
    assert train.chains == ["P11111"] and train.report == {"listed_chains": 3, "kept_chains": 1, "dropped_chains": 2}
    # a split in which no protein survives is a failure, even when the QC limit would allow it
    assert thermo.build_processed(config, splits=["test"], workers=1) == 1
    test_qc = json.loads((out / "qc_test.json").read_text())
    assert test_qc["status"] == {"failed": 1} and test_qc["reasons"] == {"structure_missing": 1}
    assert not (out / "test.pt").exists()


def test_qc_limit_blocks_the_processed_file_and_unfetched_accessions_raise(tmp_path):
    config = make_processed_config(tmp_path, ROWS, limit=0.2)
    write_afdb(config, mismatch=("P11111", "Q22222"))
    assert thermo.build_processed(config, splits=["train"], workers=1) == 1
    assert not (thermo.processed_dir(config) / "train.pt").exists()
    assert (thermo.processed_dir(config) / "qc_train.json").exists()  # the report is written either way
    (thermo.task_paths(config)["afdb"] / structures.MANIFEST).write_text("")
    with pytest.raises(ValueError, match="never fetched"):
        thermo.build_processed(config, splits=["valid"], workers=1)


def test_processed_split_rejects_corrupt_payloads(tmp_path):
    import torch

    config = make_processed_config(tmp_path, ROWS)
    write_afdb(config)
    thermo.build_processed(config, splits=["valid"], workers=1)
    path = thermo.processed_dir(config) / "valid.pt"
    payload = torch.load(path, weights_only=False)
    for change, message in (({"labels": payload["labels"].reshape(-1)}, "finite float32 column"),
                            ({"labels": payload["labels"].double()}, "finite float32 column"),
                            ({"labels": torch.tensor([[float("nan")]])}, "finite float32 column"),
                            ({"target": "other"}, "not a thermostability processed split")):
        bad = tmp_path / "bad.pt"
        torch.save({**payload, **change}, bad)
        with pytest.raises(ValueError, match=message):
            thermo.ProcessedSplit(bad)


# ---------------------------------------------------------------------------
# Regression probe with standardized targets, report
# ---------------------------------------------------------------------------

def write_embeddings(outputs, model, sizes, *, seed=0):
    rng = np.random.default_rng(seed)
    for split, count in sizes.items():
        signal = rng.normal(0, 1, (count, 1)).astype(np.float32)
        features = np.concatenate([signal, rng.normal(0, 1, (count, 3)).astype(np.float32)], axis=1)
        labels = (52.0 + 6.0 * signal + rng.normal(0, 0.5, (count, 1))).astype(np.float32)  # degrees Celsius
        path = outputs / "downstream" / "thermostability" / model / "embeddings" / f"{split}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, chains=np.array([f"{split}{i}" for i in range(count)]), labels=labels, emb_mean_atoms=features)
        path.with_suffix(".json").write_text(json.dumps({"split": split}))


def test_probe_fits_standardized_tm_and_reports_celsius_metrics_and_literature_table(tmp_path):
    data = yaml.safe_load(thermo.TASK_YAML.read_text())
    data["probe"].update(epochs=60, patience=60, lr=0.02, batch_size=32)
    config_path = tmp_path / "task.yaml"
    config_path.write_text(yaml.safe_dump(data))
    outputs = tmp_path / "outputs"
    write_embeddings(outputs, "toy", {"train": 200, "valid": 40, "test": 60})
    module = load_task("thermostability")
    original = module.TASK_YAML
    module.TASK_YAML = config_path  # the CLI reads task.TASK_YAML
    try:
        assert probe.main(["--task", "thermostability", "--model-id", "toy", "--head", "linear", "--seeds", "0",
                           "--outputs-root", str(outputs), "--threads", "1"]) == 0
    finally:
        module.TASK_YAML = original
    run = outputs / "downstream" / "thermostability" / "toy" / "linear_probe.mean_atoms" / "seed0"
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["kind"] == "regression" and sorted(metrics["test"]) == ["all"]
    standardization = metrics["target_standardization"]
    assert 50.0 < standardization["mean"][0] < 54.0 and 4.0 < standardization["std"][0] < 8.0
    test = metrics["test"]["all"]
    assert test["spearman_rho"] > 0.95 and test["pearson_r"] > 0.95
    assert 0.3 < test["rmse"] < 3.0 and test["mae"] < test["rmse"]  # degrees Celsius, not standardized units
    predictions = np.load(run / "predictions.npz")
    assert 40.0 < predictions["test_scores"].mean() < 65.0 and predictions["test_labels"].shape == (60, 1)
    assert report.main(["--task", "thermostability", "--outputs-root", str(outputs)]) == 0
    table = (outputs / "downstream" / "thermostability" / "results.md").read_text()
    assert "| SaProt 650M | literature | - | - | - | 0.724 | - |" in table
    assert "| ESM-2 650M | literature | - | - | - | 0.680 | - |" in table and "5,310 / 706 / 706" in table
    assert "5,056 / 639 / 1,336" in table and "not re-checked here" in table
    assert "headline is the test Spearman rho" in table and "chosen by the validation RMSE" in table
    literature = json.loads((outputs / "downstream" / "thermostability" / "results.json").read_text())["literature"]
    assert {entry["model"]: entry["test_spearman_rho"] for entry in literature}["SaProt 35M"] == 0.692


def test_only_opt_in_regression_tasks_are_standardized():
    assert probe.uses_target_scale("regression", thermo.load_task_config()) is True
    assert probe.uses_target_scale("regression", load_task("lba").load_task_config(load_task("lba").TASK_YAML)) is False
    assert probe.uses_target_scale("multitarget_regression", {}) and probe.uses_target_scale("ranking_regression", {})
    assert not probe.uses_target_scale("multiclass", {"standardize_targets": True})
    import torch

    scale = (np.array([50.0], np.float32), np.array([5.0], np.float32))
    output = torch.tensor([[0.0], [1.0]])
    np.testing.assert_allclose(probe.output_scores(output, kind="regression", scale=scale), [50.0, 55.0])
    np.testing.assert_allclose(probe.output_scores(output, kind="regression"), [0.0, 1.0])  # untouched without a scale
    from downstream import finetune

    labels = np.array([[45.0], [55.0]], np.float32)
    np.testing.assert_allclose(finetune.training_targets(labels, "regression", scale).numpy(), [[-1.0], [1.0]])
    np.testing.assert_allclose(finetune.training_targets(labels, "regression").numpy(), labels)
