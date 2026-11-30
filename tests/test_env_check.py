"""Environment checker (tools/env_check.py) on synthetic locks and repositories, plus lock consistency."""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("env_check", REPO / "tools" / "env_check.py")
env_check = importlib.util.module_from_spec(_spec)
sys.modules["env_check"] = env_check
_spec.loader.exec_module(env_check)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _kinds(findings):
    return sorted((f.kind, f.subject) for f in findings)


def _check(pins, imports=None, installed=None, owners=None, **kwargs):
    return env_check.check_environment(
        pins, kwargs.pop("python_version", None), imports or {}, kwargs.pop("scan_errors", []),
        installed=installed if installed is not None else dict(pins),
        module_to_distributions=owners or {},
        module_available=kwargs.pop("module_available", lambda name: True),
        **kwargs,
    )


# -- lock parsing ----------------------------------------------------------------------------------------

def test_parse_lock_reads_pins_options_comments_and_python_header(tmp_path):
    lock = _write(tmp_path / "lock.txt", "\n".join([
        "# python: 3.11",
        "--extra-index-url https://example.invalid/simple",
        "-f https://example.invalid/wheels.html",
        "",
        "Torch_Scatter==2.1.2+pt27cu128",
        "PyYAML==6.0.2  # comment",
        "# flash-attn==9.9.9 is only a comment",
    ]))
    pins, python_version = env_check.parse_lock(lock)
    assert pins == {"torch-scatter": "2.1.2+pt27cu128", "pyyaml": "6.0.2"}
    assert python_version == (3, 11)


@pytest.mark.parametrize("body", ["numpy>=1.0\n", "numpy==1.0\nNumPy==1.1\n", "# only comments\n", ""])
def test_parse_lock_rejects_unpinned_duplicate_and_empty_files(tmp_path, body):
    with pytest.raises(env_check.LockError):
        env_check.parse_lock(_write(tmp_path / "lock.txt", body))


def test_parse_lock_rejects_a_missing_file(tmp_path):
    with pytest.raises(env_check.LockError, match="cannot read"):
        env_check.parse_lock(tmp_path / "absent.txt")


# -- comparison ------------------------------------------------------------------------------------------

def test_matching_environment_has_no_findings():
    pins = {"numpy": "1.26.4", "torch": "2.7.1+cu128"}
    assert _check(pins) == []


def test_missing_and_mismatched_packages_are_reported():
    pins = {"numpy": "1.26.4", "torch": "2.7.1+cu128", "tqdm": "4.67.1"}
    installed = {"numpy": "2.0.0", "torch": "2.7.1"}  # local build tag differs; tqdm absent
    assert _kinds(_check(pins, installed=installed)) == [
        ("mismatch", "numpy"), ("mismatch", "torch"), ("missing", "tqdm")]


def test_equivalent_version_spellings_match():
    assert env_check.versions_equal("1.0", "1.0.0")
    assert env_check.versions_equal("2.8.0.post2", "2.8.0.post2")
    assert not env_check.versions_equal("2.7.1", "2.7.1+cu128")


def test_extra_installed_packages_that_no_import_needs_are_ignored():
    pins = {"numpy": "1.26.4"}
    installed = {"numpy": "1.26.4", "ogb": "1.3.6"}
    assert _check(pins, installed=installed) == []


def test_python_minor_version_must_match_the_lock_header():
    pins = {"numpy": "1.26.4"}
    assert _check(pins, python_version=(3, 11), running_python=(3, 11)) == []
    assert _kinds(_check(pins, python_version=(3, 11), running_python=(3, 12))) == [("python", "interpreter")]


def test_imported_module_of_a_distribution_missing_from_the_lock_is_undeclared():
    pins = {"numpy": "1.26.4"}
    installed = {"numpy": "1.26.4", "matplotlib": "3.10.5"}
    imports = {"numpy": ["a.py"], "matplotlib": ["plot.py"]}
    owners = {"numpy": ["numpy"], "matplotlib": ["matplotlib"]}
    findings = _check(pins, imports, installed, owners)
    assert _kinds(findings) == [("undeclared", "matplotlib")]
    assert "plot.py" in findings[0].detail


def test_import_name_is_mapped_to_its_distribution():
    pins = {"pyyaml": "6.0.2"}
    assert _check(pins, {"yaml": ["a.py"]}, owners={"yaml": ["PyYAML"]}) == []


def test_unresolvable_module_is_reported_as_unresolved_not_undeclared():
    findings = _check({"numpy": "1.26.4"}, {"ghost": ["a.py"]}, module_available=lambda name: False)
    assert _kinds(findings) == [("unresolved", "ghost")]


def test_import_check_reports_modules_that_fail_to_import(tmp_path, monkeypatch):
    _write(tmp_path / "broken_mod_for_env_check.py", "raise RuntimeError('binary mismatch')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    findings = _check({"numpy": "1.26.4"}, {"broken_mod_for_env_check": ["a.py"]},
                      owners={"broken_mod_for_env_check": ["numpy"]}, import_check=True)
    assert _kinds(findings) == [("unresolved", "broken_mod_for_env_check")]
    assert "binary mismatch" in findings[0].detail
    assert _check({"numpy": "1.26.4"}, {"broken_mod_for_env_check": ["a.py"]},
                  owners={"broken_mod_for_env_check": ["numpy"]}) == []


# -- import discovery ------------------------------------------------------------------------------------

def test_scan_finds_module_level_third_party_imports_only(tmp_path):
    _write(tmp_path / "pkg" / "__init__.py", "")
    _write(tmp_path / "pkg" / "sibling.py", "")
    _write(tmp_path / "pkg" / "sub" / "mod.py", "import sibling\nfrom pkg import sibling as s\nimport os\nimport alpha.beta\n")
    _write(tmp_path / "pkg" / "a.py", "\n".join([
        "import json",
        "from . import sibling",
        "import numpy as np",
        "from torch_geometric.data import Data",
        "try:",
        "    import optional_one",
        "except ImportError:",
        "    optional_one = None",
        "try:",
        "    import required_one",
        "except KeyError:",
        "    pass",
        "if True:",
        "    import conditional_one",
        "def f():",
        "    import lazy_one",
        "class C:",
        "    def g(self):",
        "        import lazy_two",
    ]))
    _write(tmp_path / "script.py", "import yaml\nfrom sibling_name import x\n")
    _write(tmp_path / "sibling_name.py", "")
    _write(tmp_path / "papers" / "skipped.py", "import skipped_dep\n")
    _write(tmp_path / ".hidden" / "skipped.py", "import hidden_dep\n")
    modules, errors = env_check.scan_imports(tmp_path)
    assert errors == []
    assert sorted(modules) == ["alpha", "conditional_one", "numpy", "required_one", "torch_geometric", "yaml"]
    assert modules["numpy"] == ["pkg/a.py"]


def test_scan_reports_files_that_cannot_be_parsed(tmp_path):
    _write(tmp_path / "bad.py", "def broken(:\n")
    _write(tmp_path / "good.py", "import numpy\n")
    modules, errors = env_check.scan_imports(tmp_path)
    assert list(modules) == ["numpy"]
    assert _kinds(errors) == [("scan", "bad.py")]


def test_repository_scan_finds_the_known_third_party_modules():
    modules, errors = env_check.scan_imports(REPO)
    assert errors == []
    assert {"torch", "torch_geometric", "flash_attn", "pytorch_lightning", "yaml", "sklearn", "Bio"} <= set(modules)
    assert not {"core", "esa", "data_loading", "adapters", "data_types", "tests"} & set(modules)


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_scan_of_a_git_work_tree_ignores_untracked_files_and_an_export_scans_everything(tmp_path):
    repo = tmp_path / "repo"
    _write(repo / "pkg" / "tracked.py", "import numpy\n")
    _write(repo / "Docs" / "local" / "audit.py", "import local_audit_helper\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "pkg/tracked.py"], check=True)
    modules, errors = env_check.scan_imports(repo)
    assert errors == [] and sorted(modules) == ["numpy"]
    subdirectory_scan, _ = env_check.scan_imports(repo / "Docs")
    assert sorted(subdirectory_scan) == ["local_audit_helper"]
    exported = tmp_path / "exported"
    shutil.copytree(repo, exported, ignore=shutil.ignore_patterns(".git"))
    exported_modules, _ = env_check.scan_imports(exported)
    assert sorted(exported_modules) == ["local_audit_helper", "numpy"]


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_scan_skips_a_tracked_file_deleted_from_the_work_tree(tmp_path):
    repo = tmp_path / "repo"
    _write(repo / "kept.py", "import numpy\n")
    _write(repo / "deleted.py", "import yaml\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    (repo / "deleted.py").unlink()
    modules, _ = env_check.scan_imports(repo)
    assert sorted(modules) == ["numpy"]


def test_scan_rejects_a_missing_root(tmp_path):
    with pytest.raises(NotADirectoryError):
        env_check.scan_imports(tmp_path / "absent")


# -- command line ----------------------------------------------------------------------------------------

def _repo_with_import(tmp_path, module):
    return _write(tmp_path / "repo" / "m.py", f"import {module}\n").parent


def test_main_exit_codes_for_matching_and_mismatching_locks(tmp_path, capsys):
    repo = _repo_with_import(tmp_path, "pytest")
    installed = env_check.installed_versions()["pytest"]
    good = _write(tmp_path / "good.txt", f"pytest=={installed}\n")
    bad = _write(tmp_path / "bad.txt", "pytest==0.0.1\nnot-installed-package-xyz==1.0\n")
    assert env_check.main(["--lock", str(good), "--root", str(repo)]) == 0
    assert env_check.main(["--lock", str(bad), "--root", str(repo)]) == 1
    output = capsys.readouterr().out
    assert "mismatch" in output and "pytest: locked 0.0.1" in output
    assert "missing" in output and "not-installed-package-xyz" in output


def test_main_strict_is_the_default_and_warn_never_fails(tmp_path, capsys):
    repo = _repo_with_import(tmp_path, "pytest")
    bad = _write(tmp_path / "bad.txt", "pytest==0.0.1\n")
    args = ["--lock", str(bad), "--root", str(repo)]
    assert env_check.main(args) == env_check.main([*args, "--strict"]) == 1
    capsys.readouterr()
    assert env_check.main([*args, "--warn"]) == 0
    assert "warn mode" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        env_check.main([*args, "--warn", "--strict"])


def test_main_reports_an_undeclared_import_and_an_unreadable_lock(tmp_path, capsys):
    repo = _repo_with_import(tmp_path, "pytest")
    lock_without_import = _write(tmp_path / "lock.txt", "numpy==%s\n" % env_check.installed_versions()["numpy"])
    assert env_check.main(["--lock", str(lock_without_import), "--root", str(repo)]) == 1
    assert "undeclared pytest" in re.sub(r"\s+", " ", capsys.readouterr().out)
    assert env_check.main(["--lock", str(tmp_path / "absent.txt"), "--root", str(repo)]) == 2
    assert "cannot read lock file" in capsys.readouterr().err


def test_main_exits_2_for_an_undecodable_lock_and_a_missing_root(tmp_path, capsys):
    repo = _repo_with_import(tmp_path, "pytest")
    undecodable = tmp_path / "undecodable.txt"
    undecodable.write_bytes(b"pytest==1.0\n\xff\n")
    assert env_check.main(["--lock", str(undecodable), "--root", str(repo)]) == 2
    assert "cannot read lock file" in capsys.readouterr().err
    installed = env_check.installed_versions()["pytest"]
    good = _write(tmp_path / "good.txt", f"pytest=={installed}\n")
    assert env_check.main(["--lock", str(good), "--root", str(tmp_path / "absent")]) == 2
    assert "is not a directory" in capsys.readouterr().err


# -- checked-in lock files -------------------------------------------------------------------------------

def _requirement_pins(path: Path) -> dict[str, str]:
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==(\S+)$", line.strip())
        if match:
            pins[env_check.normalize(match.group(1))] = match.group(2)
    return pins


def test_checked_in_lock_parses_and_pins_the_core_stack():
    pins, python_version = env_check.parse_lock(REPO / "environment" / "lock.txt")
    assert python_version == (3, 11)
    assert {"torch", "torch-geometric", "flash-attn", "pytorch-lightning", "bitsandbytes", "numpy"} <= set(pins)
    lock_text = (REPO / "environment" / "lock.txt").read_text(encoding="utf-8")
    assert "file://" not in lock_text and " @ " not in lock_text
    assert pins["torch"].endswith("+cu128")


def test_conda_environment_matches_the_lock_apart_from_flash_attention():
    pins, _ = env_check.parse_lock(REPO / "environment" / "lock.txt")
    spec = yaml.safe_load((REPO / "environment" / "environment.yml").read_text(encoding="utf-8"))
    pip_entries = next(item["pip"] for item in spec["dependencies"] if isinstance(item, dict))
    yaml_pins = {}
    for entry in pip_entries:
        if entry.startswith("-"):
            continue
        name, version = entry.split("==")
        yaml_pins[env_check.normalize(name)] = version
    assert yaml_pins == {name: version for name, version in pins.items() if name != "flash-attn"}


# requirements.txt pins patched releases of these packages; the lock records the versions of the
# environment that produced the reported results.
PATCHED_RELEASE_PINS = {"pytorch-lightning", "transformers", "huggingface-hub", "tokenizers", "biopython", "requests"}


def test_requirements_pins_agree_with_the_lock():
    pins, _ = env_check.parse_lock(REPO / "environment" / "lock.txt")
    for name, version in _requirement_pins(REPO / "requirements.txt").items():
        if name in PATCHED_RELEASE_PINS:
            continue
        assert name in pins, f"{name} is pinned in requirements.txt but absent from the lock"
        assert pins[name].split("+")[0] == version.split("+")[0], f"{name}: requirements {version}, lock {pins[name]}"


def test_every_repository_third_party_import_is_covered_by_the_lock():
    pins, _ = env_check.parse_lock(REPO / "environment" / "lock.txt")
    modules, errors = env_check.scan_imports(REPO)
    assert errors == []
    owners = {
        "Bio": "biopython", "rdkit": "rdkit-pypi", "yaml": "pyyaml", "sklearn": "scikit-learn",
        "flash_attn": "flash-attn", "pytorch_lightning": "pytorch-lightning",
        "torch_geometric": "torch-geometric",
    }
    uncovered = sorted(m for m in modules if env_check.normalize(owners.get(m, m)) not in pins)
    assert uncovered == []
