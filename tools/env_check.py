"""Compare the running Python environment with the pinned lock file.

The lock (default ``environment/lock.txt``) lists ``name==version`` pins. The check
reports, for the interpreter that runs it:

* ``missing``: a locked package is not installed;
* ``mismatch``: a locked package is installed with another version;
* ``undeclared``: a third-party module imported at module level by the repository
  belongs to an installed distribution that the lock does not list;
* ``unresolved``: a third-party module imported at module level by the repository
  cannot be found (or, with ``--import-check``, cannot be imported);
* ``python``: the interpreter minor version differs from the ``# python: X.Y`` header;
* ``scan``: a repository file could not be parsed.

Third-party imports are discovered by parsing the ``.py`` files of the repository
(imports inside functions, classes and ``try`` blocks that catch ``ImportError`` are
optional and not reported). When the scan root is the top level of a Git work tree, the
files tracked by Git are scanned, so untracked local scripts do not count. Otherwise (for
example a tree exported with ``git archive``) every ``.py`` file below the root is scanned,
except hidden directories and the local directories in ``SKIPPED_DIRS``.

Exit codes: 0 no findings (or ``--warn``), 1 findings in strict mode (default),
2 unreadable lock, missing scan root or invalid arguments.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.metadata as metadata
import importlib.util
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    from packaging.version import InvalidVersion, Version
except ImportError:  # pragma: no cover - packaging is a pytest dependency
    Version = None  # type: ignore[assignment]
    InvalidVersion = ValueError  # type: ignore[assignment,misc]

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCK = REPO_ROOT / "environment" / "lock.txt"
SKIPPED_DIRS = frozenset({
    "__pycache__", "papers", "template", "logs", "outputs", "datasets", "node_modules",
})
PIN_PATTERN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;#]+)\s*(?:#.*)?$")
PYTHON_HEADER = re.compile(r"^#\s*python:\s*(\d+)\.(\d+)\s*$")
OPTIONAL_IMPORT_ERRORS = frozenset({"ImportError", "ModuleNotFoundError", "Exception"})


class LockError(ValueError):
    """The lock file is missing, unreadable or contains an unsupported line."""


@dataclass(frozen=True)
class Finding:
    kind: str
    subject: str
    detail: str

    def __str__(self) -> str:
        return f"{self.kind:<10} {self.subject}: {self.detail}"


def normalize(name: str) -> str:
    """PEP 503 name normalization."""
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_lock(path: Path) -> tuple[dict[str, str], tuple[int, int] | None]:
    """Return ``{normalized name: version}`` and the optional ``(major, minor)`` of Python."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise LockError(f"cannot read lock file {path}: {error}") from error
    pins: dict[str, str] = {}
    python_version: tuple[int, int] | None = None
    for number, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            header = PYTHON_HEADER.match(line)
            if header:
                python_version = (int(header.group(1)), int(header.group(2)))
            continue
        if line.startswith("-"):
            continue  # pip options such as --extra-index-url and -f
        match = PIN_PATTERN.match(line)
        if match is None:
            raise LockError(f"{path}:{number}: expected 'name==version', got {raw!r}")
        name = normalize(match.group(1))
        if name in pins:
            raise LockError(f"{path}:{number}: duplicate pin for {match.group(1)!r}")
        pins[name] = match.group(2)
    if not pins:
        raise LockError(f"{path}: no pinned packages found")
    return pins, python_version


def versions_equal(left: str, right: str) -> bool:
    if Version is not None:
        try:
            return Version(left) == Version(right)
        except InvalidVersion:
            pass
    return left == right


def installed_versions() -> dict[str, str]:
    result: dict[str, str] = {}
    for distribution in metadata.distributions():
        name = distribution.metadata["Name"]
        if name:
            result.setdefault(normalize(name), distribution.version)
    return result


def _is_optional_try(node: ast.Try) -> bool:
    for handler in node.handlers:
        names: list[str] = []
        if handler.type is None:
            return True
        types = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
        for item in types:
            names.append(item.id if isinstance(item, ast.Name) else getattr(item, "attr", ""))
        if OPTIONAL_IMPORT_ERRORS & set(names):
            return True
    return False


def _module_level_imports(statements: list[ast.stmt]) -> list[str]:
    """Top-level names imported outside functions, classes and optional ``try`` blocks."""
    found: list[str] = []
    for node in statements:
        if isinstance(node, ast.Import):
            found.extend(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                found.append(node.module.split(".")[0])
        elif isinstance(node, ast.Try):
            if not _is_optional_try(node):
                found.extend(_module_level_imports(node.body))
            found.extend(_module_level_imports(node.orelse))
            found.extend(_module_level_imports(node.finalbody))
            for handler in node.handlers:
                found.extend(_module_level_imports(handler.body))
        elif isinstance(node, (ast.If, ast.With, ast.For, ast.While)):
            found.extend(_module_level_imports(node.body))
            found.extend(_module_level_imports(getattr(node, "orelse", [])))
    return found


def _sibling_names(directory: Path) -> set[str]:
    names = set()
    for entry in directory.iterdir():
        if entry.is_dir():
            names.add(entry.name)
        elif entry.suffix == ".py":
            names.add(entry.stem)
    return names


def git_tracked_files(root: Path) -> list[Path] | None:
    """Tracked ``.py`` files when ``root`` is the top level of a Git work tree, else ``None``."""
    environment = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    try:
        top = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, env=environment, check=False)
    except OSError:
        return None
    if top.returncode != 0 or Path(top.stdout.strip()).resolve() != root.resolve():
        return None
    listing = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--cached", "--", "*.py"],
        capture_output=True, env=environment, check=False)
    if listing.returncode != 0:
        raise RuntimeError(
            f"git ls-files failed in {root}: {listing.stderr.decode(errors='replace').strip()}")
    names = [name for name in listing.stdout.decode("utf-8").split("\0") if name]
    return [root / name for name in names]


def _python_files(root: Path):
    tracked = git_tracked_files(root)
    candidates = sorted(root.rglob("*.py")) if tracked is None else sorted(set(tracked))
    for path in candidates:
        if not path.is_file():
            continue  # tracked file deleted in the working tree
        relative = path.relative_to(root).parts[:-1]
        if any(part in SKIPPED_DIRS or part.startswith(".") for part in relative):
            continue
        yield path


def scan_imports(root: Path) -> tuple[dict[str, list[str]], list[Finding]]:
    """Return ``{third-party top-level module: [files]}`` and parse failures.

    A name is repository-local when it is an entry of the root or of any directory between
    the root and the importing file (scripts and tests run with such a directory on
    ``sys.path``).
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"scan root {root} is not a directory")
    standard = set(sys.stdlib_module_names)
    modules: dict[str, list[str]] = {}
    errors: list[Finding] = []
    local_cache: dict[Path, set[str]] = {}
    for path in _python_files(root):
        relative = str(path.relative_to(root))
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
        except (SyntaxError, UnicodeDecodeError, ValueError) as error:
            errors.append(Finding("scan", relative, f"cannot parse: {error}"))
            continue
        if path.parent not in local_cache:
            local_cache[path.parent] = set().union(*(
                _sibling_names(directory) for directory in (path.parent, *path.parent.parents)
                if directory == root or root in directory.parents))
        local = local_cache[path.parent]
        for name in _module_level_imports(tree.body):
            if name in standard or name in local:
                continue
            files = modules.setdefault(name, [])
            if relative not in files:
                files.append(relative)
    return modules, errors


def check_environment(
    pins: dict[str, str],
    python_version: tuple[int, int] | None,
    imports: dict[str, list[str]],
    scan_errors: list[Finding],
    *,
    installed: dict[str, str] | None = None,
    module_to_distributions: dict[str, list[str]] | None = None,
    running_python: tuple[int, int] | None = None,
    import_check: bool = False,
    module_available=None,
) -> list[Finding]:
    """Compare the lock, the installed set and the repository imports."""
    installed = installed_versions() if installed is None else installed
    if module_to_distributions is None:
        module_to_distributions = metadata.packages_distributions()
    if module_available is None:
        module_available = lambda name: importlib.util.find_spec(name) is not None  # noqa: E731
    findings = list(scan_errors)

    running = running_python or (sys.version_info.major, sys.version_info.minor)
    if python_version is not None and running != python_version:
        findings.append(Finding(
            "python", "interpreter",
            f"running {running[0]}.{running[1]}, lock expects {python_version[0]}.{python_version[1]}",
        ))

    for name in sorted(pins):
        if name not in installed:
            findings.append(Finding("missing", name, f"locked {pins[name]}, not installed"))
        elif not versions_equal(installed[name], pins[name]):
            findings.append(Finding(
                "mismatch", name, f"locked {pins[name]}, installed {installed[name]}"))

    for module in sorted(imports):
        files = ", ".join(imports[module][:3]) + (" ..." if len(imports[module]) > 3 else "")
        try:
            available = module_available(module)
        except (ImportError, ValueError):
            available = False
        if not available:
            findings.append(Finding("unresolved", module, f"not found; imported by {files}"))
            continue
        if import_check:
            try:
                importlib.import_module(module)
            except Exception as error:  # noqa: BLE001 - report any import-time failure
                findings.append(Finding(
                    "unresolved", module,
                    f"import failed ({type(error).__name__}: {error}); imported by {files}"))
                continue
        distributions = {normalize(item) for item in module_to_distributions.get(module, [])}
        if not distributions & set(pins):
            owner = ", ".join(sorted(distributions)) or "no distribution metadata"
            findings.append(Finding(
                "undeclared", module, f"installed ({owner}) but not in the lock; imported by {files}"))
    return findings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK, help="lock file to compare with")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root to scan for imports")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--strict", action="store_true", help="exit 1 on any finding (default)")
    mode.add_argument("--warn", action="store_true", help="print findings but exit 0")
    parser.add_argument(
        "--import-check", action="store_true",
        help="import every discovered module (slower; catches binary incompatibilities)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        pins, python_version = parse_lock(args.lock)
    except LockError as error:
        print(f"env_check: {error}", file=sys.stderr)
        return 2
    if not args.root.is_dir():
        print(f"env_check: scan root {args.root} is not a directory", file=sys.stderr)
        return 2
    imports, scan_errors = scan_imports(args.root)
    findings = check_environment(
        pins, python_version, imports, scan_errors, import_check=args.import_check)
    for finding in findings:
        print(finding)
    summary = (
        f"env_check: {len(pins)} locked packages, {len(imports)} third-party modules imported, "
        f"{len(findings)} finding(s)"
    )
    if findings and args.warn:
        print(f"{summary} (warn mode, exit 0)")
        return 0
    print(summary)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
