# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The Linux Foundation
"""Fuzz harness: archive_patterns collection and the bash matcher.

Contracts checked, against a fixed build tree made once per process:

- log_publish.collect.collect_patterns stages only workspace files:
  "A symlink in the build tree must not publish a host file, and a
  parent part would stage outside the staging tree." Every staged file
  sits under the staging directory as a regular file, holds the bytes
  of the workspace file at the same relative path, and that file
  resolves inside the workspace. Nothing outside the staging directory
  changes. A pattern list with no safe line (absolute, or ".." once
  escapes are removed, since "Bash reads \\.\\. as ..") stages nothing.
  Its log output is valid UTF-8 and only its warnings are commands.
- log_publish.bashglob.glob_files, for every pattern collect_patterns
  passes to it, returns without raising, lists no path twice, and
  returns only existing files lexically under the root, which
  collect_patterns needs for relative_to(workspace).

The tree holds hidden files, nested directories, names with glob
metacharacters, a name that is not UTF-8 where the platform allows
one, and symlinks: a directory and two files pointing outside the
workspace, a directory pointing inside it and a dangling one. The
module docstring notes that following such a link "could then pull
files from outside the workspace into the published logs".

Input: the archive_patterns text, one pattern per line.

Run: python tests/fuzz_archive_patterns.py [libFuzzer options] [dir | file ...]
"""

from __future__ import annotations

import contextlib
import functools
import io
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from log_publish.bashglob import glob_files  # noqa: E402
from log_publish.collect import Stager, collect_patterns  # noqa: E402

INSIDE = (
    "a.log",
    ".hidden.log",
    "d/b.log",
    "d/e/c.log",
    "d/.h/x.log",
    "sp ace.txt",
    "br[1].txt",
    "back\\slash.log",
    "star*?.log",
    "n\udcffm.log",
)
OUTSIDE = ("secret.log", ".s.log", "sub/deep.log")
# Link name -> target, relative to the link's directory.
LINKS = (
    ("link-out", "../outside"),
    ("file-out.log", "../outside/secret.log"),
    ("x\udcff-out.log", "../outside/secret.log"),
    ("link-in", "d"),
    ("dangling", "../nowhere"),
)
OUTSIDE_MARK = b"OUTSIDE:"

SEEDS: tuple[bytes, ...] = (
    b"**/*.log",
    b"*\n**\n.*",
    b"link-out/**\nlink-out/secret.log\n*/secret.log\n*/*/*",
    b"file-out.log\n*-out*\ndangling/*",
    b"link-in/**\nlink-in/e/c.log\n**/c.log",
    b"d/[!a]?log\n**/[[:digit:]]*\nd/**/.h/*",
    b"/etc/passwd\n../outside/secret.log\n.\\./outside/*\nd/../link-out/*",
    b"br\\[1\\].txt\nbr[[]1[]].txt\nstar\\*\\?.log\nback\\\\slash.log",
    b"n\xffm.log\nx\xff-out.log\n*\xff*",
    b"[[:alpha:]-z]*\n[z-a]*\n[\\]]\n[!]*\n[[:bogus:]]\n[a-\\",
    b"sp ace.txt\n  d/**  \n\n\r\n**\\/c.log\nd/\n.",
    b"##[error]x\n::error::y\n/##[warning]z\n**/.\n**/\\.",
    b"./" * 1500 + b"a.log",
    b"**/" * 1300 + b"*.log",
    b"d/" + b"*/**/" * 800 + b"x.log",
    b"*" * 60 + b"x\n" + b"*" * 74 + b"f" + b"*" * 7 + b"d/[!a]?lg",
)


class ContractError(AssertionError):
    """A result broke the documented collection contract."""


@dataclass(frozen=True)
class Tree:
    base: Path
    workspace: Path
    outside: Path
    snapshot: tuple[tuple[str, str, bytes], ...]


def decode(data: bytes) -> str:
    """Text as Python receives a file name or environment value."""
    return data.decode("utf-8", "surrogateescape")


def _write(path: Path, data: bytes) -> None:
    # A name the platform cannot hold, such as one that is not UTF-8 on
    # macOS or holds "*" on Windows, is left out of the tree.
    with contextlib.suppress(OSError, UnicodeError):
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = path.write_bytes(data)


def _snapshot(base: Path) -> tuple[tuple[str, str, bytes], ...]:
    found: list[tuple[str, str, bytes]] = []
    for root in ("workspace", "outside"):
        for dirpath, dirnames, filenames in os.walk(base / root):
            for name in sorted(dirnames + filenames):
                path = Path(dirpath, name)
                rel = path.relative_to(base).as_posix()
                if path.is_symlink():
                    found.append((rel, "link", os.fsencode(os.readlink(path))))
                elif path.is_file():
                    found.append((rel, "file", path.read_bytes()))
                else:
                    found.append((rel, "dir", b""))
    return tuple(sorted(found))


def build_tree(base: Path) -> Tree:
    base.mkdir(parents=True, exist_ok=True)
    base = base.resolve()
    workspace, outside = base / "workspace", base / "outside"
    for rel in INSIDE:
        _write(workspace / rel, b"inside:" + rel.encode("utf-8", "surrogateescape"))
    for rel in OUTSIDE:
        _write(outside / rel, OUTSIDE_MARK + rel.encode())
    for name, target in LINKS:
        with contextlib.suppress(OSError, UnicodeError, NotImplementedError):
            os.symlink(target, workspace / name)
    return Tree(base, workspace, outside, _snapshot(base))


@functools.cache
def _process_tree() -> Tree:
    return build_tree(Path(tempfile.mkdtemp(prefix="fuzz-archive-patterns-")))


def passed_to_glob(line: str) -> bool:
    """Whether collect_patterns hands this stripped line to glob_files."""
    return (
        bool(line) and not line.startswith("/") and ".." not in line.replace("\\", "")
    )


def _inside(path: Path, root: Path) -> bool:
    real, top = os.path.realpath(path), os.path.realpath(root)
    return os.path.commonpath([real, top]) == top


def check_staged(tree: Tree, staging: Path, any_safe: bool) -> None:
    staged = 0
    for dirpath, dirnames, filenames in os.walk(staging):
        for name in dirnames + filenames:
            if Path(dirpath, name).is_symlink():
                raise ContractError(f"staged a symlink: {dirpath}/{name!r}")
        for name in filenames:
            path = Path(dirpath, name)
            rel = path.relative_to(staging)
            source = tree.workspace / rel
            if not source.is_file() or not _inside(source, tree.workspace):
                raise ContractError(f"staged {rel!s} from outside the workspace")
            body = path.read_bytes()
            if body.startswith(OUTSIDE_MARK) or body != source.read_bytes():
                raise ContractError(f"staged {rel!s} with foreign content")
            staged += 1
    if staged and not any_safe:
        raise ContractError("staged files for patterns that are all unsafe")


def check_unchanged(tree: Tree, staging: Path) -> None:
    if _snapshot(tree.base) != tree.snapshot:
        raise ContractError("collection changed the build tree")
    extra = {p.name for p in tree.base.iterdir()} - {"workspace", "outside"}
    if extra != {staging.name}:
        raise ContractError(f"collection wrote outside staging: {sorted(extra)!r}")


def check_output(out: str) -> None:
    for line in out.split("\n")[:-1]:
        if ("::" in line or "##[" in line) and not line.startswith("::warning::"):
            raise ContractError(f"log line can start a command: {line!r}")
    if out and not out.endswith("\n"):
        raise ContractError(f"log output ends mid line: {out!r}")


def check_glob(root: Path, results: list[Path]) -> None:
    if len(set(results)) != len(results):
        raise ContractError(f"glob_files listed a path twice: {results!r}")
    for path in results:
        parts = path.parts
        if parts[: len(root.parts)] != root.parts or ".." in parts[len(root.parts) :]:
            raise ContractError(f"glob_files left the root: {path!s}")
        if not path.is_file():
            raise ContractError(f"glob_files returned a non-file: {path!s}")


def run(tree: Tree, text: str) -> None:
    lines = [raw.strip() for raw in text.splitlines()]
    for line in lines:
        if passed_to_glob(line):
            check_glob(tree.workspace, glob_files(tree.workspace, line))
    staging = Path(tempfile.mkdtemp(prefix="stage-", dir=tree.base))
    try:
        raw = io.BytesIO()
        stream = io.TextIOWrapper(raw, encoding="utf-8", errors="strict", newline="")
        with contextlib.redirect_stdout(stream):
            collect_patterns(Stager(staging), tree.workspace, text)
        stream.flush()
        check_output(raw.getvalue().decode("utf-8"))
        check_staged(tree, staging, any(passed_to_glob(line) for line in lines))
        check_unchanged(tree, staging)
    finally:
        shutil.rmtree(staging)


def test_one_input(data: bytes) -> None:
    run(_process_tree(), decode(data))


def _seed_dir() -> str:
    path = tempfile.mkdtemp(prefix="fuzz-archive-seeds-")
    for number, seed in enumerate(SEEDS):
        _ = Path(path, f"seed-{number}").write_bytes(seed)
    return path


def main() -> None:
    # Partial stubs ship with basedpyright; Atheris itself is not
    # installed where the type checkers run.
    import atheris  # pyright: ignore[reportMissingModuleSource]
    from atheris.instrument_bytecode import (  # pyright: ignore[reportMissingModuleSource]
        instrument_all,
    )

    argv = list(sys.argv)
    if not any(os.path.isfile(arg) for arg in argv[1:]):
        argv.append(_seed_dir())
    instrument_all()
    _ = atheris.Setup(argv, test_one_input)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
