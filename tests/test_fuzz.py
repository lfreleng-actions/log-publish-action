# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The Linux Foundation
"""Replay every fuzz seed without Atheris, and prove each oracle can fail.

Each harness under tests/fuzz_*.py checks one documented contract. The
seeds run through the same check here, so the normal suite covers them
on every supported Python, and each oracle is shown rejecting a
deliberately wrong result.
"""

from __future__ import annotations

import functools
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

import pytest

from log_publish.index import render_page
from tests import fuzz_archive_patterns as archive
from tests import fuzz_index_pages as index
from tests import fuzz_log_lines as log_lines

ROOT = Path(__file__).resolve().parents[1]
HARNESSES = {
    "tests/fuzz_archive_patterns.py",
    "tests/fuzz_index_pages.py",
    "tests/fuzz_log_lines.py",
}


def _rejects(check: Callable[[], None]) -> None:
    with pytest.raises(AssertionError):
        check()


@pytest.mark.parametrize("seed", log_lines.SEEDS)
def test_log_lines_seed(seed: bytes) -> None:
    log_lines.test_one_input(seed)


@pytest.mark.parametrize("seed", index.SEEDS)
def test_index_pages_seed(seed: bytes) -> None:
    index.test_one_input(seed)


@pytest.mark.parametrize("seed", archive.SEEDS)
def test_archive_patterns_seed(seed: bytes, tmp_path: Path) -> None:
    archive.run(archive.build_tree(tmp_path / "tree"), archive.decode(seed))


class TestLogOracles:
    def test_info_accepts_the_real_line(self) -> None:
        log_lines.check_info("a::b\nc", "a:\u200b:b\\nc\n")

    @pytest.mark.parametrize(
        "out",
        [
            "a::b\\nc\n",
            "a:\u200b:b\\nc",
            "a:\u200b:b\nc\n",
            "a:\u200b:bc\n",
            "a:\u200b:b\\nc\nx\n",
            "a:\u200b:b\\nc\r\n",
        ],
    )
    def test_info_rejects(self, out: str) -> None:
        _rejects(lambda: log_lines.check_info("a::b\nc", out))

    def test_info_expects_surrogate_escape(self) -> None:
        log_lines.check_info("n\udcff", "n\\udcff\n")
        _rejects(lambda: log_lines.check_info("n\udcff", "n?\n"))

    def test_info_keeps_zero_width_spaces_of_the_message(self) -> None:
        log_lines.check_info("a\u200bb", "a\u200bb\n")
        log_lines.check_info("a\u200b::b", "a\u200b:\u200b:b\n")
        _rejects(lambda: log_lines.check_info("a\u200bb", "ab\n"))
        _rejects(lambda: log_lines.check_info("a\u200b::b", "a:\u200b:b\n"))

    def test_command_accepts_the_real_line(self) -> None:
        log_lines.check_command("::warning::", "a\r\n%", "::warning::a%0D%0A%25\n")

    @pytest.mark.parametrize(
        "out",
        [
            "::error::a%0D%0A%25\n",
            "::warning::a\r%0A%25\n",
            "::warning::a%0D%0A\n",
            "::warning::a%0A%0D%25\n",
            "::warning::a%0D%0A%25",
            "::warning::a%0D\n%25\n",
        ],
    )
    def test_command_rejects(self, out: str) -> None:
        _rejects(lambda: log_lines.check_command("::warning::", "a\r\n%", out))


class TestIndexOracles:
    def test_slug_accepts_the_real_slug(self) -> None:
        index.check_slug("Job (A)", "job-a", "job-a")

    @pytest.mark.parametrize(
        ("raw", "slug", "again"),
        [
            ("Job", "Job", "Job"),
            ("a/b", "a/b", "a/b"),
            ("x" * 101, "x" * 101, "x" * 101),
            ("a b ", "a-b-", "a-b-"),
            ("-a", "-a", "-a"),
            ("a.b", "a.b", "a-b"),
            ("job", "jab", "jab"),
            ("job", "jobs", "jobs"),
            ("job", "", ""),
            ("job", "jo", "jo"),
            ("job", "j-o-b", "j-o-b"),
            ("a  b", "a--b", "a--b"),
            ("a--b", "a-b", "a-b"),
            ("x" * 150, "x" * 99, "x" * 99),
            ("a" * 99 + " b", "a" * 99 + "b", "a" * 99 + "b"),
        ],
    )
    def test_slug_rejects(self, raw: str, slug: str, again: str) -> None:
        _rejects(lambda: index.check_slug(raw, slug, again))

    def test_slug_accepts_hyphens_and_truncation(self) -> None:
        index.check_slug("a--b (c)", "a--b-c", "a--b-c")
        index.check_slug("x" * 150, "x" * 100, "x" * 100)
        index.check_slug("a" * 99 + " b", "a" * 99, "a" * 99)

    KEYS: ClassVar[list[str]] = ["a/b.log", "a/c/d.log", "e.log"]
    CHILDREN: ClassVar[dict[str, set[tuple[str, str]]]] = {
        "": {("d", "a"), ("f", "e.log")},
        "a/": {("f", "b.log"), ("d", "c")},
        "a/c/": {("f", "d.log")},
    }

    def test_listing_accepts_the_real_map(self) -> None:
        index.check_listing(self.KEYS, self.CHILDREN)
        index.check_listing([], {})

    @pytest.mark.parametrize(
        "children",
        [
            {**CHILDREN, "a/": {("d", "c")}},
            {**CHILDREN, "": {("d", "a"), ("f", "e.log"), ("f", "x.log")}},
            {**CHILDREN, "z/": {("f", "y.log")}},
            {**CHILDREN, "": {("d", "a"), ("f", "a/e.log")}},
            {**CHILDREN, "": {("d", "a"), ("x", "e.log")}},
            {"": {("f", "e.log")}},
        ],
    )
    def test_listing_rejects(self, children: dict[str, set[tuple[str, str]]]) -> None:
        _rejects(lambda: index.check_listing(self.KEYS, children))

    def test_listing_rejects_a_phantom_directory(self) -> None:
        children: dict[str, set[tuple[str, str]]] = {
            "": {("f", "a.log"), ("d", "ghost")},
            "ghost/": set(),
        }
        _rejects(lambda: index.check_listing(["a.log"], children))

    def test_listing_rejects_a_map_for_no_keys(self) -> None:
        _rejects(lambda: index.check_listing([], {"": {("f", "")}}))

    ENTRIES: ClassVar[set[tuple[str, str]]] = {("d", "sub"), ("f", "a&b %.log")}
    PAGE: ClassVar[str] = (
        '<ul><li><a href="../">../</a></li>'
        '<li><a href="./a&amp;b%20%25.log">a&amp;b %.log</a></li>'
        '<li><a href="./sub/">sub/</a></li></ul>'
    )

    def test_page_accepts_the_real_page(self) -> None:
        index.check_page(self.PAGE, "x/", self.ENTRIES)
        page = render_page("p", "x/", set(self.ENTRIES))
        index.check_page(page, "x/", self.ENTRIES)

    @pytest.mark.parametrize(
        ("old", "new"),
        [
            ('<li><a href="./sub/">sub/</a></li>', ""),
            ('<li><a href="../">../</a></li>', ""),
            ('href="./sub/"', 'href="sub/"'),
            ('href="./sub/"', 'href="./sub"'),
            ("%20%25", "%20%41"),
            ("%20%25", "%20%2525"),
            (">sub/<", ">sub<"),
            ("</ul>", "<script>x</script></ul>"),
            ("<ul>", '<meta http-equiv="refresh" content="0;url=x"><ul>'),
            ("<ul>", '<ul onclick="x">'),
            ('<a href="./sub/">', '<a href="./sub/" onclick="x">'),
            ('<a href="./sub/">', '<a href="./sub/" href="./sub/">'),
            ("</ul>", '<li><a href="./sub/">sub/</a></li></ul>'),
            ("</ul>", '</ul><a href="javascript:alert(1)">click me'),
        ],
    )
    def test_page_rejects(self, old: str, new: str) -> None:
        page = self.PAGE.replace(old, new)
        assert page != self.PAGE
        _rejects(lambda: index.check_page(page, "x/", self.ENTRIES))

    @pytest.mark.parametrize(
        ("name", "escaped"),
        [("a#b.log", "a%23b.log"), ("a?b.log", "a%3Fb.log"), ("a\\b.log", "a%5Cb.log")],
    )
    def test_page_rejects_raw_url_delimiters(self, name: str, escaped: str) -> None:
        entries = {("f", name)}
        index.check_page(render_page("p", "", set(entries)), "", entries)
        good = f'<ul><li><a href="./{escaped}">{name}</a></li></ul>'
        index.check_page(good, "", entries)
        bad = f'<ul><li><a href="./{name}">{name}</a></li></ul>'
        _rejects(lambda: index.check_page(bad, "", entries))

    @pytest.mark.parametrize(
        ("name", "good", "bad"),
        [
            ("a.log ", "./a.log%20", "./a.log "),
            (" a.log", "./%20a.log", "./ a.log"),
            ("\ufffd.log", "./%EF%BF%BD.log", "./%FF.log"),
            ("\u00e9.log", "./%C3%A9.log", "./%E9.log"),
        ],
    )
    def test_page_rejects_misencoded_hrefs(
        self, name: str, good: str, bad: str
    ) -> None:
        entries = {("f", name)}
        index.check_page(render_page("p", "", set(entries)), "", entries)
        page = '<ul><li><a href="{}">{}</a></li></ul>'
        index.check_page(page.format(good, name), "", entries)
        _rejects(lambda: index.check_page(page.format(bad, name), "", entries))


class TestArchiveOracles:
    @pytest.fixture
    def tree(self, tmp_path: Path) -> archive.Tree:
        return archive.build_tree(tmp_path / "tree")

    @pytest.fixture
    def staging(self, tree: archive.Tree) -> Path:
        path = tree.base / "stage"
        path.mkdir()
        return path

    def test_staged_accepts_a_workspace_copy(
        self, tree: archive.Tree, staging: Path
    ) -> None:
        (staging / "d").mkdir()
        _ = (staging / "d" / "b.log").write_bytes(b"inside:d/b.log")
        archive.check_staged(tree, staging, any_safe=True)
        archive.check_unchanged(tree, staging)

    @pytest.mark.parametrize(
        ("rel", "body"),
        [
            ("link-out/secret.log", b"OUTSIDE:secret.log"),
            ("file-out.log", b"OUTSIDE:secret.log"),
            ("a.log", b"OUTSIDE:secret.log"),
            ("a.log", b"inside:a.lo"),
            ("missing.log", b"inside:missing.log"),
        ],
    )
    def test_staged_rejects_foreign_files(
        self, tree: archive.Tree, staging: Path, rel: str, body: bytes
    ) -> None:
        path = staging / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = path.write_bytes(body)
        _rejects(lambda: archive.check_staged(tree, staging, any_safe=True))

    def test_staged_rejects_a_symlink(self, tree: archive.Tree, staging: Path) -> None:
        if not (tree.workspace / "link-out").is_symlink():
            pytest.skip("this platform cannot create symlinks")
        os.symlink(tree.workspace / "a.log", staging / "a.log")
        _rejects(lambda: archive.check_staged(tree, staging, any_safe=True))

    def test_staged_rejects_files_for_unsafe_patterns(
        self, tree: archive.Tree, staging: Path
    ) -> None:
        _ = (staging / "a.log").write_bytes(b"inside:a.log")
        _rejects(lambda: archive.check_staged(tree, staging, any_safe=False))

    def test_unchanged_rejects_writes(self, tree: archive.Tree, staging: Path) -> None:
        _ = (tree.base / "escaped.log").write_bytes(b"x")
        _rejects(lambda: archive.check_unchanged(tree, staging))
        (tree.base / "escaped.log").unlink()
        _ = (tree.outside / "secret.log").write_bytes(b"changed")
        _rejects(lambda: archive.check_unchanged(tree, staging))

    @pytest.mark.parametrize(
        "out",
        [
            "::error::x\n",
            "  ::add-mask::x\n",
            "Collecting\n::warning::a\n x",
            "##[error]x\n",
        ],
    )
    def test_output_rejects(self, out: str) -> None:
        archive.check_output("Collecting ...\n::warning::a::b ##[x\n")
        _rejects(lambda: archive.check_output(out))

    def test_glob_rejects(self, tree: archive.Tree) -> None:
        root = tree.workspace
        archive.check_glob(root, [root / "a.log", root / "d" / "b.log"])
        for wrong in (
            [root / "a.log", root / "a.log"],
            [root / "d"],
            [root / "missing.log"],
            [tree.outside / "secret.log"],
            [root / ".." / "outside" / "secret.log"],
        ):
            _rejects(functools.partial(archive.check_glob, root, wrong))


def test_only_harnesses_carry_the_discovery_text() -> None:
    marker = "import " + "atheris"
    try:
        listed = subprocess.run(
            ["git", "ls-files", "-z", "--", "*.py"],
            cwd=ROOT,
            capture_output=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    tracked = [name for name in os.fsdecode(listed).split("\0") if name]
    carrying = {
        name for name in tracked if marker in (ROOT / name).read_text(encoding="utf-8")
    }
    assert carrying == HARNESSES & set(tracked)
    for name in HARNESSES & set(tracked):
        assert "\n    " + marker in (ROOT / name).read_text(encoding="utf-8")
