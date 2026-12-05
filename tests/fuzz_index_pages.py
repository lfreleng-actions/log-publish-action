# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The Linux Foundation
"""Fuzz harness: object key segments and R2 index pages.

Contracts checked:

- log_publish.paths.slugify "reduce[s] a string to one safe key
  segment": the result holds only [a-z0-9._-], no "/" that "would
  silently create extra path levels", at most 100 characters, no
  leading or trailing hyphen, and slugifying it again changes nothing.
  The whole slug equals one derived here without a regex: ASCII
  letters lowercased, each run of other characters replaced by one
  hyphen, edge hyphens stripped, then cut to 100 characters.
- log_publish.index.listing maps "each directory ... to its children
  as (kind, name) pairs": walking the map from the root rebuilds
  exactly the keys given, and reaches every directory in it; each
  directory holds at least one child.
- log_publish.index.render_page renders one link per child. Parsed
  with html.parser, a page holds only the tags and attributes
  render_page writes (charset on meta, href on a, none elsewhere), so
  an escaping regression cannot add a script or a meta refresh. It
  holds one anchor per entry, each closed, plus "../" when
  the directory is not the root; each anchor's text is its label (the
  name, with "/" after a directory), and each href starts with "./"
  ("The ./ prefix keeps a name such as javascript:x.log a relative
  path") and percent-decodes to the UTF-8 bytes of "./" and the label.
  A raw "#", "?" or backslash, which a browser reads as a fragment, a
  query or a slash, never appears before decoding, and neither does
  raw whitespace, which a browser trims or drops.

Keys are restricted the way build_manifest restricts them before any
page is rendered: no control character, and valid UTF-8.

Input: the first line is s3_path, every later line one object key.

Run: python tests/fuzz_index_pages.py [libFuzzer options] [dir | file ...]
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
import urllib.parse
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from log_publish.index import listing, render_page  # noqa: E402
from log_publish.paths import slugify  # noqa: E402

SLUG_CHARS = re.compile(r"[a-z0-9._-]*")
SLUG_MAX = 100
SAFE = frozenset("abcdefghijklmnopqrstuvwxyz0123456789._-")
# Browsers trim edge spaces from a URL and drop tabs and newlines in it.
HREF_DELIMITERS = frozenset("#?\\ \t\n\r\f")
PAGE_ATTRS: dict[str, frozenset[str]] = {
    "html": frozenset(),
    "head": frozenset(),
    "meta": frozenset({"charset"}),
    "title": frozenset(),
    "body": frozenset(),
    "h1": frozenset(),
    "ul": frozenset(),
    "li": frozenset(),
    "a": frozenset({"href"}),
}

SEEDS: tuple[bytes, ...] = (
    b"logs/gha/repo/wf/1/1/job\nconsole/build.log\nindex.html\na/b/c.txt",
    b"x\n15.1.x / publish-nexus\n--Gerrit Maven (JDK 21)--",
    b'p<"&>\njavascript:x.log\na&b/<c>.html\n"q"/#?%.log\nsp ace/back\\slash',
    b"p\n%2e%2e/x\n%25\n&amp;\n&#47;\n../x\n./y\na//b\nend/",
    "p\n\u00dcn\u00efcode/\u65e5\u672c.log\n\U0001f600".encode(),
    b"p\nbad \xff name\n\x7fdel\ttab",
    b"p\nedge.log \n lead.log\nd /x \xef\xbf\xbd.log",
    b"p\n" + b"A" * 99 + b" b",
    b"p\n" + b"a" + b"-" * 150 + b"b",
    b"p\n" + b"x" * 300,
    b"p\n" + b"d/" * 200 + b"f",
)


class ContractError(AssertionError):
    """A result broke the documented contract."""


def decode(data: bytes) -> str:
    return data.decode("utf-8", "surrogateescape")


def manifest_key(text: str) -> bool:
    """Whether build_manifest would keep a file with this relative path."""
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
        return False
    try:
        _ = text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def expected_slug(raw: str) -> str:
    out: list[str] = []
    unsafe_run = False
    for ch in raw:
        if "A" <= ch <= "Z":
            ch = chr(ord(ch) + 32)
        if ch in SAFE:
            if unsafe_run:
                out.append("-")
            out.append(ch)
            unsafe_run = False
        else:
            unsafe_run = True
    return "".join(out).strip("-")[:SLUG_MAX].rstrip("-")


def check_slug(raw: str, slug: str, again: str) -> None:
    """again is slugify(slug)."""
    if SLUG_CHARS.fullmatch(slug) is None:
        raise ContractError(f"unsafe slug {slug!r} from {raw!r}")
    if len(slug) > SLUG_MAX:
        raise ContractError(f"slug longer than {SLUG_MAX}: {slug!r}")
    if slug.startswith("-") or slug.endswith("-"):
        raise ContractError(f"slug has an edge hyphen: {slug!r}")
    if again != slug:
        raise ContractError(f"slugify not idempotent: {slug!r} -> {again!r}")
    expected = expected_slug(raw)
    if slug != expected:
        raise ContractError(f"slug {slug!r} from {raw!r}, expected {expected!r}")


def check_listing(keys: list[str], children: dict[str, set[tuple[str, str]]]) -> None:
    if not keys:
        if children:
            raise ContractError(f"listing of no keys is not empty: {children!r}")
        return
    rebuilt: list[str] = []
    seen: set[str] = set()
    stack = [""]
    while stack:
        directory = stack.pop()
        if directory in seen:
            continue
        seen.add(directory)
        if directory not in children:
            raise ContractError(f"directory {directory!r} has no listing")
        if not children[directory]:
            raise ContractError(f"directory {directory!r} has no children")
        for kind, name in children[directory]:
            if "/" in name:
                raise ContractError(f"child {name!r} spans directories")
            if kind == "f":
                rebuilt.append(directory + name)
            elif kind == "d":
                stack.append(f"{directory}{name}/")
            else:
                raise ContractError(f"unknown kind {kind!r}")
    if Counter(rebuilt) != Counter(set(keys)):
        raise ContractError(f"listing does not rebuild the keys: {sorted(rebuilt)!r}")
    if seen != set(children):
        raise ContractError("listing holds unreachable directories")


class _Anchors(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.anchors: list[tuple[str | None, str]] = []
        self.tags: list[str] = []
        self.attrs: list[tuple[str, list[str]]] = []
        self._text: list[str] | None = None
        self._href: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        self.attrs.append((tag, [name for name, _value in attrs]))
        if tag == "a":
            if self._text is not None:
                raise ContractError("nested anchor")
            self._href = dict(attrs).get("href")
            self._text = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._text is not None:
            self.anchors.append((self._href, "".join(self._text)))
            self._text = None

    def handle_data(self, data: str) -> None:
        if self._text is not None:
            self._text.append(data)

    @property
    def open_anchor(self) -> bool:
        return self._text is not None


def check_page(page: str, directory: str, entries: set[tuple[str, str]]) -> None:
    parser = _Anchors()
    parser.feed(page)
    parser.close()
    # Anchors are recorded on </a>; one left open would escape every
    # check below while a browser still renders it as a link.
    if parser.open_anchor:
        raise ContractError("anchor left open")
    unexpected = set(parser.tags) - set(PAGE_ATTRS)
    if unexpected:
        raise ContractError(f"page carries injected tags: {sorted(unexpected)!r}")
    for tag, names in parser.attrs:
        if len(names) != len(set(names)) or not PAGE_ATTRS[tag].issuperset(names):
            raise ContractError(f"<{tag}> carries injected attributes: {names!r}")
    anchors = parser.anchors
    if directory:
        if not anchors or anchors[0] != ("../", "../"):
            raise ContractError(f"no parent link first: {anchors[:1]!r}")
        anchors = anchors[1:]
    labels = [f"{name}/" if kind == "d" else name for kind, name in entries]
    if Counter(text for _href, text in anchors) != Counter(labels):
        raise ContractError(f"anchors {anchors!r} do not match {sorted(labels)!r}")
    for href, text in anchors:
        if href is None or not href.startswith("./"):
            raise ContractError(f"href is not relative: {href!r}")
        if not HREF_DELIMITERS.isdisjoint(href):
            raise ContractError(f"href {href!r} holds a raw URL delimiter")
        # unquote would hide invalid UTF-8 behind U+FFFD; compare bytes.
        try:
            decoded = urllib.parse.unquote_to_bytes(href)
        except UnicodeEncodeError as exc:
            raise ContractError(f"href {href!r} is not valid text") from exc
        if decoded != ("./" + text).encode("utf-8"):
            raise ContractError(f"href {href!r} does not decode to ./{text}")


def test_one_input(data: bytes) -> None:
    lines = decode(data).split("\n")
    for line in lines:
        slug = slugify(line)
        check_slug(line, slug, slugify(slug))
    # s3_path passes validation first; an unusable one still lets the
    # keys through to the pages.
    s3_path = lines[0] if manifest_key(lines[0]) else "logs"
    keys = [key for key in lines[1:] if manifest_key(key)]
    children = listing(list(keys))
    check_listing(keys, children)
    for directory, entries in children.items():
        page = render_page(s3_path, directory, set(entries))
        check_page(page, directory, entries)


def _seed_dir() -> str:
    path = tempfile.mkdtemp(prefix="fuzz-index-pages-")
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
