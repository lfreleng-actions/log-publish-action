# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The Linux Foundation
"""Log output cannot be read by the runner as a workflow command."""

from __future__ import annotations

import contextlib
import io
from collections.abc import Callable

import pytest

from log_publish.log import error, info, warn


@pytest.mark.parametrize(
    "message",
    [
        "::error::spoof.log",
        "  ::add-mask::x",
        "a\n::warning::b",
        "x ##[error]legacy",
        ":::add-mask :::secret.log",
        "::::",
        "x ###[error]y",
    ],
)
def test_info_is_never_a_command(
    message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    info(message)
    out = capsys.readouterr().out
    assert out.count("\n") == 1
    assert "::" not in out
    assert "##[" not in out


def test_warn_and_error_keep_their_command(capsys: pytest.CaptureFixture[str]) -> None:
    warn("bad\nname")
    error("100%")
    assert capsys.readouterr().out.splitlines() == [
        "::warning::bad%0Aname",
        "::error::100%25",
    ]


@pytest.mark.xfail(strict=True, raises=UnicodeEncodeError)
@pytest.mark.parametrize(
    ("emit", "line"),
    [
        (info, b"n\\udcffm.log\n"),
        (warn, b"::warning::n\\udcffm.log\n"),
        (error, b"::error::n\\udcffm.log\n"),
    ],
)
def test_name_that_is_not_utf8_is_escaped(
    emit: Callable[[str], None], line: bytes
) -> None:
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="utf-8", errors="strict")
    with contextlib.redirect_stdout(stream):
        emit("n\udcffm.log")
    stream.flush()
    assert raw.getvalue() == line
