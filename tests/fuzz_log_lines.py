# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The Linux Foundation
"""Fuzz harness: workflow-command neutralisation in log_publish.log.

The module docstring states the contract: messages "often carry file
names from the build tree. A newline in one could start a line the
runner reads as a workflow command, so line breaks are escaped the way
the runner expects in command data." _neutralize breaks "the markers
that make the runner treat a line as a command: '::' ... and the legacy
'##['".

For any message, each of info, warn and error must write exactly one
LF-terminated line to a strict UTF-8 stdout, and:

- info: the line holds no "::", no "##[" and no CR, and it is the
  message with CR and LF spelt as the two-character escapes "\\r" and
  "\\n", plus nothing but zero-width spaces;
- warn and error: the line is "::warning::" or "::error::" and command
  data holding no CR or LF, which decodes (%0A, %0D, then %25, as the
  runner does) back to the message.

A lone surrogate, which Python uses for a file name byte that is not
UTF-8, cannot be written to a UTF-8 stream; it is expected back as its
backslash escape, "\\udcff" for "\\udcff".

Run: python tests/fuzz_log_lines.py [libFuzzer options] [dir | file ...]
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from log_publish.log import error, info, warn  # noqa: E402

ZWSP = "\u200b"

SEEDS: tuple[bytes, ...] = (
    b"",
    b"plain message",
    b"::error::spoof.log",
    b"  ::add-mask::x",
    b"a\n::warning::b",
    b"a\r\n::set-output name=x::y",
    b"x ##[error]legacy",
    b":::add-mask :::secret.log",
    b"x ###[error]y ##[ #[",
    b"100% %0A %25 %0D %%",
    b"name \xff\xfe not utf-8",
    b"\xed\xa0\x80 encoded surrogate",
    "\u00e9t\u00e9 \u200b:\u200b: \u2028 \U0001f600".encode(),
    b":" * 64 + b"#" * 64 + b"\n" * 64 + b"%" * 64,
)


class ContractError(AssertionError):
    """The output broke the documented logging contract."""


def decode(data: bytes) -> str:
    """Text as Python receives a file name or environment value."""
    return data.decode("utf-8", "surrogateescape")


def writable(message: str) -> str:
    """The message with each lone surrogate spelt as its escape."""
    return "".join(
        f"\\u{ord(ch):04x}" if 0xD800 <= ord(ch) <= 0xDFFF else ch for ch in message
    )


def capture(emit: Callable[[str], None], message: str) -> str:
    """What emit writes, through a strict UTF-8 stdout."""
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="utf-8", errors="strict", newline="")
    with contextlib.redirect_stdout(stream):
        emit(message)
    stream.flush()
    return raw.getvalue().decode("utf-8")


def _one_line(out: str) -> str:
    if not out.endswith("\n") or out.count("\n") != 1:
        raise ContractError(f"not exactly one line: {out!r}")
    return out[:-1]


def check_info(message: str, out: str) -> None:
    line = _one_line(out)
    if "::" in line or "##[" in line or "\r" in line:
        raise ContractError(f"info line can start a command: {line!r}")
    expected = writable(message).replace("\r", "\\r").replace("\n", "\\n")
    if not _with_inserted_zwsp(line, expected):
        raise ContractError(f"info changed the message: {message!r} -> {line!r}")


def _with_inserted_zwsp(line: str, expected: str) -> bool:
    """Whether line is expected with zero or more zero-width spaces added.

    Every character of expected, its own zero-width spaces included,
    must appear in order; only zero-width spaces may be added. Matching
    each character at its earliest place is enough, since a skipped
    character must be a zero-width space either way."""
    index = 0
    for ch in line:
        if index < len(expected) and ch == expected[index]:
            index += 1
        elif ch != ZWSP:
            return False
    return index == len(expected)


def check_command(prefix: str, message: str, out: str) -> None:
    line = _one_line(out)
    if not line.startswith(prefix):
        raise ContractError(f"missing {prefix}: {line!r}")
    data = line[len(prefix) :]
    if "\r" in data:
        raise ContractError(f"raw CR in command data: {line!r}")
    decoded = data.replace("%0A", "\n").replace("%0D", "\r").replace("%25", "%")
    if decoded != writable(message):
        raise ContractError(f"data does not decode: {message!r} -> {line!r}")


def test_one_input(data: bytes) -> None:
    message = decode(data)
    check_info(message, capture(info, message))
    check_command("::warning::", message, capture(warn, message))
    check_command("::error::", message, capture(error, message))


def _seed_dir() -> str:
    path = tempfile.mkdtemp(prefix="fuzz-log-lines-")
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
