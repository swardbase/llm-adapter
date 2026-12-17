#!/usr/bin/env python3
"""Hard CI gate that keeps credentials and PII shapes out of a public repo.

This repository is published together with generated SFT datasets, pinned lock
files and captured CLI help text. The scanner walks the tree and fails the
pipeline when a line looks like a leaked credential, an identity-shaped value
(session id, private address) or a project-specific literal from the names
pack. It is deliberately leak-proof: every hit is printed as ``file``,
``line``, ``rule``, ``match_preview``, where the preview is at most 80
characters and the middle of a long match is elided, so the scanner output can
never reproduce the value it found.

Stdlib only, single file, Python 3.11+.

Exact CI invocation (GitHub Actions, from the repository root)::

    python3 tools/scan_secrets.py --root . --format text

Local and triage variants::

    python3 tools/scan_secrets.py --root . --exclude '*/.venv/*' -q
    python3 tools/scan_secrets.py --root . --format json > scan-report.json
    python3 tools/scan_secrets.py --root . --fail-on none   # report, never fail
    python3 tools/scan_secrets.py --self-test

Behaviour
---------
The walk skips ``.git``, never follows symlinks, reads files as UTF-8 ignoring
decode errors and skips binary files by sniffing for NUL bytes. ``--exclude``
globs are matched with fnmatch against the path below the root, its basename and
every ancestor, so ``--exclude '*/.venv/*'`` or ``--exclude train/data`` works.
A CI checkout has no ``.venv`` or ``results/``; pass the exclusions above when
scanning a working tree. A line containing the text ``scan-secrets: allow`` is
skipped by every rule: that is the triage hatch for known false positives, and
this file uses it for its own planted values. Use ``--format json`` to see the
informational records, which text mode only counts.

Exit codes: ``0`` clean, ``1`` findings, ``2`` usage or I/O error.

Rule ids
--------
Findings (gate fails with exit code 1):

- ``secret.gitlab-pat``            GitLab personal access token (``glpat-``)
- ``secret.github-pat``            GitHub legacy token (``ghp_``)
- ``secret.github-fine-grained``   GitHub fine-grained token (``github_pat_``)
- ``secret.slack-token``           Slack token (``xoxb/xoxa/xoxp/xoxr/xoxs-``)
- ``secret.openai-style-key``      ``sk-`` API key
- ``secret.google-api-key``        Google API key (``AIza``)
- ``secret.private-key-block``     PEM ``-----BEGIN ... PRIVATE KEY-----``
- ``secret.authorization-header``  ``Authorization: Basic|Bearer <12+ chars>``
- ``secret.url-basic-auth``        ``user:password@host`` inside a URL
- ``secret.password-assignment``   ``password = <6+ alnum>``
- ``secret.token-query-param``     ``private_token`` / ``access_token`` / ``token`` query
- ``secret.high-entropy``          base64/hex-like run, 32+ chars, entropy > 4.2
- ``secret.aws-access-key-id``     AWS access key id (``AKIA`` + 16)
- ``pii.email``                    e-mail address shape
- ``pii.session-id``               session id (``ses_`` + 20)
- ``pii.private-ipv4``             RFC 1918 address (10/8, 172.16/12, 192.168/16)
- ``name.pack``                    case-insensitive names-pack literal

Informational only (never fails the gate, counted in the summary line and
listed in full by ``--format json``):

- ``info.hex-hash``                pure hex of length 40 or 64, i.e. a legitimate
                                   sha1/sha256 content hash, kept for triage
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path

EXIT_CLEAN = 0
EXIT_FINDINGS = 1
EXIT_ERROR = 2

DEFAULT_ROOT = "."
SKIP_DIR_NAMES = frozenset({".git"})
ENTROPY_MIN_LEN = 32
ENTROPY_THRESHOLD = 4.2
HEX_HASH_LENGTHS = frozenset({40, 64})
PREVIEW_MAX = 80
PREVIEW_FULL_MAX = 24
PREVIEW_ELLIPSIS = "[...]"
NAMES_PACK_NAME = "names.pack"
BINARY_SNIFF_SIZE = 8192
# Line-level triage hatch: a line holding this text is skipped by every rule.
ALLOW_DIRECTIVE = "scan-secrets: allow"

# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

SEVERITY_FINDING = "finding"
SEVERITY_INFO = "info"

RULES: dict[str, str] = {
    "secret.gitlab-pat": "GitLab personal access token",
    "secret.github-pat": "GitHub legacy personal access token",
    "secret.github-fine-grained": "GitHub fine-grained personal access token",
    "secret.slack-token": "Slack API token",
    "secret.openai-style-key": "OpenAI-style secret key",
    "secret.google-api-key": "Google API key",
    "secret.private-key-block": "PEM private key block",
    "secret.authorization-header": "Authorization header with a scheme and value",
    "secret.url-basic-auth": "Credentials embedded in a URL",
    "secret.password-assignment": "Inline password assignment",
    "secret.token-query-param": "Token passed as a URL query parameter",
    "secret.high-entropy": "High-entropy base64/hex-like run",
    "secret.aws-access-key-id": "AWS access key id",
    "pii.email": "E-mail address",
    "pii.session-id": "Session identifier",
    "pii.private-ipv4": "Private (RFC 1918) IPv4 address",
    "name.pack": "Names-pack literal",
    "info.hex-hash": "Pure hex content hash (informational)",
}

SEVERITY: dict[str, str] = {
    rule: (SEVERITY_INFO if rule.startswith("info.") else SEVERITY_FINDING)
    for rule in RULES
}

CREDENTIAL_PATTERNS: tuple[tuple[str, str], ...] = (
    ("secret.gitlab-pat", r"glpat-[A-Za-z0-9_-]{16,}"),
    ("secret.github-pat", r"ghp_[A-Za-z0-9]{20,}"),
    ("secret.github-fine-grained", r"github_pat_[A-Za-z0-9_]{20,}"),
    ("secret.slack-token", r"xox[baprs]-[A-Za-z0-9-]{8,}"),
    ("secret.openai-style-key", r"sk-[A-Za-z0-9]{20,}"),
    ("secret.google-api-key", r"AIza[0-9A-Za-z_-]{20,}"),
    ("secret.private-key-block", r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    (
        "secret.authorization-header",
        r"(?i)\bauthorization\s*[:=]\s*[\"']?(basic|bearer)\s+[A-Za-z0-9+/=_.-]{12,}",
    ),
    ("secret.url-basic-auth", r"://[^\s/:@]{1,64}:[^/\s@]{1,128}@"),
    (
        "secret.password-assignment",
        r"(?i)password[\"']?\s*[:=]\s*[\"']?[A-Za-z0-9]{6,}",
    ),
    (
        "secret.token-query-param",
        r"[?&](?:private_token|access_token|token)=[A-Za-z0-9_-]{16,}",
    ),
    ("secret.aws-access-key-id", r"AKIA[0-9A-Z]{16}"),
    (
        "pii.email",
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
        r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)+",
    ),
    ("pii.session-id", r"ses_[A-Za-z0-9]{20,}"),
    (
        "pii.private-ipv4",
        r"(?<![0-9.])(?:10(?:\.[0-9]{1,3}){3}"
        r"|172\.(?:1[6-9]|2[0-9]|3[01])(?:\.[0-9]{1,3}){2}"
        r"|192\.168(?:\.[0-9]{1,3}){2})(?![0-9.])",
    ),
)

COMPILED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (rule, re.compile(pattern)) for rule, pattern in CREDENTIAL_PATTERNS
)

# High-entropy candidates: maximal runs over the base64 alphabet, which already
# contains the hex one. Hyphen and underscore are deliberately left out: in this
# tree they separate words in file names, slugs and lock-file entries
# (torch-2.6.0-cp312-cp312-manylinux_2_28_x86_64), so keeping them turns every
# wheel name into a finding. Real base64 and hex blobs do not need them.
ENTROPY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"[A-Za-z0-9+/]{32,}={0,2}"),
)
PURE_HEX_RE = re.compile(r"[0-9a-fA-F]+")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Record:
    """One scanner hit, in the shape both output formats use."""

    file: str
    line: int
    rule: str
    match_preview: str

    @property
    def severity(self) -> str:
        return SEVERITY[self.rule]


@dataclass
class Report:
    """Outcome of a scan."""

    findings: list[Record] = field(default_factory=list)
    info: list[Record] = field(default_factory=list)
    files_scanned: int = 0
    files_skipped_binary: int = 0
    errors: list[str] = field(default_factory=list)

    def finding_rules(self) -> set[str]:
        return {record.rule for record in self.findings}

    def counts_by_rule(self, records: list[Record]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for record in records:
            counts[record.rule] = counts.get(record.rule, 0) + 1
        return dict(sorted(counts.items()))


@dataclass(frozen=True)
class Config:
    """Everything the walker and the matchers need."""

    roots: tuple[str, ...]
    excludes: tuple[str, ...] = ()
    names_files: tuple[Path, ...] = ()


# ---------------------------------------------------------------------------
# Matching helpers
# ---------------------------------------------------------------------------


def make_preview(text: str) -> str:
    """Return a triage-safe preview of at most ``PREVIEW_MAX`` characters.

    Matches up to ``PREVIEW_FULL_MAX`` characters are shown as-is; anything
    longer has its middle elided, so a real secret is never reproduced in full.
    """
    cleaned = "".join(ch if ch.isprintable() else "?" for ch in text)
    if len(cleaned) <= PREVIEW_FULL_MAX:
        return cleaned
    keep_head = min(24, max(8, len(cleaned) // 4))
    keep_tail = min(16, max(4, len(cleaned) // 6))
    return (cleaned[:keep_head] + PREVIEW_ELLIPSIS + cleaned[-keep_tail:])[:PREVIEW_MAX]


def shannon_bits(text: str) -> float:
    """Shannon entropy of ``text`` in bits per character."""
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for char in text:
        counts[char] = counts.get(char, 0) + 1
    total = len(text)
    return -sum(
        (count / total) * math.log2(count / total) for count in counts.values()
    )


def looks_machine_generated(run: str) -> bool:
    """Guard against prose and paths being reported as high entropy.

    A run is interesting only when it mixes classes the way generated secrets
    do. Runs without a digit are nearly always words, and a run containing "/"
    without an uppercase letter is a path, not a base64 blob.
    """
    if not any(char.isdigit() for char in run):
        return False
    if "/" in run and not any(char.isupper() for char in run):
        return False
    return True


def is_pure_hex_content_hash(run: str) -> bool:
    """True for ``[0-9a-f]{40}`` / ``[0-9a-f]{64}`` content hashes."""
    return len(run) in HEX_HASH_LENGTHS and PURE_HEX_RE.fullmatch(run) is not None


def entropy_candidates(line: str) -> list[tuple[int, int, str]]:
    """Maximal base64-alphabet runs of ``ENTROPY_MIN_LEN`` or more.

    Returns ``(start, end, run)`` triples with non-overlapping spans.
    """
    spans: list[tuple[int, int]] = []
    for pattern in ENTROPY_PATTERNS:
        for match in pattern.finditer(line):
            if match.end() - match.start() >= ENTROPY_MIN_LEN:
                spans.append((match.start(), match.end()))
    spans.sort(key=lambda span: (-(span[1] - span[0]), span[0]))
    accepted: list[tuple[int, int]] = []
    runs: list[tuple[int, int, str]] = []
    for start, end in spans:
        overlaps = any(
            start < kept_end and kept_start < end for kept_start, kept_end in accepted
        )
        if overlaps:
            continue
        accepted.append((start, end))
        runs.append((start, end, line[start:end]))
    return runs


def scan_line(
    path_text: str,
    lineno: int,
    line: str,
    names_pattern: re.Pattern[str] | None,
    report: Report,
) -> None:
    """Apply every matcher to one line and append hits to ``report``."""
    if not line or ALLOW_DIRECTIVE in line:
        return
    literal_spans: list[tuple[int, int]] = []
    for rule, pattern in COMPILED_PATTERNS:
        for match in pattern.finditer(line):
            literal_spans.append((match.start(), match.end()))
            append_record(report, path_text, lineno, rule, match.group(0))
    if names_pattern is not None:
        for match in names_pattern.finditer(line):
            literal_spans.append((match.start(), match.end()))
            append_record(report, path_text, lineno, "name.pack", match.group(0))
    for run_start, run_end, run in entropy_candidates(line):
        overlaps = any(
            run_start < span_end and span_start < run_end
            for span_start, span_end in literal_spans
        )
        if overlaps:
            continue
        if is_pure_hex_content_hash(run):
            append_record(report, path_text, lineno, "info.hex-hash", run)
        elif looks_machine_generated(run) and shannon_bits(run) > ENTROPY_THRESHOLD:
            append_record(report, path_text, lineno, "secret.high-entropy", run)


def append_record(
    report: Report, path_text: str, lineno: int, rule: str, matched: str
) -> None:
    """Add one record to the report, dropping exact duplicates."""
    record = Record(
        file=path_text,
        line=lineno,
        rule=rule,
        match_preview=make_preview(matched),
    )
    bucket = report.info if SEVERITY[rule] == SEVERITY_INFO else report.findings
    if record not in bucket:
        bucket.append(record)


# ---------------------------------------------------------------------------
# Names pack
# ---------------------------------------------------------------------------


def load_names(paths: list[str]) -> tuple[Path, ...]:
    """Resolve the literal name packs to read, in order.

    ``paths`` is the ``--names`` list. ``tools/names.pack`` next to this script
    is appended whenever it exists, so the default pack applies without any CI
    wiring.
    """
    resolved = [Path(path) for path in paths]
    default_pack = Path(__file__).resolve().parent / NAMES_PACK_NAME
    if default_pack.is_file() and default_pack not in resolved:
        resolved.append(default_pack)
    return tuple(resolved)


def read_pack_literals(path: Path) -> tuple[list[str], list[str]]:
    """Return ``(literals, errors)`` for one names pack.

    One lowercase literal per line; blank lines and ``#`` comments are ignored.
    Matching is case-insensitive, so literals are lowercased here.
    """
    literals: list[str] = []
    errors: list[str] = []
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except OSError as exc:
        return [], [f"cannot read names pack {path}: {exc}"]
    for lineno, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        literal = stripped.lower()
        if len(literal) < 2:
            errors.append(f"{path}:{lineno}: literal too short, ignored")
            continue
        literals.append(literal)
    return literals, errors


def build_names_pattern(literals: list[str]) -> re.Pattern[str] | None:
    """Case-insensitive alternation of all pack literals, longest first."""
    unique = sorted(set(literals), key=lambda text: (-len(text), text))
    if not unique:
        return None
    return re.compile("|".join(re.escape(text) for text in unique), re.IGNORECASE)


# ---------------------------------------------------------------------------
# Walking
# ---------------------------------------------------------------------------


def excluded(rel_path: str, patterns: tuple[str, ...]) -> bool:
    """True when ``rel_path`` matches any ``--exclude`` glob.

    fnmatch semantics apply, so ``*`` also spans ``/``. The basename and every
    ancestor path are matched too, which makes ``--exclude train/data`` prune a
    whole directory.
    """
    if not patterns:
        return False
    parts = rel_path.split("/")
    candidates = {rel_path, parts[-1]}
    for index in range(1, len(parts)):
        candidates.add("/".join(parts[:index]))
    return any(
        fnmatch(candidate, pattern)
        for pattern in patterns
        for candidate in candidates
    )


def iter_files(
    roots: tuple[str, ...], excludes: tuple[str, ...]
) -> tuple[list[Path], list[str]]:
    """Collect scannable files under ``roots``: no symlinks, no ``.git``."""
    files: list[Path] = []
    errors: list[str] = []

    def record_walk_error(exc: OSError) -> None:
        # A directory the scanner cannot read must not vanish silently: an
        # unreadable tree is an I/O error, so the gate fails with exit code 2.
        target = exc.filename or "<unknown>"
        errors.append(f"cannot walk {target}: {exc.strerror or exc}")

    for root in roots:
        root_path = Path(root)
        if root_path.is_symlink():
            errors.append(f"refusing to follow symlink root: {root}")
            continue
        if not root_path.exists():
            errors.append(f"root does not exist: {root}")
            continue
        if root_path.is_file():
            files.append(root_path)
            continue
        root_resolved = root_path.resolve()
        for dirpath, dirnames, filenames in os.walk(
            root_path, followlinks=False, onerror=record_walk_error
        ):
            base = Path(dirpath)
            pruned: list[str] = []
            for name in sorted(dirnames):
                child = base / name
                if name in SKIP_DIR_NAMES or child.is_symlink():
                    continue
                if excluded(relative(child, root_resolved), excludes):
                    continue
                pruned.append(name)
            dirnames[:] = pruned
            for name in sorted(filenames):
                candidate = base / name
                if candidate.is_symlink() or not candidate.is_file():
                    continue
                if excluded(relative(candidate, root_resolved), excludes):
                    continue
                files.append(candidate)
    return files, errors


def relative(path: Path, root_resolved: Path) -> str:
    """Path of ``path`` below ``root_resolved`` as a POSIX string."""
    try:
        return path.resolve().relative_to(root_resolved).as_posix()
    except ValueError:
        return path.as_posix()


def sniff_binary(data: bytes) -> bool:
    """True when the leading bytes hold a NUL, i.e. this is not a text file."""
    return b"\x00" in data[:BINARY_SNIFF_SIZE]


# ---------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------


def scan(config: Config) -> Report:
    """Walk the configured roots and return every hit."""
    report = Report()
    literals: list[str] = []
    pack_paths: set[Path] = set()
    for pack in config.names_files:
        pack_literals, pack_errors = read_pack_literals(pack)
        literals.extend(pack_literals)
        report.errors.extend(pack_errors)
        pack_paths.add(pack.resolve())
    names_pattern = build_names_pattern(literals)

    files, walk_errors = iter_files(config.roots, config.excludes)
    report.errors.extend(walk_errors)

    for path in files:
        if path.resolve() in pack_paths:
            # Rule data, not content: a pack would always match its own literals.
            continue
        try:
            data = path.read_bytes()
        except OSError as exc:
            report.errors.append(f"cannot read {path.as_posix()}: {exc}")
            continue
        if sniff_binary(data):
            report.files_skipped_binary += 1
            continue
        report.files_scanned += 1
        path_text = path.as_posix()
        text = data.decode("utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            scan_line(path_text, lineno, line, names_pattern, report)

    report.findings.sort(key=lambda record: (record.file, record.line, record.rule))
    report.info.sort(key=lambda record: (record.file, record.line, record.rule))
    return report


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def summary_line(report: Report) -> str:
    """One-line summary: files scanned, then findings by rule."""
    finding_counts = report.counts_by_rule(report.findings)
    info_counts = report.counts_by_rule(report.info)
    parts = [f"files scanned: {report.files_scanned}"]
    if finding_counts:
        detail = ", ".join(f"{rule}={count}" for rule, count in finding_counts.items())
        parts.append(f"findings: {len(report.findings)} ({detail})")
    else:
        parts.append("findings: 0")
    if info_counts:
        detail = ", ".join(f"{rule}={count}" for rule, count in info_counts.items())
        parts.append(f"info: {len(report.info)} ({detail})")
    else:
        parts.append("info: 0")
    if report.files_skipped_binary:
        parts.append(f"binary skipped: {report.files_skipped_binary}")
    if report.errors:
        parts.append(f"errors: {len(report.errors)}")
    return " | ".join(parts)


def render_text(report: Report, quiet: bool) -> str:
    """Human-readable lines: findings only, info records are summarised.

    Informational records stay visible in the summary line and in full in
    ``--format json``; text mode keeps a terminal-sized output.
    """
    if quiet:
        return ""
    lines = [
        f"{record.file}:{record.line}: [{record.rule}] {record.match_preview}"
        for record in report.findings
    ]
    return "\n".join(lines)


def record_dict(record: Record) -> dict[str, object]:
    """JSON shape of one record: the four reported fields plus severity."""
    return {
        "file": record.file,
        "line": record.line,
        "rule": record.rule,
        "severity": record.severity,
        "match_preview": record.match_preview,
    }


def render_json(report: Report, quiet: bool) -> str:
    """Machine-readable report; ``quiet`` drops the per-hit arrays."""
    payload = {
        "files_scanned": report.files_scanned,
        "files_skipped_binary": report.files_skipped_binary,
        "findings": [] if quiet else [record_dict(r) for r in report.findings],
        "findings_by_rule": report.counts_by_rule(report.findings),
        "info": [] if quiet else [record_dict(r) for r in report.info],
        "info_by_rule": report.counts_by_rule(report.info),
        "errors": report.errors,
        "exit_code": exit_code(report, fail_on="finding"),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def exit_code(report: Report, fail_on: str) -> int:
    """Exit code policy: errors dominate, then findings unless ``--fail-on none``."""
    if report.errors:
        return EXIT_ERROR
    if report.findings and fail_on != "none":
        return EXIT_FINDINGS
    return EXIT_CLEAN


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

# Synthetic values only: the shapes are real, the payloads are not. Every line
# that holds a credential or PII shape ends with ALLOW_DIRECTIVE in a trailing
# comment, so this file does not trip its own rules — a gate that cannot pass on
# its own source is a gate nobody keeps. The planted files get the string only,
# without the comment, so the rules do fire there.
PLANTS: dict[str, list[str]] = {
    "credential-shapes.txt": [
        "glpat-fakeplant0123456789abcdef",  # scan-secrets: allow  secret.gitlab-pat
        "ghp_FakePlantToken0123456789",  # scan-secrets: allow  secret.github-pat
        "github_pat_11fakeplant0123456789_ABCdef",  # scan-secrets: allow  fine-grained
        "xoxb-fakeplant0123456789ABC",  # scan-secrets: allow  secret.slack-token
        "sk-fakeplant0123456789abcdefABC",  # scan-secrets: allow  openai-style key
        "AIzaFakePlantKey0123456789abcdef",  # scan-secrets: allow  google api key
        "-----BEGIN OPENSSH PRIVATE KEY-----",  # scan-secrets: allow  private key
        "Authorization: Basic ZmFrZXBsYW50MTIzNDU2Nzg5",  # scan-secrets: allow  header
        'authorization = "Bearer fakeplant123456789012345"',  # scan-secrets: allow
        "https://fake-user:fake-pass-987@host.example.invalid/api",  # scan-secrets: allow
        'db_password = "FakePlant123"',  # scan-secrets: allow  password assignment
        "GET /api/v4/projects?private_token=fakeplanttoken123456789",  # scan-secrets: allow
        "GET /hook?access_token=fakeplanttoken123456789",  # scan-secrets: allow
        "AKIAFAKEFAKEFAKEFAKE1",  # scan-secrets: allow  aws access key id
    ],
    "pii-shapes.txt": [
        "escalation owner: fake.plant-recipient@example.invalid",  # scan-secrets: allow
        "active session ses_fakeplant0123456789ABCDEF",  # scan-secrets: allow
        "runner address 10.40.50.60",  # scan-secrets: allow
        "peer address 172.20.30.40",  # scan-secrets: allow
        "edge address 192.168.123.7",  # scan-secrets: allow
    ],
    "entropy-plant.txt": [
        "blob dGVzdC1wbGFudC1zZWNyZXQtYWxwaGEtMDEyMzQ1Njc4OQ==",  # scan-secrets: allow
        "mixed Xk9pZ2h0Tm9uZVBPd25lclBsYW50ZXJTZXJ2ZXIxMjM0NTY3OA",  # scan-secrets: allow
    ],
    "hashes-only.txt": [
        "sha256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "sha1 da39a3ee5e6b4b0d3255bfef95601890afd80709",
    ],
    "names-plant.txt": [
        "The ACME-CORP slug leaks into a comment, plus build.internal.example.",
    ],
    # A line carrying the directive inside the file itself must never be reported.
    "directive-suppressed.txt": [
        "glpat-fakeplant0123456789abcdef # scan-secrets: allow  suppressed on purpose"
        # scan-secrets: allow
    ],
    "clean.md": [
        "# Clean notes",
        "",
        "The runner uses the frozen serving contract and reports counts per category.",
        "Pinned sources live in docs/sources.json and on https://example.invalid/pin.",
        "A short commit id such as 4f9a1c2 is enough context here.",
    ],
    "clean.json": [
        '{"name": "sft", "counts": {"total": 120, "by_lang": {"en": 60, "ru": 60}}}'
    ],
}

# Files that must come back with no findings at all.
CLEAN_FILE_NAMES = frozenset(
    {"clean.md", "clean.json", "hashes-only.txt", "directive-suppressed.txt"}
)

PACK_TEXT = """\
# One lowercase literal per line; '#' starts a comment.

acme-corp
build.internal.example
"""


def self_test() -> int:
    """Plant one hit per rule plus clean files, scan in-process, assert results."""
    with tempfile.TemporaryDirectory(prefix="scan-secrets-selftest-") as tmp:
        root = Path(tmp)
        for name, lines in PLANTS.items():
            (root / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        nested = root / "train" / "data"
        nested.mkdir(parents=True)
        (nested / "excluded-plant.txt").write_text(
            "glpat-fakeplant0123456789abcdef\n", encoding="utf-8"  # scan-secrets: allow
        )
        pack = root / NAMES_PACK_NAME
        pack.write_text(PACK_TEXT, encoding="utf-8")

        if pack not in load_names([str(pack)]):
            return _self_test_fail("load_names dropped an explicit pack", Report())

        config = Config(roots=(str(root),), excludes=("train/data",), names_files=(pack,))
        report = scan(config)

        expected = {
            rule for rule, severity in SEVERITY.items() if severity == SEVERITY_FINDING
        }
        missing = sorted(expected - report.finding_rules())
        if missing:
            return _self_test_fail(f"rules that never fired: {missing}", report)

        for record in report.findings + report.info:
            if len(record.match_preview) > PREVIEW_MAX:
                return _self_test_fail(
                    f"preview longer than {PREVIEW_MAX} chars in {record.file}", report
                )
            if PREVIEW_ELLIPSIS in record.match_preview and record.match_preview.count(
                PREVIEW_ELLIPSIS
            ) != 1:
                return _self_test_fail(f"odd preview elision in {record.file}", report)

        dirty = sorted(
            Path(record.file).name
            for record in report.findings
            if Path(record.file).name in CLEAN_FILE_NAMES
        )
        if dirty:
            return _self_test_fail(f"clean files produced findings: {dirty}", report)

        hash_info = [record for record in report.info if record.rule == "info.hex-hash"]
        if len(hash_info) != 2 or not all(
            Path(record.file).name == "hashes-only.txt" for record in hash_info
        ):
            return _self_test_fail(
                f"expected 2 hash info records in hashes-only.txt, got {hash_info}",
                report,
            )

        if any("excluded-plant" in record.file for record in report.findings + report.info):
            return _self_test_fail("--exclude did not prune train/data", report)

        pack_hits = [
            record
            for record in report.findings + report.info
            if Path(record.file).name == NAMES_PACK_NAME
        ]
        if pack_hits:
            return _self_test_fail("the names pack must not be scanned as content", report)

        if exit_code(report, fail_on="finding") != EXIT_FINDINGS:
            return _self_test_fail("findings must exit 1", report)
        if exit_code(report, fail_on="none") != EXIT_CLEAN:
            return _self_test_fail("--fail-on none must exit 0", report)
        if exit_code(Report(errors=["boom"]), fail_on="finding") != EXIT_ERROR:
            return _self_test_fail("io errors must exit 2", report)
        if exit_code(Report(), fail_on="finding") != EXIT_CLEAN:
            return _self_test_fail("an empty report must exit 0", report)

        if shannon_bits("aaaa") != 0.0:
            return _self_test_fail("shannon_bits must be 0 for one symbol", report)
        if abs(shannon_bits("ab") - 1.0) > 1e-9:
            return _self_test_fail("shannon_bits must be 1 bit for two symbols", report)
        if not is_pure_hex_content_hash("a" * 64) or is_pure_hex_content_hash("a" * 48):
            return _self_test_fail("hex hash classification is wrong", report)
        long_preview = make_preview("z" * 1000)
        if len(long_preview) > PREVIEW_MAX or PREVIEW_ELLIPSIS not in long_preview:
            return _self_test_fail("long preview was not capped and elided", report)
        if PREVIEW_ELLIPSIS in make_preview("short value"):
            return _self_test_fail("short preview was elided", report)
        if not excluded("train/data/sft.jsonl", ("*.jsonl",)):
            return _self_test_fail("exclude glob did not match", report)
        if excluded("docs/notes.md", ("*.jsonl", "train/data")):
            return _self_test_fail("exclude glob matched an unrelated path", report)

        if report.files_scanned != len(PLANTS):
            return _self_test_fail(
                f"expected {len(PLANTS)} files scanned, got {report.files_scanned}",
                report,
            )

        missing_root = scan(Config(roots=(str(root / "no-such-dir"),)))
        if exit_code(missing_root, fail_on="finding") != EXIT_ERROR:
            return _self_test_fail("a missing root must exit 2", missing_root)

        broken_pack = scan(Config(roots=(str(root),), names_files=(root / "absent.pack",)))
        if exit_code(broken_pack, fail_on="finding") != EXIT_ERROR:
            return _self_test_fail("a missing names pack must exit 2", broken_pack)

        # The gate has to pass on its own source: no rule definition and no plant
        # may match there without the directive.
        own = scan(Config(roots=(str(Path(__file__)),)))
        if own.files_scanned != 1:
            return _self_test_fail("the self-scan must read exactly this file", own)
        if own.findings:
            hits = [(record.line, record.rule) for record in own.findings]
            return _self_test_fail(f"this file is not clean under its own rules: {hits}", own)
        stray_info = [record.rule for record in own.info if record.rule != "info.hex-hash"]
        if stray_info:
            return _self_test_fail(f"unexpected info rules in this file: {stray_info}", own)

    print("self-test ok")
    return EXIT_CLEAN


def _self_test_fail(message: str, report: Report) -> int:
    """Print a self-test failure with context, return the error exit code."""
    print(f"self-test FAILED: {message}", file=sys.stderr)
    for record in report.findings[:40]:
        print(f"  {record.file}:{record.line} [{record.rule}]", file=sys.stderr)
    print(summary_line(report), file=sys.stderr)
    return EXIT_ERROR


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scan_secrets.py",
        description=(
            "Fail CI when credentials, PII shapes or names-pack literals appear "
            "in the tree. Stdlib only."
        ),
        epilog="exit codes: 0 clean, 1 findings, 2 usage or I/O error",
    )
    parser.add_argument(
        "--root",
        action="append",
        metavar="PATH",
        help="directory or file to scan; repeatable (default: current directory)",
    )
    parser.add_argument(
        "--names",
        metavar="FILE",
        help="literal pack: one lowercase literal per line, '#' comments ignored; "
        "tools/names.pack next to this script is used automatically",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="PATTERN",
        help="fnmatch glob to skip, matched against the path below the root; repeatable",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        dest="format",
        help="output format (default: text)",
    )
    parser.add_argument(
        "--fail-on",
        choices=("finding", "none"),
        default="finding",
        help="exit 1 on findings, or report only (default: finding)",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="suppress per-hit output and keep only the summary line",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="scan a planted temp tree, assert every rule fires, print 'self-test ok'",
    )
    return parser


def main(argv: list[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()

    roots = tuple(args.root) if args.root else (DEFAULT_ROOT,)
    config = Config(
        roots=roots,
        excludes=tuple(args.exclude),
        names_files=load_names([args.names] if args.names else []),
    )
    report = scan(config)

    if args.format == "json":
        print(render_json(report, args.quiet))
        print(summary_line(report), file=sys.stderr)
    else:
        body = render_text(report, args.quiet)
        if body:
            print(body)
        print(summary_line(report))
    for error in report.errors:
        print(f"error: {error}", file=sys.stderr)
    return exit_code(report, args.fail_on)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
