# tools

Release gate for the public repo: `scan_secrets.py` fails CI on credential shapes,
PII shapes, high-entropy runs and names-pack literals. Stdlib only, Python 3.11+.

## Invocation

    python3 tools/scan_secrets.py --root . --format text
    python3 tools/scan_secrets.py --root . --exclude '*/.venv/*' --exclude '*/results/*'
    python3 tools/scan_secrets.py --self-test

Exit codes: `0` clean, `1` findings, `2` usage or I/O error. Findings print
`file:line: [rule] preview`, capped at 80 chars, middle elided, never a whole secret.
`--fail-on none` reports without failing; `-q` keeps only the summary line.

## Names pack

`--names FILE`, plus `tools/names.pack` beside the script: one lowercase literal per
line, blanks and `#` ignored; any case-insensitive hit is a finding (org slugs,
internal host names). The pack itself is never scanned.
