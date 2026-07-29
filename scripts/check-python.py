import sys

if sys.version_info < (3, 11):
    found = ".".join(str(part) for part in sys.version_info[:3])
    print(f"Python 3.11+ is required; found {found}.", file=sys.stderr)
    raise SystemExit(1)
