#!/usr/bin/env python3
"""Record SHA-256 checksums for every cached input without redistributing it."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(path for path in args.cache.rglob("*") if path.is_file())
    lines = [f"{digest(path)}  {path.relative_to(args.cache)}" for path in files]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + ("\n" if lines else ""))
    print(f"recorded {len(files)} cached input checksum(s) in {args.output}")


if __name__ == "__main__":
    main()
