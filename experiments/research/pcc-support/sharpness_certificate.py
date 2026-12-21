#!/usr/bin/env sage -python
"""Re-audit the certified q=2 PCC instance for two-support sharpness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


EXPERIMENTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXPERIMENTS))

import certified_pcc_batch_endpoint as batch_certificate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "experiments/research/pcc-support/sharpness_certificate.json"
        ),
    )
    args = parser.parse_args()
    candidates, strata = batch_certificate.enumerate_candidates()
    maximum = max(row["correlation"] for row in candidates)
    ties = [row for row in candidates if row["correlation"] == maximum]
    assert len(ties) == 1
    winner = ties[0]
    assert winner["pattern"] == ("L", "T")
    assert len(set(winner["pattern"])) == 2
    one_support_maximum = max(
        row["correlation"]
        for row in candidates
        if row["pattern"][0] == row["pattern"][1]
    )
    assert one_support_maximum < maximum
    output = {
        "schema_version": 1,
        "arithmetic": "Sage real-algebraic numbers and exact comparison",
        "candidate_count": len(candidates),
        "strata": strata,
        "maximum_pattern": list(winner["pattern"]),
        "maximum": str(maximum),
        "maximum_minimal_polynomial": str(maximum.minpoly()),
        "maximizer_count": len(ties),
        "maximum_uses_two_distinct_points": True,
        "one_support_maximum": str(one_support_maximum),
        "one_support_maximum_minimal_polynomial": str(one_support_maximum.minpoly()),
        "strict_gap": str(maximum - one_support_maximum),
        "two_support_bound_is_sharp": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
