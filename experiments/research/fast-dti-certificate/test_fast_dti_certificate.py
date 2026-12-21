#!/usr/bin/env python3
"""Regression tests for the sorted-score DTI certificate."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / "experiments" / "fast_dti_certificate.py"
sys.path.insert(0, str(ROOT / "experiments"))
SPEC = importlib.util.spec_from_file_location("fast_dti_certificate", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class FastDTICertificateTests(unittest.TestCase):
    @staticmethod
    def _fraction(record: dict[str, object]) -> Fraction:
        return Fraction(int(record["numerator"]), int(record["denominator"]))

    def test_quadratic_box_support_dominates_grid(self) -> None:
        coefficients = tuple(Fraction(value) for value in (2, -3, -2, -1, 1))
        optimum, _ = MODULE.box_quadratic_support(coefficients)
        grid = [Fraction(i, 20) for i in range(-20, 21)]
        observed = max(
            MODULE.quadratic_value(coefficients, (x, y))
            for x in grid
            for y in grid
        )
        self.assertGreaterEqual(optimum, observed)

    def test_zero_variance_is_explicit(self) -> None:
        data = ((Fraction(-1), Fraction(0)), (Fraction(1), Fraction(0)))
        self.assertEqual(
            MODULE.decision_label(MODULE.mean_summary(data), Fraction(1, 2)),
            "undefined",
        )

    def test_directed_decimal_bounds_enclose_fraction(self) -> None:
        value = Fraction(1, 7)
        bounds = MODULE.fraction_bounds(value, digits=8)
        self.assertLessEqual(Fraction(bounds["decimal_lower"]), value)
        self.assertGreaterEqual(Fraction(bounds["decimal_upper"]), value)

    def test_exact_validation_suite(self) -> None:
        _cases, summary = MODULE.exact_small_suite(quick=True)
        self.assertTrue(summary["all_intervals_contain_exact_dti"])
        self.assertTrue(summary["all_radius_certificates_dominate_exact_maxima"])
        self.assertTrue(summary["all_ptr_scores_below_exact_dti"])
        self.assertGreater(summary["same_label_sensitivity_checks"], 0)

    def test_serialized_upper_witness_replays(self) -> None:
        domain = tuple(
            (Fraction(x), Fraction(y))
            for x in (-1, 1)
            for y in (-1, 1)
        )
        data = (
            domain[0],
            domain[0],
            domain[1],
            domain[2],
            domain[3],
            domain[3],
        )
        threshold = Fraction(1, 2)
        original = MODULE.decision_label(MODULE.mean_summary(data), threshold)
        self.assertIn(original, {"significant", "nonsignificant"})
        profile = MODULE.certificate_profile(data, threshold, finite_domain=domain)
        witness = profile.upper_witness
        changed = list(data)
        if witness["kind"] == "common_score_linear":
            replacement = tuple(self._fraction(value) for value in witness["replacement_point"])
            for index in witness["changed_indices"]:
                changed[int(index)] = replacement
        else:
            for index, replacement_record in zip(
                witness["changed_indices"], witness["replacement_points"]
            ):
                changed[int(index)] = tuple(self._fraction(value) for value in replacement_record)
        self.assertEqual(len(witness["changed_indices"]), int(witness["radius"]))
        self.assertNotEqual(
            MODULE.decision_label(MODULE.mean_summary(changed), threshold), original
        )


if __name__ == "__main__":
    unittest.main()
