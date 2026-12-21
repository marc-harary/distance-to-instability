#!/usr/bin/env python3
"""Regression tests for the adversarial fast-DTI validation suite."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / "experiments" / "fast_dti_stress.py"
sys.path.insert(0, str(ROOT / "experiments"))
SPEC = importlib.util.spec_from_file_location("fast_dti_stress", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class FastDTIStressTests(unittest.TestCase):
    def test_histogram_distance_is_replacement_distance(self) -> None:
        self.assertEqual(MODULE.graph_distance((4, 1, 0), (1, 2, 2)), 3)

    def test_studentized_certificate_respects_singular_stratum(self) -> None:
        counts = (0, 1, 11)
        profile = MODULE.scalar_certificate(
            counts, MODULE.STUDENTIZED_SPEC, Fraction(4)
        )
        states, labels, radii = MODULE.scalar_state_space(
            12, MODULE.STUDENTIZED_SPEC, Fraction(4)
        )
        self.assertIn(counts, states)
        self.assertEqual(labels[counts], "significant")
        exact_dti = max(0, radii[counts] - 1)
        self.assertEqual(exact_dti, 0)
        self.assertLessEqual(profile["combined_score"], exact_dti)

    def test_complete_quick_pcc_audit(self) -> None:
        summary, cases = MODULE.exhaustive_pcc_audit(quick=True)
        self.assertTrue(summary["all_intervals_contained_exact_dti"])
        self.assertTrue(summary["all_combined_scores_below_exact_dti"])
        self.assertGreater(summary["radiuswise_sensitivity_checks"], 0)
        self.assertGreater(summary["box_coherence_inclusions"], 0)
        self.assertGreater(len(cases), 0)


if __name__ == "__main__":
    unittest.main()
