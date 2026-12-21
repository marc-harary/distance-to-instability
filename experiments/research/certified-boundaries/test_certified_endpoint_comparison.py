#!/usr/bin/env sage -python
"""Unit tests for the certified endpoint-comparison API."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from sage.all import QQ

from certified_endpoint_comparison import (
    ExactEndpoint,
    classify_reachable_interval,
    compare_tail_at_endpoint,
    normal_two_sided_tail,
    synthetic_equality_tail,
)


class CertifiedComparisonTests(unittest.TestCase):
    def test_normal_interval_classes(self):
        tail = lambda point, field: normal_two_sided_tail(point, field)
        alpha = QQ((1, 20))
        all_nonsignificant = classify_reachable_interval(
            tail, ExactEndpoint.rational(0), ExactEndpoint.rational(1), alpha
        )
        crossing = classify_reachable_interval(
            tail, ExactEndpoint.rational(1), ExactEndpoint.rational(2), alpha
        )
        all_significant = classify_reachable_interval(
            tail, ExactEndpoint.rational(2), ExactEndpoint.rational(3), alpha
        )
        self.assertEqual(all_nonsignificant["classification"], "all_nonsignificant")
        self.assertEqual(crossing["classification"], "crosses_boundary")
        self.assertEqual(all_significant["classification"], "all_significant")

    def test_exact_equality_is_not_rounded(self):
        result = compare_tail_at_endpoint(
            synthetic_equality_tail,
            ExactEndpoint.rational(1),
            QQ((1, 2)),
            (64, 128, 256),
        )
        self.assertFalse(result["certified"])
        self.assertEqual(result["relation"], "boundary_equal_or_unresolved")

    def test_algebraic_endpoint_refines(self):
        endpoint = ExactEndpoint.algebraic_root("x^2 - 2", (QQ(1), QQ(2)))
        tail = lambda point, field: normal_two_sided_tail(point, field)
        result = compare_tail_at_endpoint(tail, endpoint, QQ((1, 20)))
        self.assertTrue(result["certified"])
        self.assertEqual(result["relation"], "tail_above_alpha")

    def test_nonisolating_interval_is_rejected(self):
        with self.assertRaises(ValueError):
            ExactEndpoint.algebraic_root("x^2 - 2", (QQ(-2), QQ(2)))

    def test_negative_endpoint_is_rejected(self):
        tail = lambda point, field: normal_two_sided_tail(point, field)
        with self.assertRaises(ValueError):
            compare_tail_at_endpoint(
                tail, ExactEndpoint.rational(-1), QQ((1, 20))
            )

    def test_reversed_reachable_interval_is_rejected(self):
        tail = lambda point, field: normal_two_sided_tail(point, field)
        with self.assertRaises(ValueError):
            classify_reachable_interval(
                tail,
                ExactEndpoint.rational(2),
                ExactEndpoint.rational(1),
                QQ((1, 20)),
            )


if __name__ == "__main__":
    unittest.main()
