# Authors: The scikit-autoeval developers
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import unittest

from benchmarks.benchmark_dataset_shift import parse_run_count, summarize_errors


class TestBenchmarkDatasetShift(unittest.TestCase):
    def test_summarize_errors_uses_sample_standard_deviation(self):
        mean, std = summarize_errors([1.0, 2.0, 3.0])

        self.assertEqual(mean, 2.0)
        self.assertEqual(std, 1.0)

    def test_summarize_single_run_has_no_sample_standard_deviation(self):
        mean, std = summarize_errors([0.25])

        self.assertEqual(mean, 0.25)
        self.assertIsNone(std)

    def test_summarize_empty_results_raises_error(self):
        with self.assertRaises(ValueError):
            summarize_errors([])

    def test_run_count_requires_at_least_two_runs(self):
        self.assertEqual(parse_run_count("30"), 30)
        with self.assertRaises(argparse.ArgumentTypeError):
            parse_run_count("1")
        with self.assertRaises(argparse.ArgumentTypeError):
            parse_run_count("not-an-integer")


if __name__ == "__main__":
    unittest.main()
