"""Regression tests for the Wilson 95% lower-bound pass/fail gate (default) and the raw-rate gate."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from agent_trace_evals.runner import (case_passes, evaluate_traces, format_report, report_from_traces,
                                      wilson_lower_bound)
from agent_trace_evals.trace import Trace, write_jsonl

ROOT = Path(__file__).resolve().parent.parent


def traces_for(passes: int, total: int, case_id: str = "x") -> list[Trace]:
    return [Trace(case_id, i, i, final_answer="yes" if i < passes else "no") for i in range(total)]


CASE = {"id": "x", "question": "q", "assertions": [{"type": "answer_contains", "args": ["yes"]}], "min_pass_rate": 0.8}


class WilsonBound(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(wilson_lower_bound(1, 1), 0.2065, places=3)
        self.assertAlmostEqual(wilson_lower_bound(4, 5), 0.3755, places=3)
        self.assertAlmostEqual(wilson_lower_bound(10, 10), 0.7225, places=3)
        self.assertAlmostEqual(wilson_lower_bound(20, 20), 0.8389, places=3)
        self.assertAlmostEqual(wilson_lower_bound(19, 20), 0.7639, places=3)

    def test_edges_are_clamped_to_unit_interval(self):
        self.assertEqual(wilson_lower_bound(0, 0), 0.0)
        self.assertEqual(wilson_lower_bound(0, -2), 0.0)
        for n in (1, 2, 5, 20, 1000, 10**6):
            self.assertGreaterEqual(wilson_lower_bound(0, n), 0.0)
            self.assertEqual(wilson_lower_bound(0, n), 0.0)  # was about -3e-17 from float error
            self.assertLessEqual(wilson_lower_bound(n, n), 1.0)

    def test_monotone_in_successes_and_in_trials(self):
        for n in (1, 5, 20, 50):
            vals = [wilson_lower_bound(s, n) for s in range(n + 1)]
            self.assertEqual(vals, sorted(vals))
        # more evidence at the same observed rate gives a higher lower bound
        self.assertLess(wilson_lower_bound(5, 5), wilson_lower_bound(20, 20))
        self.assertLess(wilson_lower_bound(40, 50), wilson_lower_bound(80, 100))

    def test_impossible_counts_raise(self):
        for s, n in ((2, 1), (-1, 5), (5, 0), (-1, 0), (1, -3)):
            with self.assertRaises(ValueError): wilson_lower_bound(s, n)


class Gate(unittest.TestCase):
    def test_one_lucky_run_is_not_proof(self):
        """The claim in the README: a single success must not count as evidence."""
        row = evaluate_traces([CASE], traces_for(1, 1))["cases"][0]
        self.assertEqual(row["pass_rate"], 1.0)
        self.assertAlmostEqual(row["wilson_lower_bound"], 0.2065, places=3)
        self.assertFalse(row["passed"])

    def test_four_of_five_does_not_clear_point_eight(self):
        row = evaluate_traces([CASE], traces_for(4, 5))["cases"][0]
        self.assertEqual(row["pass_rate"], 0.8)
        self.assertFalse(row["passed"])
        self.assertTrue(evaluate_traces([CASE], traces_for(4, 5), gate="raw")["cases"][0]["passed"])

    def test_all_pass_needs_enough_runs(self):
        # smallest n with 20/20 style runs: wilson(n, n) >= 0.8 first holds at n = 16
        first = next(n for n in range(1, 100) if wilson_lower_bound(n, n) >= 0.8)
        self.assertEqual(first, 16)
        self.assertFalse(evaluate_traces([CASE], traces_for(15, 15))["passed"])
        self.assertTrue(evaluate_traces([CASE], traces_for(16, 16))["passed"])
        self.assertTrue(evaluate_traces([CASE], traces_for(20, 20))["passed"])

    def test_all_fail_and_no_runs(self):
        for gate in ("wilson", "raw"):
            self.assertFalse(evaluate_traces([CASE], traces_for(0, 10), gate=gate)["cases"][0]["passed"])
            empty = evaluate_traces([CASE], [], gate=gate)
            self.assertFalse(empty["cases"][0]["passed"])
            self.assertEqual(empty["cases"][0]["wilson_lower_bound"], 0.0)
            self.assertFalse(empty["passed"])
        self.assertFalse(evaluate_traces([], [])["passed"])  # no cases is not a pass

    def test_threshold_zero_passes_any_nonempty_case_but_not_empty(self):
        case = dict(CASE, min_pass_rate=0.0)
        self.assertTrue(evaluate_traces([case], traces_for(0, 3))["passed"])
        self.assertFalse(evaluate_traces([case], [])["passed"])

    def test_wilson_never_passes_what_raw_fails(self):
        for n in range(0, 30):
            for s in range(0, n + 1):
                for thr in (0.0, 0.5, 0.8, 0.95, 1.0):
                    if case_passes(s, n, thr, "wilson"):
                        self.assertTrue(case_passes(s, n, thr, "raw"), (s, n, thr))

    def test_unknown_gate_is_an_error(self):
        with self.assertRaises(ValueError): evaluate_traces([CASE], traces_for(1, 1), gate="loose")
        with self.assertRaises(ValueError): case_passes(1, 1, 0.5, "loose")

    def test_summary_and_report_state_the_gate(self):
        summary = evaluate_traces([CASE], traces_for(20, 20))
        self.assertEqual(summary["gate"], "wilson")
        self.assertIn("Gate: wilson", format_report(summary))
        self.assertIn("Gate: raw", format_report(evaluate_traces([CASE], traces_for(20, 20), gate="raw")))

    def test_report_from_traces_honours_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            traces, cases = Path(tmp) / "t.jsonl", Path(tmp) / "c.json"
            write_jsonl(traces_for(2, 2), traces)
            cases.write_text(json.dumps([CASE]))
            self.assertFalse(report_from_traces(traces, cases)["passed"])
            self.assertTrue(report_from_traces(traces, cases, gate="raw")["passed"])

    def test_cli_gate_flag_on_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            traces, cases = Path(tmp) / "t.jsonl", Path(tmp) / "c.json"
            write_jsonl(traces_for(2, 2), traces)
            cases.write_text(json.dumps([CASE]))
            base = [sys.executable, "-m", "agent_trace_evals", "report", str(traces), "--cases", str(cases)]
            self.assertEqual(subprocess.run(base, cwd=ROOT, capture_output=True).returncode, 1)
            self.assertEqual(subprocess.run(base + ["--gate", "raw"], cwd=ROOT, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
