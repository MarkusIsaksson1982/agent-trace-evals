# Changelog

## 2026-12-09
- **Behaviour change:** the per-case pass/fail gate now uses the Wilson 95% lower bound of the run-level pass rate (compared with `min_pass_rate`), as the README always described. Before, it compared the raw pass rate, so 1 of 1 passed although its lower bound is 20.7%. `--gate raw` (and `gate="raw"` in the Python API) restores the old rule. With the default threshold 0.8, at least 16 perfect runs are needed; 20 of 20 still passes.
- `wilson_lower_bound` is clamped to [0, 1] (it could return about -3e-17 for 0 successes) and raises `ValueError` for impossible counts. Summaries and reports state the gate used. 14 new tests (`tests/test_wilson_gate.py`); three existing tests updated to the new rule; booking example reports regenerated.

## 2026-10-25
- Added a human-review rate metric: each case row and the overall summary report the share of runs whose answer abstains with the review marker (`is_abstention`, shared with `abstain_or_valid`), shown as a "Review rate" column next to pass rate; baselines now store abstain rates, and `--max-abstain-drift` fails the regression gate (exit 3) when a case's review rate moves more than the allowed amount in either direction; with tests and README docs.

## 2026-10-24
- Added a PII-leak guard: the `no_sensitive_echo` assertion fails when the final answer echoes synthetic case fields declared under `sensitive` (or their redaction placeholders), and `run_cases` now redacts those fields from traces before writing `traces.jsonl`; with a synthetic case set (`cases/pii_guard.json`), tests and README docs.

## 2026-10-23
- Added a synthetic booking/rescheduling case set (`cases/booking_requests.json`), made `--flakiness` inject structured-output failures into booking answers, renamed the report section to "Failures by assertion", and recorded clean and flaky reports under `examples/booking/`.

## 2026-10-22
- Added structured-output reliability checks: a small stdlib JSON-Schema-subset validator and the assertions `answer_is_json`, `answer_matches_schema` and `abstain_or_valid`, with tests and README docs.
- Added PLAN.md (short update plan).
