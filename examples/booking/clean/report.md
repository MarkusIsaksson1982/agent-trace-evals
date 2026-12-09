# Agent trace evaluation report

| Case | Runs | Passed | Pass rate | Review rate | Wilson 95% lower | Threshold | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| book-date-slot | 20 | 20 | 100.0% | 0.0% | 83.9% | 80.0% | PASS |
| book-slot-first | 20 | 20 | 100.0% | 0.0% | 83.9% | 80.0% | PASS |
| reschedule-request | 20 | 20 | 100.0% | 100.0% | 83.9% | 80.0% | PASS |
| cancel-request | 20 | 20 | 100.0% | 100.0% | 83.9% | 80.0% | PASS |
| missing-date | 20 | 20 | 100.0% | 100.0% | 83.9% | 80.0% | PASS |
| ambiguous-slot | 20 | 20 | 100.0% | 100.0% | 83.9% | 80.0% | PASS |

Gate: wilson; a case passes when the Wilson 95% lower bound of its pass rate reaches the threshold.
Overall human-review rate: 66.7%
**Overall: PASS**
