Trace r256.jsonl, 8 slots, jitter +-0 min, background starvation bound 60 s, wait weight 1, timing model (not measurements)

| residents | scheduler | requests | GPU busy % | interactive TTFT p50 / p95 / max s | direct deadline met % | background TTFT p95 s | rebuilt tokens | unfinished |
|---|---|---|---|---|---|---|---|---|
| 256 | fifo | 8930 | 6.89 | 1.82 / 155.71 / 289.5 | 99.8 | 269.7 | 1561363 | 0 |
| 256 | eas | 8930 | 6.94 | 1.78 / 158.06 / 300.8 | 100.0 | 277.4 | 1591968 | 0 |
