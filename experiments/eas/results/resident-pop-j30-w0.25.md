Trace r256j.jsonl, 8 slots, each resident shifted by a fixed random offset in +-30 min at generation, background starvation bound 60 s, wait weight 0.25, timing model (not measurements)

| residents | scheduler | requests | GPU busy % | interactive TTFT p50 / p95 / max s | direct deadline met % | background TTFT p95 s | rebuilt tokens | unfinished |
|---|---|---|---|---|---|---|---|---|
| 16 | fifo | 555 | 0.39 | 1.09 / 1.99 / 2.4 | 100.0 | 1.2 | 41395 | 0 |
| 16 | eas | 555 | 0.39 | 1.09 / 1.99 / 2.4 | 100.0 | 2.6 | 41996 | 0 |
| 64 | fifo | 2240 | 1.79 | 1.31 / 2.05 / 4.0 | 100.0 | 1.5 | 323158 | 0 |
| 64 | eas | 2240 | 1.80 | 1.30 / 2.04 / 4.3 | 100.0 | 5.3 | 322537 | 0 |
| 256 | fifo | 8931 | 7.49 | 1.61 / 2.46 / 6.0 | 100.0 | 2.2 | 1565256 | 0 |
| 256 | eas | 8931 | 7.55 | 1.60 / 2.31 / 6.1 | 100.0 | 6.5 | 1563958 | 0 |
