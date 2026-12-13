Trace r256.jsonl, 8 slots, no jitter: scripted communities in lockstep, background starvation bound 60 s, timing model (not measurements)

| residents | scheduler | requests | GPU busy % | interactive TTFT p50 / p95 / max s | direct deadline met % | background TTFT p95 s | rebuilt tokens | unfinished |
|---|---|---|---|---|---|---|---|---|
| 1 | fifo | 33 | 0.02 | 1.01 / 1.39 / 1.4 | 100.0 | 0.6 | 188 | 0 |
| 1 | eas | 33 | 0.02 | 1.01 / 1.39 / 1.4 | 100.0 | 0.6 | 188 | 0 |
| 16 | fifo | 555 | 0.36 | 1.25 / 9.12 / 16.1 | 100.0 | 15.3 | 44383 | 0 |
| 16 | eas | 555 | 0.37 | 1.23 / 8.88 / 16.1 | 100.0 | 61.1 | 45586 | 0 |
| 64 | fifo | 2239 | 1.64 | 1.65 / 39.19 / 71.4 | 100.0 | 70.9 | 325011 | 0 |
| 64 | eas | 2239 | 1.67 | 1.57 / 37.63 / 69.4 | 100.0 | 82.8 | 322620 | 0 |
| 128 | fifo | 4491 | 3.42 | 1.73 / 79.59 / 143.5 | 100.0 | 138.7 | 737482 | 0 |
| 128 | eas | 4491 | 3.43 | 1.68 / 79.40 / 146.7 | 100.0 | 147.9 | 725230 | 0 |
| 256 | fifo | 8930 | 6.89 | 1.82 / 155.71 / 289.5 | 99.8 | 269.7 | 1561363 | 0 |
| 256 | eas | 8930 | 6.95 | 1.78 / 158.05 / 300.8 | 100.0 | 284.5 | 1586832 | 0 |
