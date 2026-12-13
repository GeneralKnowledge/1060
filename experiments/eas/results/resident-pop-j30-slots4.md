Trace r256j.jsonl, 4 slots, each resident shifted by a fixed random offset in +-30 min at generation, background starvation bound 60 s, timing model (not measurements)

| residents | scheduler | requests | GPU busy % | interactive TTFT p50 / p95 / max s | direct deadline met % | background TTFT p95 s | rebuilt tokens | unfinished |
|---|---|---|---|---|---|---|---|---|
| 64 | fifo | 2240 | 1.86 | 1.43 / 2.07 / 4.7 | 100.0 | 1.5 | 364802 | 0 |
| 64 | eas | 2240 | 1.86 | 1.43 / 2.06 / 4.7 | 100.0 | 61.3 | 363777 | 0 |
| 256 | fifo | 8931 | 7.60 | 1.64 / 2.56 / 6.3 | 100.0 | 2.2 | 1634823 | 0 |
| 256 | eas | 8931 | 7.64 | 1.64 / 2.37 / 6.7 | 100.0 | 61.8 | 1632103 | 0 |
