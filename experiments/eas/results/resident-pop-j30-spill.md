Trace r256j.jsonl, 8 slots, host-RAM spill of every evicted state (modelled), each resident shifted by a fixed random offset in +-30 min at generation, background starvation bound 60 s, timing model (not measurements)

| residents | scheduler | requests | GPU busy % | interactive TTFT p50 / p95 / max s | direct deadline met % | background TTFT p95 s | rebuilt tokens | unfinished |
|---|---|---|---|---|---|---|---|---|
| 64 | fifo | 2240 | 1.52 | 1.06 / 1.88 / 3.2 | 100.0 | 1.2 | 145638 | 0 |
| 64 | eas | 2240 | 1.53 | 1.06 / 1.88 / 3.4 | 100.0 | 61.1 | 147631 | 0 |
| 256 | fifo | 8931 | 6.70 | 1.26 / 2.18 / 6.0 | 100.0 | 1.9 | 1038398 | 0 |
| 256 | eas | 8931 | 6.77 | 1.24 / 2.13 / 6.0 | 100.0 | 61.4 | 1048728 | 0 |
