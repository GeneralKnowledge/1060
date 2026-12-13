Trace hungry-4x-seed1.jsonl (round-1 hungry entity, 4x), 8 slots, starvation bound 60 s, EAS rows by --bg-wait-weight; timing model (not measurements)

| wait weight | scheduler | requests | GPU busy % | interactive TTFT p50 / p95 / max s | direct deadline met % | background TTFT p95 s | rebuilt tokens | unfinished |
|---|---|---|---|---|---|---|---|---|
| - | fifo | 2592 | 60.87 | 39.34 / 1348.51 / 1409.1 | 49.1 | 1338.5 | 1870440 | 0 |
| 0 | eas | 2592 | 46.63 | 0.24 / 0.57 / 14.3 | 100.0 | 15.2 | 32514 | 0 |
| 0.1 | eas | 2592 | 46.85 | 0.25 / 0.58 / 14.4 | 100.0 | 15.5 | 57090 | 0 |
| 0.25 | eas | 2592 | 47.03 | 0.26 / 0.58 / 14.4 | 100.0 | 15.7 | 76515 | 0 |
| 1 | eas | 2592 | 69.20 | 0.47 / 14.54 / 29.9 | 100.0 | 5202.2 | 2493032 | 0 |
