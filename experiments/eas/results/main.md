
### Load 1x (~1838 human messages per evening, mean of seeds 1,2,3)

| metric | chatbot | observer | entity | entity-fifo | entity-busy | entity-busy-fifo |
|---|---|---|---|---|---|---|
| GPU busy % | 8.3 | 1.1 | 2.7 | 2.7 | 14.0 | 14.1 |
| GPU s / 1k msgs | 1228 | 200 | 462 | 467 | 2388 | 2391 |
| requests / 1k | 997 | 225 | 302 | 303 | 440 | 440 |
| bg GPU % | 0 | 0 | 77 | 77 | 96 | 96 |
| interactive TTFT p95 s | 1.2 | 2.6 | 0.5 | 0.5 | 0.5 | 1.7 |
| direct p50 s | 1.9 | 83.5 | 2.0 | 2.0 | 2.1 | 2.1 |
| direct p95 s | 2.3 | 114.7 | 2.3 | 2.4 | 3.4 | 3.6 |
| direct in patience % | 100 | 77 | 91 | 92 | 91 | 91 |
| stuck Qs helped % | 18 | 16 | 19 | 20 | 23 | 23 |
| args moderated in time | 3.0 | 3.0 | 3.0 | 3.0 | 3.0 | 3.0 |
| args never moderated | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| joins welcomed | 6.0 | 6.0 | 6.0 | 6.0 | 6.0 | 6.0 |
| bot posts / 100 msgs | 99.7 | 3.9 | 4.1 | 4.2 | 4.0 | 4.0 |
| posts engaged % | 17 | 54 | 82 | 83 | 86 | 86 |
| unwanted posts % | 84 | 27 | 5 | 5 | 4 | 4 |
| own-initiative posts engaged | 0.0 | 0.0 | 14.7 | 15.3 | 12.3 | 12.3 |
| thoughts kept silent % | - | - | 66 | 67 | 67 | 67 |
| research tokens | - | - | 13200 | 13000 | 169200 | 169800 |
| memory callbacks | 0.0 | 0.0 | 56.3 | 58.3 | 56.3 | 56.3 |
| enjoyment index | -63.22 | 0.42 | 1.60 | 1.65 | 1.64 | 1.64 |
| annoyance / member | 72.85 | 0.61 | 0.07 | 0.07 | 0.06 | 0.06 |

### Load 4x (~6809 human messages per evening, mean of seeds 1,2,3)

| metric | chatbot | observer | entity | entity-fifo | entity-busy | entity-busy-fifo |
|---|---|---|---|---|---|---|
| GPU busy % | 36.7 | 3.4 | 5.4 | 5.8 | 48.3 | 50.5 |
| GPU s / 1k msgs | 1477 | 159 | 251 | 269 | 2221 | 2324 |
| requests / 1k | 997 | 158 | 238 | 237 | 410 | 400 |
| bg GPU % | 0 | 0 | 73 | 73 | 97 | 96 |
| interactive TTFT p95 s | 510.6 | 5.1 | 0.5 | 0.6 | 0.6 | 19.5 |
| direct p50 s | 2.5 | 83.3 | 2.1 | 2.1 | 2.2 | 3.2 |
| direct p95 s | 428.7 | 116.0 | 2.6 | 2.7 | 6.2 | 38.8 |
| direct in patience % | 80 | 76 | 92 | 92 | 92 | 91 |
| stuck Qs helped % | 19 | 6 | 10 | 10 | 10 | 10 |
| args moderated in time | 10.3 | 11.3 | 12.0 | 12.0 | 12.0 | 12.0 |
| args never moderated | 0.0 | 0.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| joins welcomed | 22.0 | 23.7 | 24.0 | 24.0 | 24.0 | 24.0 |
| bot posts / 100 msgs | 99.7 | 3.0 | 2.6 | 2.6 | 2.6 | 2.6 |
| posts engaged % | 15 | 60 | 81 | 83 | 82 | 81 |
| unwanted posts % | 90 | 21 | 6 | 6 | 6 | 5 |
| own-initiative posts engaged | 0.0 | 0.0 | 7.0 | 7.0 | 6.3 | 5.7 |
| thoughts kept silent % | - | - | 75 | 75 | 75 | 76 |
| research tokens | - | - | 14600 | 14400 | 701400 | 675200 |
| memory callbacks | 0.0 | 0.0 | 122.0 | 123.7 | 122.7 | 119.7 |
| enjoyment index | -174.75 | 1.18 | 2.47 | 2.54 | 2.48 | 2.43 |
| annoyance / member | 195.02 | 1.01 | 0.15 | 0.14 | 0.15 | 0.11 |

### Load 8x (~13023 human messages per evening, mean of seeds 1,2,3)

| metric | chatbot | observer | entity | entity-fifo | entity-busy | entity-busy-fifo |
|---|---|---|---|---|---|---|
| GPU busy % | 78.0 | 5.7 | 7.8 | 8.5 | 69.8 | 72.7 |
| GPU s / 1k msgs | 1724 | 136 | 184 | 202 | 1661 | 1729 |
| requests / 1k | 997 | 110 | 214 | 214 | 355 | 314 |
| bg GPU % | 0 | 0 | 73 | 73 | 97 | 94 |
| interactive TTFT p95 s | 6781.2 | 8.0 | 0.6 | 0.6 | 0.6 | 48.3 |
| direct p50 s | 196.2 | 82.3 | 2.1 | 2.1 | 2.3 | 9.6 |
| direct p95 s | 6565.5 | 119.5 | 2.6 | 2.7 | 6.6 | 59.3 |
| direct in patience % | 43 | 74 | 90 | 90 | 91 | 89 |
| stuck Qs helped % | 15 | 3 | 4 | 3 | 4 | 3 |
| args moderated in time | 9.0 | 23.3 | 23.3 | 23.3 | 24.0 | 23.7 |
| args never moderated | 4.0 | 0.3 | 0.7 | 0.7 | 0.0 | 0.3 |
| joins welcomed | 20.7 | 47.7 | 47.3 | 48.0 | 47.7 | 47.7 |
| bot posts / 100 msgs | 83.2 | 2.5 | 2.1 | 2.2 | 2.2 | 2.2 |
| posts engaged % | 11 | 61 | 81 | 81 | 82 | 82 |
| unwanted posts % | 94 | 19 | 7 | 7 | 6 | 6 |
| own-initiative posts engaged | 0.0 | 0.0 | 1.3 | 2.3 | 2.3 | 2.3 |
| thoughts kept silent % | - | - | 83 | 82 | 83 | 85 |
| research tokens | - | - | 12800 | 12400 | 1098800 | 896800 |
| memory callbacks | 0.0 | 0.0 | 180.0 | 182.0 | 181.3 | 179.0 |
| enjoyment index | -126.34 | 1.33 | 2.57 | 2.65 | 2.66 | 2.63 |
| annoyance / member | 141.57 | 1.21 | 0.30 | 0.30 | 0.26 | 0.31 |
