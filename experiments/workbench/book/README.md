# Book benchmark: The Ides of March

Can Bonsai read a whole novel and answer questions about it with checked evidence? This folder holds the answer key.
The harness that runs the three approaches (full text, RW1 retrieval, structured book memory) comes later (B1).

| File | What |
|---|---|
| `ides_gold.json` | The 100 benchmark questions. DRAFT until the author has reviewed them; then frozen (no edits, only a new version). |
| `ides_practice.json` | 72 more questions drafted the same way. For tuning prompts and the harness only, never for reported scores. |
| `check_gold.py` | Proves every evidence quote against the manuscript. Run it before any benchmark run. |

Source: `GeneralKnowledge/Ides` at 2c1bb7d, `exports/Ides_Book1_FULL_Ch01-38.docx` (prologue + 38 chapters, 97,327 words).

## Categories (the frozen 100)

| Category | Count | What it tests |
|---|---|---|
| recall | 20 | One fact from one place |
| relationships | 15 | Who is tied to whom, and how |
| cross-chapter | 20 | Threads that span chapters, often 20 or more apart |
| chronology | 15 | Order of events, dates, how long between |
| knowledge / viewpoint | 10 | What a character knows or believes at a point, and things the book leaves unknown |
| themes | 10 | Graded blind by the author |
| continuity | 10 | Whether two passages agree (most do; two are for the author to classify) |

Questions lean on the novel's invented people (Nysa, Hordeonius, Laberius, Gaius, Visellius, Amyntas) so that Roman
history alone cannot answer them. Several have the right answer "unknown" (Caesar's last words, who killed Visellius,
whether Galba was in the Curia, Pansa's death). Three carry `upto`: they must be answered as of that chapter, with
later chapters hidden (the reading-position filter).

## Format

```json
{"id": "X04", "category": "cross", "question": "...", "answer": "...",
 "grade": "auto", "keys": ["thigh|cut|wound|knife"], "upto": 14,
 "evidence": [{"chapter": 8, "para": 21, "quote": "Porcia had gone to bed early with a pain behind her eyes"}]}
```

- `chapter` 0 is the prologue. `para` is the chapter's Nth non-heading block in `experiments/ingest`'s canonical
  document, the same numbering the corpus shows a model ("Ch 8, ¶21").
- `grade: auto`: the answer must contain every key (alternatives split by `|`); `order` lists items that must
  appear in that order. `grade: author`: graded blind by the author, keys empty.
- The front and back matter (cast list, offices, historical note, timeline) are not evidence. Runs hide them.

## Check

```bash
python3 experiments/workbench/book/check_gold.py --book ~/ides/exports/Ides_Book1_FULL_Ch01-38.docx
```

For each of the 415 quotes it checks that the quote is in that chapter and paragraph, and that RW1's own quote check
(`corpus.check_quote`, under the question's reading position) accepts it, i.e. the check a model's claim would face.
On 2026-12-19: 0 problems from the DOCX, and also from the EPUB, ODT and RTF exports. From the PDF, 138 quotes land in
a different paragraph number (the PDF has no paragraph marks), as the ingestion equivalence test predicted, so the
gold file is keyed to the DOCX.
