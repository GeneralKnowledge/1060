# Universal document ingestion (phase 1)

Accept broadly → identify the format by content → read → normalise into one canonical document → keep the original
→ index → analyse. One service for every consumer: the Research Workbench corpus uses it now; the editorial engine,
Memory Steward and multimodal input are meant to use the same `ingest.load()`, so a format read here is available to
all of them.

```bash
python3 ingest.py FILE                 # summary: blocks by type, words, chapters, losses, path taken
python3 ingest.py FILE --json          # the canonical document (ingest/0.1, canon.py)
python3 ingest.py FILE --markdown      # the text the corpus indexes
python3 equivalence.py book.docx book.epub book.pdf ...   # same chapters, same passages, across formats
python3 -m unittest discover -s tests  # 8 tests, stdlib only
```

## The canonical document

`canon.py` (schema `ingest/0.1`): source (name, detected format, sha256, bytes), the reader and the path it took
(direct / converted / ocr), metadata, **blocks** (heading, paragraph, list_item, quote, code, table, image, footnote,
comment, page_break; with italic/bold marks, and a location: page, chapter, paragraph), **losses** (everything a
reader could not keep as it was, counted) and a confidence (below 1 for OCR). Book structure is found format
independently: "Chapter N" + title (as a heading or two lines), a prologue before chapter 1, front and back matter
marked as apparatus, and every story block numbered within its chapter. The corpus keeps the original file byte for
byte and writes the canonical document beside it (`docs/<id>.canon.json`).

## Readers (`adapters.py`)

| Format | Path | Keeps | Reports as lost |
|---|---|---|---|
| DOCX | direct (stdlib XML) | heading styles (any language's "Heading N", outline levels), italic/bold/strike, lists, tables, footnotes, endnotes, comments with author and anchor text, image alt text, metadata | images (kept as references), tracked deletions (text kept in attrs), tracked insertions (accepted) |
| ODT | direct | headings, lists, tables, footnotes, comments, images | inline formatting |
| EPUB | direct | spine order, metadata, chapters, footnotes (`epub:type`), lists, tables, italics | images |
| HTML | direct | headings, paragraphs, line breaks, lists, tables, quotes, code, italics, EPUB/ARIA footnotes | images |
| RTF | converted: LibreOffice, else pandoc | via DOCX | pandoc path: may drop a letter after Unicode escapes |
| DOC | converted: LibreOffice | via DOCX | |
| PDF | direct (poppler layout: blocks, lines, words) | pages, paragraphs (indent-split), words split by drop caps rejoined, hyphenation across lines, paragraphs across pages | running heads and page numbers removed (counted); headings inferred; scanned pages without OCR |
| Scanned PDF | ocr (ocrmypdf, if installed) | as PDF, confidence 0.9 | OCR may misread words |
| Markdown, text | direct | headings, lists, code | undecodable bytes |

Later phases say so instead of failing silently: PPTX/XLSX/ODS/ODP/BibTeX/RIS/email/ZIP (phase 2), images,
audio, video, subtitles (phase 3, audio through PR 34's speech pipeline), notebooks (phase 4).

## Limits (checked before reading)

Files over 64 MiB are refused by their size on disk. ZIP containers (DOCX, ODT, EPUB) are checked from the central
directory before any member is decompressed: at most 5,000 members, 64 MiB per decompressed member, 256 MiB in all,
and at most 100x expansion for members over 1 MiB (a compression bomb is refused with that reason). Outside converters
(LibreOffice, pandoc, pdftotext, OCRmyPDF) run in their own process group with CPU-time, 4 GiB memory and 1 GiB
output-file limits and a private LibreOffice profile; at the timeout the whole group is killed. They are not
network-isolated yet: that needs bubblewrap, which the laptop has and the cloud container does not.

A PDF takes the OCR route when at least a fifth of its pages (rounded up, so a one-page scan counts) have no text layer.

## The Ides of March across formats (2026-12-19)

Reference: `exports/Ides_Book1_FULL_Ch01-38.docx` (97,327 words). The other formats were made from it with pandoc
(EPUB, HTML, ODT; RTF) and LibreOffice (PDF, 6 × 9 in book layout with drop caps and running heads). 312 sentences
sampled evenly (8 per chapter).

| Format | Chapters | Text similarity (min / mean) | Sentences found | Same chapter | Same paragraph |
|---|---|---|---|---|---|
| EPUB | 39 | 1.0 / 1.0 | 100% | 100% | 100% |
| HTML | 39 | 1.0 / 1.0 | 100% | 100% | 100% |
| ODT | 39 | 1.0 / 1.0 | 100% | 100% | 100% |
| RTF (LibreOffice) | 39 | 1.0 / 1.0 | 100% | 100% | 100% |
| RTF (pandoc) | 39 | 0.946 / 0.965 | 69.9% | 69.9% | 69.9% |
| PDF | 39 | 0.885 / 0.997 | 100% | 100% | 77.2% |

The PDF's lowest chapter is chapter 38: without heading styles the Historical Note and Timeline run on into the
last chapter. Its paragraph numbers drift where a dialogue line or a block of verse breaks differently; chapters and
passages do not. Through the corpus, the same quote ("Cato drew it a hand's breadth…") is found at "Prologue,
¶14-17" in all five formats.

## Why not Docling (yet)

`pip install docling` resolves 127 packages including torch, torchvision, transformers, accelerate, OpenCV and
RapidOCR (several GB, model downloads, heavy CPU at extraction). Its strength is layout and tables in difficult
PDFs. Phase 1 needed none of that: the stdlib readers plus poppler and LibreOffice (already on most Linux machines)
match the DOCX exactly on four formats. Docling stays a candidate reader for complex PDFs and scanned material,
to be measured against these on the same equivalence check before it becomes a dependency.
