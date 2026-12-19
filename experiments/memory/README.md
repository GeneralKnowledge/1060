# Memory Steward prototype (Phase 1)

Standalone, stdlib-only prototype of the Memory Steward: lossless archive + typed memory + validation + versioned
rebase + archive recall, for agents running on `serve.py`. Design and status: [DESIGN.md](DESIGN.md).

```bash
python3 -m unittest test_memory            # 6 tests, < 1 s
python3 eval_memory.py --seeds 3           # cloud: key-token recall of the prompt, 5 modes
python3 eval_memory.py --server http://127.0.0.1:8080 --extractor llm   # laptop (Phase 1b): model extracts and answers
```

Files: `memstore.py` (SQLite archive, items, refs, segments, versions), `steward.py` (Policy = observer, Steward,
validate, ContextBuilder + recall, Session = what a harness talks to), `eval_memory.py`, `test_memory.py`.
Nothing here changes the engine or `serve.py`.
