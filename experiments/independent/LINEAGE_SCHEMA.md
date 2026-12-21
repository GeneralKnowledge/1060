# Lineage record (`lineage.json`, shipped with every descendant)

```json
{
  "model": "<name and version>",
  "parent": {"repo": "prism-ml/Ternary-Bonsai-2-9B-gguf", "revision": "82265cc...", "sha256": "1f884aa5..."},
  "changes": [
    {
      "order": 1,
      "kind": "protocol | steering_vector | adapter | merge",
      "artefact_sha256": "...",
      "datasets": [{"name": "...", "sha256": "...", "split": "train", "licence": "..."}],
      "recipe_commit": "<GeneralKnowledge/1060 commit>",
      "evaluations": ["<run ids in LOG.jsonl>"],
      "why": "one line"
    }
  ],
  "licence": "Apache-2.0",
  "notice": "Created using Bonsai by Prism ML; built from Qwen3.5-9B (Alibaba Cloud), Apache-2.0"
}
```

This record is how a published descendant meets Apache 2.0's "state what changed". It describes everything from the
parent onward; the parent's own training is not documented by Prism ML and is never claimed as reproducible.
