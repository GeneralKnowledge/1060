"""Drop-in shims with the exact call shapes the current consumers use, built on ModelClient.

They show how each project moves onto the shared client without changing its own code paths first:
  bbw.py        BBW's OpenAIBackend.ask(role, system, user) -> (obj, meta)       (branch qor2th, bbw/bbw/llm.py)
  workbench.py  Research Workbench's Client.chat(...) -> (text, usage dict)      (branch wcwgau, workbench/brain.py)
  broadcast.py  Broadcast's commentary request -> one line of text               (branch w9tu9t, sources/commentary.py)
Behaviour each consumer relies on is kept (and tested in tests/aiservice/test_adapters.py); what changes is that every
call now leaves a CallRecord in one shape. Switching a consumer over is that consumer's own PR.
"""
