"""Tools in the chat template (no server): the built-in fallback renders the Qwen3.5 tool format. With a Qwen3.5
chat_template.jinja as argument, also checks the fallback is byte-identical to it (thinking off)."""
import json
import sys
from pathlib import Path

sys.argv, tpl = sys.argv[:1], (sys.argv[1] if len(sys.argv) > 1 else None)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import serve  # noqa: E402

F = serve.Template({}, force_fallback=True)
tools = [{"type": "function", "function": {"name": "inspect_system", "description": "Read state", "parameters": {
    "type": "object", "properties": {"component": {"type": "string"}}, "required": ["component"]}}}]
convs = [
    [{"role": "system", "content": "You are Bonsai."}, {"role": "user", "content": "How hot is the GPU?"},
     {"role": "assistant", "content": "", "tool_calls": [{"id": "c0", "type": "function", "function": {
         "name": "inspect_system", "arguments": json.dumps({"component": "gpu", "n": 3, "o": {"a": 1}})}},
         {"id": "c1", "type": "function", "function": {"name": "inspect_system", "arguments": {"component": "ram"}}}]},
     {"role": "tool", "content": "{\"gpu\": 64}"}, {"role": "tool", "content": "{\"ram\": 5}"},
     {"role": "assistant", "content": "64 C."}, {"role": "user", "content": "thanks"}],
    [{"role": "user", "content": "hi"}],
]
ok = True
for i, c in enumerate(convs):
    m, kw = serve.template_args({"messages": c, "tools": tools})
    p = F.render(m, add_generation_prompt=True, enable_thinking=False, **kw)
    good = p.startswith("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{")
    if i == 0:
        good &= "<function=inspect_system>\n<parameter=component>\ngpu\n</parameter>\n<parameter=n>\n3\n</parameter>" in p
        good &= "<parameter=o>\n{\"a\": 1}\n</parameter>" in p and "</IMPORTANT>\n\nYou are Bonsai.<|im_end|>" in p
        good &= "<|im_start|>user\n<tool_response>\n{\"gpu\": 64}\n</tool_response>\n<tool_response>\n{\"ram\": 5}\n</tool_response><|im_end|>" in p
    print(("PASS" if good else "FAIL"), f"fallback tools render {i}")
    ok &= good
    if tpl:
        J = serve.Template({"tokenizer.chat_template": Path(tpl).read_text()})
        same = J.render(m, add_generation_prompt=True, enable_thinking=False, **kw) == p
        print(("PASS" if same else "FAIL"), f"fallback == {Path(tpl).name} (conversation {i})")
        ok &= same
print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
