#!/usr/bin/env python3
"""C2: prune routed experts of a Qwen4 (qwen4exp) GGUF without requantising: slice the expert tensors and router rows.
  PYTHONPATH=<llama.cpp>/gguf-py python3 prune_gguf.py IN-00001-of-00002.gguf KEEP.json OUT_DIR
KEEP.json: {"k": 192, "layers": {"0": [ids...], ..., "39": [...]}}; layers missing from it (the unused MTP layer 40)
keep their first k experts. Writes OUT_DIR/<name>-00001-of-00002.gguf and links shard 2 (the n-gram table) beside it."""
import json, os, sys
from pathlib import Path
import numpy as np
import gguf

def main():
    src, keepf, outd = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    K = json.load(open(keepf)); k = int(K["k"]); keep = {int(l): sorted(map(int, v)) for l, v in K["layers"].items()}
    for l, v in keep.items(): assert len(v) == k and len(set(v)) == k, l
    r = gguf.GGUFReader(src)
    arch = r.fields["general.architecture"].contents()
    outd.mkdir(parents=True, exist_ok=True)
    dst = outd / src.name
    w = gguf.GGUFWriter(dst, arch, endianess=r.endianess)
    for f in r.fields.values():
        if f.name == "general.architecture" or f.name.startswith("GGUF."): continue
        vt = f.types[0]; st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        val = k if f.name == f"{arch}.expert_count" else f.contents()
        w.add_key_value(f.name, val, vt, sub_type=st)
    def ids_for(name):
        l = int(name.split(".")[1]); return np.array(keep.get(l, list(range(k))))
    def sliced(t):
        n = t.name
        if n.startswith("blk.") and "_exps." in n: return t.data[ids_for(n)]           # expert axis is outermost
        if n.startswith("blk.") and n.endswith("ffn_gate_inp.weight"): return t.data[ids_for(n)]   # router rows
        if n.startswith("blk.") and "exp_probs_b" in n: return t.data[ids_for(n)]
        return None
    for t in r.tensors:
        d = sliced(t); d = t.data if d is None else d
        w.add_tensor_info(t.name, d.shape, d.dtype, d.nbytes, t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
    for t in r.tensors:
        d = sliced(t); d = t.data if d is None else np.ascontiguousarray(d)
        w.write_tensor_data(d, tensor_endianess=r.endianess)
    w.close()
    s2 = src.with_name(src.name.replace("-00001-of-", "-00002-of-"))
    if s2.exists() and not (outd / s2.name).exists(): os.symlink(s2.resolve(), outd / s2.name)
    print(dst, os.path.getsize(dst) / 1e9, "GB")

if __name__ == "__main__":
    main()
