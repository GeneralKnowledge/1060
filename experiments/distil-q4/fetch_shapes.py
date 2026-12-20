#!/usr/bin/env python3
"""Read tensor shapes of a Hugging Face safetensors checkpoint with HTTP range reads only.

python3 fetch_shapes.py Qwen/Qwen4-35B-A3B out.json   (shapes/*.json are trimmed copies:
vision/audio dropped, the 128 n-gram shards summarised as __ngram_shards__)."""
import json, math, struct, sys, urllib.request
repo=sys.argv[1]
base=f"https://huggingface.co/{repo}/resolve/main/"
def get(url,rng=None):
    r=urllib.request.Request(url,headers={'Range':rng} if rng else {})
    return urllib.request.urlopen(r).read()
try: files=sorted(set(json.loads(get(base+"model.safetensors.index.json"))['weight_map'].values()))
except Exception: files=["model.safetensors"]
out={}
for f in files:
    n=struct.unpack('<Q',get(base+f,'bytes=0-7'))[0]
    h=json.loads(get(base+f,f'bytes=8-{7+n}'))
    for k,v in h.items():
        if k!='__metadata__': out[k]=v['shape']
json.dump(out,open(sys.argv[2],'w'))
print(repo,len(out),sum(math.prod(s) for s in out.values())/1e9)
