# Check ref_batched.py against the per-token reference ref_qwen35.py (branch gkdu7e): python3 check_batched.py MODEL.gguf 760,6511,314 DIR_WITH_REF
# 2026-12-13, Bonsai-2-2B Q2_0, 5 tokens: final residual rel. diff 4.9e-7, logits max diff 1.3e-5, same argmax.
import sys, time, numpy as np
sys.path.insert(1, sys.argv[3] if len(sys.argv) > 3 else '.')  # dir holding ref_qwen35.py + check_ref.py
import ref_qwen35 as R
from ref_batched import Ref
path = sys.argv[1]; toks = [int(x) for x in sys.argv[2].split(',')]
t0=time.time(); m = Ref(path); r = m.forward([toks, toks[:3]], keep_layers=(0,)); print('batched', time.time()-t0)
t0=time.time(); o = R.Qwen35(path); o.trace=[]
for i,tk in enumerate(toks): x, lg = o.step(tk, want_logits=(i==len(toks)-1))
print('ref', time.time()-t0)
print('final rel diff', np.abs(r['final'][0]-x).max()/np.abs(x).max(), 'layer0 rel', np.abs(r['resid'][0][0]-o.trace[1]).max()/np.abs(o.trace[1]).max())
print('logits maxdiff', np.abs(r['logits'][0]-lg).max(), 'argmax', r['logits'][0].argmax(), lg.argmax())
o.reset(); o.trace=None
for i,tk in enumerate(toks[:3]): x2, lg2 = o.step(tk, want_logits=(i==2))
print('prompt2 logits maxdiff', np.abs(r['logits'][1]-lg2).max())
