#!/usr/bin/env python3
"""Source fixes so stable-diffusion.cpp (commit in setup_sd.sh) compiles with CUDA 12.0 for sm_61.
CUDA 12.0's cuda_bf16.hpp declares some bf16 pair intrinsics only for sm_80+ (later toolkits have
fallbacks for every arch). Each fix swaps one for per-element code with the same rounding.
Idempotent: run on the checkout root."""
import sys, pathlib
root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
FIXES = [
    ("src/core/cuda/bf16.cu",
     "dst[2 * i]     = __float22bfloat162_rn(make_float2(swiglu(x.x, y.x, scale), swiglu(x.y, y.y, scale)));\n"
     "                dst[2 * i + 1] = __float22bfloat162_rn(make_float2(swiglu(x.z, y.z, scale), swiglu(x.w, y.w, scale)));",
     "CUDABFloat162 lo, hi;   /* CUDA 12.0: no __float22bfloat162_rn below sm_80 */\n"
     "                lo.x = __float2bfloat16(swiglu(x.x, y.x, scale)); lo.y = __float2bfloat16(swiglu(x.y, y.y, scale));\n"
     "                hi.x = __float2bfloat16(swiglu(x.z, y.z, scale)); hi.y = __float2bfloat16(swiglu(x.w, y.w, scale));\n"
     "                dst[2 * i] = lo; dst[2 * i + 1] = hi;"),
]
for f, old, new in FIXES:
    p = root / f
    s = p.read_text()
    if new in s:
        print(f"{f}: already patched")
    elif old in s:
        p.write_text(s.replace(old, new)); print(f"{f}: patched")
    else:
        sys.exit(f"{f}: patch does not apply (different commit?)")
