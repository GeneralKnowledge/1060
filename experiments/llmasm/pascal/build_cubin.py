#!/usr/bin/env python3
"""Compile a .cu file to an sm_61 cubin (and PTX) with NVRTC, no CUDA toolkit needed.

    pip install nvidia-cuda-nvrtc-cu12==12.6.*      # or point NVRTC_LIB at libnvrtc.so.12
    python3 build_cubin.py qwen3_kernels.cu          # -> qwen3_kernels.cubin, qwen3_kernels.ptx
"""
import ctypes
import glob
import os
import sys


def find_lib():
    if os.environ.get("NVRTC_LIB"):
        return os.environ["NVRTC_LIB"]
    cands = []
    for base in sys.path + ["/tmp/nvrtc"]:
        cands += glob.glob(os.path.join(base, "nvidia/cuda_nvrtc/lib/libnvrtc.so.12"))
    if not cands:
        raise SystemExit("libnvrtc.so.12 not found: pip install nvidia-cuda-nvrtc-cu12 or set NVRTC_LIB")
    return cands[0]


def main():
    src_path = sys.argv[1]
    arch = os.environ.get("ARCH", "sm_61")
    extra = sys.argv[2:] or ["--use_fast_math", "-default-device", "-std=c++17"]
    lib = ctypes.CDLL(find_lib())
    src = open(src_path, "rb").read()
    prog = ctypes.c_void_p()
    inc = os.path.join(os.path.dirname(find_lib()), "..", "include")
    rc = lib.nvrtcCreateProgram(ctypes.byref(prog), src, os.path.basename(src_path).encode(), 0, None, None)
    assert rc == 0, rc
    opts = [f"-arch={arch}".encode(), f"-I{inc}".encode()] + [o.encode() for o in extra]
    arr = (ctypes.c_char_p * len(opts))(*opts)
    rc = lib.nvrtcCompileProgram(prog, len(opts), arr)
    n = ctypes.c_size_t()
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    log = ctypes.create_string_buffer(n.value)
    lib.nvrtcGetProgramLog(prog, log)
    if log.value.strip():
        print(log.value.decode())
    if rc != 0:
        raise SystemExit(f"nvrtc compile failed ({rc})")
    stem = os.path.splitext(src_path)[0]
    for get_size, get, ext in (("nvrtcGetCUBINSize", "nvrtcGetCUBIN", ".cubin"), ("nvrtcGetPTXSize", "nvrtcGetPTX", ".ptx")):
        getattr(lib, get_size)(prog, ctypes.byref(n))
        buf = ctypes.create_string_buffer(n.value)
        getattr(lib, get)(prog, buf)
        data = buf.raw if ext == ".cubin" else buf.value
        open(stem + ext, "wb").write(data)
        print(f"wrote {stem + ext} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
