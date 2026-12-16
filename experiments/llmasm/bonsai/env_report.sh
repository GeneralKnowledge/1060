#!/bin/bash
# Read-only environment capture for the STA technical report's reproduction section (no GPU work, no writes
# outside stdout). MODEL=path. Prints: commit, cubin hash, model hash, GPU/driver, OS, compilers, NVRTC, CPU/RAM.
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
cd "$(dirname "$0")"
echo "commit      $(git rev-parse HEAD) ($(git rev-parse --abbrev-ref HEAD))"
echo "cubin       $(sha256sum bonsai_kernels.cubin | cut -c1-64)"
echo "model       $(basename "$MODEL") $(stat -c %s "$MODEL") bytes sha256 $(sha256sum "$MODEL" | cut -c1-64)"
echo "gpu         $(nvidia-smi --query-gpu=name,driver_version,vbios_version,memory.total,pcie.link.gen.max,power.limit,clocks.max.sm,clocks.max.mem --format=csv,noheader)"
echo "kmod        $(cat /proc/driver/nvidia/version 2>/dev/null | head -1)"
echo "os          $(. /etc/os-release; echo "$PRETTY_NAME") kernel $(uname -r)"
echo "cpu         $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs) x$(nproc)"
echo "ram         $(free -g | awk '/Mem:/{print $2" GiB"}')"
echo "gcc         $(gcc --version | head -1)"
echo "python      $(python3 --version 2>&1)"
python3 - <<'PY'
import ctypes, sys
sys.path.insert(0, "../pascal")
try:
    import build_cubin as b
    lib = ctypes.CDLL(b.find_lib())
    M, m = ctypes.c_int(), ctypes.c_int(); lib.nvrtcVersion(ctypes.byref(M), ctypes.byref(m))
    print(f"nvrtc       {M.value}.{m.value}")
except BaseException as e:   # find_lib raises SystemExit when NVRTC is absent
    print(f"nvrtc       unknown ({e})")
PY
