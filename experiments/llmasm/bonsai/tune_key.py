#!/usr/bin/env python3
"""Who is this machine and which model is this? Shared by autotune.py (writes a tuned profile) and serve.py
(loads it at start). A profile is valid for one (GPU model, driver, model file, MTP file) combination; when
any of them changes, the key changes, no profile is found, and the engine runs on its built-in defaults
until autotune.py is run again.

    python3 tune_key.py MODEL.gguf [MTP.gguf]      prints the key and the profile path it maps to
"""
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# machine-local (a profile describes this machine), shared by every checkout on it
PROFILE_DIR = os.environ.get("BONSAI_PROFILE_DIR") or os.path.expanduser("~/.local/share/bonsai/profiles")


def gpu_info(index=None):
    """name, driver, total MiB, compute capability of GPU `index` from nvidia-smi ({} if there is none)"""
    if index is None:   # the GPU the engine uses (NVP_GPU, e.g. lane 1 on a two-GPU Kaggle machine)
        index = int(os.environ.get("NVP_GPU", "0") or 0)
    q = "name,driver_version,memory.total,memory.used,pci.bus_id,compute_cap"
    for fields in (q, q.rsplit(",", 1)[0]):   # older drivers have no compute_cap field
        try:
            r = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits", "-i", str(index)],
                               capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            return {}
        if r.returncode == 0 and r.stdout.strip():
            v = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
            d = {"name": v[0], "driver": v[1], "total_mib": int(float(v[2])), "used_mib": int(float(v[3])), "bus": v[4]}
            if len(v) > 5:
                d["compute_cap"] = v[5]
            return d
    return {}


def file_id(path):
    """cheap content id of a multi-GB GGUF on a slow disk: sha256 of size + the first 8 MiB (header,
    metadata, tensor table, first tensors) + the last 1 MiB. Different quantisations or re-exports differ."""
    if not path:
        return "none"
    st = os.stat(path)
    h = hashlib.sha256(str(st.st_size).encode())
    with open(path, "rb") as f:
        h.update(f.read(8 << 20))
        if st.st_size > 9 << 20:
            f.seek(-(1 << 20), 2)
            h.update(f.read())
    return h.hexdigest()[:16]


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def key(model, mtp="", gpu=None):
    gpu = gpu if gpu is not None else gpu_info()
    g = slug(gpu.get("name", "nogpu").replace("NVIDIA", "").replace("GeForce", ""))
    m = slug(os.path.basename(model).rsplit(".", 1)[0])[:40]
    return f"{g}_drv{gpu.get('driver', 'none')}_{m}_{file_id(model)[:8]}_mtp{file_id(mtp)[:8]}"


def profile_path(model, mtp="", gpu=None):
    return os.path.join(PROFILE_DIR, key(model, mtp, gpu) + ".json")


def load_profile(model, mtp="", gpu=None):
    """(profile dict or None, path looked at)"""
    p = profile_path(model, mtp, gpu)
    if not os.path.exists(p):
        return None, p
    with open(p) as f:
        return json.load(f), p


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    mtp = sys.argv[2] if len(sys.argv) > 2 else ""
    print(json.dumps(gpu_info()))
    print(key(sys.argv[1], mtp))
    print(profile_path(sys.argv[1], mtp))
