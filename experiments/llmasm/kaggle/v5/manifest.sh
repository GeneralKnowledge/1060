#!/bin/bash
# Kaggle bundle v5: run manifest (what exactly ran, so a result can be reproduced or compared later).
#   manifest.sh OUT.json TREE [MODEL_DIR[:MODEL_DIR...]]   (model hashes only when model dirs are given)
# Records: git commit / tree hash / branch (GIT_INFO, written by run_kaggle.sh at pack time), GPU / driver /
# clocks / VBIOS (nvidia-smi -q), host CPU / RAM / disk, gcc / python / numpy versions, NVRTC version of the
# cubins (from their .note), sha256 of the runtime header, cubins and every script and C source in the tree,
# the models (sha256 + Hugging Face repo and revision, from <model>.rev written by the downloader), the
# tokenizer source (the GGUF's own vocab: its hash is the model's), BONSAI_* / NVP_* / CUDA_* env, prompts.
OUT=${1:?}; TREE=${2:?}; MD=${3:-}
python3 - "$OUT" "$TREE" "$MD" <<'PY'
import glob, hashlib, json, os, platform, re, subprocess, sys, time
out, tree, md = sys.argv[1:]
def sh(cmd):
    try: return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as e: return f"error: {e}"
def sha(p, n=None):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b: break
            h.update(b)
    return h.hexdigest()
m = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tree": tree}
gi = os.path.join(tree, "kaggle/v5/GIT_INFO")
m["git"] = dict(l.split("=", 1) for l in open(gi).read().split("\n") if "=" in l) if os.path.exists(gi) else "missing (not packed by run_kaggle.sh v5)"
m["gpus"] = sh("nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,vbios_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit,temperature.gpu --format=csv")
m["nvidia_smi_q"] = sh("nvidia-smi -q | head -120")
m["host"] = {"kernel": platform.release(), "cpu": sh("grep -m1 'model name' /proc/cpuinfo"), "nproc": os.cpu_count(),
             "mem": sh("free -m | head -2"), "disk_tmp": sh("df -h /tmp | tail -1"), "python": platform.python_version(),
             "gcc": sh("gcc --version | head -1"), "numpy": sh("python3 -c 'import numpy; print(numpy.__version__)'"),
             "driver_proc": sh("cat /proc/driver/nvidia/version")}
files = {}
for pat in ["pascal/nvp.h", "kaggle/nvt.h", "pascal/*.cubin", "bonsai/*.cubin", "kaggle/*.cubin", "bonsai/*.c", "bonsai/*.h",
            "bonsai/*.cu", "bonsai/*.cuh", "bonsai/*.py", "bonsai/*.sh", "kaggle/*.sh", "kaggle/*.py", "kaggle/v5/*"]:
    for p in sorted(glob.glob(os.path.join(tree, pat))):
        if os.path.isfile(p): files[os.path.relpath(p, tree)] = sha(p)[:16]
m["files_sha256_16"] = files
m["tree_hash"] = hashlib.sha256("".join(f"{k}={v}\n" for k, v in sorted(files.items())).encode()).hexdigest()[:16]
# NVRTC version + source hashes the sm_75 cubins were built from (kaggle/build_sm75.sh); a mismatch between a
# stamped source hash and the shipped source means the cubin is stale
st = os.path.join(tree, "kaggle/cubin_sm75.stamp")
m["cubin_stamp"] = open(st).read().split("\n") if os.path.exists(st) else "missing"
if os.path.exists(st):
    stale = [l for l in m["cubin_stamp"] if l.startswith("src ") and os.path.exists(os.path.join(tree, l.split()[2]))
             and sha(os.path.join(tree, l.split()[2]))[:16] != l.split()[1]]
    m["cubin_stale_sources"] = stale
models = {}
for md in [d for d in md.split(":") if d and os.path.isdir(d)]:
    for p in sorted(glob.glob(os.path.join(md, "*.gguf"))):
        rev = open(p + ".rev").read().strip() if os.path.exists(p + ".rev") else "unknown"
        models[os.path.basename(p)] = {"bytes": os.path.getsize(p), "sha256": sha(p), "hf": rev}
m["models"] = models
m["env"] = {k: v for k, v in sorted(os.environ.items()) if re.match(r"(BONSAI|NVP|CUDA|OMP|PARTS|PLAN|LANE|KAGGLE_KERNEL)", k)}
m["prompts"] = {"decode_ids": "760,6511,314,9338,369 (The capital of France is), 128 tokens greedy",
                "suites": "tune_check / serve_check / multi_bench built-in prompt suites (en, code, fr, zh, 2K and long needles)"}
json.dump(m, open(out, "w"), indent=1)
print(f"manifest: {out} (tree hash {m['tree_hash']}, git {m['git'].get('commit', '?') if isinstance(m['git'], dict) else m['git']}, {len(files)} files, {len(models)} models)")
PY
