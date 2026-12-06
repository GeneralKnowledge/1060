#!/usr/bin/env python3
"""Fetch ONLY the MTP (multi-token prediction) tensors of Qwen3.5-27B from Hugging Face, by HTTP range reads.

User OK 2026-12-06 19:25Z: download just the MTP layer (~1 GB bf16), not the 54 GB model. For each shard
named in model.safetensors.index.json that holds an "mtp." tensor, the script reads the safetensors header
(8-byte length + JSON) and then only the byte ranges of the mtp.* tensors. Output: one safetensors file
with those tensors (names as in the checkpoint) + a JSON with the repo, revision and sizes.

    python3 fetch_mtp.py OUT_DIR [--repo Qwen/Qwen3.5-27B] [--revision main]

Needs only the standard library. Resumable: an existing complete output is kept. HF_TOKEN is sent if set.
"""
import argparse, json, os, struct, sys, time, urllib.request

def http(url, rng=None, tries=5):
    h = {"User-Agent": "mtp-fetch/1.0"}
    if os.environ.get("HF_TOKEN"):
        h["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    if rng:
        h["Range"] = "bytes=%d-%d" % rng
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
                data = r.read()
                if rng and len(data) != rng[1] - rng[0] + 1:
                    raise IOError("short range read %d of %d" % (len(data), rng[1] - rng[0] + 1))
                return data, r.headers
        except Exception as e:  # noqa: BLE001  (network: retry with backoff)
            if i == tries - 1:
                raise
            print(f"  retry {i + 1} after {e}", flush=True)
            time.sleep(2 ** i)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--repo", default="Qwen/Qwen3.5-27B")
    ap.add_argument("--revision", default="main")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dst, meta_path = os.path.join(a.out, "mtp.safetensors"), os.path.join(a.out, "mtp.json")
    if os.path.exists(dst) and os.path.exists(meta_path):
        print(f"already fetched: {dst}"); return 0
    base = f"https://huggingface.co/{a.repo}/resolve/{a.revision}/"
    t0 = time.time()
    idx_raw, hdrs = http(base + "model.safetensors.index.json")
    sha = hdrs.get("X-Repo-Commit") or hdrs.get("x-repo-commit") or a.revision
    wm = json.loads(idx_raw)["weight_map"]
    mtp = sorted(k for k in wm if ".mtp." in "." + k or k.startswith("mtp."))
    if not mtp:
        print("no mtp.* tensors in the index; first keys:", list(wm)[:5]); return 1
    shards = sorted({wm[k] for k in mtp})
    print(f"{a.repo}@{sha}: {len(mtp)} MTP tensors in {len(shards)} shard(s): {', '.join(shards)}", flush=True)
    tensors, total = {}, 0
    for sh in shards:
        url = base + sh
        n = struct.unpack("<Q", http(url, (0, 7))[0])[0]
        hdr = json.loads(http(url, (8, 8 + n - 1))[0])
        for k in mtp:
            if wm[k] != sh:
                continue
            info = hdr[k]
            b0, b1 = info["data_offsets"]
            t1 = time.time()
            data = http(url, (8 + n + b0, 8 + n + b1 - 1))[0]
            tensors[k] = (info["dtype"], info["shape"], data)
            total += len(data)
            print(f"  {k:60s} {info['dtype']} {info['shape']}  {len(data) / 1e6:8.1f} MB  {len(data) / 1e6 / max(time.time() - t1, 1e-3):6.1f} MB/s", flush=True)
    # write one safetensors file
    hj, off = {}, 0
    for k, (dt, shp, data) in tensors.items():
        hj[k] = {"dtype": dt, "shape": shp, "data_offsets": [off, off + len(data)]}; off += len(data)
    hb = json.dumps(hj, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(dst + ".part", "wb") as f:
        f.write(struct.pack("<Q", len(hb))); f.write(hb)
        for k, (dt, shp, data) in tensors.items():
            f.write(data)
    os.replace(dst + ".part", dst)
    json.dump({"repo": a.repo, "revision": sha, "tensors": len(tensors), "bytes": total,
               "seconds": round(time.time() - t0, 1)}, open(meta_path, "w"), indent=1)
    print(f"wrote {dst}: {total / 1e9:.2f} GB in {time.time() - t0:.0f} s")
    return 0

if __name__ == "__main__":
    sys.exit(main())
