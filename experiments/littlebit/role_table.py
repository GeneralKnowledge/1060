#!/usr/bin/env python3
"""role_table.py - per tensor role: one-column decode mat-vec time, PTQ1_0 kernels vs the Q2_0 kernel the server uses,
from ptq1_bench.txt and q2_bench.txt (same 9B tensors). Each role's weight bytes differ by format (1.75 vs 2.25 bpw), so
the table gives both us and GB/s, and us relative to Q2_0 (< 1 = PTQ1_0 faster; the byte ratio alone predicts 0.78).

    role_table.py ptq1_bench.txt q2_bench.txt
"""
import re, sys

HDR = re.compile(r"^(\S+\.weight)\s+(\d+) x (\d+)\s+([\d.]+) MB")
P1 = re.compile(r"^\s+(k_ptq1\w*)\s+(ok|BAD)\s.*?([\d.]+) us(?: for 2 columns)?\s+([\d.]+) GB/s")
Q2 = re.compile(r"^\s+(k_q2\w*)\s+(?:(\d) col )?(ok|BAD)\s.*?([\d.]+) us")


def parse(path, rx, ptq1):
    out, cur = {}, None
    for ln in open(path, errors="replace"):
        m = HDR.match(ln)
        if m:
            cur = m[1]; out[cur] = dict(rows=int(m[2]), K=int(m[3]), mb=float(m[4]), k={})
            continue
        m = rx.match(ln)
        if m and cur:
            if ptq1:
                out[cur]["k"][m[1]] = (float(m[3]), m[2])
            else:
                cols = int(m[2]) if m[2] else 1
                out[cur]["k"][f"{m[1]}" + (f"/{cols}c" if m[2] else "")] = (float(m[4]), m[3])
    return out


def main():
    p = parse(sys.argv[1], P1, True)
    q = parse(sys.argv[2], Q2, False)
    pk = ["k_ptq1d_r8", "k_ptq1d_r4", "k_ptq1d_r1", "k_ptq1t_r8", "k_ptq1t_r4", "k_ptq1t_r1", "k_ptq1_r4", "k_ptq1v_r8"]
    print(f"{'tensor':26s} {'rows x K':>13s} {'Q2 MB':>6s} {'P1 MB':>6s} {'q2c1 us':>8s} " + " ".join(f"{k[2:]:>9s}" for k in pk)
          + f"  {'best':>10s} {'best/q2':>7s} {'GB/s q2|best':>13s}")
    tot_q, tot_b, tot_d = 0, 0, 0
    for name, v in p.items():
        if name not in q:
            continue
        qq = q[name]["k"].get("k_q2c1_r4/1c") or q[name]["k"].get("k_q2_r4")
        if not qq:
            continue
        tq = qq[0]
        ts = {k: v["k"][k][0] for k in pk if k in v["k"]}
        best = min(ts, key=ts.get) if ts else None
        tot_q += tq
        if best:
            tot_b += ts[best]
        tot_d += ts.get("k_ptq1d_r8", 0)
        print(f"{name:26s} {v['rows']:6d} x {v['K']:5d} {q[name]['mb']:6.1f} {v['mb']:6.1f} {tq:8.1f} "
              + " ".join(f"{ts[k]:9.1f}" if k in ts else f"{'-':>9s}" for k in pk)
              + (f"  {best[2:]:>10s} {ts[best] / tq:7.3f} {q[name]['mb'] / tq * 1e3:6.1f}|{v['mb'] / ts[best] * 1e3:6.1f}" if best else ""))
    if tot_q:
        print(f"\nsum over the tensors above (one of each role, not weighted by layer count): q2 {tot_q:.1f} us, "
              f"PTQ1 best-per-role {tot_b:.1f} us ({tot_b / tot_q:.3f}x), PTQ1 default k_ptq1d_r8 {tot_d:.1f} us ({tot_d / tot_q:.3f}x)")
    bad = [f"{n}:{k}" for d in (p, q) for n, v in d.items() for k, (_, ok) in v["k"].items() if ok != "ok"]
    if bad:
        print("BAD checks: " + ", ".join(bad))
    return 0


if __name__ == "__main__":
    sys.exit(main())
