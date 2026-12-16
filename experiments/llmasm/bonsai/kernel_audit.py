#!/usr/bin/env python3
"""Static resource audit of the engine's kernels from the sm_61 cubin (no GPU needed): registers per
thread, static shared memory per CTA, local memory (spills / stack), and the resulting theoretical
occupancy on a GP106 SM (GTX 1060). With --sass <nvdisasm or cuobjdump output> it also counts the SASS
instruction mix per kernel (IDP4A, FFMA/FADD/FMUL, I2F, LDS/LDG/STS, LOP3/SHF/PRMT, BAR, ...).

    python3 kernel_audit.py bonsai_kernels.cubin [--block NAME=THREADS ...] [--sass sass.txt] [--only REGEX]

Thread counts per kernel come from the launch sites (defaults below); occupancy is for those.
"""
import argparse
import re
import struct
import sys

# GP106 (sm_61) per-SM limits
REGS_SM, SMEM_SM, THREADS_SM, CTAS_SM, WARPS_SM = 65536, 96 * 1024, 2048, 32, 64
BLOCK = {"k_q2g": 256, "k_q2c": 128, "k_q2_": 128, "k_prep": 1024, "k_delta_pf3": 128, "k_delta": 512, "k_cdelta": 512,
         "k_attn_fl": 256, "k_attn_split": 256, "k_attn_combine": 256, "k_qk_rope": 256, "k_conv": 256, "k_gnorm": 128,
         "k_embed": 1024, "k_q8": 128, "k_q4c": 128, "k_topk": 1024, "k_mtp_cat": 1024, "k_ptq1ra": 256, "k_ptq1": 128}


def cubin_kernels(path):
    b = open(path, "rb").read()
    shoff, = struct.unpack_from("<Q", b, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", b, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", b, shoff + i * shentsize) for i in range(shnum)]
    stro = secs[shstrndx][4]
    name = lambda s: b[stro + s[0]:b.index(b"\0", stro + s[0])].decode()
    by = {name(s): s for s in secs}
    eflags, = struct.unpack_from("<I", b, 0x30)
    sm = eflags & 0xFF            # CUDA ELF: target sm in the low byte of e_flags (61, 75, ...)
    out = {}
    for n, s in by.items():
        if not n.startswith(".text."):
            continue
        k = n[6:]
        regs = s[7] >> 24
        smem = by[".nv.shared." + k][5] if (".nv.shared." + k) in by else 0
        local = 0
        info = by.get(".nv.info." + k)
        if info:
            p, end = info[4], info[4] + info[5]
            i = p
            while i + 4 <= end:
                fmt, attr = b[i], b[i + 1]
                if fmt == 0x04:
                    sz, = struct.unpack_from("<H", b, i + 2)
                    if attr in (0x11, 0x12, 0x23) and sz >= 8:
                        v, = struct.unpack_from("<I", b, i + 8)
                        local = max(local, v)
                    i += 4 + sz
                elif fmt in (1, 2, 3):
                    i += 4
                else:
                    break
        # register spills: LDL (0xef40) / STL (0xef50) in the sm_5x/6x code (64-bit words, every 4th a control
        # word, opcode in the top 13 bits); the frame size is not in the kernel's own .nv.info section
        # sm_70+ (Volta/Turing/Ampere): 128-bit instructions, opcode in the low 12 bits, LDL 0x983 / STL 0x387
        spills = 0
        if sm >= 70:
            for o in range(0, s[5] - 15, 16):
                w, = struct.unpack_from("<Q", b, s[4] + o)
                if (w & 0xFFF) in (0x983, 0x387):
                    spills += 1
        else:
            for o in range(0, s[5] - 7, 8):
                if (o // 8) % 4 == 0:
                    continue
                w, = struct.unpack_from("<Q", b, s[4] + o)
                if ((w >> 51) << 3) in (0xef40, 0xef50):
                    spills += 1
        out[k] = dict(regs=regs, smem=smem, local=local, code=s[5], spills=spills)
    return out


def occupancy(regs, smem, threads):
    warps = (threads + 31) // 32
    rw = ((max(regs, 1) * 32 + 255) // 256) * 256          # registers per warp, 256-register granularity
    by_regs = REGS_SM // (rw * warps) if rw * warps else CTAS_SM
    by_smem = SMEM_SM // ((smem + 255) // 256 * 256) if smem else CTAS_SM
    by_thr = THREADS_SM // threads
    ctas = max(0, min(by_regs, by_smem, by_thr, CTAS_SM))
    lim = "regs" if ctas == by_regs else "smem" if ctas == by_smem else "threads" if ctas == by_thr else "ctas"
    return ctas, ctas * warps / WARPS_SM, lim


CLASSES = [("IDP4A", r"^IDP"), ("FFMA", r"^FFMA"), ("FADD", r"^FADD"), ("FMUL", r"^FMUL"), ("I2F/F2I", r"^(I2F|F2I)"),
           ("LDS", r"^LDS"), ("STS", r"^STS"), ("LDG/LD", r"^(LDG|LD\b|LDC)"), ("STG", r"^(STG|ST\b|RED|ATOM)"),
           ("LOP/SHF/PRMT/BFE", r"^(LOP|SHF|SHL|SHR|PRMT|BFE|BFI)"), ("IADD/XMAD/IMAD/ISCADD", r"^(IADD|XMAD|IMAD|ISCADD|LEA)"),
           ("SHFL", r"^SHFL"), ("BAR/SYNC", r"^(BAR|SYNC|MEMBAR|DEPBAR)"), ("branch/other", r".")]


def sass_mix(path):
    """per kernel: counts of instruction classes (static, i.e. as written, not dynamic counts)"""
    mix, cur = {}, None
    for ln in open(path, errors="replace"):
        m = re.search(r"Function : (\w+)", ln) or re.match(r"\s*\.text\.(\w+):", ln)
        if m:
            cur = m.group(1); mix[cur] = {}
            continue
        m = re.search(r"/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)(\.[A-Z0-9_.]+)?", ln)
        if not m or cur is None:
            continue
        op = m.group(1)
        if op in ("NOP",):
            continue
        for cls, rx in CLASSES:
            if re.match(rx, op):
                mix[cur][cls] = mix[cur].get(cls, 0) + 1
                break
    return mix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cubin")
    ap.add_argument("--only", default=r"^k_(q2g|q2c3_(set|add|arg)|q2c4_set|q2_r4|prep|delta|cdelta|attn|qk_rope|conv)")
    ap.add_argument("--sass", default="")
    a = ap.parse_args()
    ks = cubin_kernels(a.cubin)
    print(f"{'kernel':24s} {'thr':>5s} {'regs':>5s} {'smem B':>7s} {'local B':>7s} {'CTAs/SM':>7s} {'occupancy':>9s} limit  spills")
    for k in sorted(ks):
        if not re.search(a.only, k):
            continue
        v = ks[k]
        thr = next((t for p, t in sorted(BLOCK.items(), key=lambda x: -len(x[0])) if k.startswith(p)), 256)
        c, occ, lim = occupancy(v["regs"], v["smem"], thr)
        print(f"{k:24s} {thr:5d} {v['regs']:5d} {v['smem']:7d} {v['local']:7d} {c:7d} {occ * 100:8.0f}% {lim}"
              + (f"  {v['spills']} LDL/STL" if v["spills"] else "") + ("  STACK" if v["local"] else ""))
    if a.sass:
        mix = sass_mix(a.sass)
        cols = [c for c, _ in CLASSES]
        print("\nstatic SASS instruction mix (instructions in the kernel body, not executed counts):")
        print(f"{'kernel':24s} " + " ".join(f"{c[:9]:>9s}" for c in cols) + f" {'IDP4A %':>8s}")
        for k in sorted(mix):
            if not re.search(a.only, k):
                continue
            m = mix[k]; tot = sum(m.values()) or 1
            print(f"{k:24s} " + " ".join(f"{m.get(c, 0):9d}" for c in cols) + f" {100 * m.get('IDP4A', 0) / tot:7.1f}%")


if __name__ == "__main__":
    main()
