"""Reader for llama-moestat output (see moestat.cpp)."""
import numpy as np

def read(path):
    b = open(path, 'rb').read(); p = 0
    NL, NE, H, NC = np.frombuffer(b, np.int32, 4, p); p += 16
    L = []
    for _ in range(NL):
        sc = np.frombuffer(b, np.float64, 6, p); p += 48
        d = {'ntok': sc[0], 'lcos': sc[1], 'lrel': sc[2], 'lcnt': sc[3], 'covn': sc[4]}
        for k, n in (('cnt', NE), ('gsum', NE), ('reap', NE), ('fnorm', NE), ('psum', NE), ('co', NE*NE), ('cocos', NE*NE)):
            d[k] = np.frombuffer(b, np.float64, n, p).copy(); p += 8*n
        d['co'] = d['co'].reshape(NE, NE); d['cocos'] = d['cocos'].reshape(NE, NE)
        L.append(d)
    cov = {}
    for _ in range(NC):
        li = int(np.frombuffer(b, np.int32, 1, p)[0]); p += 4
        c = np.frombuffer(b, np.float64, H*H, p).reshape(H, H).copy(); p += 8*H*H
        cov[li] = np.triu(c) + np.triu(c, 1).T
    return L, cov

def merge(paths):
    tot, cov = None, {}
    for pth in paths:
        L, C = read(pth)
        if tot is None: tot, cov = L, C; continue
        for a, b in zip(tot, L):
            for k in a: a[k] = a[k] + b[k]
        for k in C: cov[k] = cov[k] + C[k]
    return tot, cov
