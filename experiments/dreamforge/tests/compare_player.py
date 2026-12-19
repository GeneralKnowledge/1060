"""Compare the browser player's frame at each phase end with the Python replay keyframes (same operations)."""
import glob
import json
import os
import sys

import cv2
import numpy as np


def ssim(a, b):
    """Gaussian-window SSIM on grey images (Wang et al. 2004 constants)."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = g(a), g(b)
    va, vb, cab = g(a * a) - ma * ma, g(b * b) - mb * mb, g(a * b) - ma * mb
    return float((((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))).mean())

out = sys.argv[1]
res = {}
for f in sorted(glob.glob(os.path.join(out, "player_check", "phase*.png"))):
    py = cv2.imread(os.path.join(out, "keyframes", os.path.basename(f)))
    js = cv2.imread(f)
    d = np.abs(py.astype(int) - js.astype(int))
    res[os.path.basename(f)] = {"mean_abs": round(float(d.mean()), 2), "p99": int(np.percentile(d, 99)),
                                "ssim": round(float(ssim(cv2.cvtColor(py, cv2.COLOR_BGR2GRAY), cv2.cvtColor(js, cv2.COLOR_BGR2GRAY))), 4)}
print(json.dumps(res, indent=1))
