#!/usr/bin/env python3
"""measure.py CMD... -> prints 'WALL_S<TAB>PEAK_RSS_MIB' (peak RSS of the largest descendant)."""
import resource
import subprocess
import sys
import time

t = time.time()
subprocess.run(sys.argv[1:], check=False)
print(f"{time.time() - t:.2f}\t{resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024:.0f}")
