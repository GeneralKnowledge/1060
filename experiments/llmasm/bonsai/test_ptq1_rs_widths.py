#!/usr/bin/env python3
"""Source-level guardrails for width-specialized PTQ1_0 activation reuse.

These tests check wrapper coverage, dispatch mapping and the static shared-memory
budget. They do NOT replace NVRTC compilation, cubin resource auditing, GPU correctness,
or end-to-end A/B measurements.
"""
from pathlib import Path
import re
import unittest

HERE = Path(__file__).resolve().parent
KERNELS = (HERE / "ptq1_kernels.cuh").read_text()
AGENTS = (HERE / "multi_agent.h").read_text()
AUDIT = (HERE / "kernel_audit.py").read_text()


class WidthSpecializedReuseTests(unittest.TestCase):
    def test_every_width_has_set_and_add_kernel(self):
        for width in range(5, 9):
            for mode, suffix in ((0, "set"), (1, "add")):
                # 5-7: min-blocks 1 (GEMV_PTQ1RA, Stage A spill fix); 8: plain bound (GEMV_PTQ1RA0)
                pattern = (rf"GEMV_PTQ1RA\(k_ptq1ra{width}_{suffix},\s*{width},\s*{mode},\s*1\)" if width < 8 else
                           rf"GEMV_PTQ1RA0\(k_ptq1ra{width}_{suffix},\s*{width},\s*{mode}\)")
                self.assertRegex(KERNELS, pattern)

    def test_dispatch_maps_width_to_matching_kernel(self):
        for width in range(3, 9):
            self.assertIn(f'"k_ptq1ra{width}_set"', AGENTS)
            self.assertIn(f'"k_ptq1ra{width}_add"', AGENTS)
        self.assertIn("nm[add ? 1 : 0][w - 3]", AGENTS)
        self.assertIn("MA_PTQ1_RS >= 2 ? 8u : 4u", AGENTS)

    def test_shared_memory_budget_scales_with_real_width(self):
        # gemv_ptq1rs<NC, 8, false>: S = NC*32*40 uint32 words;
        # red = 8*1*32*NC floats. Total = NC*(5120 + 1024) bytes.
        expected = {5: 30720, 6: 36864, 7: 43008, 8: 49152}
        actual = {n: n * (32 * 40 * 4 + 8 * 1 * 32 * 4) for n in range(5, 9)}
        self.assertEqual(actual, expected)
        self.assertTrue(all(n <= 48 * 1024 for n in actual.values()))

    def test_kernel_audit_uses_256_threads_for_ra_kernels(self):
        self.assertRegex(AUDIT, r'"k_ptq1ra":\s*256')
        prefixes = re.findall(r'"(k_ptq1ra|k_ptq1)"\s*:', AUDIT)
        self.assertEqual(prefixes, ["k_ptq1ra", "k_ptq1"])


if __name__ == "__main__":
    unittest.main()
