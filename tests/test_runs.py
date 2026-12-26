import math
import unittest

import cv2
import numpy as np

from kbo_scorebook.core import grid, runs
from kbo_scorebook.predict import text


class RunsTest(unittest.TestCase):
    """빠르게 바꾼 계산이 원래 계산과 완전히 같은지 본다."""

    def pictures(self):
        rng = np.random.default_rng(0)
        for _ in range(150):
            size = rng.integers(5, 90, 2)
            yield ((rng.random(size) < rng.choice([.03, .8, .97])) * 255).astype(np.uint8), int(rng.integers(1, 20))

    def test_long_lines(self):
        for a, k in self.pictures():
            for got, box in ((runs.tall(a, k), (1, k)), (runs.wide(a, k), (k, 1))):
                want = cv2.morphologyEx(a, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, box))
                self.assertTrue(np.array_equal(got, want))

    def test_pieces(self):
        for a, _ in self.pictures():
            a[:, 10:30] = 0
            n, lab, st, _ = cv2.connectedComponentsWithStats(a)
            want = sorted((*st[i][:4].tolist(), int(st[i][4])) for i in range(1, n))
            self.assertEqual(sorted((*box, int((part == i).sum())) for box, part, i in runs.pieces(a)), want)

    def test_median(self):
        rng = np.random.default_rng(0)
        for n in (1, 6, 9):
            for kind in (np.float32, np.float64):
                a = rng.random((n, 70, 61)).astype(kind)
                self.assertTrue(np.array_equal(grid.median(list(a)), np.median(a, axis=0)))

    def test_adds_logs(self):
        for a, b in ((-1.5, -3.2), (-3.2, -1.5), (-2.0, -2.0), (-math.inf, -4.0), (-math.inf, -math.inf)):
            self.assertAlmostEqual(text._plus(a, b), float(np.logaddexp(a, b)), places=14)


if __name__ == "__main__":
    unittest.main()
