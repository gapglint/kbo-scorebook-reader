import unittest

import cv2
import numpy as np

from kbo_scorebook.core import trace
from kbo_scorebook.core.grid import Grid

RIGHT, TOP, LEFT = (190, 97), (100, 6), (8, 97)


def sheet(cells, diamond=45):
    """4열×9행 가짜 기록지. diamond: 인쇄된 다이아몬드 크기, cells: {(열, 행): [손글씨 선분]}"""
    img = np.full((9 * 200, 4 * 200, 3), 235, np.uint8)
    for c in range(4):
        for r in range(9):
            o = np.array([c * 200, r * 200])
            d = diamond
            pts = np.array([[100, 100 - d], [100 + d, 100], [100, 100 + d], [100 - d, 100]]) + o
            cv2.polylines(img, [pts], True, (90, 90, 90), 2)
            for a, b in cells.get((c, r), []):
                cv2.line(img, tuple(int(v) for v in o + a), tuple(int(v) for v in o + b), (50, 50, 50), 5)
    return Grid(img, [(c * 200, c * 200 + 200) for c in range(4)], (0, 0),
                [(r * 200, r * 200 + 200) for r in range(9)], strip=0.0)


class Lines(unittest.TestCase):
    def test_double_triple_and_blank_with_small_and_large_printed_diamond(self):
        for d in (45, 65):
            m = trace.ink_masks(sheet({(0, 0): [(RIGHT, TOP)], (1, 0): [(RIGHT, TOP), (TOP, LEFT)]}, d))
            a, b = trace.line_scores(m[0, 0])
            self.assertTrue(a >= trace.LINE and b < trace.NO_LINE, (d, a, b))
            self.assertGreaterEqual(min(trace.line_scores(m[1, 0])), trace.LINE)
            self.assertLess(max(trace.line_scores(m[2, 0])), trace.NO_LINE)

    def test_dense_writing_is_not_a_line(self):
        scribble = [((115, y), (190, y)) for y in range(10, 90, 9)]
        m = trace.ink_masks(sheet({(0, 0): scribble}))
        self.assertLess(trace.line_scores(m[0, 0])[0], trace.NO_LINE)


class Refine(unittest.TestCase):
    def run_one(self, result, a, b):
        c = {"pa": True, "result": result, "unsure": []}
        trace.refine(c, a, b)
        return c["result"], c["unsure"]

    def test_refine(self):
        self.assertEqual(self.run_one("single", 1.0, 0.2), ("double", []))
        self.assertEqual(self.run_one("single", 1.0, 1.0), ("triple", []))
        self.assertEqual(self.run_one("double", 0.3, 0.2), ("single", []))
        self.assertEqual(self.run_one("single", 0.7, 0.2), ("single", ["result"]))
        self.assertEqual(self.run_one("home_run", 1.0, 1.0), ("home_run", []))
        self.assertEqual(self.run_one("walk", 1.0, 0.2), ("walk", ["result"]))


if __name__ == "__main__":
    unittest.main()
