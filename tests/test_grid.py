import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from kbo_scorebook.core.grid import detect, inning_columns

# 2026년에 많이 쓰는 KBO 갑·을 용지(폭 3508px)의 세로선 위치
STARTS = [658 + round(139.7 * i) for i in range(15)]
NAMES, STATS = [135, 178, 220, 262, 330, 607], [2753, 2832, 2887, 2924, 2960, 2998, 3034]


class Columns(unittest.TestCase):
    def check(self, xs):
        cols = inning_columns(sorted(xs))
        self.assertEqual(len(cols), 15)
        for (a, _), s in zip(cols, STARTS):
            self.assertLess(abs(a - s), 6)

    def test_all_lines(self):
        self.check(NAMES + STARTS + [s + 25 for s in STARTS] + STATS)

    def test_thin_lines_missing_at_both_ends(self):
        self.check(NAMES + STARTS + [s + 25 for s in STARTS[5:11]] + STATS)

    def test_borders_broken_by_handwriting(self):
        starts = [s for i, s in enumerate(STARTS) if i not in (1, 2)]
        self.check(NAMES + starts + [s + 25 for i, s in enumerate(STARTS) if i in (1, 2, 5, 6, 7, 8)] + STATS)


def form(header, row, strip, cols=15, gaps=()):
    """번호 행 높이, 타순 행 높이, 볼카운트란 비율이 다른 빈 용지. gaps: 글씨에 끊긴 것처럼 지울 가로선"""
    img = np.full((2000, 3000, 3), 250, np.uint8)
    x, y, w = 450, 220, 125
    end, top, bottom = x + w * cols, y + header, y + header + 9 * row

    def line(a, b, t=2):
        cv2.line(img, a, b, (90, 60, 40), t)
    for k in range(cols + 1):
        line((x + w * k, y), (x + w * k, bottom + 250))
        if k < cols:
            line((x + round(w * (k + strip)), top), (x + round(w * (k + strip)), bottom))
    for v in (y, *(top + row * k for k in range(10)), bottom + 170, bottom + 250):
        line((60, v), (2940, v))
    for x0 in (60, 110, 170, 390, 2940, *range(end + 40, 2940, 45)):
        line((x0, y), (x0, bottom + 250))
    for k in gaps:
        for c in range(0, cols, 2):
            img[top + row * k - 6:top + row * k + 7, x + w * c + 10:x + w * c + 100] = 250
    return img, x, top


class Forms(unittest.TestCase):
    def check(self, **kw):
        img, x, top = form(**kw)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.png"
            cv2.imwrite(str(p), img)
            g = detect(p)
        self.assertEqual((len(g.cols), len(g.rows)), (kw.get("cols", 15), 9))
        self.assertLess(abs(g.cols[0][0] - x), 6)
        self.assertLess(abs(g.rows[0][0] - top), 6)
        self.assertLess(abs(g.strip - kw["strip"]), .03)

    def test_header_same_height(self):
        self.check(header=110, row=110, strip=.18)

    def test_header_taller_or_shorter(self):  # 1번 타순을 번호 행으로 착각하면 안 된다
        self.check(header=130, row=100, strip=.17)
        self.check(header=90, row=78, strip=.15)

    def test_narrow_strip_and_twelve_innings(self):
        self.check(header=125, row=100, strip=.09)
        self.check(header=118, row=118, strip=.16, cols=12)

    def test_rows_broken_by_handwriting(self):
        self.check(header=125, row=100, strip=.17, gaps=(3, 4))


if __name__ == "__main__":
    unittest.main()
