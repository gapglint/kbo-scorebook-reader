import unittest

from kbo_scorebook.core.grid import inning_columns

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


if __name__ == "__main__":
    unittest.main()
