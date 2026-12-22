import copy
import unittest

from kbo_scorebook.core import game, grid
from tests import truth


class Truth(unittest.TestCase):
    def test_truth_matches_sheet_totals(self):
        for s in "AB":
            r = truth.readings(s)
            pas = game.assemble(r)
            self.assertEqual(game.line_score(pas), truth.LINE[s])
            self.assertEqual(game.check(pas, r, truth.LINE[s]), [])

    def test_bat_around_stays_one_inning(self):
        pas = game.assemble(truth.readings("A"))
        self.assertEqual({p.inning for p in pas if p.column in (3, 4)}, {3})

    def test_check_flags_wrong_out_and_run(self):
        r = copy.deepcopy(truth.readings("A"))
        r[0][1]["cells"]["r2"]["center"] = "II"
        r[1][1]["cells"]["r8"]["center"] = "left"
        issues = " ".join(game.check(game.assemble(r), r, truth.LINE["A"]))
        self.assertIn("1회: 아웃", issues)
        self.assertIn("이닝별 득점", issues)

    def test_sacrifice_is_not_an_at_bat(self):
        self.assertFalse(game.PA(1, 1, "sac_fly").at_bat)
        self.assertFalse(game.PA(1, 1, "sac_bunt").at_bat)
        self.assertTrue(game.PA(1, 1, "error").at_bat)


class Lattice(unittest.TestCase):
    def test_columns_and_rows_at_any_scale(self):
        for k in (0.5, 1, 1.7):
            xs = [10, 400] + [int((1000 + 220 * i + d) * k) for i in range(14) for d in (0, 48)] + [int(4080 * k)]
            self.assertEqual(len(grid.inning_columns(sorted(xs))), 14)
            ys = [int((400 + 190 * i) * k) for i in range(11)]
            header, rows = grid.batter_rows([5, int(330 * k)] + ys + [int(2560 * k)])
            self.assertEqual((header[0], len(rows)), (ys[0], 9))


if __name__ == "__main__":
    unittest.main()
