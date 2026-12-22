import unittest

import numpy as np

from kbo_scorebook.core.labels import BASES, BY, CENTER, HOW, RESULT
from kbo_scorebook.predict import rules


def dist(names, **p):
    v = np.full(len(names), 1e-3)
    for k, x in p.items():
        v[names.index(k)] = x
    return v / v.sum()


class Order(unittest.TestCase):
    def sheet(self, columns):
        """columns: 열마다 {타순: center 확률}"""
        c, r = [], []
        for col in columns:
            for s in range(1, 10):
                on = s in col
                c.append(dist(CENTER, **(col[s] if on else {"none": 1})))
                r.append(dist(RESULT, **({"out": 1} if on else {"empty": 1})))
        return rules.batting_order({"center": np.array(c), "result": np.array(r)}, (len(columns), 9))

    def test_outs_are_used_once(self):
        got = self.sheet([{1: {"I": .9}, 2: {"III": .6, "II": .4}, 3: {"III": .9}}])
        self.assertEqual([CENTER[got[0][1][s]] for s in range(3)], ["I", "II", "III"])

    def test_phantom_and_missing_cells(self):
        # 1열은 3번에서 끝났는데 5번이 헛것으로 보이고, 2열은 4번부터 시작한다
        got = self.sheet([{1: {"I": 1}, 2: {"II": 1}, 3: {"III": 1}, 5: {"left": .6, "end": .4}},
                          {4: {"I": 1}, 5: {"II": 1}, 6: {"III": 1}}])
        self.assertEqual([sorted(g[1]) for g in got], [[0, 1, 2], [3, 4, 5]])

    def test_later_batters_continue_in_next_column(self):
        full = (0.0, {}, [2, 3, 4, 5, 6, 7, 8, 0, 1])
        chosen = (full, (0.0, {}, [2, 3]))
        self.assertEqual(rules.later_batters(chosen, 0, 1), [3, 4])
        self.assertEqual(rules.later_batters(chosen, 1, 2), [4])


class Moves(unittest.TestCase):
    def probs(self, **how):
        p = {}
        for b in BASES:
            p[b] = dist(HOW, **how[b])[None]
            p[b + "_by"] = np.full((1, len(BY)), .1)
        return p

    def test_driver_bats_later_and_in_order(self):
        p = self.probs(second={"advance": 1}, third={"advance": 1}, home={"rbi": 1})
        p["second_by"][0, 5], p["home_by"][0, [2, 6]] = .9, [.9, .5]
        got = rules.moves(p, 0, CENTER.index("earned"), [4, 5, 6])
        self.assertEqual((got[0], got[2]), (("advance", 5), ("rbi", 6)))

    def test_arrow_home_prefers_rbi(self):
        p = self.probs(second={"advance": 1}, third={"advance": .5, "rbi": .3}, home={"arrow": 1})
        self.assertEqual(rules.moves(p, 0, CENTER.index("earned"), [2, 3])[1][0], "rbi")

    def test_no_run_without_scoring_mark(self):
        p = self.probs(second={"none": 1}, third={"none": 1}, home={"rbi": .9, "none": .1})
        self.assertEqual(rules.moves(p, 0, CENTER.index("left"), [2])[2][0], "none")


if __name__ == "__main__":
    unittest.main()
