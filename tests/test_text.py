import unittest

import numpy as np

from kbo_scorebook.core import text as T
from kbo_scorebook.core.grid import paper
from kbo_scorebook.predict import names, pitcher_table, text


def picture(s, sure=.97, doubts=()):
    """글자열을 또렷하게 읽은 모델 출력. doubts: (몇 번째 글자, 헷갈리는 번호, 그 확률)"""
    p = np.full((48, len(T.VOCAB)), 1e-6)
    p[:, 0] = 1
    for i, c in enumerate(T.encode(s)):
        p[4 * i + 2] = 1e-6
        p[4 * i + 2, c] = sure
        for j, d, v in doubts:
            if i == j:
                p[4 * i + 2, d], p[4 * i + 2, c] = v, 1 - v
    return np.log(p / p.sum(1, keepdims=True))


class TextTest(unittest.TestCase):
    def test_syllables_survive_the_round_trip(self):
        for s in ("홍길동", "가나다", "뷰캐넌", "값읽닭"):
            self.assertEqual(text.name(picture(s))[0], s)
        self.assertIsNone(T.encode("金"))

    def test_common_names_win_over_odd_syllables(self):
        p = picture("김민준", doubts=[(5, T.CODE["중ㅠ"], .7)])
        self.assertEqual(text.name(p)[0], "김민준")

    def test_roster_settles_a_doubtful_name(self):
        p = picture("홍길동", doubts=[(6, T.CODE["초ㅈ"], .8)])
        self.assertEqual(text.name(p)[0], "홍길종")
        self.assertEqual(text.name(p, ("김철수", "홍길동"))[0], "홍길동")

    def test_name_outside_the_roster_is_not_forced(self):
        self.assertEqual(text.name(picture("홍길동"), ("김철수",))[0], "홍길동")

    def test_numbers(self):
        self.assertEqual([text.number(picture(s))[0] for s in ("85", "7", ".", "100", "11")], ["85", "7", ".", "100", "11"])


class NameTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = names.NameModel()

    def picture(self, *readings):
        """이름마다의 확률로 읽은 모델 출력"""
        p = np.full((3 * 4 + 2, len(self.model.char) + 2000), 1e-7)
        p[:, 0] = 1
        for i in range(3):
            p[4 * i + 2, 0] = 1e-7
            for s, v in readings:
                p[4 * i + 2, self.model.code[s[i]]] = v
        return [np.log(p)]

    def test_roster_settles_but_does_not_force(self):
        q = self.picture(("홍길동", .3), ("홍길종", .6))
        self.assertEqual(self.model.name(q)[0], "홍길종")
        self.assertEqual(self.model.name(q, ("홍길동",))[0], "홍길동")
        name, sure, _ = self.model.name(self.picture(("홍길동", .99)), ("김철수",))
        self.assertEqual(name, "홍길동")
        self.assertLess(sure, pitcher_table.SURE)  # 명단에 없으면 사람이 본다

    def test_paper_brightness_equals_percentile(self):
        r = np.random.default_rng(0)
        for n in (7, 100, 40000):
            a = r.integers(0, 256, n).astype(np.uint8)
            self.assertAlmostEqual(paper(a), np.percentile(a, 80), places=6)


class TableTest(unittest.TestCase):
    def test_totals_settle_a_doubtful_digit(self):
        near = lambda a, b: [(a, np.log(.6)), (b, np.log(.4))]
        one = lambda a: [(a, np.log(.99))]
        cand = {"batters": one(22), "ab": near(17, 12), "sh": one(0), "sf": one(0), "bb": one(8), "hbp": one(2)}
        value, ok = pitcher_table._settle(cand)
        self.assertEqual((value["ab"], ok), (12, True))
        cand["bb"] = one(4)
        self.assertFalse(pitcher_table._settle(cand)[1])

    def test_impossible_values_are_passed_over(self):
        one = lambda a: [(a, np.log(.99))]
        two = lambda a, b: [(a, np.log(.6)), (b, np.log(.4))]
        cand = {"batters": two(4, 8), "ab": two(3, 7), "sh": one(0), "sf": one(0), "bb": one(1), "hbp": one(0), "hits": one(4),
                "r": two(9, 4), "er": one(3), "pitches": two(3, 27)}
        value, ok = pitcher_table._settle(cand)
        self.assertEqual([value[k] for k in ("batters", "ab", "hits", "r", "er", "pitches")], [8, 7, 4, 4, 3, 27])

    def test_counted_pitches_choose_between_doubtful_readings(self):
        row = lambda unsure: [{"pitches": 45, "other_pitches": [(45, -.7), (85, -1.9), (90, -5.5)], "unsure": unsure}]
        for unsure, counted, want in ((["pitches"], 89, 85), ([], 89, 45), (["pitches"], 60, 45)):
            table = row(unsure)
            pitcher_table.choose_pitches(table, [{"pitches": counted}])
            self.assertEqual((table[0]["pitches"], table[0]["unsure"]), (want, unsure))

    def test_check_reports_differences(self):
        table = [{"name": "가나다", "pitches": 85, "batters": 22}]
        self.assertEqual(pitcher_table.check(table, [{"pitches": 85, "batters": 22}]), [])
        self.assertEqual(len(pitcher_table.check(table, [{"pitches": 88, "batters": 22}])), 1)


if __name__ == "__main__":
    unittest.main()
