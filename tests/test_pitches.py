import unittest
from types import SimpleNamespace

import numpy as np

from kbo_scorebook.core import pitches as P
from kbo_scorebook.predict import pitches as R


def spots(*items):
    """(종류 확률 dict, 가로선, 넘침, x, y) -> 지도"""
    m = np.zeros((P.CHANNELS, P.HEIGHT // P.STRIDE, P.WIDTH // P.STRIDE), np.float32)
    for kinds, tick, over, x, y in items:
        for k, v in kinds.items():
            m[P.NAMES.index(k), y, x] = v
        m[P.TICK, y, x], m[P.OVER, y, x] = tick, over
    return m


def read(*items, result=None):
    return R.decode(R.peaks(spots(*items)), result)


class PitchTest(unittest.TestCase):
    def test_overflow_is_read_from_the_bottom_up(self):
        for x in (8, 32):  # 왼쪽, 오른쪽
            c = read(*(({k: .9}, 0, 0, 20, 4 + 8 * i) for i, k in enumerate("BBBSS")),
                     ({"F": .9}, 0, 1, x, 40), ({"H": .9}, 0, 1, x, 32), result="out")
            self.assertEqual(R.text(c), "B B B S S F H")
            self.assertEqual((c["count"], c["unsure"]), (7, False))

    def test_running_line_belongs_to_its_pitch(self):
        c = read(({"S": .9}, .95, 0, 20, 5), ({"H": .9}, .02, 0, 20, 14), result="hit")
        self.assertEqual(R.text(c), "S- H")

    def test_count_settles_a_doubtful_symbol(self):
        three = [({"S": .9}, 0, 0, 20, 5), ({"W": .9}, 0, 0, 20, 13)]
        doubt = {"S": .5, "F": .45}
        self.assertEqual(R.text(read(*three, (doubt, 0, 0, 20, 21), ({"H": .9}, 0, 0, 20, 29), result="out")), "S W F H")
        self.assertEqual(R.text(read(*three, (doubt, 0, 0, 20, 21), result="strikeout")), "S W S")

    def test_clear_record_that_breaks_the_rules_is_kept_and_flagged(self):
        c = read(*(({"B": .97}, 0, 0, 20, 5 + 8 * i) for i in range(3)), result="walk")
        self.assertEqual((R.text(c), c["unsure"]), ("B B B", True))

    def test_pickoff_and_intentional_walk_are_not_pitches(self):
        c = read(({"B": .9}, 0, 0, 20, 5), ({"P1": .9}, 0, 0, 20, 12), ({"X": .9}, 0, 0, 20, 20), result="intentional_walk")
        self.assertEqual((R.text(c), c["count"]), ("B P1 X", 1))

    def test_change_in_the_middle_splits_the_count(self):
        c = read(({"B": .9}, 0, 0, 20, 5), ({"B": .9}, 0, 0, 20, 13), ({"C": .9}, 0, 0, 20, 18), ({"H": .9}, 0, 0, 20, 23), result="hit")
        self.assertEqual((R.text(c), c["unsure"]), ("B B C H", False))
        first = read(({"C": .9}, 0, 0, 20, 2), ({"H": .9}, 0, 0, 20, 7), result="out")  # 선발 앞의 표시는 새 투수가 아니다
        rows = [{"inning": 1, "slot": 1, "result": "out", **first}, {"inning": 1, "slot": 2, "result": "hit", **c}]
        self.assertEqual([(t["pitches"], t["batters"]) for t in R.by_pitcher(rows)], [(3, 1), (1, 1)])

    def test_red_wave_on_top_and_left_is_a_change(self):
        def edges(*lines):
            image = np.full((400, 500, 3), 250, np.uint8)
            for y, x in lines:
                image[y, x] = (90, 90, 230)
            return R.red_change(R.red_edges(SimpleNamespace(image=image, cols=[(100, 200), (200, 300)], rows=[(100, 200)]), 1, 0))
        top, left, tail = (slice(98, 101), slice(198, 300)), (slice(98, 190), slice(196, 199)), (slice(98, 101), slice(100, 225))
        self.assertEqual(edges(), (None, False))
        self.assertEqual(edges(top, left), (True, False))
        self.assertEqual(edges(top), (None, False))        # 위쪽 선만으로는 정하지 않는다
        self.assertEqual(edges(tail), (False, False))      # 앞 이닝 칸의 교체선이 넘어온 끝자락
        self.assertEqual(edges(left), (False, False))      # 타자를 바꿀 때 긋는 세로선
        self.assertEqual(edges((slice(98, 101), slice(198, 245)), left), (True, False))  # 짧게 그은 윗선
        self.assertEqual(edges(tail, left), (True, True))
        m = R.add_change(spots(({"H": .9}, 0, 0, 20, 7)), True)
        self.assertEqual(R.text(R.decode(R.peaks(m), "out")), "C H")

    def test_grey_sheet_is_told_from_a_colour_one(self):
        x = np.zeros((3, P.HEIGHT, P.WIDTH), np.uint8)
        x[0, 50:90, 60:63] = 255
        self.assertTrue(R.is_grey([x, x]))
        y = x.copy()
        y[1, 12:120, 58:61] = 200
        self.assertFalse(R.is_grey([x, y]))

    def test_change_in_the_middle_of_a_plate_appearance(self):
        found = R.peaks(spots(({"B": .9}, 0, 0, 20, 7), ({"S": .9}, 0, 0, 20, 15), ({"H": .9}, 0, 0, 20, 24)))
        self.assertEqual(R.text(R.decode(R.add_crossing(found, 19 * P.STRIDE), "out")), "B S C H")
        line = R.peaks(spots(({"B": .9}, 0, 0, 20, 7), ({"P1": .8}, 0, 0, 20, 19), ({"H": .9}, 0, 0, 20, 24)))
        self.assertEqual(R.text(R.decode(R.add_crossing(line, 19 * P.STRIDE), "out")), "B C H")
        rows = [{"pitches": R.decode(R.add_crossing(found, 19 * P.STRIDE), "out")["pitches"], "result": "out", "unsure": False,
                 "inning": 1, "slot": 1}]
        self.assertEqual([t["pitches"] for t in R.by_pitcher(rows)], [2, 1])

    def test_empty_strip(self):
        self.assertEqual(read()["pitches"], [])
        self.assertFalse(read()["unsure"])
        self.assertTrue(read(result="out")["unsure"])  # 타석인데 투구가 없으면 확인


class ChangeTest(unittest.TestCase):
    def test_change_at_the_end_belongs_to_the_next_batter(self):
        from kbo_scorebook.predict import pitches as R

        def read(*texts):
            rows = R._to_next([{"inning": 1, "column": 0, "slot": i, "result": "out", "text": t, **R.from_text(t)} for i, t in enumerate(texts, 1)])
            return [(q["text"], q["unsure"]) for q in rows], [(q["pitches"], q["batters"]) for q in R.by_pitcher(rows)]
        self.assertEqual(read("S B H", "B B H C", "C S H"), ([("S B H", False), ("B B H", False), ("C S H", False)], [(6, 2), (2, 1)]))
        self.assertEqual(read("S H", "B H C", "S H"), ([("S H", False), ("B H", False), ("C S H", True)], [(4, 2), (2, 1)]))
        self.assertEqual(read("S C H", "B H")[1], [(1, 0), (3, 2)])


if __name__ == "__main__":
    unittest.main()
