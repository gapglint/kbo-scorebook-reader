import tempfile
import unittest
from pathlib import Path

from kbo_scorebook.work import compare, queue


def sheet():
    """1회 삼진 셋. 3번 타자 앞에서 투수가 바뀐다."""
    cell = lambda c: {"pa": True, "result": "strikeout", "center": c, "second": None, "third": None, "home": None, "unsure": []}
    return {"image": "가.jpg", "columns": {"1": {"cells": {"r1": cell("I"), "r2": {**cell("II"), "unsure": ["result"]}, "r3": cell("III")}}},
            "pitches": {"1-1": "S S W", "1-2": "S F W ?", "1-3": "C S B W W"}, "pitchers": []}


REF = {"투수": {1: {"투구수": 6, "타자": 2, "볼": 0, "피안타": 0, "4구": 0, "탈삼진": 2}, 2: {"투구수": 4, "타자": 1, "볼": 1}}, "이닝": {1: {"득점": 0}}}


class CompareTest(unittest.TestCase):
    def test_equal_totals_settle_results_but_never_pitches(self):
        d, by = sheet(), lambda items: {q["field"]: queue.settled(q)[1] for q in items}
        items = queue.make("가", d)
        self.assertEqual(compare.check(d, items, REF), [])
        self.assertEqual(by(items), {"strip": None, "result": "기존 기록과 일치"})
        next(q for q in items if q["field"] == "result")["ai"] = "out"  # AI가 다르게 읽었으면 사람이 본다
        compare.check(d, items, REF)
        self.assertEqual(by(items), {"strip": None, "result": None})

    def test_mismatch_asks_that_pitchers_cells_again(self):
        d, ref = sheet(), {**REF, "투수": {**REF["투수"], 2: {"투구수": 5}}}
        items = queue.make("가", d)
        self.assertEqual(compare.check(d, items, ref, more=True), [("2번째 투수 투구수", 4, 5)])
        self.assertEqual([q["key"] for q in items if q.get("again")], ["1-3"])
        compare.check(d, items, ref, more=True)
        self.assertEqual(sum(bool(q.get("again")) for q in items), 1)

    def test_pitch_only_ignores_other_totals(self):
        ref = {**REF, "투수": {1: {**REF["투수"][1], "피안타": 3}, 2: REF["투수"][2]}}
        self.assertTrue(compare.check(sheet(), [], ref))
        self.assertEqual(compare.check({**sheet(), "only": "투구"}, [], ref), [])

    def test_files(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "대조").mkdir()
            f = Path(t) / "대조" / "투수.csv"
            f.write_text("경기,순번,이름,투구수\n가,1,홍길동,88\n가,2,,\n", encoding="utf-8-sig")
            self.assertEqual(compare.load(t)["가"]["투수"], {1: {"이름": "홍길동", "투구수": 88}, 2: {}})
            f.write_text("경기,순번,투구수\n가,1,88\n가,1,20\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                compare.load(t)
