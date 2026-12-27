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

    def test_drops_a_false_change_only_when_every_count_then_matches(self):
        def read(**ref):
            d = {**sheet(), "pitches": {"1-1": "S S W", "1-2": "C S F W ?", "1-3": "C S B W W"}}
            items = queue.make("가", d)
            return compare.drop_changes(d, items, {**REF, **ref}), d["pitches"]["1-2"], d, items
        self.assertEqual(read()[:2], (["1-2"], "S F W ?"))
        self.assertEqual(read(투수={1: {"투구수": 5}, 2: {"투구수": 5}})[0], [])      # 어느 것을 빼도 맞지 않는다
        self.assertEqual(read(투수={1: {"투구수": 6}, 2: {}})[0], [])                 # 투구수를 모르는 투수가 있다
        _, _, d, items = read()
        d["pitches"]["1-2"] = "C S F W"
        next(q for q in items if q["field"] == "strip")["human"] = "C S F W"           # 사람이 고른 교체는 두고
        self.assertEqual(compare.drop_changes(d, items, REF), [])

    def test_counts_settle_where_only_the_change_differs(self):
        def ask(pitches, answers, counts=(6, 4)):
            d = {**sheet(), "pitches": pitches}
            items = [{**queue.item("가", "투구", k, "strip", pitches[k].replace(" ?", "")), "ai": v} for k, v in answers.items()]
            compare.check(d, items, {**REF, "투수": {i: {"투구수": n} for i, n in enumerate(counts, 1)}})
            return [(queue.settled(q)[0], q.get("tally")) for q in items]
        right = {"1-1": "S S W", "1-2": "S F W", "1-3": "C S B W W"}
        self.assertEqual(ask(right, {"1-3": "S B W W"}), [("C S B W W", None)])                      # 모델이 맞다
        self.assertEqual(ask(right, {"1-2": "C S F W"}), [("S F W", None)])
        self.assertEqual(ask({**right, "1-2": "C S F W"}, {"1-2": "S F W"}), [("S F W", None)])       # AI가 맞다
        self.assertEqual(ask({**right, "1-3": "S B W W"}, {"1-3": "C S B W W"}), [("C S B W W", None)])
        self.assertEqual(ask(right, {"1-3": "S B W W"}, (6, 5)), [(None, None)])                      # 기록과 맞지 않으면 사람이 본다
        self.assertEqual(ask(right, {"1-3": "S F W W"}), [(None, None)])                              # 기호도 다르면 사람이 본다

    def test_counts_only_note_who_fits_when_the_numbers_differ(self):
        d = {**sheet(), "pitches": {"1-1": "S S W", "1-2": "S F F W", "1-3": "C S B W W"}}
        q = {**queue.item("가", "투구", "1-2", "strip", "S F F W"), "ai": "S F W"}
        compare.check(d, [q], REF)
        self.assertEqual((q["tally"], queue.settled(q)), ("ai", (None, None)))
        compare.check(d, [q], {**REF, "투수": {1: {"투구수": 7}, 2: {"투구수": 4}}})
        self.assertEqual(q["tally"], "model")

    def test_files(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "대조").mkdir()
            f = Path(t) / "대조" / "투수.csv"
            f.write_text("경기,순번,이름,투구수\n가,1,홍길동,88\n가,2,,\n", encoding="utf-8-sig")
            self.assertEqual(compare.load(t)["가"]["투수"], {1: {"이름": "홍길동", "투구수": 88}, 2: {}})
            f.write_text("경기,순번,투구수\n가,1,88\n가,1,20\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                compare.load(t)
