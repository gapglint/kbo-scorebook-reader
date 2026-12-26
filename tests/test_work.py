import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from kbo_scorebook.work import ask, crops, learn, queue
from kbo_scorebook.work.desk import Desk


def draft():
    return {"columns": {"3": {"cells": {"r2": {"pa": True, "result": "single", "center": "left", "second": {"how": "steal", "by": 4}, "third": None,
                                              "home": None, "unsure": ["center", "second"]}}}},
            "pitches": {"3-2": "B S ?", "3-3": "H"}, "pitchers": [{"row": 0, "name": "홍길동", "pitches": 85, "unsure": ["name", "pitches"]}]}


class WorkTest(unittest.TestCase):
    def test_only_doubtful_values_are_asked(self):
        self.assertEqual({(q["key"], q["field"]): q["model"] for q in queue.make("가", draft())},
                         {("3-2", "strip"): "B S", ("3-2", "center"): "left", ("3-2", "second"): "steal 4", ("0", "name"): "홍길동",
                          ("0", "pitches"): "85"})

    def test_agreement_settles_and_human_wins(self):
        q = {"model": "B S", "ai": "B S", "human": None}
        self.assertEqual(queue.settled(q)[0], "B S")
        self.assertEqual(queue.settled({**q, "ai": "B W"}), (None, None))
        self.assertEqual(queue.settled({**q, "model": "?", "ai": "?"}), (None, None))
        self.assertEqual(queue.settled({**q, "human": "W"}), ("W", "사람"))
        self.assertEqual(queue.settled({**q, "human": "?"}), (None, None))

    def test_apply_clears_only_settled_marks(self):
        items = queue.make("가", draft())
        for q in items:
            if q["field"] in ("strip", "pitches", "second"):
                q["human"] = {"3-2": "B W-" if q["field"] == "strip" else "none", "0": "88"}[q["key"]]
        d = queue.apply(draft(), items)
        self.assertEqual(d["pitches"]["3-2"], "B W-")
        cell = d["columns"]["3"]["cells"]["r2"]
        self.assertEqual((cell["second"], cell["unsure"]), (None, ["center"]))
        self.assertEqual((d["pitchers"][0]["pitches"], d["pitchers"][0]["unsure"]), (88, ["name"]))

    def test_malformed_answers_are_unknown(self):
        for field, v in (("strip", "B Q"), ("strip", "B S ?"), ("result", "hit"), ("home", "rbi 12"), ("strip", None), ("er", "a")):
            self.assertEqual(queue.clean(field, v), "" if v is None else "?", (field, v))
        self.assertEqual(queue.clean("home", "error 3"), "error")

    def test_answer_lines(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "답.txt").write_text("읽은 결과입니다\n1 B S- H\n#2: ?\n3. left; steal 4\n4\n", encoding="utf-8")
            self.assertEqual(ask.answers(d), {1: "B S- H", 2: "?", 3: "left; steal 4", 4: ""})

    def test_cli_answers_reach_the_right_items(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            items = queue.make("가", draft())
            asked = {1: ["가|투구|3-2|strip"], 2: ["가|타석|3-2|center", "가|타석|3-2|second"], 3: ["가|기록표|0|pitches"]}
            queue.save(d / "묶음001.목록.json", {"kind": "투구", "asked": asked})
            fake = d / "가짜.py"
            fake.write_text("import sys\nsys.stdin.buffer.read()\nsys.stdout.buffer.write('1 B S\\n2 earned; steal 4\\n3 85; 2\\n'.encode())", encoding="utf-8")
            waiting = ask.build(d, {"가": (None, items)}, kinds=())
            self.assertEqual(waiting, [(d / "묶음001.png", "투구", [1, 2, 3])])
            self.assertEqual(ask.run(waiting, f'"{Path(sys.executable).as_posix()}" "{fake.as_posix()}"'), [])
            ask.collect(d, {"가": (None, items)})
            self.assertEqual({q["id"]: q["ai"] for q in items if q["field"] != "name"},
                             {"가|투구|3-2|strip": "B S", "가|타석|3-2|center": "earned", "가|타석|3-2|second": "steal 4", "가|기록표|0|pitches": "?"})
            self.assertEqual(ask.build(d, {"가": (None, items)}, kinds=()), [])

    def test_crew_gives_up_after_repeated_failures(self):
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / "실패.py"
            fake.write_text("import sys\nsys.stdin.buffer.read()\nsys.exit(1)\n", encoding="utf-8")
            waiting = [(Path(d) / f"묶음{n:03d}.png", "투구", [n]) for n in range(1, 9)]
            errors = ask.run(waiting + waiting, f'"{Path(sys.executable).as_posix()}" "{fake.as_posix()}"', at_once=1)
            self.assertEqual(len(errors), ask.Crew.GIVE_UP + 1)
            self.assertIn("3묶음은 묻지 않았습니다", errors[-1])
            self.assertEqual(ask.answers(d), {})

    def test_choices_survive_a_reading_run(self):
        with tempfile.TemporaryDirectory() as d:
            desk = Desk(d)
            (desk.inbox / "가.jpg").write_bytes(b"")
            self.assertEqual((desk.waiting(), desk.games()), ({}, {}))  # 아직 읽지 않은 사진
            items = queue.make("가", draft())
            queue.save(desk.check / "가" / "항목.json", items)
            self.assertEqual(desk.waiting(), {"가": 5})
            desk.choose("가", "가|투구|3-2|strip", "B W")
            desk.choose("가", "가|기록표|0|name", "?")
            queue.save(desk.check / "가" / "항목.json", items)  # 고른 뒤에 읽는 쪽이 예전 값으로 다시 써도
            self.assertEqual({q["id"]: q["human"] for q in desk.items("가") if q["human"]}, {"가|투구|3-2|strip": "B W", "가|기록표|0|name": "?"})
            self.assertEqual(desk.waiting(), {"가": 3})

    def test_names_are_not_sent_unless_asked(self):
        with tempfile.TemporaryDirectory() as d:
            items = [q for q in queue.make("가", draft()) if q["field"] == "name"]
            self.assertEqual(ask.build(d, {"가": ("없는사진.jpg", items)}), [])

    def test_sheet_keeps_every_tile(self):
        s = crops.sheet([(f"#{n}", np.zeros((50, 30 + n, 3), np.uint8)) for n in range(1, 6)], 4)
        self.assertEqual(s.shape, (2 * 82, 4 * 47, 3))

    def test_score_sheets_never_move_to_training(self):
        names = [f"경기{i:02d}" for i in range(5)]
        train, test = learn.split(names, [])
        self.assertEqual((len(train), len(test)), (4, 1))
        more = sorted(names + [f"경기{i:02d}" for i in range(20, 31)])
        train2, test2 = learn.split(more, test)
        self.assertEqual((len(test2), set(train2) & set(test2), set(train2) | set(test2)), (4, set(), set(more)))
        self.assertLessEqual(set(test), set(test2))

    def test_new_model_must_be_better(self):
        old = Counter({"pitch": 90, "pitch/": 100, "number": 80, "number/": 90, "strip hidden": 1})
        self.assertTrue(learn.better(old, old + Counter({"pitch": 2})))
        self.assertFalse(learn.better(old, old))
        self.assertFalse(learn.better(old, old + Counter({"number": 9, "pitch": 1, "strip hidden": 1})))
        worse = old + Counter({"number": 9})
        worse["pitch"] -= 1
        self.assertFalse(learn.better(old, worse))


if __name__ == "__main__":
    unittest.main()
