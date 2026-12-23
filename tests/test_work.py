import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from kbo_scorebook.work import ask, crops, queue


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

    def test_names_are_not_sent_unless_asked(self):
        with tempfile.TemporaryDirectory() as d:
            items = [q for q in queue.make("가", draft()) if q["field"] == "name"]
            self.assertEqual(ask.build(d, {"가": ("없는사진.jpg", items)}), [])

    def test_sheet_keeps_every_tile(self):
        s = crops.sheet([(f"#{n}", np.zeros((50, 30 + n, 3), np.uint8)) for n in range(1, 6)], 4)
        self.assertEqual(s.shape, (2 * 82, 4 * 47, 3))


if __name__ == "__main__":
    unittest.main()
