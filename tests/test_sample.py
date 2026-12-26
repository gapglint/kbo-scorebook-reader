import tempfile
import unittest
from pathlib import Path

from kbo_scorebook.core import labels
from kbo_scorebook.work import queue, sample
from kbo_scorebook.work.desk import Desk


def folder(root):
    root = Path(root)
    Desk(root)
    for g in ("가", "나"):
        (root / "넣기" / f"{g}.jpg").write_bytes(b"")
        pitches = {f"1-{i}": "S B H" for i in range(1, 9)} | {"2-1": "F W ?", "2-2": "B H ?"}
        d = {"version": labels.VERSION, "image": f"{g}.jpg", "reviewed": False, "columns": {}, "pitches": pitches, "pitchers": []}
        items = queue.make(g, d)
        items[0]["ai"] = "F W"  # 2-1은 AI와 일치, 2-2는 아직 모름
        queue.save(root / "확인" / g / "초벌.json", d)
        queue.save(root / "확인" / g / "항목.json", items)
    return root


class SampleTest(unittest.TestCase):
    def test_draws_only_cells_nobody_looked_at_and_keeps_them(self):
        with tempfile.TemporaryDirectory() as t:
            s = sample.Sample(folder(t))
            self.assertEqual(s.draw(5, 1), 5)
            first = [q["id"] for q in s.rows]
            again = sample.Sample(t)
            self.assertEqual(again.draw(100, 2), 18)
            self.assertEqual([q["id"] for q in again.rows][:5], first)
            self.assertEqual({q["how"] for q in again.rows if q["key"] == "2-1"}, {sample.AGREED})
            self.assertFalse([q for q in again.rows if q["key"] == "2-2"])

    def test_corrections_reach_the_results(self):
        with tempfile.TemporaryDirectory() as t:
            s = sample.Sample(folder(t))
            s.draw(100)
            s.choose("가", "가|투구|1-1|strip", "W B H")
            s.choose("가", "가|투구|2-1|strip", "F S")
            s.choose("나", "나|투구|1-1|strip", "S B H")
            plain = Desk(t)
            d = queue.apply(labels.load_sheet(Path(t) / "확인" / "가" / "초벌.json"), plain.items("가"))
            self.assertEqual((d["pitches"]["1-1"], d["pitches"]["2-1"], d["pitches"]["1-2"]), ("W B H", "F S", "S B H"))
            self.assertEqual(len(plain.items("나")), 2)
            text = sample.report(s.rows)
            self.assertIn("확인 표시 없음: 2칸 가운데 1칸 틀림", text)
            self.assertIn("S → W 1번", text)
            self.assertNotIn("가|", text)

    def test_differences(self):
        self.assertEqual(sample.differences("S B H", "S B B H"), [("없음", "B")])
        self.assertEqual(sample.differences("S B- H", "S B H"), [("B-", "B")])
        low, high = sample.interval(0, 200)
        self.assertEqual(low, 0)
        self.assertAlmostEqual(high, .0188, places=3)
