import tempfile
import unittest
from pathlib import Path

from kbo_scorebook.work import queue, trust, truth
from kbo_scorebook.work.desk import Desk
from tests.test_trust import cell, folder


def write(path, rows):
    Path(path).write_text("경기,칸,투구\n" + "\n".join(",".join(r) for r in rows), encoding="utf-8-sig")
    return truth.load(path)


class TruthTest(unittest.TestCase):
    def test_compares_only_what_the_truth_has(self):
        with tempfile.TemporaryDirectory() as t:
            k = write(Path(t) / "a.csv", [("가", "1-1", "S/W B H"), ("가", "1-2", "none")])
        self.assertEqual(k["없음"], ["C", "P"])
        right = truth.find(k, "가", "1-1")
        self.assertTrue(truth.same("C W B- P1 H", right, k))
        self.assertFalse(truth.same("F B H", right, k))
        self.assertTrue(truth.same("", truth.find(k, "가", "1-2"), k))
        self.assertIsNone(truth.find(k, "가", "1-3"))
        self.assertTrue(truth.fair(cell("가", "1-1", "S B H"), k))
        self.assertFalse(truth.fair(cell("가", "1-1", "C S W H"), k))   # 교체가 있는지는 이 정답으로 알 수 없다
        self.assertFalse(truth.fair(cell("가", "1-1", "W B H", "S B H"), k))  # 정답이 S/W면 둘 다 맞아 누가 맞는지 모른다

    def test_bad_symbol_stops(self):
        with tempfile.TemporaryDirectory() as t, self.assertRaises(SystemExit):
            write(Path(t) / "a.csv", [("가", "1-1", "S Q")])

    def test_proves_a_rule_without_people(self):
        with tempfile.TemporaryDirectory() as t:
            root = folder(Path(t) / "정답면")
            other = folder(Path(t) / "실제", games=3)
            self.assertEqual(sum(Desk(other).waiting().values()), 15)
            known = write(Path(t) / "정답.csv", [(f"경기{i:02d}", f"1-{r}", "S B H") for i in range(40) for r in range(1, 6)])
            queue.save(root / "확인" / "정답.json", known)
            desk = Desk(root)
            games = desk.games()
            self.assertEqual(set(desk.proven().values()), {"ai"})
            text = truth.report(desk, games, known)
            self.assertIn("규칙으로 확정: 200칸 가운데 0칸 틀림", text)
            self.assertNotIn("경기0", text)
            self.assertEqual(Desk(other).waiting(), {})  # 옆 폴더의 같은 종류도 정해진다

    def test_change_has_its_own_kind(self):
        self.assertIn("투수 교체가 다름", trust.sort(cell("가", "1-1", "C S B H")))
        self.assertIn("맞는 쪽이 AI", trust.sort(cell("가", "1-1", "S H") | {"tally": "ai"}))

    def test_reads_which_cells_a_person_checked(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "정답.csv"
            p.write_text("경기,칸,투구,확인\n가,1-1,B H,1\n가,1-2,S H,\n나,1-1,H,0\n", encoding="utf-8")
            self.assertEqual(truth.load(p)["사람"], {"가": ["1-1"]})

    def test_second_answer_alone_settles_nothing(self):
        again = cell("가", "1-1", "S W H") | {"first": "S B H"}
        self.assertEqual(queue.settled(again), (None, None))
        self.assertIn("다시 물었을 때만", trust.sort(again))
        self.assertTrue(trust.sort(cell("가", "1-1", "S B H") | {"first": "S B H"}).startswith("두 번 물어 같은 답"))
