import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from kbo_scorebook import predict
from kbo_scorebook.core import labels
from kbo_scorebook.work import queue, sample, trust
from kbo_scorebook.work.desk import Desk

# 모델은 S W H로 읽었지만 가운데가 B일 수도 있다고 본 칸
SEEN = [[{"S": .95}, .01, .05], [{"W": .5, "B": .45}, .01, .05], [{"H": .95}, .01, .05]]


def cell(game, key, ai, model="S W H", result="out"):
    return queue.item(game, "투구", key, "strip", model) | {"ai": ai, "seen": SEEN, "result": result}


def folder(root, games=40, each=5):
    """경기마다 AI가 가운데를 B로 읽은 칸이 each개"""
    root = Path(root)
    Desk(root)
    queue.save(root / "확인" / "모델.json", predict.mark())
    for i in range(games):
        g = f"경기{i:02d}"
        (root / "넣기" / f"{g}.jpg").write_bytes(b"")
        keys = [f"1-{r}" for r in range(1, each + 1)]
        queue.save(root / "확인" / g / "초벌.json", {"version": labels.VERSION, "image": f"{g}.jpg", "reviewed": False, "columns": {},
                                                    "pitches": dict.fromkeys(keys, "S W H ?"), "pitchers": []})
        queue.save(root / "확인" / g / "항목.json", [cell(g, k, "S B H") for k in keys])
    return root


def answer(desk, count, value="S B H"):
    ids = [(g, q["id"]) for g, (_, items) in desk.games().items() for q in items if q["human"] is None]
    for g, i in ids[:count]:
        desk.choose(g, i, value)


class TrustTest(unittest.TestCase):
    def test_sorts(self):
        self.assertIsNone(trust.sort(cell("가", "1-1", None)))
        self.assertIsNone(trust.sort(cell("가", "1-1", "S W H")))
        self.assertIn("비슷함", trust.sort(cell("가", "1-1", "S B H")))
        self.assertIn("꽤 덜함", trust.sort(cell("가", "1-1", "S F H")))
        dash = cell("가", "1-1", "S W- H")  # 주루 가로선만 다르면 던진 것은 같다
        self.assertEqual((trust.sort(dash), queue.settled(dash)[0], queue.running(dash)), (None, "S W H", True))
        self.assertIn("H인지 W인지만 다름, 규칙에 모델 맞음 AI 어긋남", trust.sort(cell("가", "1-1", "S W W")))
        self.assertIn("AI가 모름", trust.sort(cell("가", "1-1", "?")))

    def test_settles_the_rest_only_after_enough_answers(self):
        with tempfile.TemporaryDirectory() as t:
            desk = Desk(folder(Path(t) / "하나"))
            answer(desk, 100)
            self.assertEqual(sum(desk.waiting().values()), 100)
            answer(desk, 30)
            self.assertEqual(sum(desk.waiting().values()), 0)
            q = desk.items("경기39")[0]
            self.assertEqual(queue.settled(q), ("S B H", queue.RULE))
            s = sample.Sample(desk.root)
            s.draw(500)
            self.assertEqual({q["how"] for q in s.rows}, {"규칙으로 확정"})
            self.assertEqual({q["model"] for q in s.rows}, {"S B H"})
            self.assertEqual(sum(Desk(desk.root, rules=False).waiting().values()), 70)
            desk.choose("경기39", q["id"], "S W H")  # 사람의 값이 우선한다
            self.assertEqual(queue.settled(desk.items("경기39")[0]), ("S W H", "사람"))
            self.assertEqual(sum(desk.waiting().values()), 69)  # 반대되는 답이 나오면 더 확인될 때까지 다시 묻는다

    def test_stays_off_when_people_disagree_or_games_are_few(self):
        with tempfile.TemporaryDirectory() as t:
            desk = Desk(folder(Path(t) / "하나"))
            answer(desk, 140)
            answer(desk, 10, "S F H")
            self.assertEqual(sum(desk.waiting().values()), 50)
            few = Desk(folder(Path(t) / "다른 곳" / "둘", 10, 20))
            answer(few, 150)
            self.assertEqual(sum(few.waiting().values()), 50)

    def test_learns_from_the_folder_next_door(self):
        with tempfile.TemporaryDirectory() as t:
            first = Desk(folder(Path(t) / "묶음001"))
            answer(first, 200)
            first.games()
            second = folder(Path(t) / "묶음002", 3)
            self.assertEqual(sum(Desk(second).waiting().values()), 0)
            queue.save(second / "확인" / "모델.json", "다른 모델")
            self.assertEqual(sum(Desk(second).waiting().values()), 15)

    def test_counts_the_same_photo_once(self):
        with tempfile.TemporaryDirectory() as t:
            first = Desk(folder(Path(t) / "시험"))
            answer(first, 70)
            first.games()
            shutil.copytree(first.root, Path(t) / "묶음001")
            self.assertEqual(sum(Desk(Path(t) / "묶음001").waiting().values()), 130)
            shutil.copytree(first.root, Path(t) / "묶음002")
            self.assertEqual(sum(Desk(Path(t) / "묶음002").waiting().values()), 130)

    def test_counts_each_ai_apart_and_not_the_practice(self):
        with tempfile.TemporaryDirectory() as t:
            root = folder(Path(t) / "하나")
            for p in (root / "확인").glob("*/항목.json"):
                queue.save(p, [{**q, "by": "codex" if q["key"] == "1-1" else "claude"} for q in queue.load(p)])
            desk = Desk(root)
            for g, (_, items) in desk.games().items():
                for q in items[1:]:
                    desk.choose(g, q["id"], "S B H")
            self.assertEqual(sum(desk.waiting().values()), 40)
            practice = Desk(folder(Path(t) / "연습"))
            answer(practice, 200)
            practice.games()
            self.assertEqual(sum(Desk(folder(Path(t) / "셋", 3)).waiting().values()), 15)

    def test_knows_when_results_are_old(self):
        with tempfile.TemporaryDirectory() as t:
            first = folder(Path(t) / "묶음001", 3)
            self.assertFalse(Desk(first).stale())
            second = Desk(folder(Path(t) / "묶음002"))
            answer(second, 200)
            second.games()
            self.assertTrue(Desk(first).stale())
            self.assertFalse(Desk(first, rules=False).stale())

    def test_rewrites_the_first_folder_when_a_later_one_proves_a_rule(self):
        with tempfile.TemporaryDirectory() as t:
            first, second = Desk(folder(Path(t) / "묶음001", 3)), folder(Path(t) / "묶음002")
            for g in first.games():
                first.settle(g)
            answer(Desk(second), 200)
            Desk(second).games()
            run = [sys.executable, "-m", "kbo_scorebook.work", "--pitches", "--review", "--no-browser", str(first.root), str(second)]
            r = subprocess.run(run, capture_output=True, text=True, encoding="utf-8", env=os.environ | {"PYTHONUTF8": "1"}, timeout=120)
            self.assertIn("결과 다시 쓰기", r.stdout, r.stderr)
            self.assertIn("검수로 확인된 규칙 15", r.stdout)

    def test_shows_a_spread_first(self):
        items = [cell(f"경기{i}", "1-1", "S B H") for i in range(400)]
        for q in items:
            q["sort"] = trust.sort(q)
        self.assertEqual(len(trust.teach(items, {})), 130)
        self.assertEqual(trust.teach(items[:100], {}), {})


if __name__ == "__main__":
    unittest.main()
