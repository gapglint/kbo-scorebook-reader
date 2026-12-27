import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from kbo_scorebook.work import ask, crops, queue


class AskTest(unittest.TestCase):
    def test_falls_back_for_old_cli(self):
        seen = []

        def fake(args, **_):
            seen.append(args)
            new = "--tools=" in args
            return subprocess.CompletedProcess(args, int(new), "" if new else "1 S B H\n", "error: unknown option '--tools'" if new else "")

        with tempfile.TemporaryDirectory() as t, mock.patch("shutil.which", return_value="claude"), mock.patch("subprocess.run", fake):
            images = [Path(t) / f"묶음00{i}.png" for i in (1, 2)]
            for p in images:
                p.write_bytes(b"x")
            self.assertEqual(ask.run([(p, "투구", [1]) for p in images], "claude", 1), [])
            self.assertEqual(ask.answers(t), {1: "S B H"})
            self.assertEqual(ask._by(t), {1: "claude"})
        self.assertEqual(["--tools=" in a for a in seen], [True, False, False])  # 한 번 알고 나면 바로 예전 방식으로

    def test_rests_at_limit_and_continues(self):
        calls = []

        def fake(args, **_):
            calls.append(1)
            if len(calls) <= 2:
                return subprocess.CompletedProcess(args, 1, '{"type": "result", "result": "You have hit your limit"}', "")
            return subprocess.CompletedProcess(args, 0, '{"type": "result", "result": "1 S B H"}', "")

        with tempfile.TemporaryDirectory() as t, mock.patch("shutil.which", return_value="claude"), mock.patch("subprocess.run", fake), \
                mock.patch.object(ask.Crew, "WAIT", .05):
            (Path(t) / "묶음001.png").write_bytes(b"x")
            crew = ask.Crew("claude", 1, per_hour=360000)
            crew.send([(Path(t) / "묶음001.png", "투구", [1])])
            self.assertEqual(crew.finish(), [])
            self.assertEqual(ask.answers(t), {1: "S B H"})
        self.assertEqual(len(calls), 3)

    def test_stops_at_once_when_waiting_does_not_help(self):
        for said in ("You've hit your weekly limit · resets Mon 12:00am", "Not logged in · Please run /login"):
            calls = []

            def fake(args, **_):
                calls.append(1)
                return subprocess.CompletedProcess(args, 1, json.dumps({"type": "result", "result": said}), "다른 경고")

            with tempfile.TemporaryDirectory() as t, mock.patch("shutil.which", return_value="claude"), mock.patch("subprocess.run", fake):
                images = [Path(t) / f"묶음00{i}.png" for i in range(1, 5)]
                for p in images:
                    p.write_bytes(b"x")
                crew = ask.Crew("claude", 1, per_hour=360000)
                crew.send([(p, "투구", [1]) for p in images])
                errors = crew.finish()
            self.assertEqual(len(calls), 1)
            self.assertIn(said, errors[0])

    def test_waits_when_the_server_is_busy(self):
        self.assertTrue(ask.LIMIT.search("API Error: 529 Overloaded.") and not ask.STOP.search("API Error: 529 Overloaded."))
        self.assertFalse(ask.STOP.search("You've hit your 5-hour limit · resets 8:46pm (UTC)"))

    def test_asks_again_only_where_they_differ(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            asks = t / "AI"
            items = [queue.item("가", "투구", f"1-{i}", "strip", v) | {"result": r} for i, (v, r) in
                     enumerate([("B H", "out"), ("S H", "out"), ("B B B", "walk"), ("", "intentional_walk")], 1)]
            for q in items:
                crops.write(crops.tile(t / "가", "투구", q["key"], "strip"), np.full((420, 300, 3), 255, np.uint8))
            games = {"가": (None, items)}
            (image, kind, numbers), = ask.build(asks, games)
            self.assertEqual((kind, numbers), ("투구", [1, 2, 3, 4]))
            self.assertEqual(ask.build(asks, games, again=True)[0][0], image)  # 답을 받기 전에는 다시 묻지 않는다
            (asks / "답001.txt").write_text("1 B H\n2 S W\n3 ?\n4 none\n# AI claude\n", encoding="utf-8")
            ask.collect(asks, games)
            self.assertEqual([queue.settled(q)[0] for q in items], ["B H", None, None, ""])
            self.assertFalse((t / "가" / "칸").exists())
            queue.save(t / "가" / "초벌.json", {"version": 1})
            blank = np.full((420, 300, 3), 255, np.uint8)
            with mock.patch.object(crops, "sheet", wraps=crops.sheet) as drawn, mock.patch.object(ask.grid, "detect"), \
                    mock.patch.object(ask.pitcher_table, "find"), mock.patch.object(crops, "crop", return_value=blank):
                (image, kind, numbers), = ask.build(asks, games, again=True)
            self.assertEqual((kind, numbers, [n for n, _ in drawn.call_args[0][0]]), (ask.AGAIN, [5, 6], ["#5 hit", "#6"]))  # 볼넷은 알려 주지 않는다
            self.assertIn("hit", ask.question([kind]))
            (asks / "답002.txt").write_text("5 S H\n6 ?\n# AI codex\n", encoding="utf-8")
            ask.collect(asks, games)
            self.assertEqual([(q["ai"], q.get("first"), q["by"]) for q in items[1:3]], [("S H", "S W", "codex"), ("?", "?", "claude")])
            self.assertEqual(queue.settled(items[1]), (None, None))  # 다시 물어 같아진 것만으로는 정하지 않는다
            self.assertEqual(ask.build(asks, games, again=True), [])  # 두 번까지만 묻는다

    def test_full_holds_back_the_rest(self):
        with tempfile.TemporaryDirectory() as t:
            folder, items = Path(t) / "AI", [queue.item("가", "투구", f"{c}-{r}", "strip", "S B H") for c in range(1, 7) for r in range(1, 10)]
            folder.mkdir()
            for q in items:
                crops.write(crops.tile(Path(t) / "가", *ask._key(q)), np.full((280, 200, 3), 255, np.uint8))
            size = ask.SIZE["투구"][0]
            self.assertEqual([len(b[2]) for b in ask.build(folder, {"가": (None, items)}, full=True)], [size])
            self.assertEqual(len(ask.asked(folder)), size)
            self.assertEqual([len(b[2]) for b in ask.build(folder, {"가": (None, items)})], [size, len(items) - size])


if __name__ == "__main__":
    unittest.main()
