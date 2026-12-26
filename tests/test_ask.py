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
