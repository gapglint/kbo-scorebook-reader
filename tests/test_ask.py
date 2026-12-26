import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kbo_scorebook.work import ask


class AskTest(unittest.TestCase):
    def test_falls_back_for_old_cli(self):
        seen = []

        def fake(args, **_):
            seen.append(args)
            new = "--tools" in args
            return subprocess.CompletedProcess(args, int(new), "" if new else "1 S B H\n", "error: unknown option '--tools'" if new else "")

        with tempfile.TemporaryDirectory() as t, mock.patch("shutil.which", return_value="claude"), mock.patch("subprocess.run", fake):
            images = [Path(t) / f"묶음00{i}.png" for i in (1, 2)]
            self.assertEqual(ask.run([(p, "투구", [1]) for p in images], "claude", 1), [])
            self.assertEqual(ask.answers(t), {1: "S B H"})
        self.assertEqual(["--tools" in a for a in seen], [True, False, False])  # 한 번 알고 나면 바로 예전 방식으로


if __name__ == "__main__":
    unittest.main()
