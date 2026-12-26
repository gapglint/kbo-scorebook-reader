import tempfile
import unittest
from pathlib import Path

from kbo_scorebook.work import split


class SplitTest(unittest.TestCase):
    def test_keeps_originals_and_continues(self):
        with tempfile.TemporaryDirectory() as t:
            src, to = Path(t) / "원본", Path(t) / "원본/나눔"
            for n in ("가/1.jpg", "가/2.JPG", "나/1.jpg", "나/메모.txt", "3.png"):
                (src / n).parent.mkdir(parents=True, exist_ok=True)
                (src / n).write_text(n)
            self.assertEqual(len(split.split(src, to, 3)), 2)
            (src / "4.jpg").write_text("4")
            boxes = split.split(src, to, 3)
            got = [sorted(p.name for p in (b / "넣기").iterdir()) for b in boxes]
            self.assertEqual(sorted(sum(got, [])), ["2.JPG", "3.png", "4.jpg", "가_1.jpg", "나_1.jpg"])
            self.assertEqual([len(g) for g in got], [3, 2])
            self.assertEqual((src / "가/1.jpg").read_text(), "가/1.jpg")

    def test_stops_on_same_name_with_other_extension(self):
        with tempfile.TemporaryDirectory() as t:
            for n in ("1.jpg", "1.png"):
                (Path(t) / n).write_text(n)
            with self.assertRaises(SystemExit):
                split.split(t, Path(t) / "x", 5)
