import tempfile
import unittest
import zipfile
from pathlib import Path

from kbo_scorebook.work import queue, tidy


class TidyTest(unittest.TestCase):
    def test_clean_removes_only_answered_images(self):
        with tempfile.TemporaryDirectory() as t:
            ai = Path(t) / "확인" / "AI"
            for name, n in (("묶음001", "1"), ("묶음002", "2")):
                queue.save(ai / f"{name}.목록.json", {"kind": "투구", "asked": {n: ["가|투구|1-1|strip"]}})
                (ai / f"{name}.png").write_bytes(b"1234")
            (ai / "묶음003.png").write_bytes(b"1")  # 목록이 없으면 물었는지 알 수 없다
            (ai / "답.txt").write_text("1 B S\n", encoding="utf-8")
            photo = Path(t) / "넣기" / "가.png"
            photo.parent.mkdir()
            photo.write_bytes(b"1")
            self.assertEqual(tidy.clean(t), (1, 4, 2))
            self.assertEqual(sorted(p.name for p in ai.iterdir()), sorted(["답.txt", "묶음001.목록.json", "묶음002.png", "묶음002.목록.json", "묶음003.png"]))
            self.assertTrue(photo.exists())

    def test_export_takes_only_model_files(self):
        with tempfile.TemporaryDirectory() as t:
            m = Path(t) / "모델"
            m.mkdir()
            with self.assertRaises(SystemExit):
                tidy.export(t)
            for n in ("pitches.onnx", "pitches.npz", "명단.txt", "가.json", "사진.jpg"):
                (m / n).write_text("x")
            (m / tidy.SCORE).write_text("투구 9/9\n", encoding="utf-8")
            path, text = tidy.export(t)
            with zipfile.ZipFile(path) as z:
                self.assertEqual(sorted(z.namelist()), sorted(["pitches.onnx", "pitches.npz", tidy.SCORE]))
                self.assertIn("투구 9/9", z.read(tidy.SCORE).decode())
