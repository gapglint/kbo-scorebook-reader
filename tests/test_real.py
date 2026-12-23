import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from kbo_scorebook import predict
from kbo_scorebook.core import grid, labels, pitches as P
from kbo_scorebook.predict import pitches as R
from kbo_scorebook.train import real


def spot(kind, p, y):
    k = np.zeros(len(P.NAMES))
    k[P.NAMES.index(kind)] = p
    return k, 0.0, 0.0, 20, y


class RealTest(unittest.TestCase):
    def test_written_pitches_find_their_places(self):
        found = [spot("B", .9, 5), spot("F", .2, 9), spot("S", .8, 14), spot("H", .9, 22)]
        self.assertEqual([(w, o[4]) for w, o in real.align(found, ["B-", "W", "H"])], [("B-", 5), ("W", 14), ("H", 22)])
        self.assertIsNone(real.align(found[:1], ["B", "S"]))  # 못 찾은 투구가 있으면 쓰지 않는다

    def test_label_keeps_pitches_and_table(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "경기.json"
            labels.save_sheet(p, "경기.jpg", [], "human", True, pitches={"1-1": "B C S"}, pitchers=[{"row": 0, "pitches": 85}])
            self.assertEqual(labels.load_sheet(p)["pitches"], {"1-1": "B C S"})
            self.assertEqual(json.loads(p.read_text(encoding="utf-8"))["pitchers"][0]["pitches"], 85)

    def test_korean_path_and_missing_image(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "기록지.png"
            import cv2
            cv2.imencode(".png", np.full((400, 600, 3), 255, np.uint8))[1].tofile(str(p))
            self.assertIsNotNone(grid.load(p))
            with self.assertRaises(grid.GridError):
                grid.load(Path(d) / "없는파일.jpg")

    def test_model_folder_replaces_only_what_it_has(self):
        before = R.BASE_MODEL, R.CHANGE_MODEL
        try:
            with tempfile.TemporaryDirectory() as d:
                (Path(d) / "pitches.onnx").write_bytes(b"")
                self.assertEqual(predict.use(d), ["pitches"])
                self.assertEqual((R.BASE_MODEL, R.CHANGE_MODEL), (Path(d) / "pitches.onnx", before[1]))
        finally:
            R.BASE_MODEL, R.CHANGE_MODEL = before


if __name__ == "__main__":
    unittest.main()
