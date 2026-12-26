import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from kbo_scorebook.core import grid


class PhotoTest(unittest.TestCase):
    def test_counts_tif_pages(self):
        a = np.zeros((40, 60, 3), np.uint8)
        with tempfile.TemporaryDirectory() as t:
            for n in (1, 3):
                p = str(Path(t) / f"{n}.tif")
                cv2.imwritemulti(p, [a] * n)
                self.assertEqual(grid.pages(Path(p).read_bytes()), n)
            with self.assertRaisesRegex(grid.GridError, "3쪽"):
                grid.load(Path(t) / "3.tif")
        self.assertEqual(grid.pages(b"\xff\xd8\xff\xe0abcd"), 1)

    def test_refuses_cut_photo(self):
        """OpenCV의 판과 상관없이 끝이 잘린 사진은 읽지 않는다."""
        img = np.random.default_rng(0).integers(0, 255, (300, 400, 3), np.uint8)
        with tempfile.TemporaryDirectory() as t:
            for kind in (".jpg", ".png"):
                whole, p = cv2.imencode(kind, img)[1].tobytes(), Path(t) / f"가{kind}"
                for data, fine in ((whole, True), (whole + bytes(50), True), (whole[:-2], False), (whole[:len(whole) // 2], False)):
                    p.write_bytes(data)
                    if fine:
                        self.assertGreater(grid.load(p).shape[1], 0)
                    else:
                        self.assertRaises(grid.GridError, grid.load, p)

    def test_turns_photo(self):
        a = np.zeros((1500, 2400, 3), np.uint8)
        a[:200] = 255
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "a.png"
            cv2.imwrite(str(p), a)
            self.assertGreater(grid.load(p)[50].mean(), 200)
            self.assertLess(grid.load(p, True)[50].mean(), 50)


if __name__ == "__main__":
    unittest.main()
