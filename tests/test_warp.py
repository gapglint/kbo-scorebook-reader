import hashlib
import unittest

import cv2
import numpy as np

from kbo_scorebook.core import warp


def picture():
    a = np.arange(90 * 140 * 3, dtype=np.int64)
    return ((a * a * 7919 + a * 104729) % 251).astype(np.uint8).reshape(90, 140, 3)


def mark(a):
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


class WarpTest(unittest.TestCase):
    """OpenCV의 판이 바뀌어도 픽셀 하나까지 같아야 한다. 이 시험이 깨지면 판독이 달라졌다는 뜻이니 정답과 다시 견준다."""

    def test_same_on_every_version(self):
        img, m = picture(), cv2.getRotationMatrix2D((70, 45), 1.3, 1.0)
        p = np.float64([[1.01, .02, -3], [-.01, .99, 2], [1e-5, -2e-5, 1]])
        got = [mark(warp.affine(img, m, (140, 90))), mark(warp.affine(img, np.float32([[1.31, 0, -5.3], [0, 1.31, -7.7]]), (160, 100))),
               mark(warp.perspective(img, p, (140, 90))), mark(warp.cubic(img, k=1.7)), mark(warp.cubic(img[..., 0], (300, 96)))]
        self.assertEqual(got, GOLDEN)

    def test_moves_by_whole_pixels(self):
        img = picture()
        self.assertTrue(np.array_equal(warp.affine(img, np.float32([[1, 0, 4], [0, 1, 2]]), (140, 90))[2:, 4:], img[:-2, :-4]))


GOLDEN = ["629128d111e1d66c", "bfe2d4d918eca187", "e8c858b20c6b120b", "78f537eba2b79e78", "56178f79fe212040"]

if __name__ == "__main__":
    unittest.main()
