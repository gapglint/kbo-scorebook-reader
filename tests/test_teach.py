import importlib.util
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from kbo_scorebook.core import pitches as P
from kbo_scorebook.predict import pitches as R


def spot(y, line=0., **kinds):
    k = np.zeros(len(P.NAMES))
    for n, p in kinds.items():
        k[P.NAMES.index(n)] = p
    return k, line, 0., 20, y


class PairTest(unittest.TestCase):
    def test_two_models_are_averaged(self):
        x = np.random.default_rng(0).integers(0, 255, (2, 3, P.HEIGHT, P.WIDTH), np.uint8)
        one = R.PitchModel(R.BASE_MODEL)
        np.testing.assert_allclose(R.PitchModel(f"{R.BASE_MODEL},{R.BASE_MODEL}").maps(x), one.maps(x), atol=1e-5)

    def test_clear_cells_stop_early_with_the_same_answer(self):
        import cv2
        x = np.zeros((2, 3, P.HEIGHT, P.WIDTH), np.uint8)
        x[:, 2, :, 60:100] = 255
        for y in (30, 60, 90):  # 볼 셋
            cv2.line(x[0, 0], (66, y - 6), (94, y + 6), 220, 5)
        net, reads = R.PitchModel(), []
        run = net._sum
        net._sum = lambda a, b: reads.append((len(a), len(b))) or run(a, b)
        full = R.text(R.decode(R.peaks(net.maps(x)[0]), "hit_by_pitch"))
        self.assertEqual(sum(b for _, b in reads), 10)  # 결과를 모르면 끝까지 읽는다
        self.assertEqual(R.text(R.decode(R.peaks(net.maps(x, ["hit_by_pitch", None])[0]), "hit_by_pitch")), full)

    def test_second_model_is_found_beside_the_first(self):
        before = R.BASE_MODEL
        try:
            with tempfile.TemporaryDirectory() as d:
                R.BASE_MODEL = Path(d) / "pitches.onnx"
                self.assertEqual(len(R.files()), 1)
                (Path(d) / "pitches2.onnx").touch()
                self.assertEqual(len(R.files()), 2)
        finally:
            R.BASE_MODEL = before


@unittest.skipUnless(importlib.util.find_spec("torch"), "학습 도구가 없다")
class TeachTest(unittest.TestCase):
    def setUp(self):
        from kbo_scorebook.train import teach
        self.t = teach

    def names(self, *a):
        got = self.t.place(*a)
        return got and [P.NAMES[m[0]] + "-" * m[1] for m in got]

    def test_record_corrects_the_kind(self):
        found = [spot(5, S=.3, W=.6), spot(14, B=.9), spot(22, H=.9)]
        self.assertEqual(self.names(found, ["S", "B", "H"], ["C", "P"], False), ["S", "B", "H"])
        self.assertIsNone(self.t.place(found[:1], ["B", "S"], ["C", "P"], False))

    def test_ambiguous_record_follows_the_model_only_when_it_is_sure(self):
        self.assertEqual(self.names([spot(5, S=.9, W=.05)], ["S/W"], ["C", "P"], False), ["S"])
        self.assertIsNone(self.t.place([spot(5, S=.5, W=.4)], ["S/W"], ["C", "P"], False))

    def test_keeps_what_the_record_does_not_have(self):
        found = [spot(5, S=.9), spot(9, P1=.8), spot(14, .9, H=.9)]
        self.assertCountEqual(self.names(found, ["S", "H"], ["C", "P"], False), ["S", "P1", "H-"])
        self.assertCountEqual(self.names(found, ["S-", "H"], ["C", "P"], True), ["S-", "P1", "H"])

    def test_adopts_only_when_nothing_gets_worse(self):
        old = Counter({"확인": 100, "틀림": 20, "표시 없이 틀림": 2})
        self.assertTrue(self.t.better(old, Counter({"확인": 80, "틀림": 18, "표시 없이 틀림": 2})))
        self.assertFalse(self.t.better(old, Counter({"확인": 50, "틀림": 18, "표시 없이 틀림": 3})))
        self.assertFalse(self.t.better(old, old))

    def test_shares_are_stable(self):
        held = [self.t.held(f"경기{i}") for i in range(1000)]
        self.assertTrue(60 < sum(held) < 140)


if __name__ == "__main__":
    unittest.main()
