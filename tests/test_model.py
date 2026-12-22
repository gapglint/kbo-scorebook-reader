import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from kbo_scorebook.core import labels
from kbo_scorebook.core.cells import SIZE
from kbo_scorebook.train import synth


class Labels(unittest.TestCase):
    def test_targets(self):
        t = labels.targets({"pa": True, "result": "double", "center": "earned", "second": None,
                            "third": {"how": "advance", "by": 5}, "home": {"how": "rbi", "by": 7}, "unsure": ["third"]})
        self.assertEqual(labels.RESULT[t["result"]], "hit")
        self.assertEqual((labels.HOW[t["home"]], t["home_by"]), ("rbi", 7))
        self.assertEqual((t["third"], t["third_by"]), (None, None))  # 불확실한 라벨은 학습에서 뺀다
        self.assertEqual(labels.targets({"pa": False, "center": "end"})["center"], labels.CENTER.index("end"))
        self.assertIsNone(labels.targets({"pa": True, "result": "interference", "center": "left"})["result"])

    def test_sheet_roundtrip_and_version(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.json"
            labels.save_sheet(p, "/x/a.jpg", [(1, {"cells": {"r1": {"pa": False}}})], "model")
            s = labels.load_sheet(p)
            self.assertEqual((s["image"], s["reviewed"], list(s["columns"])), ("a.jpg", False, ["1"]))
            p.write_text(json.dumps({**s, "version": 99}))
            with self.assertRaises(ValueError):
                labels.load_sheet(p)


class Synth(unittest.TestCase):
    def test_shape_targets_and_repeatable(self):
        for seed in range(60):
            x, y = synth.sample(np.random.default_rng(seed))
            self.assertEqual((x.shape, x.dtype), ((2, SIZE, SIZE), np.uint8))
            self.assertEqual(set(y), {"center", "result", *labels.BASES, *(b + "_by" for b in labels.BASES)})
            for b in labels.BASES:
                if y[b + "_by"] is not None:
                    self.assertIn(labels.HOW[y[b]], labels.BY_HOW)
            empty = labels.CENTER[y["center"]] in labels.NOT_PA
            self.assertEqual(empty, labels.RESULT[y["result"]] == "empty")
        a, b = (synth.sample(np.random.default_rng(5))[0] for _ in range(2))
        self.assertTrue((a == b).all())


class BaseModel(unittest.TestCase):
    def test_reads_unseen_synthetic_cells(self):
        from kbo_scorebook.predict.model import Model
        rng = np.random.default_rng(987654)
        xs, ys = zip(*(synth.sample(rng) for _ in range(300)))
        p = Model().probs(np.stack(xs))
        for head in ("center", "result"):
            ok = np.mean([p[head][i].argmax() == y[head] for i, y in enumerate(ys)])
            self.assertGreater(ok, .9, head)


if __name__ == "__main__":
    unittest.main()
