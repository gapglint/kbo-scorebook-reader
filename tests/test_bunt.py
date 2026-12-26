import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
    from kbo_scorebook.train import net as N, pitch_net
except ImportError:
    torch = None

MODEL = Path(__file__).resolve().parents[1] / "kbo_scorebook/models/pitches"


@unittest.skipUnless(torch, "PyTorch가 있어야 한다")
class BuntTest(unittest.TestCase):
    def test_weights_match_the_model_in_use(self):
        import onnxruntime
        net = N.load_weights(pitch_net.PitchNet(), f"{MODEL}.npz").eval()
        x = np.random.default_rng(0).random((4, 3, 192, 160), np.float32)
        with torch.no_grad():
            mine = net(torch.from_numpy(x)).numpy()
        self.assertLess(np.abs(mine - onnxruntime.InferenceSession(f"{MODEL}.onnx").run(None, {"strips": x})[0]).max(), 1e-3)

    def test_learns_bunts_and_saves_again(self):
        net = N.load_weights(pitch_net.PitchNet(), f"{MODEL}.npz")
        plain, bunt = pitch_net.PAIRS[0]
        heat, mask = torch.zeros(2, pitch_net.CHANNELS, 48, 40), torch.zeros(2, 2, 48, 40)
        heat[0, plain, 9, 9] = heat[1, bunt, 9, 9] = 1
        net.loss(torch.rand(2, 3, 192, 160), heat, mask).backward()
        self.assertGreater(net.bunt[0].weight.grad.abs().sum(), 0)
        with tempfile.TemporaryDirectory() as t:
            N.save_weights(net, f"{t}/x.npz")
            again = N.load_weights(pitch_net.PitchNet(), f"{t}/x.npz")
        self.assertTrue(torch.equal(again.threshold, net.threshold))


if __name__ == "__main__":
    unittest.main()
