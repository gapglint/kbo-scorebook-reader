"""투구 기호의 위치와 종류를 한꺼번에 찾는 작은 CNN. 기호마다 가운데에 봉우리가 생기는 지도를 낸다."""
import torch
from torch import nn
from torch.nn import functional as F

from ..core.pitches import CHANNELS, HEIGHT, NAMES, WIDTH
from .net import _block


PAIRS = (NAMES.index("W"), NAMES.index("BW")), (NAMES.index("F"), NAMES.index("BF"))


class PitchNet(nn.Module):
    """bunt: 헛스윙과 파울이 번트인지만 다시 가리는 가지. 가중치 파일에 있을 때만 붙는다. 기호의 자리와 나머지 종류는 건드리지 않는다."""

    def __init__(self, w=16):
        super().__init__()
        self.d1, self.d2 = _block(3, w), _block(w, 2 * w)
        self.d3, self.d4 = _block(2 * w, 4 * w), _block(4 * w, 6 * w)
        self.d5 = _block(6 * w, 6 * w)  # 기호 전체의 배열을 한눈에 본다
        self.u4 = self._up(12 * w, 4 * w)
        self.u3 = self._up(8 * w, 3 * w)
        self.u2 = self._up(5 * w, 3 * w)
        self.out = nn.Conv2d(3 * w, CHANNELS, 1)
        nn.init.constant_(self.out.bias, -4)
        self.bunt = None

    def add_bunt(self):
        self.bunt = nn.Sequential(nn.Conv2d(self.out.in_channels, 24, 3, padding=1), nn.ReLU(), nn.Conv2d(24, 2, 1))
        self.register_buffer("threshold", torch.zeros(2))  # 점수가 이보다 높아야 번트로 바꾼다

    @staticmethod
    def _up(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))

    def features(self, x):
        c2 = self.d2(self.d1(x))
        c3 = self.d3(c2)
        c4 = self.d4(c3)
        y = self.d5(c4)
        for up, c in ((self.u4, c4), (self.u3, c3), (self.u2, c2)):
            y = up(torch.cat([F.interpolate(y, scale_factor=2., mode="nearest"), c], 1))
        return y

    def forward(self, x):
        """학습할 때는 번트로 바꾸기 전의 값을 낸다."""
        y = self.features(x)
        z = self.out(y)
        if self.bunt is None or self.training:
            return z
        score, maps = self.bunt(y), list(torch.split(z, 1, dim=1))
        for j, (plain, bunt) in enumerate(PAIRS):
            a, b = maps[plain], maps[bunt]
            swap = (score[:, j:j + 1] > self.threshold[j]) & (a > b) & (a > -2.2)
            maps[plain], maps[bunt] = torch.where(swap, b, a), torch.where(swap, a, b)
        return torch.cat(maps, dim=1)

    def loss(self, x, heat, mask):
        y = self.features(x)
        out = loss_fn(self.out(y), heat, mask)
        if self.bunt is not None:  # 앞부분이 바뀌는 대로 따라 배운다. 앞부분에는 영향을 주지 않는다
            score = self.bunt(y.detach())
            for j, (plain, bunt) in enumerate(PAIRS):
                here = (heat[:, plain] > .99) | (heat[:, bunt] > .99)
                if here.any():
                    out = out + F.binary_cross_entropy_with_logits(score[:, j][here], (heat[:, bunt][here] > .99).float())
        return out


def loss_fn(z, heat, mask):
    """heat: 종류별 봉우리(0~1)와 두 성질의 정답, mask: 성질을 배울 자리(기호 가운데)"""
    n = len(NAMES)
    p, t = torch.sigmoid(z[:, :n]).clamp(1e-5, 1 - 1e-5), heat[:, :n]
    pos = t > .99
    focal = torch.where(pos, -(1 - p) ** 2 * p.log(), -(1 - t) ** 4 * p ** 2 * (1 - p).log()).sum() / pos.sum().clamp(min=1)
    extra = F.binary_cross_entropy_with_logits(z[:, n:], heat[:, n:], reduction="none")
    return focal + (extra * mask).sum() / mask.sum().clamp(min=1) / 2


def export_onnx(net, path):
    net.eval()
    torch.onnx.export(net, (torch.zeros(1, 3, HEIGHT, WIDTH),), str(path), input_names=["strips"], output_names=["maps"],
                      dynamic_axes={"strips": {0: "n"}, "maps": {0: "n"}}, opset_version=17, dynamo=False)
