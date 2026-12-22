"""투수 교체선만 판별하는 작은 CNN. 칸 위쪽·왼쪽의 물결선이 있는지와, 타석 도중 투구란을 가로지른 자리를 낸다."""
import torch
from torch import nn

from ..core.pitches import CHANGE_ROWS, HEIGHT, WIDTH


def _c(a, b, stride):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))


class ChangeNet(nn.Module):
    """입력: (검은 필기, 붉은 필기, 투구란 자리). 투구란은 늘 가운데에 있으므로 자리를 뭉개지 않고 끝까지 남긴다.

    출력: [새 타자부터 교체, 타석 도중 교체 없음, 가로지른 높이별 점수 × CHANGE_ROWS]"""

    def __init__(self, w=16):
        super().__init__()
        self.low = nn.Sequential(_c(3, w, 2), _c(w, 2 * w, 2), _c(2 * w, 2 * w, 1), _c(2 * w, 3 * w, 2), _c(3 * w, 3 * w, 1))
        self.high = nn.Sequential(_c(3 * w, 4 * w, 2), _c(4 * w, 4 * w, 1), _c(4 * w, 2 * w, 2), nn.Flatten(), nn.Dropout(.2))
        n = 2 * w * (HEIGHT // 32) * (WIDTH // 32)
        self.top, self.none = nn.Linear(n, 1), nn.Linear(n, 1)
        self.narrow = _c(3 * w, w, 1)
        self.rows = nn.Sequential(nn.Conv1d(w * (WIDTH // 8), 2 * w, 5, 1, 2), nn.ReLU(True), nn.Conv1d(2 * w, 1, 5, 1, 2))

    def forward(self, x):
        a = self.low(x)
        b = self.high(a)
        r = self.narrow(a).permute(0, 1, 3, 2).flatten(1, 2)
        return torch.cat([self.top(b), self.none(b), self.rows(r)[:, 0]], 1)


def export_onnx(net, path):
    net.eval()
    torch.onnx.export(net, (torch.zeros(1, 3, HEIGHT, WIDTH),), str(path), input_names=["strips"], output_names=["change"],
                      dynamic_axes={"strips": {0: "n"}, "change": {0: "n"}}, opset_version=17, dynamo=False)
