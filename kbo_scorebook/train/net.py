"""칸 하나를 읽는 작은 CNN. 공통 특징을 뽑고 사분면별로 나눠 읽는다."""
import copy
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch import nn

from ..core.labels import BASES, BY, CENTER, HOW, RESULT

HEADS = ("center", "result", *BASES, *(b + "_by" for b in BASES))


def _block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, 2, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                         nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))


class CellNet(nn.Module):
    """order: 아웃 순번(I·II·III)만 다시 가리는 가지. 가중치 파일에 있을 때만 붙는다. 아웃인지 아닌지는 center가 정한다."""
    def __init__(self, width=16):
        super().__init__()
        w = width
        self.body = nn.Sequential(_block(2, w), _block(w, 2 * w), _block(2 * w, 4 * w), _block(4 * w, 6 * w))  # 8×8

        def head(size, *outs):
            return nn.ModuleList([nn.Sequential(nn.Flatten(), nn.Dropout(.2), nn.Linear(6 * w * size * size, 96), nn.ReLU(True)),
                                  *(nn.Linear(96, n) for n in outs)])
        self.center, self.result = head(6, len(CENTER)), head(5, len(RESULT))
        self.moves = nn.ModuleList(head(5, len(HOW), len(BY)) for _ in BASES)
        self.order = None

    def add_order(self):
        self.order = nn.ModuleList([nn.Sequential(*(copy.deepcopy(m) for m in self.center[0])), nn.Linear(96, 3)])

    def forward(self, x):
        f = self.body(x)
        parts = {"second": f[:, :, :5, 3:], "third": f[:, :, :5, :5], "home": f[:, :, 3:, :5]}
        c, r = self.center[0](f[:, :, 1:7, 1:7]), self.result[0](f[:, :, 3:, 3:])
        center = self.center[1](c)
        if self.order is not None:
            o = self.order[1](self.order[0](f[:, :, 1:7, 1:7]))
            center = torch.cat([center[:, :1], torch.logsumexp(center[:, 1:4], 1, keepdim=True) + torch.log_softmax(o, 1), center[:, 4:]], 1)
        how, by = [], []
        for b, m in zip(BASES, self.moves):
            z = m[0](parts[b])
            how.append(m[1](z))
            by.append(m[2](z))
        return (center, self.result[1](r), *how, *by)


def workers(n, **more):
    """칸을 그리는 작업 프로세스. 스레드를 쓰는 OpenCV·torch를 부른 뒤 복제(fork)하면 멈추므로 새로 띄운다(spawn)."""
    return ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn"), **more)


def average(old, new, n):
    """학습 후반 가중치의 평균. 초반에는 빨리 따라가 처음의 무작위 가중치가 남지 않게 한다."""
    k = max(.002, 10 / (int(n) + 10))
    for a, b in zip(old, new):
        if a.is_floating_point():
            a.lerp_(b, k)
        else:
            a.copy_(b)


def save_weights(net, path):
    np.savez_compressed(path, **{k: v.cpu().numpy() for k, v in net.state_dict().items()})


def load_weights(net, path):
    with np.load(path, allow_pickle=False) as z:  # 파일을 여는 것만으로 코드가 실행되지 않는다
        if any(k.startswith("order.") for k in z.files) and net.order is None:
            net.add_order()
        if "threshold" in z.files and net.bunt is None:
            net.add_bunt()
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
    return net


def export_onnx(net, path):
    from ..core.cells import SIZE
    net.eval()
    torch.onnx.export(net, (torch.zeros(1, 2, SIZE, SIZE),), str(path), input_names=["cells"], output_names=list(HEADS),
                      dynamic_axes={n: {0: "n"} for n in ("cells", *HEADS)}, opset_version=17, dynamo=False)
