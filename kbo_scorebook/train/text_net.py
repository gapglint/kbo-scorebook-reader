"""한 칸의 글자를 왼쪽부터 차례로 읽는 작은 모델(CNN + 양방향 GRU + CTC)."""
import torch
from torch import nn

from ..core.text import HEIGHT, VOCAB, WIDTH


def _c(a, b, pool):
    return nn.Sequential(nn.Conv2d(a, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True), nn.MaxPool2d(pool))


class TextNet(nn.Module):
    def __init__(self, w=24, hidden=128):
        super().__init__()
        self.body = nn.Sequential(_c(1, w, 2), _c(w, 2 * w, 2), _c(2 * w, 4 * w, (2, 1)), _c(4 * w, 5 * w, 1),
                                  _c(5 * w, 6 * w, (2, 1)), nn.Dropout(.1))
        self.rnn = nn.GRU(6 * w * 3, hidden, 2, bidirectional=True, batch_first=True, dropout=.1)
        self.out = nn.Linear(2 * hidden, len(VOCAB))

    def forward(self, x):
        f = self.body(x)                                       # (n, c, 3, 48)
        return self.out(self.rnn(f.flatten(1, 2).transpose(1, 2))[0])   # (n, 48, 글자 수)


def export_onnx(net, path):
    net.eval()
    torch.onnx.export(net, (torch.zeros(2, 1, HEIGHT, WIDTH),), str(path), input_names=["cells"], output_names=["logits"],
                      dynamic_axes={"cells": {0: "n"}, "logits": {0: "n"}}, opset_version=17, dynamo=False)
