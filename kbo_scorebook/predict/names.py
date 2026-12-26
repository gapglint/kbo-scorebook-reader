"""투수 이름을 읽는다. 많은 사람의 한글 손글씨로 학습된 공개 모델(models/hangul, Apache-2.0)을 쓴다."""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

from ..core.grid import median
from . import text

FOLDER = Path(__file__).parents[1] / "models" / "hangul"
HEIGHT, K = 48, 4
GAPS = (None, .25, .08)  # 글자 사이를 그대로, 조금, 바짝 좁혀 세 번 읽는다
LISTED = 7.0             # 명단에 있는 이름을 로그 확률로 이만큼 더 믿는다


def cells(image, col, rows):
    """이름 칸마다 인쇄선과 이웃 줄의 글씨를 지운 필기(0~1, K배 크기). 빈칸은 None"""
    (x0, x1), h = col, rows[0][1] - rows[0][0]
    m, out = round(h * .3), []
    for y0, y1 in rows:
        ys, xs = np.clip(np.arange(y0 - m, y0 + h + m), 0, len(image) - 1), np.clip(np.arange(x0 - 4, x1 + 4), 0, image.shape[1] - 1)
        c = image[ys][:, xs].max(axis=2).astype(np.float32)  # 빨간 글씨는 옅어진다
        c = cv2.resize(c, None, fx=K, fy=K, interpolation=cv2.INTER_CUBIC)
        out.append(c / max(1.0, np.percentile(c, 80)))
    form = cv2.erode(median(out).astype(np.float32), np.ones((2 * K + 1, 2 * K + 1), np.uint8))
    return [_own(np.clip((form - c - .08) / .35, 0, 1), m * K, h * K) for c in out]


def _own(ink, top, high):
    """절반 넘게 이 줄 안에 있는 획만 남긴다."""
    n, lab, st, mid = cv2.connectedComponentsWithStats((ink > .3).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        y, h = st[i][1], st[i][3]
        inside = min(y + h, top + high) - max(y, top)
        keep[i] = st[i][4] > 2 * K * K and inside > .5 * h and top - .1 * high < mid[i][1] < top + high
    ink = np.where(keep[lab], ink, 0).astype(np.float32)
    return cv2.dilate(ink, np.ones((3, 3), np.uint8)) if (ink > .3).sum() > 4 * K * K * K else None


def _input(ink, gap):
    ys, xs = np.nonzero(ink > .3)
    a = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    if gap is not None:
        blank, keep = 0, []
        for x, full in enumerate((a > .3).any(axis=0)):
            blank = 0 if full else blank + 1
            if blank <= gap * len(a):
                keep.append(x)
        a = a[:, keep]
    a = np.pad(a, round(len(a) * .12))
    w = max(16, round(HEIGHT * a.shape[1] / len(a)))
    a = cv2.resize(255 * (1 - .8 * a), (w, HEIGHT), interpolation=cv2.INTER_AREA)
    x = np.zeros((1, 3, HEIGHT, max(320, w)), np.float32)
    x[..., :w] = a / 127.5 - 1
    return x


def _usual(n):
    """흔한 성일수록 크다. 드문 성과 외국인 이름은 조금 낮을 뿐이다."""
    return text.SURNAMES.get(n[0], np.log(.05)) if 2 <= len(n) <= 3 else np.log(.05)


class NameModel:
    def __init__(self):
        o = onnxruntime.SessionOptions()
        o.log_severity_level = 3
        o.intra_op_num_threads = text.THREADS
        self.session = onnxruntime.InferenceSession(str(FOLDER / "hangul.onnx"), o, providers=["CPUExecutionProvider"])
        chars = (FOLDER / "글자.txt").read_text(encoding="utf-8").split("\n")
        self.code = {c: i for i, c in enumerate(chars, 1) if "가" <= c <= "힣"}
        self.char = {i: c for c, i in self.code.items()}

    def logps(self, ink):
        """글자 간격을 달리해 읽은 (시간, 글자) 로그 확률들"""
        key = self.session.get_inputs()[0].name
        return [np.log(np.maximum(self.session.run(None, {key: _input(ink, g)})[0][0], 1e-7)) for g in GAPS]

    def name(self, logps, roster=()):
        """(이름, 확신 0~1, 다른 후보들). 명단에 있는 이름을 더 믿되, 글씨와 많이 다르면 쓰지 않는다."""
        found = set()
        for q in logps:
            use = [i for i in np.nonzero(q.max(axis=0) > np.log(.002))[0] if i in self.char]
            small = q[:, [0, *use]]
            for k, _ in text._beam(small, lambda k: range(1, len(use) + 1) if len(k) < 8 else [], bool)[:8]:
                found.add("".join(self.char[use[i - 1]] for i in k))
        listed = {n for n in roster if n and all(c in self.code for c in n)}
        score = {n: float(np.mean([text.likelihood(q, [self.code[c] for c in n]) for q in logps])) + _usual(n) + LISTED * (n in listed)
                 for n in found | listed}
        if not score:
            return "", 0.0, []
        best = sorted(score, key=score.get, reverse=True)
        v = np.array([score[n] for n in best])
        sure = 1 / np.exp(v - v[0]).sum()
        if v[0] < -12 or roster and best[0] not in listed:  # 글자로 보기 어렵거나 명단에 없는 이름
            sure = min(sure, .5)
        return best[0], float(sure), best[1:4]
