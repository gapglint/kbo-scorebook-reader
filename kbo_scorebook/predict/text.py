"""글자 모델의 출력을 이름이나 숫자로 푼다. 선수 명단이 있으면 명단 안에서 가장 그럴듯한 이름을 고른다."""
from pathlib import Path

import numpy as np
import onnxruntime

from ..core import text as T

BASE_MODEL = Path(__file__).parents[1] / "models" / "text.onnx"
SHIFTS = ((0, 0), (0, 4), (-2, 0), (2, 0))


class TextModel:
    def __init__(self, path=BASE_MODEL):
        self.session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def logp(self, cells):
        """(칸, 시간, 글자) 로그 확률. 조금씩 밀어 읽고 평균 낸다."""
        out = 0
        for dy, dx in SHIFTS:
            x = np.roll(cells, (dy, dx), (1, 2))[:, None].astype(np.float32) / 255
            z = self.session.run(None, {"cells": x})[0]
            e = np.exp(z - z.max(axis=2, keepdims=True))
            p = e / e.sum(axis=2, keepdims=True)
            out = out + np.roll(p, -dx // 4, 1)
        return np.log(np.maximum(out / len(SHIFTS), 1e-8))


def likelihood(logp, code):
    """이 글자열일 로그 확률(CTC 전향 계산)"""
    if not code:
        return float(logp[:, 0].sum())
    seq = [0]
    for c in code:
        seq += [c, 0]
    seq = np.array(seq)
    skip = np.r_[False, False, (seq[2:] != 0) & (seq[2:] != seq[:-2])]
    a = np.full(len(seq), -np.inf)
    a[:2] = logp[0, seq[:2]]
    for t in range(1, len(logp)):
        b = np.logaddexp(a, np.r_[-np.inf, a[:-1]])
        b[2:] = np.where(skip[2:], np.logaddexp(b[2:], a[:-2]), b[2:])
        a = b + logp[t, seq]
    return float(np.logaddexp(a[-1], a[-2]))


def _beam(logp, follow, end, width=24):
    """follow(앞 글자들) -> 다음에 올 수 있는 번호들. [(글자 번호들, 로그 확률)] 좋은 순서"""
    beam = {(): (0.0, -np.inf)}
    for row in logp:
        new = {}

        def add(k, blank, score):
            b, n = new.get(k, (-np.inf, -np.inf))
            new[k] = (np.logaddexp(b, score), n) if blank else (b, np.logaddexp(n, score))
        for k, (b, n) in beam.items():
            both = np.logaddexp(b, n)
            add(k, True, both + row[0])
            if k:
                add(k, False, n + row[k[-1]])
            for c in follow(k):
                if row[c] > -12:
                    add(k + (c,), False, (b if k and c == k[-1] else both) + row[c])
        beam = dict(sorted(new.items(), key=lambda q: -np.logaddexp(*q[1]))[:width])
    out = [(k, float(np.logaddexp(*v))) for k, v in beam.items() if end(k)]
    return sorted(out, key=lambda q: -q[1])


_KIND = {i: ("숫" if v[0] in T.DIGITS else v[0]) for i, v in enumerate(T.VOCAB) if v}
_OF = {k: [i for i, q in _KIND.items() if q == k] for k in "초중종숫"}


def _name_next(k):
    if not k:
        return _OF["초"]
    return {"초": _OF["중"], "중": _OF["종"] + _OF["초"], "종": _OF["초"]}[_KIND[k[-1]]]


def _join(k):
    out, parts = "", []
    for c in [*k, None]:
        if parts and (c is None or _KIND[c] == "초"):
            out, parts = out + T.syllable(*parts), []
        if c is not None:
            parts.append(T.VOCAB[c][1:])
    return out


def name(logp, roster=()):
    """(이름, 확신 0~1, 다른 후보들). 명단의 이름은 자유롭게 읽은 것과 견줘 너무 다르면 쓰지 않는다."""
    free = _beam(logp, _name_next, lambda k: not k or _KIND[k[-1]] != "초")
    free = [(_join(k), v) for k, v in free]
    if roster:
        scored = sorted(((n, likelihood(logp, T.encode(n))) for n in roster if T.encode(n)), key=lambda q: -q[1])
        if scored and free and scored[0][1] > free[0][1] - 14:
            free = scored
    if not free or not free[0][0]:
        return "", 1.0, []
    v = np.array([s for _, s in free])
    p = np.exp(v - v.max()) / np.exp(v - v.max()).sum()
    return free[0][0], float(p[0]), [n for n, _ in free[1:4] if n]


def numbers(logp):
    """[(숫자 글자열, 로그 확률)] 좋은 순서. '.'은 0, ''은 빈칸"""
    found = _beam(logp, lambda k: _OF["숫"] if len(k) < 3 else [], lambda k: True)
    return [("".join(T.VOCAB[c] for c in k), v) for k, v in found]


def number(logp):
    found = numbers(logp)
    v = np.array([s for _, s in found])
    return found[0][0], float(1 / np.exp(v - v[0]).sum())
