"""글자 모델의 출력을 이름이나 숫자로 푼다. 선수 명단이 있으면 명단 안에서 가장 그럴듯한 이름을 고른다."""
import math
from pathlib import Path

import numpy as np
import onnxruntime

from ..core import text as T

BASE_MODEL = Path(__file__).parents[1] / "models" / "text.onnx"
THREADS = 0  # 모델 하나가 쓸 CPU 수. 0이면 모두. 여러 장을 동시에 읽을 때는 1
_LOG2 = math.log(2)
SHIFTS = ((0, 0), (0, 4), (-2, 0), (2, 0))


class TextModel:
    def __init__(self, path=None):
        self.session = session(path or BASE_MODEL)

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


def session(path):
    o = onnxruntime.SessionOptions()
    o.intra_op_num_threads = THREADS
    return onnxruntime.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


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


def _plus(a, b):
    """np.logaddexp와 같은 값. 숫자 하나씩이면 이쪽이 몇 배 빠르다."""
    if a == b:
        return a + _LOG2
    return a + math.log1p(math.exp(b - a)) if a > b else b + math.log1p(math.exp(a - b))


def _beam(logp, follow, end, width=24):
    """follow(앞 글자들) -> 다음에 올 수 있는 번호들. [(글자 번호들, 로그 확률)] 좋은 순서"""
    beam = {(): (0.0, -np.inf)}
    allowed = {}
    for row in logp:
        new, near, row = {}, set(np.nonzero(row > -12)[0].tolist()), row.tolist()

        def add(k, blank, score):
            b, n = new.get(k, (-np.inf, -np.inf))
            new[k] = (_plus(b, score), n) if blank else (b, _plus(n, score))
        for k, (b, n) in beam.items():
            both = _plus(b, n)
            add(k, True, both + row[0])
            if k:
                add(k, False, n + row[k[-1]])
            if k not in allowed:
                allowed[k] = follow(k)
            for c in allowed[k]:
                if c in near:
                    add(k + (c,), False, (b if k and c == k[-1] else both) + row[c])
        beam = dict(sorted(new.items(), key=lambda q: -_plus(*q[1]))[:width])
    out = [(k, float(_plus(*v))) for k, v in beam.items() if end(k)]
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


SURNAMES = dict(zip("김이박최정강조윤장임한오서신권황안송류전홍고문양손배백허유남심노하곽성차주우구민진나지엄채원천방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용",
                    np.log([21, 15, 8.4, 4.7, 4.4, 2.3, 2.1, 2.1, 2, 1.7, 1.5, 1.5, 1.5, 1.5, 1.5, 1.4, 1.4, 1.3, 1.3, 1.1, 1.1, 1] + [.5] * 25 + [.15] * 60)))
GIVEN = ("민준서예도윤시우주원하지호후현건진선영수성재혁태규상동훈철기용석종찬승범정환경균근광국권남대덕두명문배병봉빈산삼섭세소순식신안양언"
         "연열오완욱웅은의인일임장제조중창천청충택필학한해형홍화효휘희강걸겸관구길나라람래로룡률린마모무미백별보복솔슬아엘여온운유율을음이찬초헌혁흠")


def _more(logp, front, code):
    """앞 글자들까지 읽은 상태(시간별 빈칸/글자로 끝날 로그 확률과 마지막 번호)에 글자 번호 하나씩을 덧붙인다."""
    b, n, last = front
    both, t, k = np.logaddexp(b, n), logp.shape[0], len(code)
    nb, nn = np.full((k, t), -np.inf), np.full((k, t), -np.inf)
    before = np.where((last == code)[:, None], b, both)
    first = last < 0                       # 아직 아무 글자도 없을 때
    for i in range(t):
        come = np.where(first, 0.0 if i == 0 else before[:, i - 1], before[:, i - 1] if i else -np.inf)
        nn[:, i] = np.logaddexp(come, nn[:, i - 1] if i else -np.inf) + logp[i, code]
        nb[:, i] = np.logaddexp(nb[:, i - 1], nn[:, i - 1]) + logp[i, 0] if i else -np.inf
    return nb, nn, code


def _syllables(logp, front, chars):
    """front의 모든 앞부분에 chars의 모든 글자를 붙인다. (앞부분 번호, 글자 번호) 순서"""
    m = len(front[2])
    codes = [T.encode(c) for c in chars]
    a = np.repeat(np.arange(m), len(chars))
    now = tuple(q[a] for q in front)
    for j in range(2):
        now = _more(logp, now, np.tile([c[j] for c in codes], m))
    tail = np.tile([c[2] if len(c) > 2 else -1 for c in codes], m)
    w = np.nonzero(tail >= 0)[0]
    if len(w):
        b, n, last = (q.copy() for q in now)
        b[w], n[w], last[w] = _more(logp, tuple(q[w] for q in now), tail[w])
        now = b, n, last
    return now


def _korean(logp):
    """흔한 성과 이름 글자로 된 세 글자(드물게 두 글자) 이름을 모두 견줘 [(이름, 로그 확률)]"""
    t = len(logp)
    front = np.cumsum(logp[:, 0])[None], np.full((1, t), -np.inf), np.array([-1])
    words, prior, out = [""], np.zeros(1), []
    given = "".join(dict.fromkeys(GIVEN))
    rate = -np.log(len(given)) - np.arange(len(given)) / len(given)
    for i, keep in enumerate((14, 60, 30)):
        chars = "".join(SURNAMES) if i == 0 else given
        front = _syllables(logp, front, chars)
        prior = np.repeat(prior, len(chars)) + np.tile(np.array(list(SURNAMES.values())) - np.log(120) if i == 0 else rate, len(words))
        words = [w + c for w in words for c in chars]
        if i:
            end = np.logaddexp(front[0][:, -1], front[1][:, -1]) + prior + np.log(.05 if i == 1 else .95)
            out += [(words[q], float(end[q])) for q in np.argsort(-end)[:12]]
        rest = np.r_[np.cumsum(logp.max(1)[::-1])[::-1][1:], 0]  # 남은 부분을 가장 잘 읽었을 때
        best = (np.logaddexp(front[0], front[1]) + rest).max(1) + prior
        o = np.argsort(-best)[:keep]
        front, prior, words = tuple(q[o] for q in front), prior[o], [words[q] for q in o]
    return out


def name(logp, roster=()):
    """(이름, 확신 0~1, 다른 후보들). 명단의 이름은 자유롭게 읽은 것과 견줘 너무 다르면 쓰지 않는다."""
    free = _beam(logp, _name_next, lambda k: not k or _KIND[k[-1]] != "초")
    free = [(_join(k), v) for k, v in free]
    if free and free[0][0]:
        # 흔한 이름의 모습이면 그쪽을, 외국인 이름처럼 다르면 자유롭게 읽은 것을 쓴다
        best = {n: v - 20 if n else v - 4 for n, v in free}
        for n, v in _korean(logp):
            best[n] = max(v, best.get(n, -np.inf))
        free = sorted(best.items(), key=lambda q: -q[1])
    if roster:
        scored = sorted(((n, likelihood(logp, T.encode(n))) for n in roster if T.encode(n)), key=lambda q: -q[1])
        if scored and free and scored[0][1] > max(likelihood(logp, T.encode(n)) for n, _ in free[:3]) - 14:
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
