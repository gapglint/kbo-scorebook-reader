"""학습된 모델(ONNX)로 칸을 읽는다. 인터넷과 API 키가 필요 없다."""
from pathlib import Path

import numpy as np

from ..core import cells, trace
from ..core.grid import GridError, detect
from ..core.labels import BASES, CENTER, HOW, NOT_PA, RESULT
from . import rules
from .text import session

MODELS = Path(__file__).parents[1] / "models"
BASE_MODEL = f"{MODELS / 'base.onnx'},{MODELS / 'base2.onnx'}"  # 따로 학습한 두 모델의 확률을 평균 낸다
SURE = 0.55  # 확률이 이보다 낮은 항목은 사람이 확인하도록 표시한다

BLANK = .95  # 필기가 없는 칸이라고 이만큼 확신하면 여러 번 읽지 않는다
DOUBTFUL = .93  # 사진 전체의 확신이 이보다 낮으면 거꾸로인지 의심한다
SHIFTS = ((0, 0), (0, -4), (0, 4), (-4, 0), (4, 0))


def _softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class Model:
    def __init__(self, path=None):
        """path: 모델 파일. 쉼표로 여럿을 주면 함께 읽어 평균 낸다."""
        self.sessions = [session(p) for p in str(path or BASE_MODEL).split(",")]
        self.names = [o.name for o in self.sessions[0].get_outputs()]

    def probs(self, inputs):
        """{항목: (칸 수, 종류 수) 확률}. 조금씩 밀어 다섯 번 읽고 평균 낸다. 첫 번에 확실히 빈 칸이면 한 번으로 끝낸다."""
        first = self._mean(inputs, SHIFTS[:1])
        rest = np.nonzero(first["center"][:, CENTER.index("none")] < BLANK)[0]
        if len(rest):
            more = self._mean(inputs[rest], SHIFTS[1:])
            for n in self.names:
                first[n][rest] = (first[n][rest] + more[n] * (len(SHIFTS) - 1)) / len(SHIFTS)
        return first

    def _mean(self, inputs, shifts):
        runs = [self._once(m, np.roll(inputs, s, (2, 3))) for s in shifts for m in self.sessions]
        return {n: np.mean([r[n] for r in runs], axis=0) for n in self.names}

    def _once(self, session, inputs):
        out = session.run(None, {"cells": np.asarray(inputs, np.float32) / 255})
        return {n: _softmax(z) for n, z in zip(self.names, out)}


def cell_label(p, i, center=None, after=()):
    """i번째 칸의 확률 -> 라벨 형식. center: 타석이면 규칙으로 고른 가운데 표시 번호, 타석이 아니면 None"""
    unsure = []

    def sure(head, k, field):
        if p[head][i][k] < SURE:
            unsure.append(field)

    if center is None:
        k = max((CENTER.index(c) for c in NOT_PA), key=lambda k: p["center"][i][k])
        sure("center", k, "center")
        return {"pa": False, "center": None if CENTER[k] == "none" else CENTER[k], "unsure": unsure}
    r = rules.best_result(p, i, center)
    sure("center", center, "center")
    sure("result", r, "result")
    cell = {"pa": True, "result": "single" if RESULT[r] == "hit" else RESULT[r], "center": CENTER[center]}
    for b, (how, by) in zip(BASES, rules.moves(p, i, center, after)):
        sure(b, HOW.index(how), b)
        if by is not None:
            sure(b + "_by", by, b)
        cell[b] = None if how == "none" else {"how": how, "by": by}
    cell["unsure"] = sorted(set(unsure))
    return cell


def look(grid, model=None):
    """모든 칸의 확률"""
    return (model or Model()).probs(np.stack(list(cells.cell_inputs(grid).values())))


def confidence(p):
    """가운데 표시에 얼마나 확신하는지의 평균. 바로 놓인 기록지는 .94가 넘고, 거꾸로 되거나 많이 흐리면 .9 아래다."""
    return float(p["center"].max(axis=1).mean())


def read_photo(path, model=None):
    """(격자, 판독 결과, 거꾸로였는지, 확신). 확신이 낮거나 격자를 못 찾으면 거꾸로도 읽어 보고 나은 쪽을 쓴다."""
    model, tried, error = model or Model(), [], None
    for turn in (False, True):
        try:
            g = detect(path, turn)
        except GridError as e:
            error = error or e
            continue
        p = look(g, model)
        tried.append((confidence(p), g, p, turn))
        if tried[-1][0] >= DOUBTFUL:
            break
    if not tried:
        raise error
    sure, g, p, turn = max(tried, key=lambda t: t[0])
    return g, read_sheet(g, p=p), turn, sure


def read_sheet(grid, model=None, p=None):
    """[(열 번호(0부터), 판독 결과)]. 필기가 없는 열은 뺀다. p: 이미 구한 확률"""
    p = look(grid, model) if p is None else p
    n, out = len(grid.rows), {}
    chosen = rules.batting_order(p, (len(grid.cols), n))
    for col, pick in enumerate(chosen):
        centers = pick[1] if pick else {}
        r = {f"r{row + 1}": cell_label(p, col * n + row, centers.get(row),
                                       rules.later_batters(chosen, col, row) if row in centers else ())
             for row in range(n)}
        out[col] = {"header": {}, "cells": r}
    readings = [(c, r) for c, r in sorted(out.items()) if any(v["pa"] for v in r["cells"].values())]
    return trace.refine_all(grid, readings)
