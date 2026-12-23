"""학습된 모델(ONNX)로 칸을 읽는다. 인터넷과 API 키가 필요 없다."""
from pathlib import Path

import numpy as np
import onnxruntime

from ..core import cells, trace
from ..core.labels import BASES, CENTER, HOW, NOT_PA, RESULT
from . import rules

MODELS = Path(__file__).parents[1] / "models"
BASE_MODEL = f"{MODELS / 'base.onnx'},{MODELS / 'base2.onnx'}"  # 따로 학습한 두 모델의 확률을 평균 낸다
SURE = 0.55  # 확률이 이보다 낮은 항목은 사람이 확인하도록 표시한다

SHIFTS = ((0, 0), (0, -4), (0, 4), (-4, 0), (4, 0))


def _softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class Model:
    def __init__(self, path=None):
        """path: 모델 파일. 쉼표로 여럿을 주면 함께 읽어 평균 낸다."""
        self.sessions = [onnxruntime.InferenceSession(p, providers=["CPUExecutionProvider"]) for p in str(path or BASE_MODEL).split(",")]
        self.names = [o.name for o in self.sessions[0].get_outputs()]

    def probs(self, inputs):
        """{항목: (칸 수, 종류 수) 확률}. 조금씩 밀어 다섯 번 읽고 평균 낸다."""
        runs = [self._once(m, np.roll(inputs, s, (2, 3))) for s in SHIFTS for m in self.sessions]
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


def read_sheet(grid, model=None):
    """[(열 번호(0부터), 판독 결과)]. 필기가 없는 열은 뺀다."""
    model = model or Model()
    inputs = cells.cell_inputs(grid)
    keys = list(inputs)
    p = model.probs(np.stack([inputs[k] for k in keys]))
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
