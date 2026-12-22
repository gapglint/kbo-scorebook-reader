"""학습된 모델(ONNX)로 칸을 읽는다. 인터넷과 API 키가 필요 없다."""
from pathlib import Path

import numpy as np
import onnxruntime

from ..core import cells, trace
from ..core.labels import BASES, BY_HOW, CENTER, HOW, NOT_PA, RESULT

BASE_MODEL = Path(__file__).parents[1] / "models" / "base.onnx"
SURE = 0.7  # 확률이 이보다 낮은 항목은 사람이 확인하도록 표시한다


def _softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class Model:
    def __init__(self, path=BASE_MODEL):
        self.session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.names = [o.name for o in self.session.get_outputs()]

    def probs(self, inputs):
        """{항목: (칸 수, 종류 수) 확률}"""
        out = self.session.run(None, {"cells": np.asarray(inputs, np.float32) / 255})
        return {n: _softmax(z) for n, z in zip(self.names, out)}


def decode(p, i):
    """i번째 칸의 확률 -> 라벨 형식"""
    unsure = []

    def top(head, names, field):
        v = p[head][i]
        k = int(v.argmax())
        if v[k] < SURE:
            unsure.append(field)
        return names[k]

    center, result = top("center", CENTER, "center"), top("result", RESULT, "result")
    if center in NOT_PA and result == "empty" or center in ("end", "sub"):
        return {"pa": False, "center": None if center == "none" else center, "unsure": unsure}
    if result == "empty":  # 가운데 표시는 있는데 결과가 비었다고 읽음: 다음으로 그럴듯한 결과를 쓰고 표시
        result = RESULT[1 + int(p["result"][i][1:].argmax())]
        unsure.append("result")
    cell = {"pa": True, "result": "single" if result == "hit" else result,
            "center": None if center == "none" else center}
    for b in BASES:
        how = top(b, HOW, b)
        if how == "none":
            cell[b] = None
            continue
        by = None
        if how in BY_HOW:
            by = 1 + int(p[b + "_by"][i][1:].argmax())
            if p[b + "_by"][i][by] < SURE:
                unsure.append(b)
        cell[b] = {"how": how, "by": by}
    cell["unsure"] = sorted(set(unsure))
    return cell


def read_sheet(grid, model=None):
    """[(열 번호(0부터), 판독 결과)]. 필기가 없는 열은 뺀다."""
    model = model or Model()
    inputs = cells.cell_inputs(grid)
    keys = list(inputs)
    p = model.probs(np.stack([inputs[k] for k in keys]))
    out = {}
    for i, (col, row) in enumerate(keys):
        out.setdefault(col, {"header": {}, "cells": {}})["cells"][f"r{row + 1}"] = decode(p, i)
    readings = [(c, r) for c, r in sorted(out.items()) if any(v["pa"] for v in r["cells"].values())]
    return trace.refine_all(grid, readings)
