"""칸별 확률과 야구 규칙을 함께 써서 기록지 전체에서 가장 그럴듯한 판독을 고른다.

규칙: 한 열의 타석은 타순대로 이어지고 다음 열은 그다음 타자부터 시작한다. I·II·III은 한 열에 한 번씩만 나온다.
진루·타점의 타순은 그 주자보다 뒤에 친 타자이고, 2루→3루→홈 순서로 뒤로 간다.
"""
from itertools import product

import numpy as np

from ..core.labels import BASES, BY_HOW, CENTER, HOW, NOT_PA, RESULT

FLOOR = 1e-4  # 모델이 틀렸다고 해도 이 이상 벌하지 않는다(규칙의 예외와 모델의 과신에 대비)
BY_FLOOR = 0.02
ARROW_WITHOUT_RBI = np.log(0.2)  # 한 플레이로 홈까지 왔는데 타점이 아닌 경우는 드물다
REACHED = ("hit", "walk", "intentional_walk", "hit_by_pitch", "error", "fielders_choice", "home_run")
OUTS = tuple(CENTER.index(c) for c in ("I", "II", "III"))
LIVE = [i for i, c in enumerate(CENTER) if c not in NOT_PA]
OFF = [i for i, c in enumerate(CENTER) if c in NOT_PA]
SCORED = {CENTER.index(c) for c in ("earned", "unearned", "half")}


def _log(p):
    return np.log(np.maximum(p, FLOOR))


def _best_centers(rows):
    """rows: 타석마다 center 로그 확률. 앞의 0, 1, 2 … 타석까지 I·II·III이 겹치지 않는 가장 좋은 조합 [(점수, 번호들)]"""
    free = [i for i in LIVE if i not in OUTS]
    states = {0: (0.0, ())}  # 쓴 아웃 번호(비트) -> (점수, 번호들)
    out = [states[0]]
    for r in rows:
        top = max(free, key=lambda i: r[i])
        new = {}
        for used, (score, path) in states.items():
            for c in (top, *OUTS):
                bit = 1 << OUTS.index(c) if c in OUTS else 0
                if used & bit:
                    continue
                cand = (score + r[c], path + (c,))
                if used | bit not in new or cand[0] > new[used | bit][0]:
                    new[used | bit] = cand
        states = new
        out.append(max(states.values()))
    return out


def batting_order(p, shape):
    """열마다 (첫 타순, 타석 수, center 번호들). p의 순서는 열 우선."""
    cols, n = shape
    center, result = (_log(p[h]).reshape(cols, n, -1) for h in ("center", "result"))
    live = result[..., 1:].max(axis=2)
    off = center[..., OFF].max(axis=2) + result[..., 0]
    slots = 9
    states = {None: (0.0, ())}  # 다음에 칠 타순 -> (점수, 열별 선택). None은 아직 시작 전
    for c in range(cols):
        choice = {}
        starts = [_best_centers([center[c, (s + k) % slots] for k in range(slots) if (s + k) % slots < n]) for s in range(slots)]
        for start, size in product(range(slots), range(1, slots + 1)):
            order = [(start + k) % slots for k in range(size)]
            seen = [s for s in order if s < n]  # 사진에서 잘린 타순은 점수에 넣지 않는다
            score, best = starts[start][len(seen)]
            score += sum(live[c, s] for s in seen) + sum(off[c, s] for s in range(n) if s not in order)
            choice[start, size] = score, dict(zip(seen, best)), order
        empty = float(off[c].sum())
        new = {}
        for nxt, (score, path) in states.items():
            options = [(nxt, score + empty, None)]
            options += [((s + k) % slots, score + v[0], v) for (s, k), v in choice.items() if nxt in (None, s)]
            for key, total, v in options:
                if key not in new or total > new[key][0]:
                    new[key] = total, path + (v,)
        states = new
    return max(states.values(), key=lambda s: s[0])[1]


def later_batters(chosen, col, row):
    """이 타석 뒤에 같은 이닝에서 친 타순(1부터). 아홉 명이 다 친 열은 다음 열로 이어질 수 있다."""
    order = chosen[col][2]
    k = order.index(row)
    out = order[k + 1:]
    if len(order) == 9 and col + 1 < len(chosen) and chosen[col + 1]:
        out = out + chosen[col + 1][2][:k]
    return [s + 1 for s in out]


def best_result(p, i, center):
    """아웃 표시가 있으면 타자 아웃일 때가 많고, 주자로 살았으면 타자 아웃일 수 없다."""
    q = np.array(p["result"][i], float)
    q[0] = 0
    if CENTER[center] in ("I", "II", "III"):
        q[[RESULT.index(r) for r in REACHED]] *= 0.3
    else:
        q[[RESULT.index(r) for r in ("out", "sac_fly")]] *= 0.05
    return int(q.argmax())


def moves(p, i, center, after):
    """진루 세 곳의 (종류, 타순). after: 이 주자보다 뒤에 친 타순(1부터, 친 순서대로)"""
    hows = [_log(p[b][i]) for b in BASES]
    bys = []
    for b in BASES:  # 가능한 타순 안에서만 비교한다. 숫자를 못 읽었다고 진루 종류까지 의심하지 않는다
        q = np.maximum(p[b + "_by"][i], BY_FLOOR)
        bys.append(np.log(q / max(q[list(after)].max(), BY_FLOOR)) if after else np.log(q))
    states = {(0, None): (0.0, ())}  # (after에서 지금까지 온 위치, 마지막으로 적힌 종류) -> (점수, 선택)

    def keep(new, key, score, path):
        if key not in new or score > new[key][0]:
            new[key] = score, path

    for b, (how, by) in enumerate(zip(hows, bys)):
        new = {}
        for (at, last), (score, path) in states.items():
            for h, name in enumerate(HOW):
                s = score + how[h]
                if b == 2 and name in ("advance", "rbi") and center not in SCORED:
                    continue
                if name in BY_HOW:
                    for k in range(at, len(after)):
                        keep(new, (k, name), s + by[after[k]], path + ((name, after[k]),))
                    continue
                if name == "arrow" and b == 2 and last == "advance":
                    s += ARROW_WITHOUT_RBI
                keep(new, (at, last if name in ("none", "arrow") else name), s, path + ((name, None),))
        states = new
    return max(states.values(), key=lambda s: s[0])[1]
