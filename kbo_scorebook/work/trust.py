"""모델과 AI가 다르게 읽은 칸을 종류로 나누고, 사람이 고른 답으로 종류마다 누가 맞는지 센다.

어느 종류에서 한쪽이 거의 늘 맞는다고 확인되면, 사람이 아직 보지 않은 같은 종류의 칸은 그쪽 값으로 정한다.
근거는 이 작업에서 사람이 고른 답뿐이다. 미리 정해 둔 종류는 없다.
"""
import hashlib
import math

import numpy as np

from ..predict import pitches
from . import queue, truth

WRONG = .03  # 틀리는 비율이 95% 확률로 이보다 낮다고 볼 수 있어야 한다. 하나도 안 틀리면 125칸쯤에서 켜진다
GAMES = 20   # 한두 경기의 글씨만 보고 정하지 않는다
FLOOR = 1e-3


def interval(bad, n):
    """틀린 비율의 95% 범위(윌슨)"""
    if not n:
        return 0.0, 1.0
    p, z = bad / n, 1.96
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (mid - half) / (1 + z * z / n)), min(1.0, (mid + half) / (1 + z * z / n))


def likely(seen, result, strip):
    """(모델이 본 봉우리들에서 이 투구 순서가 나올 로그 확률, 볼카운트와 타석 결과에 맞는지)"""
    words = [(w.rstrip("-"), w.endswith("-")) for w in strip.split()]
    best = np.full(len(words) + 1, -np.inf)
    best[0] = 0
    for kinds, tick, none in seen:
        new = best + math.log(max(FLOOR, none))
        for j, (k, line) in enumerate(words):
            t = min(.99, max(.01, tick))
            new[j + 1] = max(new[j + 1], best[j] + math.log(max(FLOOR, kinds.get(k, 0))) + math.log(t if line else 1 - t))
        best = new
    state, last, broken = (0, 0, None), None, 0
    for k, _ in words:
        state, bad = pitches._step(state, k)
        broken += bad
        last = k if k not in pitches.EVENTS else last
    fits = pitches._fits(state, last, result)
    return float(best[-1]) + (broken + (not fits)) * pitches.BREAK, fits and not broken


def sort(q):
    """이 칸의 종류. 모델과 AI의 답이 다 있고 서로 다를 때만. 아니면 None"""
    if q["ai"] is None or queue.agreed(q):
        return None
    key = q.get("by"), q["id"], q["model"], q["ai"], q.get("result"), len(q.get("seen") or ()), q.get("first"), q.get("tally")
    if key not in _known:
        by = f"[{q['by']}] " if q.get("by") else ""
        if queue.same(q, q["ai"], q["model"]):
            _known[key] = by + "투구: 다시 물었을 때만 모델과 같음"
        else:
            again = "" if "first" not in q else "두 번 물어 같은 답, " if queue.same(q, q["first"], q["ai"]) else "두 번 물어 다른 답, "
            _known[key] = by + again + _sort(q)  # AI마다 잘 읽는 것이 다르니 따로 센다
    return _known[key]


_known = {}  # 검수 화면이 몇 초마다 모든 칸을 다시 본다


def _sort(q):
    model, ai = q["model"], q["ai"]
    if q["kind"] != "투구":
        return f"{q['kind']} {q['field']}: " + ("AI가 모름" if ai == "?" else "모델이 모름" if model == "?" else "서로 다름")
    if q.get("seen") is None:
        return "투구: AI가 모름" if ai == "?" else "투구: 서로 다름"
    sure, fits = likely(q["seen"], q["result"], model)
    rule = lambda ok: "맞음" if ok else "어긋남"
    if ai == "?":
        return f"투구: AI가 모름, 규칙에 모델 {rule(fits)}"
    changes = lambda s: [i for i, w in enumerate(w for w in s.split() if w[0] != "P") if w == "C"]
    if changes(ai) != changes(model):
        return "투구: 투수 교체가 다름"
    if q.get("tally"):  # 던진 수가 서로 다르고, 기존 기록의 투구수가 한쪽 편을 든다
        return "투구: 기존 투구수와 맞는 쪽이 " + ("AI" if q["tally"] == "ai" else "모델")
    other, right = likely(q["seen"], q["result"], ai)
    rules = f"규칙에 모델 {rule(fits)} AI {rule(right)}"
    a, b = ai.split(), model.split()
    if len(a) == len(b) and a[:-1] == b[:-1] and {a[-1], b[-1]} == {"H", "W"}:
        return f"투구: 마지막이 H인지 W인지만 다름, {rules}"
    gap = sure - other
    return f"투구: {rules}, 모델이 보기에 AI의 답이 " + ("비슷함" if gap <= 1 else "조금 덜함" if gap <= 2 else "꽤 덜함" if gap <= 8 else "아님")


def count(games, sampled=None, known=None):
    """{경기: {종류: [사람이 본 칸, AI가 맞은 칸, 모델이 맞은 칸]}}. games: {경기: 항목들}. sampled: 표본에서 사람이 고른 값. known: truth.load로 읽은 정답"""
    out = {}
    for g, items in games.items():
        for q in items:
            right = (sampled or {}).get(q["id"], q["human"])
            kind = sort(q) if right not in (None, "?") else None
            if right is None and known and q["kind"] == "투구" and (v := truth.find(known, g, q["key"])) is not None:
                kind = sort(q) if truth.fair(q, known) else None
                if kind:
                    n = out.setdefault(g, {}).setdefault(kind, [0, 0, 0])
                    n[0], n[1], n[2] = n[0] + 1, n[1] + truth.same(q["ai"], v, known), n[2] + truth.same(q["model"], v, known)
                continue
            if kind:
                n = out.setdefault(g, {}).setdefault(kind, [0, 0, 0])
                n[0] += 1
                n[1] += queue.same(q, q["ai"], right)
                n[2] += queue.same(q, q["model"], right)
    return out


def add(folders):
    """폴더마다 센 것을 모아 {종류: [본 칸, AI, 모델, 경기 수]}. 같은 이름의 경기는 같은 사진으로 보고 많이 센 쪽 하나만 넣는다."""
    best, out = {}, {}
    for games in folders:
        for g, kinds in games.items():
            if g not in best or sum(n[0] for n in kinds.values()) > sum(n[0] for n in best[g].values()):
                best[g] = kinds
    for kinds in best.values():
        for kind, n in kinds.items():
            out[kind] = [a + b for a, b in zip(out.get(kind, (0, 0, 0, 0)), (*n, 1))]
    return out


def winner(n):
    """이 종류에서 믿을 쪽: 'ai', 'model' 또는 None"""
    if n[3] < GAMES:
        return None
    return next((who for who, right in (("ai", n[1]), ("model", n[2])) if interval(n[0] - right, n[0])[1] <= WRONG), None)


def proven(table):
    """{확인된 종류: 믿을 쪽}"""
    return {k: who for k, n in table.items() if (who := winner(n))}


def mark(items, table):
    """확인된 종류의 칸에 정한 값(rule)을 적는다. 사람이 본 칸에도 적지만 사람의 값이 우선한다."""
    good = proven(table)
    for q in items:
        q.pop("rule", None)
        who = good.get(sort(q)) if good else None
        if who and q[who] != "?":
            q["rule"] = q[who]


def teach(items, table):
    """{항목: 차례}. 남은 칸이 많은 종류는 여러 경기에서 고루 뽑은 칸부터 사람에게 보인다. 확인되면 나머지는 보지 않아도 된다."""
    left, out = {}, []
    for q in items:
        if q["sort"] and q["human"] is None:
            left.setdefault(q["sort"], []).append(q["id"])
    for kind, ids in sorted(left.items(), key=lambda v: -len(v[1])):
        n = table.get(kind, [0, 0, 0, 0])
        need = max(20, 130 - n[0])
        hopeless = n[0] >= 30 and max(n[1], n[2]) < .95 * n[0]
        if len(ids) > 2 * need and not hopeless:
            out += sorted(ids, key=lambda i: hashlib.sha256(i.encode()).digest())[:need]
    return {i: k for k, i in enumerate(out)}


def report(table, waiting):
    """종류마다 한 줄. waiting: {종류: 남은 칸}"""
    out = []
    for kind in sorted({*table, *waiting}, key=lambda k: -waiting.get(k, 0) - table.get(k, [0])[0]):
        n = table.get(kind, [0, 0, 0, 0])
        who = winner(n)
        state = f"{'AI' if who == 'ai' else '모델'} 값으로 자동 확정" if who else f"남은 칸 {waiting.get(kind, 0)}"
        out.append(f"  {kind} | 답을 아는 {n[0]}칸({n[3]}경기) 중 AI {n[1]}, 모델 {n[2]} 맞음 | {state}")
    return "\n".join(out)
