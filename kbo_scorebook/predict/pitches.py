"""투구 기호 지도 -> 투구 순서. 볼카운트 규칙으로 헷갈리는 기호를 고르고, 맞지 않는 칸은 확인하도록 표시한다."""
from pathlib import Path

import cv2
import numpy as np

from ..core import pitches as P
from ..core.cells import RED_BYTE, redness
from .text import session

BASE_MODEL = Path(__file__).parents[1] / "models" / "pitches.onnx"
CHANGE_MODEL = BASE_MODEL.with_name("change.onnx")
LOW = 0.18    # 이보다 흐린 봉우리는 보지 않는다
DOUBT, COLOR_DOUBT = (.1, .8), .2  # 흑백 교체선의 확률이 이 사이면 확인하도록 표시한다. 놓치면 두 투수의 공이 합쳐지므로 아래쪽을 넓게 잡는다. 컬러는 색으로 가리니 그럴 필요가 없다
MARGIN = 1.0  # 두 번째로 그럴듯한 판독보다 이만큼(로그 확률) 앞서지 않으면 확인하도록 표시한다
SHIFTS = ((0, 0), (0, -4), (0, 4), (-4, 0), (4, 0))
# 모델이 둘일 때 읽는 차례: (이만큼 앞서면 그만 읽는다, [(모델, 민 방향)]). 두 모델이 번갈아 네 방향을 나눠 맡는다
STEPS = (2.5, ((0, 1), (0, 4), (1, 2), (1, 3))), (1.5, ((0, 2), (0, 3), (1, 1), (1, 4)))
BLANK = .03  # 처음 읽었을 때 어떤 기호의 확률도 이보다 낮으면 빈 칸이다. 이런 칸은 여러 번 읽어도 LOW에 못 미친다
NO_CHANGE = .025  # 교체선도 마찬가지로, 처음에 이보다 낮으면 여러 번 읽어도 DOUBT에 못 미친다
EVENTS = ("P1", "P2", "P3", "C")  # 투구가 아닌 표시
STRIKES, BALLS = ("S", "W", "BW"), ("B", "V")
# 규칙에 어긋난 기록도 실제로 있으므로(볼넷인데 볼이 3개만 적힌 칸 등) 막지 않고 불리하게만 한다
BREAK = np.log(.04)


def files():
    second = Path(BASE_MODEL).with_name("pitches2.onnx")
    return [BASE_MODEL, *([second] if second.exists() else [])]


class PitchModel:
    """path: 모델 파일. 쉼표로 둘을 적으면 확률을 평균 낸다. 적지 않으면 기본 모델(짝 pitches2.onnx가 옆에 있으면 함께)"""

    def __init__(self, path=None):
        self.sessions = [session(p) for p in (str(path).split(",") if path else files())]

    def maps(self, inputs, results=None):
        """조금씩 밀어 여러 번 읽고 평균 낸다. 첫 번에 기호가 전혀 안 보이면 한 번으로 끝낸다.
        results(칸마다의 타석 결과)를 주면, 모델이 둘일 때 읽는 도중에 답이 뚜렷해진 칸도 거기서 끝낸다."""
        x, pair = np.asarray(inputs), len(self.sessions) == 2
        total, n = self._sum(x, [(k, 0) for k in range(len(self.sessions))]), len(self.sessions)
        out = total / n
        rest = np.nonzero(out[:, :len(P.NAMES)].max(axis=(1, 2, 3)) >= BLANK)[0]
        steps = STEPS if pair else ((0, [(k, i) for k in range(n) for i in range(1, len(SHIFTS))]),)
        for enough, reads in steps:
            if pair and results is not None:
                rest = np.array([i for i in rest if not _clear(decode(peaks(out[i]), results[i]), enough)], int)
            if not len(rest):
                break
            total[rest] += self._sum(x[rest], reads)
            n += len(reads)
            out[rest] = total[rest] / n
        return out

    def _sum(self, x, reads):
        """reads: [(모델 번호, SHIFTS의 번호)]"""
        out = 0
        for k, i in reads:
            dy, dx = SHIFTS[i]
            z = self.sessions[k].run(None, {"strips": np.roll(x, (dy, dx), (2, 3)).astype(np.float32) / 255})[0]
            out = out + np.roll(1 / (1 + np.exp(-z)), (-dy // P.STRIDE, -dx // P.STRIDE), (2, 3))
        return out


def _clear(d, enough):
    """더 읽어도 답과 확인 표시가 바뀌지 않을 만큼 뚜렷한지"""
    return not d["unsure"] and d["margin"] > enough and all(abs(o[1] - .5) > .25 for o in d["found"])


class ChangeModel:
    """투수 교체선을 모양으로 찾는다. 흑백 기록지처럼 색으로 가릴 수 없거나 타석 도중에 바뀐 경우에 쓴다."""

    def __init__(self, path=None):
        self.session = session(path or CHANGE_MODEL)

    def probs(self, inputs):
        """(칸마다 새 타자부터 바뀌었을 확률, [(타석 도중에 바뀌었을 확률, 가로지른 높이)])"""
        x = np.asarray(inputs).astype(np.float32) / 255
        top, rows = self._sum(x, (0,))
        rest = np.nonzero(np.maximum(top, 1 - rows[:, 0]) >= NO_CHANGE)[0]
        if len(rest):
            for a, more in zip((top, rows), self._sum(x[rest], (-4, 4))):
                a[rest] = (a[rest] + more) / 3
        mid = []
        for p in rows:
            k = int(np.argmax(p[1:]))
            a, b = max(0, k - 1), min(len(p) - 1, k + 2)
            w = p[1:][a:b]
            mid.append((float(1 - p[0]), float((w * (np.arange(a, b) * 8 + 4)).sum() / max(w.sum(), 1e-9))))
        return top, mid

    def _sum(self, x, shifts):
        top, rows = 0, 0
        for dx in shifts:
            z = self.session.run(None, {"strips": np.roll(x, dx, 3)})[0]
            e = np.exp(z[:, 1:] - z[:, 1:].max(axis=1, keepdims=True))
            top, rows = top + 1 / (1 + np.exp(-z[:, 0])), rows + e / e.sum(axis=1, keepdims=True)
        return top, rows


def is_grey(inputs):
    """붉은 글씨가 없는 기록지(흑백 복사본)인지"""
    return np.mean([(x[1] > 70).mean() for x in inputs]) < 2e-4


def red_edges(grid, col, row):
    """칸의 붉은 선이 덮은 비율: (왼쪽 칸 윗변의 끝, 윗변, 윗변의 뒤 절반, 왼쪽 변). 투구란 둘레가 아니라 칸 전체를 본다."""
    (x0, x1), (y0, y1) = grid.cols[col], grid.rows[row]
    w, h = x1 - x0, y1 - y0
    left, up = max(0, round(x0 - .45 * w)), max(0, round(y0 - .12 * h))
    red = cv2.LUT(redness(grid.image[up:round(y0 + .75 * h), left:round(x1)]), RED_BYTE) > 70
    x, y, a, b = round(x0) - left, round(y0) - up, max(0, round(x0 - .12 * w) - left), round(x0 + .05 * w) - left
    top, side = red[:round(y0 + .12 * h) - up].any(axis=0), red[y:, a:b].any(axis=1)
    share = lambda v: float(v.mean()) if v.size else 0.0
    return share(top[:a]), share(top[x:]), share(top[x:][(len(top) - x) // 2:]), share(side)


def red_change(edges):
    """(새 타자부터 교체인지, 확인이 필요한지. None이면 투구 모델이 교체로 보았을 때만 필요하다). 교체선은 칸의 왼쪽 위 모서리에서 시작해 윗변과 왼쪽 변을 따라 긋는다. 모르면 None

    실제 컬러 기록지에서 교체 칸은 두 변 모두 .26을 넘었고, 다른 칸은 둘 가운데 하나가 늘 .06 아래였다."""
    before, top, back, side = edges
    came = before > .5 and back < .15  # 왼쪽 칸에서 이어져 와 끊긴 선. 앞 이닝 칸의 교체선이 넘어온 끝자락이다
    if top > .22 and side > .35:
        return True, came
    if came and side < .15 or side > .35 and top < .1:  # 왼쪽 세로선만 있는 것은 타자 교체나 위 칸에서 내려온 꼬리다
        return False, False
    if top > .22:  # 윗선만 있다. 실제 컬러 100장에서 이런 칸은 모두 끝자락이나 글씨였고 교체는 없었다
        return False, side > .12 or None
    return None, min(top, side) > .12


def red_rows(x):
    """투구란을 가로지르는 붉은 선이 있을 만한 높이(지도의 줄마다 참·거짓)"""
    strip = x[1][:, x[2][0] > 0] > 70
    wide = np.array([strip[max(0, y - 8):y + 8].any(axis=0).mean() for y in range(0, P.HEIGHT, P.STRIDE)])
    return wide > .4


def add_change(m, found):
    """투수 교체를 놓치지 않게, 교체선이 분명하면 칸 맨 위에 교체 표시를 더한다."""
    if found:
        c, top = P.NAMES.index("C"), max(2, P.HEIGHT // P.STRIDE // 12)
        if m[c, :top + 3].max() < .9:
            m = m.copy()
            m[c, :top + 3] = 0
            m[:len(P.NAMES), 0, m.shape[2] // 2] = 0
            m[c, 0, m.shape[2] // 2] = .95
    return m


def add_crossing(found, y):
    """타석 도중 교체를 가로지른 높이에 맞는 투구 사이에 넣는다. 넘쳐 쓴 투구는 모두 그 뒤에 던진 것이다."""
    c = P.NAMES.index("C")
    kinds = np.zeros(len(P.NAMES))
    kinds[c] = .95
    kind = lambda o: P.NAMES[int(np.argmax(o[0]))]
    # 가로지른 선 자체를 견제 표시로 읽은 것은 뺀다
    found = [o for o in found if not (kind(o) == "C" and o[4] >= 3) and not (kind(o)[0] == "P" and abs(o[4] - y / P.STRIDE) <= 3)]
    k = sum(o[2] <= .5 and o[4] < y / P.STRIDE for o in found)
    return found[:k] + [(kinds, 0.0, 0.0, P.WIDTH // P.STRIDE // 2, int(y // P.STRIDE))] + found[k:]


def peaks(m, low=None):
    """[(종류별 확률, 가로선, 넘침, x, y)] 적은 순서대로. 투구란은 위에서 아래로, 넘친 것은 아래에서 위로 적는다."""
    n = len(P.NAMES)
    top = m[:n].max(axis=0)
    spots = np.argwhere((top == cv2.dilate(top, np.ones((3, 3)))) & (top > (low or LOW)))
    out = []
    for y, x in sorted(spots, key=lambda q: -top[q[0], q[1]]):
        if any(abs(y - o[4]) <= 2 and abs(x - o[3]) <= 2 for o in out):
            continue  # 한 기호에 봉우리가 둘
        kinds = m[:n, max(0, y - 1):y + 2, max(0, x - 1):x + 2].max(axis=(1, 2))
        out.append((kinds, float(m[P.TICK, y, x]), float(m[P.OVER, y, x]), int(x), int(y)))
    return sorted(out, key=lambda o: (o[2] > .5, -o[4] if o[2] > .5 else o[4]))


def _step(state, k):
    """볼카운트를 한 칸 옮긴다. (새 상태, 규칙 위반 여부)"""
    b, s, end = state
    if k in EVENTS:
        return state, False
    broken = end is not None
    if k in BALLS:
        b += 1
    elif k in STRIKES:
        s += 1
    elif k == "F":
        s = min(2, s + 1)
    elif k == "BF":
        s += 1
    end = "X" if k == "X" else "H" if k == "H" else "B" if b >= 4 else "K" if s >= 3 else None
    return (min(b, 4), min(s, 3), end), broken


def _fits(state, last, result):
    """타석 결과와 마지막 투구가 맞는지. result가 None이면(타석이 아닌 칸) 모두 맞다."""
    end = state[2]
    if result is None:
        return True
    if last is None:  # 타석인데 투구가 없다
        return result == "intentional_walk"
    if result == "walk":
        return end == "B"
    if result == "intentional_walk":
        return end in ("X", "B")
    if result == "strikeout":
        return end == "K"
    if result == "hit_by_pitch":
        return last == "B"
    return end == "H"


def decode(found, result=None):
    """봉우리들 가운데 확률과 볼카운트 규칙을 함께 따져 가장 그럴듯한 투구 순서를 고른다."""
    if result is None:  # 타석이 아닌 칸은 대부분 비어 있으므로 또렷한 것만 읽는다
        found = [o for o in found if o[0].max() > .5]
    beam = {((0, 0, None), None): [(0.0, [])]}
    for o in found:
        kinds, new = o[0], {}
        options = [(None, np.log(max(1e-3, 1 - kinds.sum())))]
        options += [(P.NAMES[i], np.log(kinds[i])) for i in np.argsort(-kinds)[:4] if kinds[i] > .02]
        for (state, last), paths in beam.items():
            for k, w in options:
                if k is None:
                    key = (state, last)
                else:
                    after, broken = _step(state, k)
                    key, w = (after, k if k not in EVENTS else last), w + (BREAK if broken else 0)
                new.setdefault(key, []).extend((v + w, seq if k is None else seq + [(k, o)]) for v, seq in paths)
        beam = {k: sorted(v, key=lambda q: -q[0])[:3] for k, v in new.items()}
    ends = sorted(((v + (0 if _fits(*key, result) else BREAK), key, seq) for key, paths in beam.items() for v, seq in paths),
                  key=lambda q: -q[0])
    best, (state, last), seq = ends[0]
    names = [k for k, _ in seq]
    margin = best - max((v for v, _, q in ends[1:] if [k for k, _ in q] != names), default=-np.inf)
    out = [{"kind": k, "running": o[1] > .5, "at": [o[3], o[4]],
            "sure": bool(o[0][P.NAMES.index(k)] >= .5 * o[0].sum() and abs(o[1] - .5) > .1)} for k, o in seq]
    ok = _fits(state, last, result) and not any(_broken(seq)) and margin > MARGIN
    return {"pitches": out, "count": sum(p["kind"] in P.PITCHES for p in out), "margin": round(float(min(margin, 99)), 2),
            "unsure": not ok or not all(p["sure"] for p in out), "found": found}


def seen(found):
    """모델이 본 봉우리들을 저장할 수 있게 줄인 것: [({종류: 확률}, 가로선일 확률, 아무것도 아닐 확률)]"""
    return [[{k: round(float(v), 4) for k, v in zip(P.NAMES, o[0]) if v > 1e-3}, round(float(o[1]), 3), round(max(0.0, float(1 - o[0].sum())), 4)] for o in found]


def _broken(seq):
    state = (0, 0, None)
    for k, _ in seq:
        state, bad = _step(state, k)
        yield bad


def text(cell):
    """사람과 시험용 짧은 표기. 가로선은 그 투구 뒤에 '-' 를 붙인다."""
    return " ".join(p["kind"] + ("-" if p["running"] else "") for p in cell["pitches"])


def read_pitches(grid, results=None, model=None, cols=None):
    """{(열, 행): decode 결과}. results: {(열, 행): 타석 결과}. cols: 읽을 열(기본: 모두)"""
    model, inputs = model or PitchModel(), P.strip_inputs(grid)
    keys = [k for k in inputs if cols is None or k[0] in cols]
    if not keys:
        return {}
    x = np.stack([inputs[k] for k in keys])
    maps = model.maps(x, [(results or {}).get(k) for k in keys])
    top, mid = ChangeModel().probs(x) if CHANGE_MODEL.exists() else (np.zeros(len(x)), [(0.0, 0.0)] * len(x))
    grey = is_grey(inputs.values())
    low = DOUBT[0] if grey else COLOR_DOUBT
    doubt = set()
    if not grey:  # 붉은 펜이 있으면 교체선은 색으로 가리는 쪽이 확실하다. 검은 가로선은 주루다
        shape = [red_change(red_edges(grid, *k)) for k in keys]
        top = [float(v is True) for v, _ in shape]
        maps, c, upper = maps.copy(), P.NAMES.index("C"), max(2, P.HEIGHT // P.STRIDE // 12) + 3
        for i, v in enumerate(x):
            red = red_rows(v)
            change, unsure = shape[i]
            if unsure or (change is None or unsure is None) and maps[i, c, :upper].max() > .3:
                doubt.add(keys[i])  # 투구 모델만 교체로 보았다. 색이 바랜 사진일 수 있다
            if change is False:
                maps[i, c, :upper] *= .1
            maps[i, c, upper:][~red[upper:]] *= .1
            if mid[i][0] > .5 and not red[min(len(red) - 1, int(mid[i][1] // P.STRIDE))]:
                mid[i] = (.5, mid[i][1])  # 교체로 세지 않고 확인 표시만 남긴다
    out = {}
    for k, m, p, (q, y) in zip(keys, maps, top, mid):
        result = (results or {}).get(k)
        d = decode(peaks(m), result)
        if max(p, q) > low and (d["count"] or result):  # 교체는 타석이 있는 칸에만 적는다
            found = peaks(add_change(m, p > .5))
            d = decode(add_crossing(found, y) if q > .5 else found, result)
            d["unsure"] = d["unsure"] or any(low < v < DOUBT[1] for v in (p, q))
        d["unsure"] = d["unsure"] or k in doubt and bool(d["count"] or result)
        out[k] = d
    return out


def from_text(s):
    """text의 반대. 뒤에 ?가 있으면 확인이 필요한 칸"""
    words = s.split()
    out = [{"kind": w.rstrip("-"), "running": w.endswith("-")} for w in words if w != "?"]
    return {"pitches": out, "count": sum(p["kind"] in P.PITCHES for p in out), "unsure": "?" in words}


def in_order(grid, readings, pas, model=None, read=None):
    """투구가 있거나 투수가 바뀐 칸을 경기 순서대로. read를 주면 grid는 없어도 된다. 타석이 끝나지 않은 칸(주자 아웃으로 이닝 종료 등)도 넣는다."""
    inning, due = {p.column: p.inning for p in pas}, {}
    for p in pas:
        due.setdefault(p.column, p.slot)
    results = {(c, int(r[1:]) - 1): v.get("result") if v.get("pa") else None
               for c, reading in readings for r, v in reading["cells"].items()}
    read = read_pitches(grid, results, model, set(inning)) if read is None else read
    n = len(grid.rows) if grid else max((len(r["cells"]) for _, r in readings), default=1)
    rows = [{"inning": inning[c], "column": c, "slot": r + 1, "result": results.get((c, r)), "text": text(v), **v}
            for (c, r), v in read.items() if c in inning and (v["pitches"] or results.get((c, r)))]
    return _to_next(sorted(rows, key=lambda q: (q["inning"], q["column"], (q["slot"] - due[q["column"]]) % n)))


def _to_next(rows):
    """칸의 맨 끝에서 찾은 교체선은 다음 타자 칸의 윗선이다. 그대로 두면 다음 칸의 교체와 함께 두 번 세어 한 개도 안 던진 투수가 생긴다."""
    for q, after in zip(rows, rows[1:]):
        if len(q["pitches"]) > 1 and q["pitches"][-1]["kind"] == "C":
            mark = q["pitches"][-1]
            q["pitches"] = q["pitches"][:-1]
            q["text"] = text(q)
            if not after["pitches"] or after["pitches"][0]["kind"] != "C":
                after.update(pitches=[mark, *after["pitches"]], unsure=True)
                after["text"] = text(after)
    return rows


def by_pitcher(rows):
    """교체 표시로 나눈 투수별 투구수. 타석 도중에 바뀌면 그 앞뒤 투구를 나눠 센다."""
    def new(q):
        return {"pitches": 0, "kinds": dict.fromkeys(P.PITCHES, 0), "batters": 0, "unsure": 0,
                "from": f"{q['inning']}회 {q['slot']}번 타자"}
    out = []
    for q in rows:
        if not out:
            out.append(new(q))
        for p in q["pitches"]:
            if p["kind"] == "C" and (out[-1]["pitches"] or out[-1]["batters"]):
                out.append(new(q))
            elif p["kind"] in P.PITCHES:
                out[-1]["pitches"] += 1
                out[-1]["kinds"][p["kind"]] += 1
        out[-1]["batters"] += bool(q["result"])  # 도중에 바뀌면 끝낸 투수에게 센다
        out[-1]["unsure"] += q["unsure"]
    return out
