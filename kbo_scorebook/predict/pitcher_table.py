"""투수 기록표를 읽고, 표 안의 계산과 투구 판독 결과로 검산한다."""
import numpy as np

from ..core import pitcher_table, text as T
from . import names, text

SURE = .8
# 한 투수에게 드물게 생기는 기록은 하나 늘 때마다 이만큼(로그 확률) 덜 믿는다
RARE = {"bk": 1.5, "ibb": 1.5, "sh": .8, "sf": .8, "hbp": .8, "wp": .8, "hr": .6}
NUMBERS = ("ip", "third", *pitcher_table.FULL)
TITLES = {"ip": "이닝", "third": "/3", "batters": "타자", "pitches": "투구수", "ab": "타수", "hits": "피안타", "hr": "피홈런",
          "sh": "희타", "sf": "희비", "bb": "4구", "ibb": "고의4구", "hbp": "사구", "so": "탈삼진", "wp": "폭투", "bk": "보크",
          "r": "실점", "er": "자책점"}


def _value(s):
    """'.'이나 빈칸은 0. 점이 섞인 숫자는 얼룩으로 보고 숫자만 쓴다."""
    s = s.replace(".", "")
    return int(s) if s else 0


def _candidates(found, key):
    """[(값, 로그 확률)]. 같은 값('.', '0', 빈칸)은 합친다."""
    top = {"third": 2, "ip": 15, "pitches": 200, "batters": 60}.get(key, 40)
    best = {}
    for s, v in found:
        n = _value(s)
        if n <= top:
            best[n] = np.logaddexp(best.get(n, -np.inf), v - RARE.get(key, 0) * n)
    v = np.array(list(best.values()))
    v -= np.logaddexp.reduce(v)
    return sorted(zip(best, v), key=lambda q: -q[1])[:6]


def _balance(cand):
    """타자 = 타수 + 희타 + 희비 + 4구 + 사구 가 맞는 가장 그럴듯한 값과 점수"""
    keys = [k for k in ("ab", "sh", "sf", "bb", "hbp") if k in cand]
    sums = {0: (0.0, {})}
    for k in keys:
        new = {}
        for s, (v, pick) in sums.items():
            for n, w in cand[k]:
                if s + n not in new or new[s + n][0] < v + w:
                    new[s + n] = (v + w, {**pick, k: n})
        sums = new
    fits = [(sums[n][0] + w, {**sums[n][1], "batters": n}) for n, w in cand["batters"] if n in sums]
    return max(fits, key=lambda q: q[0]) if fits else (-np.inf, {})


def _limit(cand, value):
    """피안타 ≤ 타수, 실점 ≤ 타자처럼 더 클 수 없는 값을 지키는 후보를 고른다."""
    out, score = {}, 0.0
    for k, top in (("hits", "ab"), ("hr", "hits"), ("so", "ab"), ("ibb", "bb"), ("r", "batters"), ("er", "r")):
        if k in cand and (top in value or top in out):
            most = {**value, **out}[top]
            n, w = next((q for q in cand[k] if q[0] <= most), (cand[k][0][0], -8.0))
            out[k], score = n, score + w
    if "pitches" in cand:
        n, w = next((q for q in cand["pitches"] if q[0] >= value["batters"]), (cand["pitches"][0][0], -8.0))
        out["pitches"], score = n, score + w
    return score, out


def _settle(cand):
    """표 안의 계산과 한계가 맞도록, 확률이 조금 낮은 후보까지 함께 고른다. (값, 계산이 맞는지)"""
    free = {k: c[0][0] for k, c in cand.items()}
    base = sum(cand[k][0][1] for k in ("batters", "ab", "sh", "sf", "bb", "hbp") if k in cand)
    options = [(base - 5, {k: free[k] for k in ("batters", "ab", "bb") if k in free}, False)]
    for n in cand["batters"]:
        for m in cand["ab"]:
            v, pick = _balance({**cand, "batters": [n], "ab": [m]})
            if pick:
                options.append((v, pick, True))
    best = max(((v + _limit(cand, pick)[0], pick, ok) for v, pick, ok in options), key=lambda q: q[0])
    return {**free, **best[1], **_limit(cand, best[1])[1]}, best[2]


def read_table(grid, roster=(), model=None):
    """[{name, 숫자들, unsure: [항목]}] 또는 표를 못 찾으면 None"""
    table = pitcher_table.find(grid)
    if table is None:
        return None
    model, out = model or text.TextModel(), []
    logp = {k: model.logp(T.column_inputs(table.image, x, table.rows)) for k, x in table.cols.items() if k != "name"}
    reader, inks = names.NameModel(), names.cells(table.image, table.cols["name"], table.rows)
    for i in range(len(table.rows)):
        found = {k: text.numbers(logp[k][i]) for k in NUMBERS if k in logp}
        cand = {k: _candidates(f, k) for k, f in found.items()}
        value, balanced = _settle(cand)
        if sum(f[0][0] != "" for f in found.values()) < len(cand) / 3 or value["batters"] == value["pitches"] == 0:
            continue  # 빈 줄. 윗줄 글씨의 꼬리만 내려왔거나 아직 정리하지 않은 투수다
        name, sure, others = ("", 0.0, []) if inks[i] is None else reader.name(reader.logps(inks[i]), roster)
        unsure = [k for k, c in cand.items() if value[k] != c[0][0] or np.exp(c[0][1]) < SURE]
        if not balanced:
            unsure.append("batters")
        if sure < SURE:
            unsure.append("name")
        out.append({"row": i, "name": name, "other_names": others, **value, "unsure": sorted(set(unsure)),
                    "other_pitches": [(n, round(float(v), 2)) for n, v in cand["pitches"] if v > -6]})
    return out


def choose_pitches(table, counted):
    """흐릿하게 읽은 투구수는 모델의 확신과 칸에서 센 수와의 차이를 함께 따져 후보 가운데서 고른다. 확인 표시는 남긴다."""
    if len(table) == len(counted):
        for t, c in zip(table, counted):
            if "pitches" in t["unsure"] and t["other_pitches"]:
                t["pitches"] = max(t["other_pitches"], key=lambda q: q[1] - min(6, .4 * abs(q[0] - c["pitches"])))[0]


def check(table, counted):
    """기록표와 투구 판독(by_pitcher)이 다른 곳. counted: 교체 표시로 나눈 투수별 집계"""
    issues = []
    if len(table) != len(counted):
        issues.append(f"투수 기록표는 {len(table)}명인데 교체 표시로 나누면 {len(counted)}명입니다")
        return issues
    for i, (t, c) in enumerate(zip(table, counted), 1):
        who = t["name"] or f"{i}번째 투수"
        if t["pitches"] != c["pitches"]:
            issues.append(f"{who}: 투구수가 기록표 {t['pitches']}개, 칸에서 센 것 {c['pitches']}개로 다릅니다")
        if t["batters"] != c["batters"]:
            issues.append(f"{who}: 상대 타자가 기록표 {t['batters']}명, 칸에서 센 것 {c['batters']}명으로 다릅니다")
    return issues
