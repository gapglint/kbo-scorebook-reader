"""투수 기록표를 읽고, 표 안의 계산과 투구 판독 결과로 검산한다."""
import numpy as np

from ..core import pitcher_table, text as T
from . import text

SURE = .8
NUMBERS = ("ip", "third", *pitcher_table.FULL)
TITLES = {"ip": "이닝", "third": "/3", "batters": "타자", "pitches": "투구수", "ab": "타수", "hits": "피안타", "hr": "피홈런",
          "sh": "희타", "sf": "희비", "bb": "4구", "ibb": "고의4구", "hbp": "사구", "so": "탈삼진", "wp": "폭투", "bk": "보크",
          "r": "실점", "er": "자책점"}


def _value(s):
    """'.'이나 빈칸은 0. 점이 섞인 숫자는 얼룩으로 보고 숫자만 쓴다."""
    s = s.replace(".", "")
    return int(s) if s else 0


def _candidates(logp, key):
    """[(값, 로그 확률)]. 같은 값('.', '0', 빈칸)은 합친다."""
    top = {"third": 2, "ip": 15, "pitches": 200, "batters": 60}.get(key, 40)
    best = {}
    for s, v in text.numbers(logp):
        n = _value(s)
        if n <= top:
            best[n] = np.logaddexp(best.get(n, -np.inf), v)
    v = np.array(list(best.values()))
    v -= np.logaddexp.reduce(v)
    return sorted(zip(best, v), key=lambda q: -q[1])[:6]


def _settle(cand):
    """타자 = 타수 + 희타 + 희비 + 4구 + 사구 가 맞도록, 확률이 조금 낮은 후보까지 함께 고른다."""
    keys = [k for k in ("ab", "sh", "sf", "bb", "hbp") if k in cand]
    sums = {0: (0.0, {})}
    for k in keys:
        new = {}
        for s, (v, pick) in sums.items():
            for n, w in cand[k]:
                if s + n not in new or new[s + n][0] < v + w:
                    new[s + n] = (v + w, {**pick, k: n})
        sums = new
    free = {k: c[0][0] for k, c in cand.items()}
    score = sum(cand[k][0][1] for k in keys) + cand["batters"][0][1]
    fits = [(sums[n][0] + w, {**sums[n][1], "batters": n}) for n, w in cand["batters"] if n in sums]
    if fits:
        v, pick = max(fits, key=lambda q: q[0])
        if v > score - 5:
            return {**free, **pick}, True
    return free, False


def read_table(grid, roster=(), model=None):
    """[{name, 숫자들, unsure: [항목]}] 또는 표를 못 찾으면 None"""
    table = pitcher_table.find(grid)
    if table is None:
        return None
    model, out = model or text.TextModel(), []
    logp = {k: model.logp(T.column_inputs(table.image, x, table.rows)) for k, x in table.cols.items()}
    for i in range(len(table.rows)):
        name, sure, others = text.name(logp["name"][i], roster)
        cand = {k: _candidates(logp[k][i], k) for k in NUMBERS if k in logp}
        value, balanced = _settle(cand)
        if value["batters"] == 0 and value["pitches"] == 0:
            continue  # 빈 줄. 이름만 적혔으면 아직 정리하지 않은 투수다
        unsure = [k for k, c in cand.items() if value[k] != c[0][0] or np.exp(c[0][1]) < SURE]
        if not balanced:
            unsure.append("batters")
        if sure < SURE:
            unsure.append("name")
        out.append({"name": name, "other_names": others, **value, "unsure": sorted(set(unsure))})
    return out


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
