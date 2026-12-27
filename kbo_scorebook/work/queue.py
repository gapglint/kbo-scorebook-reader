"""애매한 항목의 목록. 항목 하나 = 칸 하나의 값 하나.

모델과 AI가 따로 읽은 값이 같으면 확정하고, 다르면 사람이 정한다. 사람의 값이 늘 우선한다.
"""
import json
import os
import threading
import time
from pathlib import Path

from ..core import labels, pitches as P

UNKNOWN = "?"
RULE = "검수로 확인된 규칙"  # trust.py
MOVES = ("second", "third", "home")
RESULT = ("out", "strikeout", "single", "double", "triple", "home_run", "walk", "intentional_walk", "hit_by_pitch", "error", "fielders_choice",
          "interference", "sac_bunt", "sac_fly", "strikeout_reached")
KOREAN = {"strip": "투구", "result": "타석 결과", "center": "가운데 표시", "second": "2루 진루", "third": "3루 진루", "home": "홈 진루", "name": "이름"}


def move_text(v):
    """진루 라벨 -> 'rbi 4', 'steal', 'none'"""
    return "none" if not v else v["how"] + (f" {v['by']}" if v.get("by") else "")


def move_label(s):
    how, _, by = s.partition(" ")
    return None if how == "none" else {"how": how, "by": int(by) if by else None}


def clean(field, v):
    """답을 견줄 수 있는 모양으로 맞춘다. 형식에 맞지 않으면 '?'"""
    s = " ".join(str(v if v is not None else "none").split())
    if UNKNOWN in s:
        return UNKNOWN
    if field == "strip":
        words = s.upper().split() if s not in ("none", "") else []
        return " ".join(words) if all(w.rstrip("-") in P.NAMES and w.count("-") <= 1 for w in words) else UNKNOWN
    if field == "result":
        return s if s in RESULT else UNKNOWN
    if field == "center":
        return s if s in labels.CENTER else UNKNOWN
    if field in MOVES:
        how, _, by = s.partition(" ")
        ok = how in labels.HOW and (not by or by.isdigit() and 1 <= int(by) <= 9)
        return (f"{how} {by}" if by and how in labels.BY_HOW else how) if ok else UNKNOWN
    if field == "name":
        return "".join(s.split())
    return str(int(s)) if s.isdigit() else UNKNOWN


def item(game, kind, key, field, value):
    return {"id": f"{game}|{kind}|{key}|{field}", "kind": kind, "key": key, "field": field, "model": clean(field, value), "ai": None, "human": None}


def make(game, d):
    """초벌 라벨 -> 물어볼 항목들. 확실한 값은 묻지 않는다."""
    out = []

    def add(kind, key, field, value):
        out.append(item(game, kind, key, field, value))
    for k, v in d["pitches"].items():
        if "?" in v.split():
            add("투구", k, "strip", " ".join(w for w in v.split() if w != "?"))
    for c, r in d["columns"].items():
        for row, v in r["cells"].items():
            for f in v.get("unsure", ()) if v.get("pa") else ():
                add("타석", f"{c}-{row[1:]}", f, move_text(v.get(f)) if f in MOVES else v.get(f))
    for q in d["pitchers"]:
        for f in q["unsure"]:
            add("기록표", str(q["row"]), f, q[f])
    return out


def same(q, value, other):
    """두 판독이 같은지. 투구 칸은 주루 가로선(-)이 달라도 던진 것은 같다"""
    return value == other or q.get("field") == "strip" and UNKNOWN not in (value, other) and value.replace("-", "") == other.replace("-", "")


def agreed(q):
    """처음 물은 AI의 답이 모델과 같은지. 다시 물어 같아진 것은 넣지 않는다: 실제 기록지에서 126칸 중 12칸이 틀렸다"""
    return q["ai"] is not None and q["ai"] != UNKNOWN and same(q, q["ai"], q["model"]) and ("first" not in q or same(q, q["first"], q["model"]))


def running(q):
    """투구는 정해졌지만 주루 가로선이 있는지는 모델과 AI가 다른 칸인지"""
    return q.get("field") == "strip" and q["human"] is None and q["ai"] not in (None, UNKNOWN) and settled(q)[1] is not None and q["ai"].count("-") != q["model"].count("-")


def settled(q):
    """(정해진 값, 누가 정했는지) 또는 (None, None)"""
    if q["human"] is not None:
        return (None, None) if q["human"] == UNKNOWN else (q["human"], "사람")
    if agreed(q):
        return q["model"], "모델과 AI 일치"
    if q.get("change") is not None:  # compare.witness
        return q["change"], "기존 기록과 일치"
    if q.get("ref"):
        return q["model"], "기존 기록과 일치"
    if q.get("rule") is not None:
        return q["rule"], RULE
    return None, None


def apply(d, items):
    """정해진 값을 라벨에 넣는다. 못 정한 값은 모델의 값과 확인 표시가 그대로 남는다."""
    d = json.loads(json.dumps(d))
    for q in items:
        value, who = settled(q)
        if who is None:
            continue
        if q["kind"] == "투구":
            d["pitches"][q["key"]] = value
        elif q["kind"] == "타석":
            c, r = q["key"].split("-")
            cell = d["columns"][c]["cells"]["r" + r]
            cell[q["field"]] = move_label(value) if q["field"] in MOVES else None if value == "none" else value
            cell["unsure"] = [f for f in cell["unsure"] if f != q["field"]]
        else:
            row = next(p for p in d["pitchers"] if str(p["row"]) == q["key"])
            row[q["field"]] = value if q["field"] == "name" else int(value)
            row["unsure"] = [f for f in row["unsure"] if f != q["field"]]
    return d


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, data):
    """쓰는 도중 꺼져도 앞 파일이 남게 한다. 읽는 쪽과 검수 화면이 같은 파일을 동시에 써도 된다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.part")
    part.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    for wait in (.05, .1, .2, .5, 1, None):
        try:
            part.replace(path)
            return
        except PermissionError:  # 윈도우는 다른 쪽이 읽는 동안 바꾸지 못하게 한다
            if wait is None:
                part.unlink(missing_ok=True)
                raise
            time.sleep(wait)
