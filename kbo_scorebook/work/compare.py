"""이미 있는 경기 기록과 맞춰 본다. 합계가 맞는 타석 결과와 기록표 값은 확정하고, 안 맞는 투수의 칸은 다시 읽게 한다.

작업/대조/투수.csv   경기,순번,이름,투구수,타자, ... 투수 한 명에 한 줄. 순번은 등판 순서
작업/대조/이닝.csv   경기,이닝,득점
경기는 사진 파일 이름(확장자 제외)이다. 경기, 순번, 이닝 말고는 없는 열이나 빈칸이 있어도 된다.

애매한 투구 칸은 합계가 맞아도 확정하지 않는다. 투수 교체만 서로 다른 칸은 투구수로 가린다(witness). 투구수가 같아도 종류(스트라이크와 헛스윙 등)는 틀릴 수 있다.
가짜 기록지 24장에서 투구수가 맞는다고 확정해 보니 48칸 중 3칸의 종류나 주루선이 틀렸다.
"""
import csv
from itertools import combinations
from pathlib import Path

from ..core import game, labels
from ..predict import pitcher_table, pitches
from . import queue

FILES = {"투수": ("순번", ("이름", "투구수", "타자", "스트라이크", "볼")), "이닝": ("이닝", ("득점",))}
TITLE = {v: k for k, v in pitcher_table.TITLES.items() if k not in ("ip", "third")}
BY_RESULT = {"hits": tuple(game.HITS), "hr": ("home_run",), "bb": tuple(game.WALKS), "hbp": ("hit_by_pitch",), "so": ("strikeout", "strikeout_reached")}


def load(root):
    """{경기: {"투수": {순번: 줄}, "이닝": {이닝: 줄}}}"""
    out = {}
    for name, (order, _) in FILES.items():
        path = Path(root) / "대조" / f"{name}.csv"
        if not path.exists() and Path(root).resolve().name.startswith("묶음"):  # --split으로 나눈 폴더는 위에 둔 것 하나를 함께 쓴다
            path = Path(root).resolve().parent / "대조" / f"{name}.csv"
        if not path.exists():
            continue
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = csv.DictReader(f)
            lost = {"경기", order} - set(rows.fieldnames or ())
            if lost:
                raise SystemExit(f"{path}: {', '.join(sorted(lost))} 열이 없습니다")
            unknown = set(rows.fieldnames) - {"경기", order, *FILES[name][1], *(TITLE if name == "투수" else ())}
            if unknown:
                print(f"{path.name}: 쓰지 않는 열 {', '.join(sorted(unknown))}")
            for n, r in enumerate(rows, 2):
                g = out.setdefault(r["경기"].strip(), {k: {} for k in FILES})[name]
                try:
                    i = int(r[order])
                    row = {k: v.strip() if k == "이름" else int(v) for k, v in r.items() if k not in ("경기", order) and k and v and v.strip()}
                except (TypeError, ValueError):
                    raise SystemExit(f"{path} {n}번째 줄: 숫자가 아닌 값이 있습니다") from None
                if i in g:
                    raise SystemExit(f"{path} {n}번째 줄: 같은 경기의 {order} {i}이 두 번 나옵니다")
                g[i] = row
    return out


def names(ref):
    return tuple("".join(r["이름"].split()) for r in ref["투수"].values() if r.get("이름")) if ref else ()


def listed(ref):
    """등판 순서대로 투수 이름. 이름이 없는 투수는 빈칸"""
    return [ref["투수"][i].get("이름", "") for i in sorted(ref["투수"])] if ref else []


def _pitchers(d):
    """(투수별 집계, {칸: 던진 투수들}, {칸: 타석을 끝낸 투수}, 타석들)"""
    readings = [(int(c) - 1, r) for c, r in d["columns"].items()]
    pas = game.assemble(readings)
    read = {tuple(int(v) - 1 for v in k.split("-")): pitches.from_text(v) for k, v in d["pitches"].items()}
    rows, threw, ended = pitches.in_order(None, readings, pas, read=read), {}, {}
    for n in range(1, len(rows) + 1):  # 앞에서부터 한 칸씩 늘려 가며 그 칸이 누구 것인지 본다
        q, count = rows[n - 1], len(pitches.by_pitcher(rows[:n]))
        key, first = f"{q['column'] + 1}-{q['slot']}", len(pitches.by_pitcher(rows[:n - 1])) if n > 1 else 1
        if q["pitches"] and q["pitches"][0]["kind"] == "C":
            first = count
        threw[key], ended[key] = set(range(first, count + 1)), count
    return pitches.by_pitcher(rows), threw, ended, pas


def drop_changes(d, items, ref):
    """잘못 찾은 투수 교체를 뺀다. 빼고 나면 모든 투수의 투구수가 기존 기록과 똑같아지고, 그런 방법이 하나뿐일 때만. 사람이 고른 칸은 두고. 뺀 칸들을 돌려준다."""
    want = [ref["투수"][i].get("투구수") for i in sorted(ref["투수"])] if ref else []
    have = [q["pitches"] for q in _pitchers(d)[0]]
    extra = len(have) - len(want)
    if not want or None in want or not 0 < extra <= 3 or sum(have) != sum(want):
        return []
    fixed = {q["key"] for q in items if q["field"] == "strip" and q["human"] is not None}
    cells, ways = [k for k, v in d["pitches"].items() if "C" in v.split() and k not in fixed], []
    if len(cells) > 12:
        return []
    for keys in combinations(cells, extra):
        pitches_ = {k: " ".join(w for w in v.split() if w != "C") if k in keys else v for k, v in d["pitches"].items()}
        if [q["pitches"] for q in _pitchers({**d, "pitches": pitches_})[0]] == want:
            ways.append((keys, pitches_))
    if len(ways) != 1:
        return []
    d["pitches"] = ways[0][1]
    return list(ways[0][0])


def _thrown(text):
    return sum(w.rstrip("-") in pitches.P.PITCHES for w in text.split())


def witness(d, items, ref):
    """모델과 AI가 갈린 투구 칸에서 기존 투구수가 누구 편인지 본다.

    투수 교체만 다르면 정한다(change): 그 앞뒤 투수의 투구수가 기록과 똑같은 쪽. 던진 것은 둘이 같게 읽었으니 교체 자리만 남은 문제다.
    던진 수가 다르면 적어만 둔다(tally): 기호는 여전히 틀릴 수 있어, 그런 칸에서 그쪽이 늘 맞는다고 확인되어야 쓴다(trust)."""
    for q in items:
        q.pop("change", None), q.pop("tally", None)
    want = [ref["투수"][i].get("투구수") for i in sorted(ref["투수"])] if ref else []
    split = [q for q in items if q["field"] == "strip" and q["human"] is None and q["ai"] not in (None, queue.UNKNOWN) and queue.settled(q)[1] is None]
    if not want or None in want or not split:
        return
    d = queue.apply(d, items)
    bare = lambda v: [w.rstrip("-") for w in v.split() if w != "C"]
    count = lambda new: [p["pitches"] for p in _pitchers({**d, "pitches": {**d["pitches"], **new}})[0]]
    cells = [q for q in split if bare(q["ai"]) == bare(q["model"]) and not queue.same(q, q["ai"], q["model"])]
    have = count({})
    if cells and have != want and len(cells) <= 12:
        ways = [some for n in (1, 2, 3) for some in combinations(cells, n) if count({q["key"]: q["ai"] for q in some}) == want]
        if len(ways) == 1:
            for q in cells:
                q["change"] = q["ai"] if any(q is w for w in ways[0]) else q["model"]
            d = queue.apply(d, items)
            have = count({})
    if len(have) != len(want):
        return
    counted, threw, _, _ = _pitchers(d)
    for q in cells:
        who = threw.get(q["key"], set())
        if "C" in q["model"].split() and who:
            who = who | {max(1, min(who) - 1)}
        if "change" not in q and who and all(have[i - 1] == want[i - 1] for i in who) and count({q["key"]: q["ai"]}) != want:
            q["change"] = q["model"]
    mine = {}
    for q in split:
        who = threw.get(q["key"], set())
        if q not in cells and len(who) == 1 and _thrown(q["ai"]) != _thrown(q["model"]):
            mine.setdefault(next(iter(who)), []).append(q)
    for i, qs in mine.items():
        gap = want[i - 1] - have[i - 1]
        ways = [some for n in range(len(qs) + 1) for some in combinations(qs, n) if sum(_thrown(q["ai"]) - _thrown(q["model"]) for q in some) == gap] if len(qs) <= 5 else []
        if len(ways) == 1:
            for q in qs:
                q["tally"] = "ai" if any(q is w for w in ways[0]) else "model"


def check(d, items, ref, more=False):
    """항목에 기존 기록과 맞는지(ref) 적고 [(무엇, 읽은 값, 기존 기록)] 다른 곳을 돌려준다. more: 안 맞는 투수의 칸을 항목에 더한다."""
    if d.get("only"):  # 투구만 읽었으면 투구에 관한 것만 맞춘다
        ref = {"투수": {i: {k: v for k, v in r.items() if k in ("투구수", "타자", "스트라이크", "볼")} for i, r in ref["투수"].items()}, "이닝": {}}
    witness(d, items, ref)
    d = queue.apply(d, items)
    drop_changes(d, items, ref)
    counted, threw, ended, pas = _pitchers(d)
    want, runs, wrong, good = ref["투수"], ref["이닝"], [], {}
    for q in items:
        q["ref"] = False

    def same(who, title, got, value):
        if got != value:
            wrong.append((f"{who} {title}".strip(), got, value))
        return got == value

    if want and same("", "투수 수", len(counted), len(want)):
        for i, (c, r) in enumerate(zip(counted, (want[k] for k in sorted(want))), 1):
            who = f"{i}번째 투수"
            mine = [p for p in pas if ended.get(f"{p.column + 1}-{p.slot}") == i]
            ok = [same(who, k, v, r[k]) for k, v in (("투구수", c["pitches"]), ("타자", c["batters"])) if k in r]
            if "볼" in r:
                ok.append(same(who, "볼", c["kinds"]["B"] + c["kinds"].get("V", 0), r["볼"]))
            if "스트라이크" in r:
                ok.append(same(who, "스트라이크", c["pitches"] - c["kinds"]["B"], r["스트라이크"]))
            good["strip", i] = "투구수" in r and all(ok)
            ok = [same(who, pitcher_table.TITLES[k], sum(p.result in v for p in mine), r[pitcher_table.TITLES[k]])
                  for k, v in BY_RESULT.items() if pitcher_table.TITLES[k] in r]
            good["result", i] = all(ok) and all(pitcher_table.TITLES[k] in r for k in ("hits", "bb", "so"))
            good["result?", i] = all(ok)
    line = game.line_score(pas)
    for i, r in sorted(runs.items()):
        if "득점" in r:
            outs = sorted(game.OUTS[p.center] for p in pas if p.inning == i and p.center in game.OUTS)
            good["runs", i] = same(f"{i}회", "득점", line[i - 1] if i <= len(line) else 0, r["득점"]) and outs == [1, 2, 3]
    earned = [r["자책점"] for r in want.values() if "자책점" in r]
    earned = len(earned) == len(want) > 0 and sum(earned) == sum(p.center == "earned" for p in pas)
    cells = {f"{p.column + 1}-{p.slot}": p for p in pas}
    rows = {str(p["row"]): want[k] for p, k in zip(d["pitchers"], sorted(want))} if len(d["pitchers"]) == len(want) else {}
    for q in items:
        if q["model"] == queue.UNKNOWN or q["ai"] not in (None, q["model"]) or q["human"] is not None:
            continue  # AI가 다르게 읽은 칸은 합계가 맞아도 사람이 본다
        k, f, p = q["key"], q["field"], cells.get(q["key"])
        if f == "result":
            q["ref"] = good.get(("result", ended.get(k)), False)
        elif f == "center" and p:
            q["ref"] = good.get(("runs", p.inning), False) and (not p.scored or earned)
        elif q["kind"] == "기록표":
            v = rows.get(k, {}).get("이름" if f == "name" else pitcher_table.TITLES.get(f))
            q["ref"] = v is not None and "".join(str(v).split()) == q["model"]
    if more and good:  # 투수 수가 다르면 누구의 칸인지 알 수 없어 더하지 않는다
        have, values = {(q["key"], q["field"]) for q in items}, {"strip": d["pitches"]}
        values["result"] = {k: p.result for k, p in cells.items()}
        if d.get("only"):
            del values["result"]
        for f, kind, bad, owner in (("strip", "투구", "strip", threw), ("result", "타석", "result?", ended)):
            for k, v in values.get(f, {}).items():
                who = owner.get(k, set())
                who = who if isinstance(who, set) else {who}
                if (k, f) not in have and any((bad, i) in good and not good[bad, i] and (bad != "strip" or "투구수" in want[sorted(want)[i - 1]])
                                              for i in who):
                    items.append({**queue.item(d["image"].rsplit(".", 1)[0], kind, k, f, v), "ref": False, "again": True})
    return wrong


def refresh(desk, games, refs):
    """읽는 쪽에서만 부른다. 기존 기록이 있는 경기의 항목을 새로 맞춘다."""
    for g, (_, items) in games.items():
        if g in refs:
            check(labels.load_sheet(desk.check / g / "초벌.json"), items, refs[g], more=True)
