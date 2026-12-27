"""정답을 아는 경기로 채점하고, 모델과 AI가 다를 때 누가 맞는지 사람 대신 센다.

정답.csv의 열은 경기(사진 파일 이름, 확장자 제외), 칸(열-타순), 투구(예: B S- F H). 투구가 없는 칸은 none.
정답에서 구분하지 않은 기호는 S/W처럼 적는다. 모르는 칸은 넣지 않는다. 학습에 쓴 경기도 넣지 않는다.
"""
import csv
from collections import Counter

from ..core import labels, pitches as P
from . import queue

EXTRA = {"C": "C", "P": "P1 P2 P3", "-": "-"}  # 정답에 아예 적지 않았을 수 있는 것: 투수 교체, 견제, 주루 가로선


def load(path):
    """{"칸": {경기: {칸: 투구}}, "없음": 정답 파일 어디에도 없는 표시들}"""
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    except UnicodeDecodeError:  # 엑셀이 그냥 CSV로 저장한 것
        with open(path, encoding="cp949", newline="") as f:
            rows = list(csv.DictReader(f))
    if not rows or not {"경기", "칸", "투구"} <= set(rows[0]):
        raise SystemExit(f"{path}: 경기, 칸, 투구 열이 있어야 합니다")
    out, found = {}, set()
    for i, r in enumerate(rows, 2):
        words = [] if (r["투구"] or "").strip() in ("", "none") else r["투구"].upper().split()
        for w in words:
            names = w.rstrip("-").split("/")
            if not set(names) <= set(P.NAMES) or w.count("-") > 1:
                raise SystemExit(f"{path} {i}줄: 모르는 기호 {w}")
            found |= {n[0] for n in names if n[0] in "CP"} | ({"-"} if w.endswith("-") else set())
        out.setdefault(r["경기"].strip(), {})[r["칸"].strip()] = " ".join(words)
    return {"칸": out, "없음": sorted(set(EXTRA) - found)}


def find(known, game, key):
    return known["칸"].get(game, {}).get(key)


def _plain(text, known):
    """정답에 적지 않은 표시를 뺀 기호들"""
    gone = known["없음"]
    words = [w.rstrip("-") if "-" in gone else w for w in text.split()]
    return [w for w in words if w[0] not in gone]


def fair(q, known):
    """이 칸으로 누가 맞는지 정해도 되는지. 정답에 없는 표시만큼은 두 답이 같아야 한다."""
    if q["ai"] in (None, queue.UNKNOWN):
        return q["ai"] is not None
    rest = lambda s: [(i, w) for i, w in enumerate(s.split()) if w[0] in known["없음"]] + ([i for i, w in enumerate(s.split()) if w.endswith("-")] if "-" in known["없음"] else [])
    return rest(q["ai"]) == rest(q["model"])


def same(text, right, known):
    if text in (None, queue.UNKNOWN):
        return False
    a, b = _plain(text, known), _plain(right, known)
    return len(a) == len(b) and all(x.endswith("-") == y.endswith("-") and x.rstrip("-") in y.rstrip("-").split("/") for x, y in zip(a, b))


def report(desk, games, known):
    """경기 이름이 들어가지 않은 채점표"""
    from . import trust
    from .sample import NO_MARK, how
    seen, bad = Counter(), Counter()
    for g, (_, items) in games.items():
        if g not in known["칸"]:
            continue
        have = {q["key"]: q for q in desk.items(g) if q["field"] == "strip"}
        for key, v in labels.load_sheet(desk.check / g / "초벌.json")["pitches"].items():
            right, q = find(known, g, key), have.get(key)
            if right is None:
                continue
            value, who = queue.settled(q) if q else (v, None)
            if q and who is None or q is None and "?" in v.split():
                name, value = "사람이 볼 칸(모델의 값으로 채점)", q["model"] if q else v.replace("?", "").strip()
            else:
                name = how(q, who) if who != "사람" else "사람"
            seen[name] += 1
            bad[name] += not same(value, right, known)
    out = [f"정답이 있는 경기 {sum(g in known['칸'] for g in games)}개, 칸 {sum(seen.values())}개"]
    if known["없음"]:
        out.append("정답에 없어 채점하지 않은 표시: " + ", ".join(EXTRA[k] for k in known["없음"]))
    for name, n in sorted(seen.items(), key=lambda v: (v[0] != NO_MARK, -v[1])):
        low, high = trust.interval(bad[name], n)
        out.append(f"{name}: {n}칸 가운데 {bad[name]}칸 틀림({bad[name] / n:.2%}). 전체로는 {low:.2%}~{high:.2%}로 본다")
    left = Counter(k for _, items in games.values() for q in items if q["human"] is None and queue.settled(q)[1] is None and (k := trust.sort(q)))
    out.append("모델과 AI가 다른 칸의 종류\n" + trust.report(desk.table, left))
    return "\n".join(out) + "\n"
