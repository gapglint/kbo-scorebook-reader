"""검수한 라벨로 판독을 채점한다. 기본 모델과 새 모델을 나란히 견준다.

  python -m kbo_scorebook.score --labels 채점라벨 --images 사진 [--models 우리모델] [--roster 명단.txt] [--show]

채점 기록지는 학습에 쓴 것과 겹치면 안 된다.
"""
import argparse
import difflib
from collections import Counter
from pathlib import Path

from . import predict
from .__main__ import roster
from .core import game, grid, labels
from .predict import model, pitcher_table, pitches

ROWS = (("타석 결과", "result"), ("아웃·득점·잔루", "center"), ("타점 준 타순", "rbi"), ("투구(순서까지)", "pitch"), ("투구가 모두 맞은 칸", "strip"),
        ("주루 가로선", "line"), ("투수 교체 자리", "change"), ("투수별 투구수(3개 이내)", "count"), ("기록표 숫자", "number"), ("투수 이름", "name"))


def one(d, g, names=(), show=print):
    """기록지 하나의 {항목: 맞은 수, 항목+'/': 전체}와 사람이 볼 칸 수"""
    n = Counter()

    def tally(key, good, size=1):
        n[key] += good
        n[key + "/"] += size
    want = [(int(c), r) for c, r in d["columns"].items()]
    got = [(c + 1, r) for c, r in model.read_sheet(g)]
    w, h = ({(p.column, p.slot): p for p in game.assemble(x)} for x in (want, got))
    doubt = {(c, int(r[1:])) for c, x in got for r, v in x["cells"].items() if v.get("unsure")}
    for k in sorted(set(w) | set(h)):
        a, b = w.get(k), h.get(k)
        if a is None:
            n["타석이 없는데 읽은 칸"] += 1
            show(f"  타석 {k[0]}-{k[1]}: 타석이 없는데 {b.result}")
            continue
        good = [b is not None and x(a) == x(b) for x in (lambda p: p.result, lambda p: p.center, lambda p: p.driven_in_by)]
        for key, v in zip(("result", "center", "rbi"), good):
            tally(key, v)
        n["cell flag"] += k in doubt
        if not all(good):
            n["cell wrong"] += 1
            n["cell hidden"] += b is not None and k not in doubt
            show(f"  타석 {k[0]}-{k[1]}: 정답 {a.result}/{a.center}/{a.driven_in_by} | 판독 "
                 + (f"{b.result}/{b.center}/{b.driven_in_by}" if b else "없음") + (" (확인 표시)" if k in doubt else ""))
    readings = [(c - 1, r) for c, r in got]
    rows = pitches.in_order(g, readings, game.assemble(readings))
    counted = pitches.by_pitcher(rows)
    if d.get("pitches"):
        read = {f"{q['column'] + 1}-{q['slot']}": q for q in rows}
        for k in sorted(set(d["pitches"]) | set(read), key=lambda s: tuple(map(int, s.split("-")))):
            a, b = d["pitches"].get(k, "").split(), read.get(k, {"text": "", "unsure": False})
            if "?" in a:
                continue
            c = b["text"].split()
            if not a:
                n["빈 칸인데 읽은 투구란"] += bool(c)
                continue
            strip = lambda s: [x.rstrip("-") for x in s if x != "C"]
            x, y = strip(a), strip(c)
            tally("pitch", sum(m.size for m in difflib.SequenceMatcher(None, x, y, False).get_matching_blocks()), len(x))
            tally("strip", x == y)
            tally("line", sum(p.endswith("-") and p in c for p in a), sum(p.endswith("-") for p in a))
            if "C" in a:
                tally("change", "C" in c and a.index("C") == c.index("C"))
            n["없는 교체를 읽음"] += "C" in c and "C" not in a
            n["strip flag"] += b["unsure"]
            if x != y or ("C" in a) != ("C" in c):
                n["strip wrong"] += 1
                n["strip hidden"] += not b["unsure"]
                show(f"  투구 {k}: 정답 {' '.join(a)} | 판독 {' '.join(c)}" + (" (확인 표시)" if b["unsure"] else ""))
    if d.get("pitchers"):
        for i, q in enumerate(d["pitchers"]):
            if "pitches" in q and "pitches" not in q.get("unsure", ()):
                tally("count", len(counted) == len(d["pitchers"]) and abs(counted[i]["pitches"] - q["pitches"]) <= 3)
        table = pitcher_table.read_table(g, names) or []
        pitcher_table.choose_pitches(table, counted)
        table = {q["row"]: q for q in table}
        for q in d["pitchers"]:
            t = table.get(q["row"], {"unsure": []})
            for k in ("name", *pitcher_table.NUMBERS):
                if k not in q or k in q.get("unsure", ()):
                    continue
                good = t.get(k) == q[k]
                tally("name" if k == "name" else "number", good)
                if not good:
                    n["table hidden"] += k not in t["unsure"]
                    show(f"  기록표 {q['row'] + 1}번째 줄 {'이름' if k == 'name' else pitcher_table.TITLES[k]}: 정답 {q[k]} | 판독 {t.get(k)}"
                         + (" (확인 표시)" if k in t["unsure"] else ""))
    return n


def run(sheets, names, show):
    total = Counter()
    for name, d, g in sheets:
        show(name)
        total.update(one(d, g, names, show))
    return total


def report(size, results):
    """results: [(제목, run 결과)]. 표를 화면에 적는다."""
    print(f"\n기록지 {size}장 | " + " | ".join(k for k, _ in results))
    for title, key in ROWS:
        if results[0][1][key + "/"]:
            print(f"{title} | " + " | ".join(f"{n[key]}/{n[key + '/']}" for _, n in results))
    for title, key in (("타석이 없는데 읽은 칸", None), ("빈 칸인데 읽은 투구란", None), ("없는 교체를 읽음", None), ("확인할 타석 칸", "cell flag"),
                       ("틀렸는데 표시가 없는 타석 칸", "cell hidden"), ("확인할 투구 칸", "strip flag"), ("틀렸는데 표시가 없는 투구 칸", "strip hidden"),
                       ("틀렸는데 표시가 없는 기록표 값", "table hidden")):
        print(f"{title} | " + " | ".join(str(n[key or title]) for _, n in results))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--models", help="견줄 새 모델 폴더")
    ap.add_argument("--roster")
    ap.add_argument("--show", action="store_true", help="틀린 칸을 모두 보여 준다")
    a = ap.parse_args()
    sheets = []
    for p in sorted(Path(a.labels).glob("*.json")):
        d = labels.load_sheet(p)
        if d["reviewed"]:
            sheets.append((p.stem, d, grid.detect(Path(a.images) / d["image"], d.get("turned", False))))
        else:
            print(f"건너뜀(검수 전): {p.name}")
    if not sheets:
        raise SystemExit("검수된 라벨(\"reviewed\": true)이 없습니다")
    names, show = roster(a.roster), print if a.show else (lambda *_: None)
    show("[기본 모델]")
    results = [("기본 모델", run(sheets, names, show))]
    if a.models:
        found = predict.use(a.models)
        show(f"[{a.models}]")
        results.append((f"새 모델({', '.join(found)})", run(sheets, names, show)))
    report(len(sheets), results)


if __name__ == "__main__":
    main()
