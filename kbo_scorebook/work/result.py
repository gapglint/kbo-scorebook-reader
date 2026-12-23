"""정해진 라벨 -> 결과 파일. CSV는 엑셀에서 바로 열리게 쓴다."""
import csv
from pathlib import Path

from ..core import game
from ..predict import pitcher_table, pitches
from . import queue


def _csv(path, head, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        f = open(path, "w", encoding="utf-8-sig", newline="")
    except PermissionError:
        print(f"엑셀에서 열려 있어 새로 쓰지 못했습니다. 닫고 다시 돌리세요: {path.name}", flush=True)
        return
    with f:
        w = csv.writer(f)
        w.writerow(head)
        # 엑셀이 '-'나 '='로 시작하는 글자를 수식으로 읽지 않게 한다
        w.writerows([["'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v for v in r] for r in rows])


def write(folder, name, d, grid, items):
    """경기 하나의 결과를 쓰고 요약 한 줄을 돌려준다."""
    readings = [(int(c) - 1, r) for c, r in d["columns"].items()]
    pas = game.assemble(readings)
    read = {}
    for k, v in d["pitches"].items():
        c, r = map(int, k.split("-"))
        read[c - 1, r - 1] = pitches.from_text(v)
    rows = pitches.in_order(grid, readings, pas, read=read)
    counted = pitches.by_pitcher(rows)
    left = [q for q in items if queue.settled(q)[1] is None]
    doubt = {(q["kind"], q["key"]) for q in left}
    mark = lambda kind, key: "확인" if (kind, key) in doubt else ""
    cells = {(p.column, p.slot): p for p in pas}
    who, pitcher, seen = {}, 0, False
    for q in rows:  # 칸마다 던진 투수의 순번
        first = pitcher
        for p in q["pitches"]:
            if p["kind"] == "C" and seen:
                pitcher += 1
            seen = seen or p["kind"] != "C"
        seen = seen or bool(q["result"])
        start = pitcher if q["pitches"] and q["pitches"][0]["kind"] == "C" else first
        who[q["column"], q["slot"]] = f"{start + 1}" if start == pitcher else f"{start + 1}→{pitcher + 1}"
    table = d["pitchers"]
    names = [t["name"] for t in table] if len(table) == len(counted) else []
    folder = Path(folder)
    _csv(folder / f"{name}-타석.csv", ["이닝", "타순", "투수 순번", "투구", "투구수", "타석 결과", "결말", "2루", "3루", "홈", "확인"],
         [[q["inning"], q["slot"], who[q["column"], q["slot"]], q["text"], q["count"], getattr(p, "result", ""), getattr(p, "center", "") or "",
           *(queue.move_text(d["columns"][str(q["column"] + 1)]["cells"].get(f"r{q['slot']}", {}).get(b)) for b in queue.MOVES),
           mark("투구", f"{q['column'] + 1}-{q['slot']}") or mark("타석", f"{q['column'] + 1}-{q['slot']}")]
          for q in rows for p in [cells.get((q["column"], q["slot"]))]])
    head = ["순번", "이름", "시작", "투구란에서 센 투구수", "상대 타자", *pitches.P.PITCHES]
    _csv(folder / f"{name}-투수별투구수.csv", head,
         [[i + 1, names[i] if names else "", t["from"], t["pitches"], t["batters"], *t["kinds"].values()] for i, t in enumerate(counted)])
    keys = [k for k in pitcher_table.NUMBERS if any(k in t for t in table)]
    _csv(folder / f"{name}-투수기록표.csv", ["순번", "이름", *(pitcher_table.TITLES[k] for k in keys), "확인할 항목"],
         [[i + 1, t["name"], *(t.get(k, "") for k in keys), ", ".join("이름" if k == "name" else pitcher_table.TITLES[k] for k in t["unsure"])]
          for i, t in enumerate(table)])
    notes = pitcher_table.check(table, counted) if table else ["투수 기록표를 읽지 못했습니다"]
    queue.save(folder / f"{name}.json", {"경기": name, "타석": rows, "투수별": counted, "투수기록표": table,
                                         "이닝별득점": game.line_score(pas), "사람이확인할항목": [q["id"] for q in left], "맞지않는곳": notes})
    done = [queue.settled(q)[1] for q in items]
    return [name, "완료" if not left else "확인 필요", len(rows), sum(t["pitches"] for t in counted), " · ".join(str(t["pitches"]) for t in counted),
            done.count("모델과 AI 일치"), done.count("사람"), len(left), " / ".join(notes)]


def summary(folder, lines):
    _csv(Path(folder) / "전체요약.csv", ["경기", "상태", "칸", "투구수", "투수별 투구수", "AI와 일치해 확정", "사람이 확정", "남은 확인", "맞지 않는 곳"], lines)
