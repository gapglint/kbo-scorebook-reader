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


KIND = {"S": "스트라이크", "W": "헛스윙", "F": "파울", "B": "볼", "H": "타격", "BW": "번트 헛스윙", "BF": "번트 파울", "V": "시간 위반 볼",
        "X": "자동 고의4구", "P1": "1루 견제", "P2": "2루 견제", "P3": "3루 견제"}


BLURRY = .9  # 사진 전체의 확신이 이보다 낮으면 요약에 적는다


def write(folder, name, d, items, wrong=None, known=()):
    """경기 하나의 결과를 쓰고 요약 한 줄을 돌려준다. wrong: 기존 기록과 다른 곳. 기존 기록이 없으면 None. known: 기존 기록의 투수 이름들(등판 순서)"""
    readings = [(int(c) - 1, r) for c, r in d["columns"].items()]
    pas = game.assemble(readings)
    read = {}
    for k, v in d["pitches"].items():
        c, r = map(int, k.split("-"))
        read[c - 1, r - 1] = pitches.from_text(v)
    rows = pitches.in_order(None, readings, pas, read=read)
    counted = pitches.by_pitcher(rows)
    left = [q for q in items if queue.settled(q)[1] is None]
    doubt = {(q["kind"], q["key"]) for q in left}
    line = {("투구", q["key"]) for q in items if queue.running(q)}  # 던진 것은 정해졌고 주루 가로선만 모르는 칸
    mark = lambda kind, key: "확인" if (kind, key) in doubt else "주루만 확인" if (kind, key) in line else ""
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
    names = next((n for n in (list(known), [t["name"] for t in table]) if n and len(n) == len(counted)), [])  # 투수 수가 다르면 누구인지 알 수 없다
    folder = Path(folder)
    _csv(folder / f"{name}-타석.csv", ["이닝", "타순", "투수 순번", "투구", "투구수", "타석 결과", "결말", "2루", "3루", "홈", "확인"],
         [[q["inning"], q["slot"], who[q["column"], q["slot"]], q["text"], q["count"], getattr(p, "result", ""), getattr(p, "center", "") or "",
           *(queue.move_text(d["columns"][str(q["column"] + 1)]["cells"].get(f"r{q['slot']}", {}).get(b)) for b in queue.MOVES),
           mark("투구", f"{q['column'] + 1}-{q['slot']}") or mark("타석", f"{q['column'] + 1}-{q['slot']}")]
          for q in rows for p in [cells.get((q["column"], q["slot"]))]])
    balls = []
    for q in rows:
        key, who_, b, s, n = f"{q['column'] + 1}-{q['slot']}", int(who[q["column"], q["slot"]].split("→")[0]), 0, 0, 0
        for p in q["pitches"]:
            k = p["kind"]
            if k == "C":
                who_ += bool(n)  # 타석 도중 교체
            elif k in KIND:
                n += k in pitches.P.PITCHES
                balls.append([name, q["inning"], q["slot"], who_, n if k in pitches.P.PITCHES else "", k, KIND[k], f"{b}-{s}",
                              "주루" if p["running"] else "", mark("투구", key), names[who_ - 1] if 0 < who_ <= len(names) else ""])
                b += k in ("B", "V")
                s = min(2, s + 1) if k in ("F", "S", "W", "BW", "BF") else s
    _balls[name] = balls
    _counts[name] = [[name, i + 1, names[i] if names else "", t["from"], t["pitches"], t["batters"], *t["kinds"].values()] for i, t in enumerate(counted)]
    head = ["순번", "이름", "시작", "투구란에서 센 투구수", "상대 타자", *pitches.P.PITCHES]
    _csv(folder / f"{name}-투수별투구수.csv", head,
         [q[1:] for q in _counts[name]])
    keys = [k for k in pitcher_table.NUMBERS if any(k in t for t in table)]
    _csv(folder / f"{name}-투수기록표.csv", ["순번", "이름", *(pitcher_table.TITLES[k] for k in keys), "확인할 항목"],
         [[i + 1, t["name"], *(t.get(k, "") for k in keys), ", ".join("이름" if k == "name" else pitcher_table.TITLES[k] for k in t["unsure"])]
          for i, t in enumerate(table)])
    notes = pitcher_table.check(table, counted) if table else [] if d.get("only") else ["투수 기록표를 읽지 못했습니다"]
    if d.get("confidence", 1) < BLURRY:
        notes = ["사진이 흐리거나 작아 놓친 투구가 있을 수 있습니다", *notes]
    queue.save(folder / f"{name}.json", {"경기": name, "타석": rows, "투수별": counted, "투수기록표": table,
                                         "이닝별득점": game.line_score(pas), "사람이확인할항목": [q["id"] for q in left], "맞지않는곳": notes})
    done = [queue.settled(q)[1] for q in items]
    waiting = any(q["human"] is None for q in left)
    unknown = [[name, f"{q['kind']} {q['key']}", queue.KOREAN.get(q["field"]) or pitcher_table.TITLES[q["field"]], q["model"], "", "사람도 읽지 못함"]
               for q in left if q["human"] is not None]
    asks = unknown + ([] if waiting else [[name, "기존 기록 대조", *v, "다시 봐도 기존 기록과 다름"] for v in wrong or ()])
    _asks[name] = asks
    state = "확인 필요" if waiting else "고객사 확인" if asks else "완료"
    return [name, state, len(rows), sum(t["pitches"] for t in counted), " · ".join(str(t["pitches"]) for t in counted),
            done.count("모델과 AI 일치"), done.count("사람"), sum(q["human"] is None for q in left), " / ".join(notes), done.count("기존 기록과 일치"),
            "없음" if wrong is None else "모두 맞음" if not wrong else " / ".join(f"{a}: 읽은 값 {b}, 기존 {c}" for a, b, c in wrong), done.count(queue.RULE)]


_asks, _balls, _counts = {}, {}, {}  # 경기마다 고객사에 물어볼 줄, 투구 한 개에 한 줄, 투수 한 명에 한 줄


def summary(folder, lines):
    _csv(Path(folder) / "투구.csv", ["경기", "이닝", "타순", "투수 순번", "몇 구째", "기호", "종류", "던지기 전 볼-스트라이크", "주루", "확인", "투수 이름"],
         [r for q in lines for r in _balls.get(q[0], ())])
    _csv(Path(folder) / "투수별투구수.csv", ["경기", "순번", "이름", "시작", "투구란에서 센 투구수", "상대 타자", *pitches.P.PITCHES, "경기에 남은 확인"],
         [[*r, q[7]] for q in lines for r in _counts.get(q[0], ())])
    asks = [r for q in lines for r in _asks.get(q[0], ())] + [[q[0], "사진 전체", "", "", "", q[8]] for q in lines if q[1] == "읽지 못함"]
    _csv(Path(folder) / "고객사확인.csv", ["경기", "위치", "항목", "읽은 값", "기존 기록", "이유"], asks)
    _csv(Path(folder) / "전체요약.csv", ["경기", "상태", "칸", "투구수", "투수별 투구수", "AI와 일치해 확정", "사람이 확정", "남은 확인", "맞지 않는 곳", "기존 기록과 맞아 확정",
                                                 "기존 기록과 비교", "규칙으로 확정"], lines)


TOGETHER = ("전체요약.csv", "투수별투구수.csv", "고객사확인.csv")


def gather(roots, folder):
    """여러 작업 폴더의 요약을 한 벌로 모은다. 투구 하나에 한 줄인 투구.csv는 엑셀이 열 수 있는 줄 수를 넘기기 쉬워 모으지 않는다."""
    for name in TOGETHER:
        head, rows = None, []
        for root in roots:
            path = Path(root) / "결과" / name
            if path.exists():
                with open(path, encoding="utf-8-sig", newline="") as f:
                    first, *rest = csv.reader(f)
                head = ["폴더", *first]
                rows += [[Path(root).name, *q] for q in rest]
        if head:
            _csv(Path(folder) / name, head, rows)
