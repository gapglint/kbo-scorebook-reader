"""python -m kbo_scorebook 기록지.jpg [--linescore 0,2,8,2,4] [--pitch-count 22,20,59] [--json out.json]

기본은 학습된 모델로 읽는다(토큰 0, 인터넷 불필요). --llm 을 주면 비전 LLM으로 읽는다.
"""
import argparse
import json
from dataclasses import asdict

from .core import game, grid


def read(g, model_path=None, llm=None):
    if llm:
        from .train.label import llm_readings
        return llm_readings(g, None if llm == "default" else llm)
    from .predict import model
    return model.read_sheet(g, model.Model(model_path) if model_path else None)


def print_pitches(rows, expected=None, pitchers=None):
    from .predict import pitches
    print("\n투구 (S ○, W 헛스윙, F 파울, B 볼, H 타격, X 고의4구, C 투수 교체, '-' 주루 시점)")
    for i in sorted({q["inning"] for q in rows}):
        ps = [q for q in rows if q["inning"] == i]
        n = sum(q["count"] for q in ps)
        want = expected[i - 1] if expected and i <= len(expected) else None
        print(f" {i}회 {n}개" + (f"  ← 기록지에는 {want}개" if want not in (None, n) else ""))
        for q in ps:
            print(f"   {q['slot']}번  {q['text']}{'   (확인)' if q['unsure'] else ''}")
    print("\n투수별 투구수")
    table = pitches.by_pitcher(rows)
    if pitchers and len(pitchers) != len(table):
        print(f" 주의: 투수가 {len(pitchers)}명인데 교체 표시로는 {len(table)}명입니다. 교체 시점을 확인하세요")
    for k, t in enumerate(table):
        name, _, want = (pitchers[k] if pitchers and k < len(pitchers) else f"{k + 1}번째 투수").partition(":")
        note = f"  ← 기록지에는 {want}개" if want and int(want) != t["pitches"] else ""
        kinds = " ".join(f"{x}{n}" for x, n in t["kinds"].items() if n)
        print(f" {name}: {t['pitches']}개 ({kinds}), 타자 {t['batters']}명, {t['from']}부터{note}"
              + (f", 확인할 칸 {t['unsure']}개" if t["unsure"] else ""))


def roster(path):
    if not path:
        return ()
    with open(path, encoding="utf-8-sig") as f:
        return tuple(dict.fromkeys(x for x in ("".join(line.split()) for line in f) if x))


def print_table(g, rows, names):
    """오른쪽 아래 투수 기록표. 못 찾거나 모델이 없으면 None"""
    from .predict import pitcher_table as T, pitches, text
    if not text.BASE_MODEL.exists():
        print("\n투수 기록표: 글자 모델이 아직 없습니다")
        return None
    table, counted = T.read_table(g, names), pitches.by_pitcher(rows)
    if table is None:
        print("\n투수 기록표를 찾지 못했습니다")
        return None
    print("\n투수 기록표 (? 는 확인할 값)")
    T.choose_pitches(table, counted)
    for t in table:
        def show(k):
            return f"{t[k]}{'?' if k in t['unsure'] else ''}"
        third = f" {show('third')}/3"
        maybe = f" (또는 {', '.join(t['other_names'][:2])})" if "name" in t["unsure"] and t["other_names"] else ""
        print(f" {t['name'] or '(이름 모름)'}{'?' if 'name' in t['unsure'] else ''}{maybe}: 이닝 {show('ip')}{third}, "
              + ", ".join(f"{T.TITLES[k]} {show(k)}" for k in T.NUMBERS[2:] if k in t))
    for i in T.check(table, counted):
        print(" -", i)
    return table


def main():
    ap = argparse.ArgumentParser(prog="kbo_scorebook")
    ap.add_argument("image")
    ap.add_argument("--model", help="쓸 모델 파일(.onnx). 쉼표로 여럿을 주면 평균 낸다. 없으면 기본 모델")
    ap.add_argument("--models", help="추가 학습한 모델 폴더(train.tune의 --out). 없는 모델은 기본 모델을 쓴다")
    ap.add_argument("--llm", nargs="?", const="default", help="비전 LLM으로 읽기(모델 이름을 줄 수 있음)")
    ap.add_argument("--linescore", help="기록지 점수표의 이닝별 득점(검산용)")
    ap.add_argument("--pitch-count", help="기록지 하단의 이닝별 투구수(검산용)")
    ap.add_argument("--pitchers", help="등판 순서대로 이름, 또는 이름:투구수 (예: 가:85,나:47)")
    ap.add_argument("--roster", help="선수 명단 파일(한 줄에 한 명). 있으면 투수 이름을 이 안에서 고른다")
    ap.add_argument("--json", help="판독 결과를 저장할 파일")
    ap.add_argument("--grid-only", action="store_true", help="격자만 확인")
    a = ap.parse_args()
    if a.models:
        from . import predict
        print("새 모델 사용:", ", ".join(predict.use(a.models)))

    g = grid.detect(a.image)
    print(f"격자: 이닝 {len(g.cols)}열 × 타순 {len(g.rows)}행, 기록된 열 {[c + 1 for c in grid.used_columns(g)]}")
    if len(g.rows) < grid.SLOTS:
        print(f"주의: {len(g.rows) + 1}번 타순부터 사진에 없습니다. 성적과 검산이 불완전합니다")
    if a.grid_only:
        return
    readings = read(g, a.model, a.llm)
    pas = game.assemble(readings)
    expected = [int(x) for x in a.linescore.split(",")] if a.linescore else None

    print("이닝별 득점:", *game.line_score(pas), "| 합계", sum(game.line_score(pas)))
    table = game.batting(pas)
    print("타순", *(f"{k:>3}" for k in table[1]))
    for slot, t in table.items():
        print(f"{slot:>4}", *(f"{v:>3}" for v in t.values()))
    issues = game.check(pas, readings, expected)
    print("\n확인할 곳:" if issues else "\n검산 통과")
    for i in issues:
        print(" -", i)
    from .predict import pitches
    rows = pitches.in_order(g, readings, pas)
    print_pitches(rows, [int(x) for x in a.pitch_count.split(",")] if a.pitch_count else None,
                  a.pitchers.split(",") if a.pitchers else None)
    table = print_table(g, rows, roster(a.roster))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"plate_appearances": [asdict(p) for p in pas], "issues": issues, "pitches": [{k: v for k, v in q.items() if k != "found"} for q in rows],
                       "pitchers": pitches.by_pitcher(rows), "pitcher_table": table}, f,
                      ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
