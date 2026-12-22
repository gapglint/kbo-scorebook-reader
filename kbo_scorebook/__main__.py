"""python -m kbo_scorebook 기록지.jpg [--model M] [--linescore 0,2,8,2,4] [--json out.json]"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from . import game, grid, read, trace


def main():
    ap = argparse.ArgumentParser(prog="kbo_scorebook")
    ap.add_argument("image")
    ap.add_argument("--model", default=read.DEFAULT_MODEL)
    ap.add_argument("--linescore", help="기록지 점수표의 이닝별 득점(검산용)")
    ap.add_argument("--json", help="판독 결과를 저장할 파일")
    ap.add_argument("--grid-only", action="store_true", help="격자만 확인(API 호출 없음)")
    a = ap.parse_args()

    g = grid.detect(a.image)
    cols = grid.used_columns(g)
    print(f"격자: 이닝 {len(g.cols)}열 × 타순 {len(g.rows)}행, 기록된 열 {[c + 1 for c in cols]}")
    if len(g.rows) < grid.SLOTS:
        print(f"주의: {len(g.rows) + 1}번 타순부터 사진에 없습니다. 성적과 검산이 불완전합니다")
    if a.grid_only:
        return
    with ThreadPoolExecutor(8) as ex:
        readings = list(zip(cols, ex.map(lambda i: read.read_column(grid.column_pngs(g, i), a.model, rows=len(g.rows)), cols)))
    trace.refine_all(g, readings)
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
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"plate_appearances": [asdict(p) for p in pas], "issues": issues}, f,
                      ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
