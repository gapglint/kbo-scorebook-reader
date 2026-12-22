"""판독 정확도 측정. python -m tests.score 이미지폴더 [모델 ...]  (API 호출, 응답은 캐시)"""
import sys
from concurrent.futures import ThreadPoolExecutor

from kbo_scorebook import game, grid, read, trace
from tests import truth


def score(want, got):
    """(칸 수, 결과 일치, 가운데 표시 일치, 타점 일치, 전부 일치, 틀린 칸)"""
    w = {(p.column, p.slot): p for p in game.assemble(want)}
    g = {(p.column, p.slot): p for p in game.assemble(got)}
    n, hit, bad = len(set(w) | set(g)), [0, 0, 0, 0], []
    for k in sorted(set(w) | set(g)):
        a, b = w.get(k), g.get(k)
        if not a or not b:
            bad.append((k, "없는 칸을 읽음" if b else "칸을 놓침"))
            continue
        ok = [a.result == b.result, a.center == b.center, a.driven_in_by == b.driven_in_by]
        for i, v in enumerate(ok + [all(ok)]):
            hit[i] += v
        if not all(ok):
            bad.append((k, f"정답 {a.result}/{a.center}/{a.driven_in_by} 판독 {b.result}/{b.center}/{b.driven_in_by}"))
    return n, hit, bad


def main():
    folder, models = sys.argv[1], sys.argv[2:] or [read.DEFAULT_MODEL]
    grids = {s: grid.detect(f"{folder}/20230402-{s}.jpg") for s in "AB"}
    jobs = [(m, s, i) for m in models for s in "AB" for i in grid.used_columns(grids[s])]
    with ThreadPoolExecutor(12) as ex:
        res = dict(zip(jobs, ex.map(lambda j: read.read_column(grid.column_pngs(grids[j[1]], j[2]), j[0]), jobs)))
    for m in models:
        for s in "AB":
            got = trace.refine_all(grids[s], [(i, r) for (mm, ss, i), r in res.items() if (mm, ss) == (m, s)])
            got = [(i + 1, r) for i, r in got]
            n, hit, bad = score(truth.readings(s), got)
            pas = game.assemble(got)
            print(f"{m} {s}: 칸 {n} | 결과 {hit[0]} 가운데 {hit[1]} 타점 {hit[2]} 전부 {hit[3]} | 득점 {game.line_score(pas)}"
                  f" | 검산 지적 {len(game.check(pas, got, truth.LINE[s]))}")
            for b in bad:
                print("   ", *b)


if __name__ == "__main__":
    main()
