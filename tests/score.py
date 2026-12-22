"""판독 정확도 측정. python -m tests.score 표본폴더 [--llm | --model 파일.onnx]"""
import argparse

from kbo_scorebook.__main__ import read
from kbo_scorebook.core import game, grid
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
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--model")
    ap.add_argument("--llm", nargs="?", const="default")
    a = ap.parse_args()
    total, hits = 0, [0] * 4
    for s in "AB":
        got = [(i + 1, r) for i, r in read(grid.detect(f"{a.folder}/20230402-{s}.jpg"), a.model, a.llm)]
        n, hit, bad = score(truth.readings(s), got)
        total, hits = total + n, [x + y for x, y in zip(hits, hit)]
        pas = game.assemble(got)
        print(f"{s}: 칸 {n} | 결과 {hit[0]} 가운데 {hit[1]} 타점 {hit[2]} 전부 {hit[3]} | 득점 {game.line_score(pas)}"
              f" (정답 {truth.LINE[s]}) | 검산 지적 {len(game.check(pas, got, truth.LINE[s]))}")
        for b in bad:
            print("   ", *b)
    print(f"합계 {total}칸: 결과 {hits[0]}, 가운데 {hits[1]}, 타점 {hits[2]}, 전부 {hits[3]}")


if __name__ == "__main__":
    main()
