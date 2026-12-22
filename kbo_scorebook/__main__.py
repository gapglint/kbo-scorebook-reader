"""python -m kbo_scorebook 기록지.jpg [--linescore 0,2,8,2,4] [--json out.json]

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


def main():
    ap = argparse.ArgumentParser(prog="kbo_scorebook")
    ap.add_argument("image")
    ap.add_argument("--model", help="쓸 모델 파일(.onnx). 없으면 기본 모델")
    ap.add_argument("--llm", nargs="?", const="default", help="비전 LLM으로 읽기(모델 이름을 줄 수 있음)")
    ap.add_argument("--linescore", help="기록지 점수표의 이닝별 득점(검산용)")
    ap.add_argument("--json", help="판독 결과를 저장할 파일")
    ap.add_argument("--grid-only", action="store_true", help="격자만 확인")
    a = ap.parse_args()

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
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"plate_appearances": [asdict(p) for p in pas], "issues": issues}, f,
                      ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
