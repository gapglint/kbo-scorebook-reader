"""초벌 라벨(타석, 투구, 투수 기록표)을 만든다. 결과는 사람이 검수한 뒤 reviewed를 true로 바꿔야 학습에 쓰인다.

python -m kbo_scorebook.train.label 사진폴더 라벨폴더 [--by llm|model] [--roster 명단.txt]
--by llm 은 이닝 칸 이미지를 외부 API로 보낸다(선수명 칸은 보내지 않음). model 은 아무것도 보내지 않는다.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..core import game, grid, labels, trace

IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def llm_readings(g, model=None):
    from . import llm
    cols = grid.used_columns(g)
    with ThreadPoolExecutor(8) as ex:
        got = ex.map(lambda i: llm.read_column(grid.column_pngs(g, i), model or llm.DEFAULT_MODEL, rows=len(g.rows)), cols)
        return trace.refine_all(g, list(zip(cols, got)))


def extra(g, got, names=(), only=False, seen=None):
    """투구란과 투수 기록표의 초벌. only: 투구란만. seen: 주면 애매한 투구 칸마다 (모델이 본 것, 타석 결과)를 담는다"""
    from ..predict import pitcher_table, pitches
    rows = pitches.in_order(g, got, game.assemble(got))
    if seen is not None:
        seen.update({f"{q['column'] + 1}-{q['slot']}": (pitches.seen(q["found"]), q["result"]) for q in rows if q["unsure"]})
    table = [] if only else pitcher_table.read_table(g, names) or []
    pitcher_table.choose_pitches(table, pitches.by_pitcher(rows))
    return {"pitches": {f"{q['column'] + 1}-{q['slot']}": q["text"] + (" ?" if q["unsure"] else "") for q in rows},
            "pitchers": [{k: v for k, v in q.items() if k not in ("other_names", "other_pitches")} for q in table], **({"only": "투구"} if only else {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images")
    ap.add_argument("labels")
    ap.add_argument("--by", choices=("llm", "model"), default="model")
    ap.add_argument("--roster", help="선수 명단 파일(한 줄에 한 명)")
    a = ap.parse_args()
    from ..__main__ import roster
    names = roster(a.roster)
    Path(a.labels).mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(a.images).iterdir()):
        out = Path(a.labels) / (p.stem + ".json")
        if p.suffix.lower() not in IMAGES or out.exists():  # 이미 있는 라벨은 덮어쓰지 않는다
            continue
        try:
            g = grid.detect(p)
        except grid.GridError as e:
            print(f"{p.name}: {e}")
            continue
        if a.by == "llm":
            got = llm_readings(g)
        else:
            from ..predict import model
            got = model.read_sheet(g)
        labels.save_sheet(out, p, [(c + 1, r) for c, r in got], a.by, **extra(g, got, names))
        print(f"{p.name}: {len(got)}열 -> {out}")


if __name__ == "__main__":
    main()
