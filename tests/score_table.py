"""투수 기록표 판독 채점. 정답(JSON의 pitchers)은 저장소에 두지 않는다(실명).

  python -m tests.score_table 기록지.jpg=정답.json ... [--model text.onnx] [--roster]
"""
import argparse
import json

from kbo_scorebook.core import game, grid
from kbo_scorebook.predict import model as cells, pitcher_table, pitches, text

KEYS = {"ip": "ipWhole", "third": "ipThird", "batters": "batters", "pitches": "pitches", "ab": "ab", "hits": "hits", "hr": "hr",
        "sh": "sh", "sf": "sf", "bb": "bb", "ibb": "ibb", "hbp": "hbp", "so": "so", "wp": "wp", "bk": "bk", "r": "r", "er": "er"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sheets", nargs="+")
    ap.add_argument("--model", default=text.BASE_MODEL)
    ap.add_argument("--roster", action="store_true", help="두 팀 명단을 준 것처럼 정답 속 이름들에서 고른다")
    a = ap.parse_args()
    model, pairs = text.TextModel(a.model), [s.split("=", 1) for s in a.sheets]
    truth = [json.load(open(j, encoding="utf-8")) for _, j in pairs]
    names = {"".join(p["name"].split()) for t in truth for p in t["pitchers"]}
    names |= {"".join(p.get("name", "").split()) for t in truth for s in t.get("slots", []) for p in s["rows"]}
    names = tuple(n for n in names if n) if a.roster else ()
    for (path, _), t in zip(pairs, truth):
        g = grid.detect(path)
        got, readings = pitcher_table.read_table(g, names, model), cells.read_sheet(g)
        pitcher_table.choose_pitches(got, pitches.by_pitcher(pitches.in_order(g, readings, game.assemble(readings))))
        n = hit = sure_wrong = name_hit = 0
        for g, w in zip(got, t["pitchers"]):
            want = "".join(w["name"].split())
            name_hit += g["name"] == want
            print(f"  이름 {want} | {g['name']}{'?' if 'name' in g['unsure'] else ''}")
            for k, q in KEYS.items():
                v = int(w[q] or 0)
                n += 1
                hit += g.get(k) == v
                if g.get(k) != v:
                    sure_wrong += k not in g["unsure"]
                    print(f"    {k}: 정답 {v} 판독 {g.get(k)}{'?' if k in g['unsure'] else ''}")
        print(f"{path[-5:]} 줄 {len(got)}/{len(t['pitchers'])} 이름 {name_hit}/{len(t['pitchers'])} 숫자 {hit}/{n} 표시 없이 틀림 {sure_wrong}")


if __name__ == "__main__":
    main()
