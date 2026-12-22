"""실제 기록지로 투구 판독을 채점한다. python -m tests.score_pitches A=사진 B=사진 K=사진 [--model x.onnx]"""
import argparse
import difflib

from kbo_scorebook.core import game, grid
from kbo_scorebook.predict import model, pitches
from tests import pitch_truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sheets", nargs="+")
    ap.add_argument("--model", default=pitches.BASE_MODEL)
    a = ap.parse_args()
    for name, path in (s.split("=", 1) for s in a.sheets):
        g, truth = grid.detect(path), getattr(pitch_truth, name)
        readings = model.read_sheet(g)
        results = {(c, int(r[1:]) - 1): v["result"] if v["pa"] else None for c, reading in readings for r, v in reading["cells"].items()}
        net = pitches.PitchModel(a.model)
        got = pitches.read_pitches(g, results, net)
        n = dict.fromkeys(("칸", "칸 일치", "투구", "맞은 투구", "가로선", "맞은 가로선", "가짜 가로선", "교체", "맞은 교체", "가짜 교체", "빈 칸 오인", "틀린 칸", "그중 표시", "표시"), 0)
        for (c, r), v in sorted(got.items()):
            key = f"{c + 1}-{r + 1}"
            if key in pitch_truth.SKIP[name]:
                continue
            want, have = truth.get(key, "").split(), pitches.text(v).split()
            if not want:
                n["빈 칸 오인"] += bool(have)
                if have:
                    print(f"  {name} {key}: 빈 칸인데 {' '.join(have)}")
                continue
            n["교체"] += "C" in want
            n["맞은 교체"] += "C" in want and "C" in have and want.index("C") == have.index("C")
            n["가짜 교체"] += "C" in have and "C" not in want
            w, h = [x.rstrip("-") for x in want if x != "C"], [x.rstrip("-") for x in have if x != "C"]
            want, have = [x for x in want if x != "C"], [x for x in have if x != "C"]
            n["칸"] += 1
            n["칸 일치"] += w == h
            n["표시"] += v["unsure"]
            n["투구"] += len(w)
            for i, j, k in difflib.SequenceMatcher(None, w, h, False).get_matching_blocks():
                n["맞은 투구"] += k
                n["맞은 가로선"] += sum(want[i + q].endswith("-") and have[j + q].endswith("-") for q in range(k))
            n["가로선"] += sum(x.endswith("-") for x in want)
            n["가짜 가로선"] += max(0, sum(x.endswith("-") for x in have) - sum(x.endswith("-") for x in want))
            if w != h:
                n["틀린 칸"] += 1
                n["그중 표시"] += v["unsure"]
            if want != have:
                print(f"  {name} {key}: 정답 {' '.join(want)} | 판독 {' '.join(have)}{' (확인 표시)' if v['unsure'] else ''}")
        print(name, n)
        table = pitches.by_pitcher(pitches.in_order(g, readings, game.assemble(readings), net))
        print(name, "투수별", [t["pitches"] for t in table], "기록표", pitch_truth.PITCHERS.get(name))


if __name__ == "__main__":
    main()
