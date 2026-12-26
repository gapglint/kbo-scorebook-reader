"""투수 교체선 채점. 실제 기록지의 교체 칸과, 실제 투구란에 타석 도중 교체선을 그려 넣은 칸으로 잰다.

  python -m tests.score_change A=기록지A.jpg B=... K=... [--model change.onnx]

타석 도중 교체는 실례가 한 칸(K 6회 3번)뿐이라 선을 그려 넣은 칸으로도 잰다. 컬러 기록지는 흑백으로 바꾼 것으로도 잰다.
"""
import argparse
import tempfile
from pathlib import Path

import cv2
import numpy as np

from kbo_scorebook.core import grid, pitches as P
from kbo_scorebook.predict import pitches as R
from kbo_scorebook.train import change_synth, pitch_synth as Y
from kbo_scorebook.train.synth import Pen
from tests import pitch_truth


def cross(x, y, r, grey):
    """입력 x의 높이 y에 타석 도중 교체선을 그린다."""
    p = Pen(r, P.HEIGHT)
    p.thick *= .72
    w = change_synth.WideWave(p)
    w.red = not grey
    m = x[2][0] > 0
    half = m.sum() / P.HEIGHT / 2
    w.inside(.5 - half, .5 + half, y / P.HEIGHT)
    ink = cv2.resize((p.dark if grey else p.red)[:, Y.CUT:Y.S - Y.CUT], (P.WIDTH, P.HEIGHT), interpolation=cv2.INTER_AREA)
    out = x.copy()
    out[0 if grey else 1] = np.maximum(out[0 if grey else 1], (ink * (r.uniform(.4, 1) if grey else 1)).astype(np.uint8))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sheets", nargs="+")
    ap.add_argument("--model", default=R.CHANGE_MODEL)
    a = ap.parse_args()
    model, net, r = R.ChangeModel(a.model), R.PitchModel(), np.random.default_rng(0)
    for s in a.sheets:
        name, path = s.split("=", 1)
        truth = getattr(pitch_truth, name)
        for grey in (False, True):
            if grey:
                with tempfile.TemporaryDirectory() as d:
                    f = str(Path(d) / "grey.png")
                    cv2.imwrite(f, cv2.imread(path, cv2.IMREAD_GRAYSCALE))
                    g = grid.detect(f)
            else:
                g = grid.detect(path)
            cells = P.strip_inputs(g)
            keys = [f"{c + 1}-{q + 1}" for c, q in cells]
            x = np.stack(list(cells.values()))
            if not grey and R.is_grey(x):
                continue
            top, mid = model.probs(x)
            if not grey:
                top = np.array([float(R.red_change(R.red_edges(g, *k))[0] is True) for k in cells])
            seqs = [truth.get(k, "").split() for k in keys]
            real, inner = np.array([q[:1] == ["C"] for q in seqs]), np.array(["C" in q[1:] for q in seqs])
            used = np.array([bool(truth.get(k)) for k in keys])
            print(f"{name} {'흑백' if grey else '컬러'} | 새 타자부터 교체 {(top[real] > .5).sum()}/{real.sum()}"
                  f" 잘못 {(top[used & ~real] > .5).sum()}/{(used & ~real).sum()}"
                  f" | 도중 교체 {sum(q > .5 for (q, _), i in zip(mid, inner) if i)}/{inner.sum()}"
                  f" 잘못 {sum(q > .5 for (q, _), u in zip(mid, used & ~inner) if u)}/{(used & ~inner).sum()}")
            print("   놓침", [(k, round(float(v), 2)) for k, v, t in zip(keys, top, real) if t and v <= .5],
                  "잘못", [(k, round(float(v), 2)) for k, v, t, u in zip(keys, top, real, used) if u and not t and v > .5],
                  [(k, round(q, 2)) for k, (q, _), u in zip(keys, mid, used & ~inner) if u and q > .5])
            # 실제 투구 사이에 선을 그려 넣는다
            made, want = [], []
            for k, v, m in zip(keys, x, net.maps(x)):
                spots = [o for o in R.peaks(m) if o[0].max() > .5 and o[2] < .5 and P.NAMES[int(np.argmax(o[0]))] != "C"]
                if truth.get(k) and "C" not in truth[k].split()[1:] and k not in pitch_truth.SKIP[name]:
                    for i in range(1, len(spots)):
                        made.append(cross(v, (spots[i - 1][4] + spots[i][4] + 1) / 2 * P.STRIDE, r, grey))
                        want.append((i, len(R.peaks(m)), [P.NAMES[int(np.argmax(o[0]))] for o in spots]))
            _, mid = model.probs(np.stack(made))
            maps = net.maps(np.stack(made))
            found = place = same = 0
            for (q, y), m, (i, _, kinds) in zip(mid, maps, want):
                found += q > .5
                if q > .5:
                    seq = [p["kind"] for p in R.decode(R.add_crossing(R.peaks(m), y))["pitches"]]
                    if "C" in seq:
                        k = seq.index("C")
                        place += k == i
                        same += [v for v in seq if v != "C"][:len(kinds)] == kinds
            print(f"   그려 넣은 도중 교체 {len(want)}칸: 찾음 {found}, 앞 투수 투구수까지 맞음 {place}, 투구 기호도 그대로 {same}")


if __name__ == "__main__":
    main()
