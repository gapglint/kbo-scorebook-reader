"""사람이 검수한 라벨과 기록지 사진 -> 네 모델의 학습 표본. 투구 기호의 위치는 적지 않아도 지금 모델로 찾아 맞춘다."""
from pathlib import Path

import numpy as np

from ..core import grid, labels, pitcher_table, pitches as P, text as T
from ..predict import pitches as R, text
from . import change_synth

SHARE = .25  # 한 묶음에서 실제 칸이 차지하는 비율. 나머지는 합성이라 배운 것을 잊지 않는다


def sheets(label_dir, image_dir):
    """검수가 끝난 기록지만 (이름, 라벨, 격자)로"""
    n = 0
    for path in sorted(Path(label_dir).glob("*.json")):
        d = labels.load_sheet(path)
        if not d["reviewed"]:
            print(f"건너뜀(검수 전): {path.name}")
            continue
        n += 1
        yield path.stem, d, grid.detect(Path(image_dir) / d["image"], d.get("turned", False))
    if not n:
        raise SystemExit(f"검수된 라벨(\"reviewed\": true)이 없습니다: {label_dir}")


def align(found, words):
    """찾은 기호들과 사람이 적은 순서를 맞춘다. 적은 기호는 S/W처럼 여럿일 수 있다. [(적은 기호, 찾은 기호)] 또는 하나라도 못 찾았으면 None"""
    n, m = len(found), len(words)
    best = np.full((n + 1, m + 1), -np.inf)
    best[0, 0], took = 0, np.zeros((n + 1, m + 1), bool)
    for i in range(1, n + 1):
        kinds = found[i - 1][0]
        for j in range(m + 1):
            best[i, j] = best[i - 1, j] + np.log(max(.02, 1 - kinds.max()))
            if j:
                v = best[i - 1, j - 1] + np.log(max(kinds[P.NAMES.index(w)] for w in words[j - 1].rstrip("-").split("/")) + .02)
                if v > best[i, j]:
                    best[i, j], took[i, j] = v, True
    if not np.isfinite(best[n, m]):
        return None
    out, i, j = [], n, m
    while i:
        if took[i, j]:
            out.append((words[j - 1], found[i - 1]))
            j -= 1
        i -= 1
    return out[::-1]


def strips(label_dir, image_dir):
    """[(입력, [(종류 번호, 가로선, 넘침, x, y)])]. 투구 모델과 교체선 모델이 함께 쓴다."""
    net, out, lost = R.PitchModel(), [], []
    for name, d, g in sheets(label_dir, image_dir):
        if d.get("pitches") is None:
            continue
        inputs = P.strip_inputs(g)
        maps = net.maps(np.stack(list(inputs.values())))
        pa = {(int(c) - 1, int(r[1:]) - 1) for c, q in d["columns"].items() for r, v in q["cells"].items() if v.get("pa")}
        used = {c for c, _ in pa}
        for (c, r), m in zip(inputs, maps):
            words = d["pitches"].get(f"{c + 1}-{r + 1}", "").split()
            if "?" in words or (not words and ((c, r) in pa or c not in used)):
                continue  # 확실하지 않은 칸과 아직 안 적은 칸
            pitched = [w for w in words if w != "C"]
            got = align([o for o in R.peaks(m, .06) if P.NAMES[int(np.argmax(o[0]))] != "C"], pitched) if pitched else []
            if got is None:
                lost.append(f"{name} {c + 1}-{r + 1}")
                continue
            marks = [(P.NAMES.index(w.rstrip("-")), w.endswith("-"), o[2] > .5, o[3] * P.STRIDE + 2., o[4] * P.STRIDE + 2.) for w, o in got]
            if "C" in words:
                k = words.index("C")
                y = P.HEIGHT * P.MARGIN / (1 + 2 * P.MARGIN) if k == 0 or not marks else \
                    (marks[k - 1][4] + (marks[k][4] if k < len(marks) and not marks[k][2] else P.HEIGHT * .93)) / 2
                marks.insert(k, (P.NAMES.index("C"), False, False, P.WIDTH / 2, y))
            out.append((inputs[c, r], marks))
    if lost:
        print(f"투구 위치를 못 찾아 뺀 칸 {len(lost)}개: {', '.join(lost[:12])}")
    return out


def words(label_dir, image_dir):
    """[(입력, 글자열)]. 0은 점·0·빈칸 가운데 무엇으로 적었는지 모델이 읽은 대로 쓴다."""
    net, out = text.TextModel(), []
    for _, d, g in sheets(label_dir, image_dir):
        table = pitcher_table.find(g) if d.get("pitchers") else None
        if table is None:
            continue
        for key, col in table.cols.items():
            x = T.column_inputs(table.image, col, table.rows)
            logp = net.logp(x)
            for q in d["pitchers"]:
                v, i = q.get(key), q["row"]
                if v is None or key in q.get("unsure", ()):
                    continue
                if key != "name":
                    v = str(v) if v else next((s for s, _ in text.numbers(logp[i]) if s.strip(".0") == ""), "")
                if T.encode(v) is not None:  # 한자 이름은 아직 배우지 못한다
                    out.append((x[i], v))
    return out


def shifted(x, r, size=4):
    dy, dx = r.integers(-size, size + 1, 2)
    return np.roll(x, (dy, dx), (-2, -1)), dx, dy


def mix_pitches(x, heat, mask, cells, r, share=SHARE, rare=()):
    """rare: 드문 기호의 번호. 실제 칸의 열에 셋은 이 기호가 든 칸에서 고른다."""
    from .pitch_synth import target
    few = [q for q in cells if any(m[0] in rare for m in q[1])] if rare else []
    for i in range(int(len(x) * share)):
        pool = few if few and r.random() < .3 else cells
        a, marks = pool[r.integers(len(pool))]
        x[i], dx, dy = shifted(a, r)
        heat[i], mask[i] = target([(k, run, over, u + dx, v + dy) for k, run, over, u, v in marks])


def mix_change(x, top, mid, cells, r):
    c = P.NAMES.index("C")
    with_c = [q for q in cells if any(m[0] == c for m in q[1])]
    for i in range(int(len(x) * SHARE)):
        pool = with_c if with_c and r.random() < .4 else cells  # 교체는 드물어 더 자주 보여 준다
        a, marks = pool[r.integers(len(pool))]
        x[i], _, dy = shifted(a, r)
        at = [(k, m[4]) for k, m in enumerate(marks) if m[0] == c]
        top[i] = any(k == 0 for k, _ in at)
        mid[i] = change_synth.target(next((y + dy for k, y in at if k), None))


def mix_words(x, answers, cells, r):
    for i in range(int(len(x) * SHARE)):
        a, answers[i] = cells[r.integers(len(cells))]
        x[i], _, _ = shifted(a, r, 2)
