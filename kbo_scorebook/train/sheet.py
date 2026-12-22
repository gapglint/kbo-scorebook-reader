"""빈 용지에 합성 필기를 얹어 완성된 기록지 사진을 만들고, 격자 찾기부터 판독까지 전 과정을 시험한다.

python -m kbo_scorebook.train.sheet 빈용지.png [...] [--model 파일.onnx] [--save 폴더]
빈 용지 이미지는 저장소에 넣지 않는다. 다른 양식도 같은 방법으로 시험할 수 있다.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from ..core import cells, grid, labels
from . import synth


def fill(form, rng, share=.8):
    """(필기를 얹은 사진, {(열, 행): 정답 번호}, 빈 용지의 격자). 뒤쪽 열은 비워 둔다."""
    g = grid.detect(form)
    img, truth = g.image.astype(np.float32), {}
    for c, (x0, x1) in enumerate(g.cols[:round(len(g.cols) * share)]):
        style = int(rng.integers(1 << 31))  # 같은 열은 같은 사람이 쓴 것처럼
        left = x0 + int((x1 - x0) * g.strip)
        for r, (y0, y1) in enumerate(g.rows):
            ink, truth[c, r] = synth.sample(rng, style=style, clean=True, aspect=(y1 - y0) / (x1 - left))
            w, h = x1 - left, y1 - y0
            dark, red = (cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255 for a in ink)
            box = img[y0:y1, left:x1]
            box[:] = box * (1 - dark) + np.array([70, 65, 65]) * dark
            box[:] = box * (1 - red) + np.array([60, 50, 210]) * red
    return photograph(img, rng), truth, g


def photograph(img, rng):
    """비스듬한 각도, 고르지 않은 조명, 누런 종이, 흐림, JPEG 손실"""
    h, w = img.shape[:2]
    src = np.float32([(0, 0), (w, 0), (w, h), (0, h)])
    m = cv2.getPerspectiveTransform(src, src + rng.normal(0, .0025 * w, (4, 2)).astype(np.float32))
    img = cv2.warpPerspective(img, m, (w, h), borderValue=(255, 255, 255))
    light = cv2.resize(rng.uniform(.82, 1, (3, 4)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
    img = img * light * np.array([rng.uniform(.9, 1), .98, 1]) + rng.normal(0, 3, (h, w, 1))
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (0, 0), rng.uniform(.4, 1.1))
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 95))])[1], 1)


def main():
    from ..predict.model import BASE_MODEL, Model
    ap = argparse.ArgumentParser()
    ap.add_argument("forms", nargs="+")
    ap.add_argument("--model", default=str(BASE_MODEL))
    ap.add_argument("--save", default="runs/sheets")
    ap.add_argument("--copies", type=int, default=3)
    a = ap.parse_args()
    Path(a.save).mkdir(parents=True, exist_ok=True)
    model = Model(a.model)
    for f in a.forms:
        for k in range(a.copies):
            photo, truth, form = fill(f, np.random.default_rng([77, k]))
            out = Path(a.save) / f"{Path(f).stem}-{k}.jpg"
            cv2.imwrite(str(out), photo)
            try:
                g = grid.detect(out)
            except grid.GridError as e:
                print(f"{out.name}: 격자 실패 - {e}")
                continue
            used = grid.used_columns(g)
            want = sorted({c for c, _ in truth})
            x = cells.cell_inputs(g)
            if (len(g.cols), len(g.rows)) != (len(form.cols), len(form.rows)):
                print(f"{out.name}: 격자 크기가 다름 {len(g.cols)}×{len(g.rows)}")
                continue
            # 사진을 비틀 때 움직이는 정도(반 칸 미만)보다 크게 어긋나면 행이나 열이 밀린 것이다
            k = form.image.shape[1] / g.image.shape[1]
            off = max(abs(g.cols[0][0] * k - form.cols[0][0]) / (form.cols[0][1] - form.cols[0][0]),
                      abs(g.rows[0][0] * k - form.rows[0][0]) / (form.rows[0][1] - form.rows[0][0]))
            if off > 0.5:
                print(f"{out.name}: 격자가 밀림({off:.2f}칸)")
                continue
            p = model.probs(np.stack([x[k] for k in truth]))
            acc = {}
            for h in ("center", "result", *labels.BASES, *(b + "_by" for b in labels.BASES)):
                pairs = [(p[h][i].argmax(), y[h]) for i, y in enumerate(truth.values()) if y[h] is not None]
                acc[h] = round(float(np.mean([u == v for u, v in pairs])), 3)
            print(f"{out.name}: 격자 {len(g.cols)}×{len(g.rows)}, 기록된 열 {'맞음' if used == want else used}, {acc}")


if __name__ == "__main__":
    main()
