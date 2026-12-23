"""물어볼 칸을 잘라 크게 만든다. 이웃 칸은 흐리게 해서 섞어 읽지 않게 한다."""
import cv2
import numpy as np

from ..core import pitcher_table


def _cut(image, x0, y0, x1, y1, inner, height):
    h, w = image.shape[:2]
    x0, y0, x1, y1 = max(0, round(x0)), max(0, round(y0)), min(w, round(x1)), min(h, round(y1))
    c = image[y0:y1, x0:x1].astype(np.float32)
    if inner:
        a, b = max(0, round(inner[0] - y0)), max(0, round(inner[1] - y0))
        c[:a], c[b:] = 255 - (255 - c[:a]) * .3, 255 - (255 - c[b:]) * .3
    k = height / c.shape[0]
    return cv2.resize(c.astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)


def crop(g, kind, key, field=None, table=None, height=520):
    if kind == "기록표":
        table = table or pitcher_table.find(g)
        x0, x1 = table.cols[field]
        y0, y1 = table.rows[int(key)]
        h, w = y1 - y0, x1 - x0
        return _cut(table.image, x0 - .12 * w, y0 - .3 * h, x1 + .12 * w, y1 + .3 * h, (y0 - .06 * h, y1 + .06 * h), height // 3)
    c, r = map(int, key.split("-"))
    (x0, x1), (y0, y1) = g.cols[c - 1], g.rows[r - 1]
    h, w = y1 - y0, x1 - x0
    if kind == "투구":
        return _cut(g.image, x0 - .3 * w, y0 - .12 * h, x0 + .5 * w, y1 + .12 * h, (y0 - .02 * h, y1 + .02 * h), height)
    return _cut(g.image, x0 - .05 * w, y0 - .08 * h, x1 + .05 * w, y1 + .08 * h, (y0 - .02 * h, y1 + .02 * h), height)


def tile(folder, kind, key, field):
    return folder / "칸" / ("-".join(str(v) for v in (kind, key, field) if v) + ".png")


def sheet(tiles, across):
    """[(제목, 그림)] -> 제목을 붙인 한 장"""
    w, h = max(t.shape[1] for _, t in tiles), max(t.shape[0] for _, t in tiles)
    rows = []
    for i in range(0, len(tiles), across):
        row = []
        for n, t in tiles[i:i + across]:
            box = np.full((h + 32, w + 12, 3), 255, np.uint8)
            cv2.putText(box, n, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, min(.75, w / (len(n) * 15)), (200, 0, 0), 2)
            box[29:29 + t.shape[0], 6:6 + t.shape[1]] = t
            cv2.rectangle(box, (0, 0), (box.shape[1] - 1, box.shape[0] - 1), (0, 140, 0), 2)
            row.append(box)
        row += [np.full_like(row[0], 255)] * (across - len(row))
        rows.append(np.hstack(row))
    return np.vstack(rows)


def write(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", image)[1].tofile(str(path))  # 한글 경로
