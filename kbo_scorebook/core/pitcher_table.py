"""기록지 오른쪽 아래의 투수 기록표를 찾아 칸으로 나눈다. 용지마다 열 구성이 조금씩 다르다."""
from dataclasses import dataclass

import cv2
import numpy as np

from .grid import _binary, _cluster

# 이름 오른쪽 열의 순서. 열 수로 어느 양식인지 정한다(굵은 점선까지 나뉜 이닝 두 칸은 하나로 센다)
FULL = ("batters", "pitches", "ab", "hits", "hr", "sh", "sf", "bb", "ibb", "hbp", "so", "wp", "bk", "r", "er")
SHORT = tuple(k for k in FULL if k != "ibb")  # 고의4구 칸이 없는 옛 양식


@dataclass
class Table:
    image: np.ndarray
    rows: list    # [(y0, y1)] 투수 한 명씩
    cols: dict    # 이름 -> (x0, x1). name, ip(정수), third(1/3), batters, pitches ...


def _lines(bw, vertical, least, bridge):
    """점선도 이어 붙여 찾은 선의 위치. least: 그 방향 길이에서 선이 덮어야 하는 비율"""
    if vertical:
        return _lines(bw.T.copy(), False, least, bridge)
    m = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((1, bridge), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, bridge * 4), np.uint8))
    cover = (cv2.dilate(m, np.ones((3, 1), np.uint8)) > 0).mean(axis=1)
    ys = [y for y in range(len(cover)) if cover[y] >= least]
    return _cluster(ys, max(3, bridge // 4))


def _boxes(grid):
    """큰 기록란 아래의 네모들 (x0, y0, x1, y1). 오른쪽 것부터"""
    img = grid.image
    h, w = img.shape[:2]
    y0 = grid.rows[-1][1] + (grid.rows[0][1] - grid.rows[0][0]) // 2
    bw = _binary(cv2.cvtColor(img[y0:], cv2.COLOR_BGR2GRAY))
    k = max(9, w // 90)
    mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1, k), np.uint8)) | cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((k, 1), np.uint8))
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask)
    out = [(x, y + y0, x + a, y + y0 + b) for x, y, a, b, _ in st[1:] if .15 * w < a < .6 * w and b > .05 * h and x + a > .7 * w]
    return bw, y0, sorted(out, key=lambda b: (-b[2], -b[1]))


def _table_rows(ys):
    """제목 행(높다) 아래로 같은 높이가 이어지는 행들"""
    best = []
    for i in range(1, len(ys) - 3):
        run = [ys[i], ys[i + 1]]
        for y in ys[i + 2:]:
            step = (run[-1] - run[0]) / (len(run) - 1)
            k = round((y - run[-1]) / step)
            if k in (1, 2) and abs(y - run[-1] - k * step) <= .22 * step:  # 글씨나 점선 때문에 빠진 선 하나는 메운다
                run += [round(run[-1] + (y - run[-1]) * j / k) for j in range(1, k + 1)]
            elif y - run[-1] > 1.3 * step:
                break
        head = ys[i] - ys[0]
        if len(run) >= 6 and head > .9 * (run[1] - run[0]) and len(run) > len(best):
            best = run
    return list(zip(best, best[1:]))


def _columns(xs):
    """세로선들 -> 이름이 붙은 열. 가장 넓은 칸이 투수 이름이다."""
    cells = list(zip(xs, xs[1:]))
    n = max(range(len(cells)), key=lambda i: cells[i][1] - cells[i][0])
    tail = cells[n + 1:]
    if len(tail) < 2:
        return None
    # 이름 뒤에는 (좁은 빈칸), 이닝(정수와 1/3)이 온다. 이닝을 나누는 점선이 안 잡히면 한 칸이다
    one = tail[0][1] - tail[0][0] > 1.5 * (tail[1][1] - tail[1][0])
    for keys, extra in ((FULL, 3), (FULL, 2), (FULL, 1), (SHORT, 2), (SHORT, 1)):
        if len(tail) != len(keys) + extra or extra < 3 and one != (extra == 1):
            continue
        ip, name = tail[:extra], cells[n]
        if extra == 3:
            name, ip = (name[0], ip[0][1]), ip[1:]
        if extra == 1:
            (x0, x1), = ip
            ip = [(x0, (x0 + x1) // 2), ((x0 + x1) // 2, x1)]
        return {"name": name, "ip": ip[0], "third": ip[1], **dict(zip(keys, tail[extra:]))}
    return None


def find(grid):
    """Table 또는 None. 판독할 때와 물어볼 칸을 자를 때 두 번 쓰므로 찾은 것을 기억해 둔다."""
    if not hasattr(grid, "_table"):
        grid._table = _find(grid)
    return grid._table


def _find(grid):
    bw, top, boxes = _boxes(grid)
    for x0, y0, x1, y1 in boxes:
        part = bw[y0 - top:y1 - top, x0:x1]
        bridge = max(5, grid.image.shape[1] // 400)
        ys = [y + y0 for y in _lines(part, False, .6, bridge)]
        rows = _table_rows(ys) if len(ys) > 6 else []
        if not rows:
            continue
        a, b = rows[0][0], rows[-1][1]
        xs = [x + x0 for x in _lines(bw[a - top:b - top, x0:x1], True, .55, bridge)]
        cols = _columns(xs) if len(xs) > 12 else None
        if cols:
            return Table(grid.image, rows, cols)
    return None
