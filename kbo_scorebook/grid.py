"""기록지 이미지에서 이닝 열과 타순 행을 찾아 열 단위로 잘라낸다.

선 검출과 기울기 보정은 yasumorishima/baseball-scorebook-reader(MIT)의
cv/grid_detect.py 를 바탕으로 했다. 원본은 칸 크기가 픽셀 값으로 고정돼 있어,
여기서는 반복 간격을 이미지에서 직접 추정한다(해상도·용지에 무관).
"""
from dataclasses import dataclass

import cv2
import numpy as np

SLOTS = 9
MIN_WIDTH = 2400  # 작은 사진은 이만큼 키워서 선을 찾는다


class GridError(RuntimeError):
    pass


@dataclass
class Grid:
    image: np.ndarray
    cols: list  # [(x0, x1)] 이닝 열. 왼쪽의 볼카운트란 포함
    header: tuple  # (y0, y1) 이닝 번호 행
    rows: list  # [(y0, y1)] 타순 1~9
    strip: float = 0.22  # 열 너비에서 볼카운트란이 차지하는 비율


def _binary(gray):
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, 31, 15)


def skew_angle(gray):
    bw = _binary(cv2.resize(gray, None, fx=0.25, fy=0.25))
    h, w = bw.shape
    best, best_v = 0.0, -1.0
    for a in np.arange(-3.0, 3.01, 0.1):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        v = float(np.var(cv2.warpAffine(bw, m, (w, h)).sum(axis=1)))
        if v > best_v:
            best, best_v = float(a), v
    return best


def load(path):
    img = cv2.imread(str(path))
    if img is None:
        raise GridError(f"이미지를 읽을 수 없습니다: {path}")
    if img.shape[0] > img.shape[1]:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if img.shape[1] < MIN_WIDTH:
        k = MIN_WIDTH / img.shape[1]
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    a = skew_angle(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if abs(a) >= 0.15:
        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return img


def _cluster(vals, gap):
    out = []
    for v in sorted(vals):
        if out and v - out[-1][-1] <= gap:
            out[-1].append(v)
        else:
            out.append([v])
    return [int(round(float(np.mean(c)))) for c in out]


def line_positions(gray):
    """(세로선 x 목록, 가로선 y 목록)"""
    h, w = gray.shape
    bw = _binary(gray)
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (1, h // 25)))
    horz = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (w // 25, 1)))
    gap = max(3, w // 700)
    n, _, st, _ = cv2.connectedComponentsWithStats(vert)
    xs = [int(st[i][0] + st[i][2] // 2) for i in range(1, n) if st[i][3] >= 0.30 * h]
    n, _, st, _ = cv2.connectedComponentsWithStats(horz)
    ys = [int(st[i][1] + st[i][3] // 2) for i in range(1, n) if st[i][2] >= 0.40 * w]
    return _cluster(xs, gap), _cluster(ys, gap)


def inning_columns(xs, tol=0.04):
    """(좁은 볼카운트란 + 넓은 타석칸)이 같은 간격으로 반복되는 구간을 찾는다."""
    starts = []
    for a, b, c in zip(xs, xs[1:], xs[2:]):
        if 0.15 <= (b - a) / (c - a) <= 0.32:
            starts.append((a, c - a))
    best = []
    for _, pitch in starts:
        same = [s for s, p in starts if abs(p - pitch) <= tol * pitch]
        for i, s0 in enumerate(same):
            run = [s0]
            for s in same[i + 1:]:
                k = round((s - run[-1]) / pitch)
                if k < 1 or k > 3 or abs(s - run[-1] - k * pitch) > tol * pitch * k:
                    continue
                base = run[-1]
                run += [round(base + (s - base) * j / k) for j in range(1, k + 1)]
            if len(run) > len(best):
                best, width = run, pitch
    if len(best) < 3:
        raise GridError("이닝 열을 찾지 못했습니다")
    return [(s, s + width) for s in best]


def strip_ratio(xs, cols):
    """열 너비에서 왼쪽 볼카운트란의 비율."""
    r = [(x - x0) / (x1 - x0) for x0, x1 in cols for x in xs if 0.12 <= (x - x0) / (x1 - x0) <= 0.35]
    return float(np.median(r)) if r else 0.22


def batter_rows(ys, tol=0.04):
    """같은 높이로 이어지는 가장 긴 구간 = 이닝 번호 행 + 타순 1~9.
    아래가 잘린 사진이면 9번까지 없을 수 있다."""
    best = []
    for i in range(len(ys) - 1):
        run = [ys[i], ys[i + 1]]
        for y in ys[i + 2:]:
            step = (run[-1] - run[0]) / (len(run) - 1)
            if abs(y - run[-1] - step) <= tol * step:
                run.append(y)
            elif y - run[-1] > step * (1 + tol):
                break
        if len(run) > len(best):
            best = run
    if not 6 <= len(best) <= SLOTS + 2:
        raise GridError(f"타순 행을 찾지 못했습니다(선 {len(best)}개, 온전하면 {SLOTS + 2}개)")
    rows = list(zip(best, best[1:]))
    return rows[0], rows[1:]


def detect(path):
    img = load(path)
    xs, ys = line_positions(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    header, rows = batter_rows(ys)
    cols = inning_columns(xs)
    return Grid(img, cols, header, rows, strip_ratio(xs, cols))


def _png(img):
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise GridError("PNG 변환 실패")
    return buf.tobytes()


def column_pngs(grid, i, height=420):
    """[이닝 번호 칸, r1~3, r4~6, r7~9]. 칸마다 번호를 붙여 이웃 칸과 섞이지 않게 한다.
    선수명·교대란은 들어가지 않는다."""
    x0, x1 = grid.cols[i]
    m = round((x1 - x0) * 0.06)

    def cut(y0, y1, label):
        c = grid.image[max(0, y0 - m // 2):y1 + m, max(0, x0 - m):x1 + m]
        k = height / c.shape[0]
        c = cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        bar = np.full((56, c.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, label, (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
        return np.vstack([bar, c])

    tiles = [cut(y0, y1, f"r{n}") for n, (y0, y1) in enumerate(grid.rows, 1)]
    out = [_png(cut(*grid.header, "header"))]
    for j in range(0, SLOTS, 3):
        row = []
        for t in tiles[j:j + 3]:
            t = t[:min(x.shape[0] for x in tiles), :min(x.shape[1] for x in tiles)]
            row += [t, np.full((t.shape[0], 40, 3), 128, np.uint8)]
        out.append(_png(np.hstack(row[:-1])))
    return out


def _ink(grid, i):
    x0, x1 = grid.cols[i]
    w = x1 - x0
    out = []
    for y0, y1 in grid.rows:
        h = y1 - y0
        hsv = cv2.cvtColor(grid.image[y0 + h // 5:y1 - h // 10, x0 + w // 3:x1 - w // 12], cv2.COLOR_BGR2HSV)
        blue = (hsv[..., 0] > 85) & (hsv[..., 0] < 130) & (hsv[..., 1] > 50)
        out.append(float(((hsv[..., 2] < 185) & ~blue).mean()))
    return out


def used_columns(grid, extra=0.03):
    """손글씨가 있는 열. 가장 깨끗한 칸(인쇄만 있는 칸)보다 잉크가 많은지로 본다."""
    ink = [_ink(grid, i) for i in range(len(grid.cols))]
    blank = min(min(c) for c in ink)
    return [i for i, c in enumerate(ink) if max(c) - blank > extra]
