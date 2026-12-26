"""기록지 이미지에서 이닝 열과 타순 행을 찾아 열 단위로 잘라낸다.

선 검출과 기울기 보정은 yasumorishima/baseball-scorebook-reader(MIT)의
cv/grid_detect.py 를 바탕으로 했다. 원본은 칸 크기가 픽셀 값으로 고정돼 있어,
여기서는 반복 간격을 이미지에서 직접 추정한다(해상도·용지에 무관).
"""
from dataclasses import dataclass

import cv2
import numpy as np

from . import warp

SLOTS = 9
STRIP = (0.07, 0.35)  # 볼카운트란이 열 너비에서 차지하는 비율의 범위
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


def brightest(c):
    """픽셀마다 가장 밝은 채널. 색이 있는 글씨는 옅어지고 검은 글씨만 남는다."""
    b, g, r = cv2.split(c)
    return cv2.max(cv2.max(b, g), r)


def paper(grey):
    """종이의 밝기: 0~255 정수 그림의 80% 지점. np.percentile(grey, 80)과 같은 값을 더 빨리 구한다."""
    n = np.cumsum(cv2.calcHist([grey], [0], None, [256], [0, 256]).ravel().astype(np.int64))
    at = .8 * (grey.size - 1)
    a, b = np.searchsorted(n, [int(at), min(int(at) + 1, grey.size - 1)], side="right")
    return max(1.0, a + (b - a) * (at - int(at)))


def median(stack):
    """np.median(stack, axis=0)과 같은 값. 같은 자리의 값을 이어 놓고 캐시에 들어갈 만큼씩 정렬하면 몇 배 빠르다."""
    a = np.stack(stack)
    n, flat, part = len(a), a.reshape(len(a), -1), 4096
    out = np.empty(flat.shape[1], a.dtype)
    for i in range(0, len(out), part):
        b = flat[:, i:i + part].T.copy()
        b.sort(axis=1)
        out[i:i + part] = (b[:, (n - 1) // 2] + b[:, n // 2]) / a.dtype.type(2)
    return out.reshape(a.shape[1:])


def pieces(mask):
    """이어진 조각들: (수, 번호 그림, 위치와 크기). 번호를 16비트로 적으면 큰 사진에서 두 배 넘게 빠르다."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, None, None, None, 8, cv2.CV_16U)
    if n >= 60000:  # 16비트에 다 담기지 않는다
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    return n, lab, st


def _binary(gray):
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, 31, 15)


def skew_angle(gray):
    bw = _binary(cv2.resize(gray, None, fx=0.25, fy=0.25))
    h, w = bw.shape
    best, best_v = 0.0, -1.0
    y, x = np.nonzero(bw)
    y, x = y - h / 2, x - w / 2

    def search(angles):
        """검은 점들을 돌렸을 때 줄마다의 개수가 가장 들쭉날쭉한 각. 그림을 돌리지 않고 점이 갈 줄만 셈한다."""
        nonlocal best, best_v
        for a in angles:
            t = np.deg2rad(a)
            to = y * np.cos(t) - x * np.sin(t) + h / 2
            to = to[(to >= 0) & (to < h - 1)]
            row = to.astype(np.int64)
            part = to - row  # 두 줄 사이에 걸친 점은 나눠 센다
            v = float(np.var(np.bincount(row, 1 - part, h) + np.bincount(row + 1, part, h)))
            if v > best_v:
                best, best_v = float(a), v

    search(np.arange(-3.0, 3.01, 0.1))
    if abs(best) > 2.85:  # 더 많이 기울었다
        search(np.arange(3.1, 8.01, 0.1) * np.sign(best))
    return best


def pages(data):
    """TIF 파일에 든 쪽수. TIF가 아니면 1"""
    order = {b"II": "little", b"MM": "big"}.get(data[:2])
    if order is None or int.from_bytes(data[2:4], order) != 42:
        return 1
    at, n, seen = int.from_bytes(data[4:8], order), 0, set()
    while at and at not in seen and at + 2 <= len(data):
        seen.add(at)
        n += 1
        end = at + 2 + 12 * int.from_bytes(data[at:at + 2], order)
        at = int.from_bytes(data[end:end + 4], order)
    return max(1, n)


def cut(data):
    """끝이 잘린 JPG인지. 옛 OpenCV는 빠진 아래쪽을 회색으로 채워 말없이 연다."""
    if data[:2] != b"\xff\xd8":
        return False
    at = 2
    while data[at:at + 1] == b"\xff" and data[at + 1:at + 2] != b"\xda":  # 작은 미리보기 그림이 든 머리말을 건너뛴다
        at += 1 if data[at + 1:at + 2] == b"\xff" else 2 + int.from_bytes(data[at + 2:at + 4], "big")
    return data.find(b"\xff\xd9", at) < 0


def load(path, turn=False):
    """turn: 거꾸로 찍힌 사진이면 돌려서 연다."""
    try:  # 윈도우의 cv2.imread는 한글 경로를 읽지 못한다
        data = np.fromfile(str(path), np.uint8)
        count = pages(data.tobytes()) if str(path).lower().endswith((".tif", ".tiff")) else 1
        img = None if cut(data.tobytes()) else cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        img = None
    if img is not None and count > 1:
        raise GridError(f"{count}쪽짜리 TIF입니다. 첫 쪽만 읽히지 않도록 한 쪽씩 나눠 저장하세요")
    if img is None:
        raise GridError("이미지를 읽을 수 없습니다. 파일이 깨졌거나 사진이 아닙니다")
    if img.shape[0] > img.shape[1]:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if turn:
        img = cv2.rotate(img, cv2.ROTATE_180)
    if img.shape[1] < MIN_WIDTH:
        k = MIN_WIDTH / img.shape[1]
        img = warp.cubic(img, k=k)
    a = skew_angle(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if abs(a) >= 0.15:
        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        img = warp.affine(img, m, (w, h))
    return flatten(img)


def _slopes(mask, vertical, min_len):
    """긴 선마다 (위치, 기울기). 세로선이면 dx/dy, 가로선이면 dy/dx."""
    n, lab, st = pieces(mask)
    out = []
    for i in range(1, n):
        x, y, w, h = st[i][:4]
        if (h if vertical else w) < min_len or (w if vertical else h) > 0.1 * min_len:
            continue
        yy, xx = np.nonzero(lab[y:y + h, x:x + w] == i)
        a, b = (yy, xx) if vertical else (xx, yy)
        out.append(((x + w / 2) if vertical else (y + h / 2), float(np.polyfit(a, b, 1)[0])))
    return np.array(out)


def _slope_at(found):
    """위치에 따라 고르게 변하는 기울기(원근)를 튀는 값에 끌려가지 않게 맞춘다."""
    keep = np.ones(len(found), bool)
    for _ in range(4):
        c = np.polyfit(found[keep, 0], found[keep, 1], 1)
        err = np.abs(np.polyval(c, found[:, 0]) - found[:, 1])
        keep = err <= max(0.0006, 2.5 * float(np.median(err)))
        if keep.sum() < 4:
            break
    return lambda v: float(np.polyval(c, v))


def flatten(img, least=0.0012):
    """비스듬히 찍힌 표를 직사각형으로 편다. 휘어진 정도가 너비의 least보다 작으면 그대로 둔다."""
    h, w = img.shape[:2]
    bw = _binary(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    kv, kh = ((1, h // 40), (w // 40, 1))
    v = _slopes(cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, kv)), True, 0.15 * h)
    z = _slopes(cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, kh)), False, 0.15 * w)
    if len(v) < 6 or len(z) < 6:
        return img
    fv, fz = _slope_at(v), _slope_at(z)
    # 기준점(가운데)에서 네 변을 따라간 교점이 원래의 네 모서리
    quad = []
    for x, y in ((0, 0), (w, 0), (w, h), (0, h)):
        a, b = fz(y), fv(x)  # y' = y + a(x' - w/2), x' = x + b(y' - h/2)
        yy = (y + a * (x - b * h / 2 - w / 2)) / (1 - a * b)
        quad.append((x + b * (yy - h / 2), yy))
    quad, rect = np.float32(quad), np.float32([(0, 0), (w, 0), (w, h), (0, h)])
    if not least * w < np.abs(quad - rect).max() < 0.1 * w:
        return img
    return warp.perspective(img, cv2.getPerspectiveTransform(quad, rect), (w, h))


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
    n, _, st = pieces(vert)
    xs = [int(st[i][0] + st[i][2] // 2) for i in range(1, n) if st[i][3] >= 0.30 * h]
    n, _, st = pieces(horz)
    ys = [int(st[i][1] + st[i][3] // 2) for i in range(1, n) if st[i][2] >= 0.40 * w]
    return _cluster(xs, gap), _cluster(ys, gap)


def broken_lines(bw, run, near, least=0.45):
    """세로선의 x 목록. 글씨에 끊긴 조각의 길이를 합쳐서 본다. 가로선은 전치해서 넣는다.
    run: 조각의 최소 길이(점선은 뺀다). near: 조금 기운 선을 이어 주는 옆 픽셀 수."""
    mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, run)))
    cover = (cv2.dilate(mask, np.ones((1, 2 * near + 1), np.uint8)) > 0).mean(axis=0)
    out, x, w = [], 0, len(cover)
    while x < w:
        e = x
        while e < w and cover[e] >= least:
            e += 1
        if 0 < e - x <= 8 * near:  # 넓은 얼룩은 선이 아니다
            out.append((x + e - 1) // 2)
        x = max(e, x + 1)
    return out


def inning_columns(xs, tol=0.04):
    """(좁은 볼카운트란 + 넓은 타석칸)이 같은 간격으로 반복되는 구간을 찾는다."""
    starts = []
    for a, b, c in zip(xs, xs[1:], xs[2:]):
        if STRIP[0] <= (b - a) / (c - a) <= 0.32:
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
    return _extend([(s, s + width) for s in best], xs)


def _extend(cols, xs, tol=0.03):
    """가는 볼카운트선이 안 잡힌 끝쪽 열을 굵은 경계선의 간격으로 이어 붙인다.
    경계선이 글씨에 끊겨 빠졌으면 볼카운트선이 보일 때만 두 열까지 건너뛴다.
    사이에 다른 세로선이 있으면(이름란, 성적란) 이닝 열이 아니므로 멈춘다."""
    pitch = (cols[-1][0] - cols[0][0]) / (len(cols) - 1)

    def step(edge, side):
        for k in (1, 2, 3):
            hit = [x for x in xs if abs(x - edge - side * k * pitch) <= tol * pitch * k]
            if not hit:
                continue
            a, b = sorted((edge, min(hit, key=lambda x: abs(x - edge - side * k * pitch))))
            w = (b - a) / k
            at = [divmod((x - a) / w, 1) for x in xs if a + 0.05 * w < x < b - 0.05 * w]
            strips = {int(n) for n, f in at if STRIP[0] <= f <= STRIP[1]}
            if any(0.05 < f < 0.95 and not STRIP[0] <= f <= STRIP[1] for _, f in at) or len(strips) < k - 1:
                return []
            return [(round(a + w * n), round(a + w * (n + 1))) for n in range(k)]
        return []

    while new := step(cols[0][0], -1):
        cols = new + cols
    while new := step(cols[-1][1], 1):
        cols = cols + new
    return cols


def strip_ratio(xs, cols):
    """열 너비에서 왼쪽 볼카운트란의 비율."""
    r = [(x - x0) / (x1 - x0) for x0, x1 in cols for x in xs if STRIP[0] <= (x - x0) / (x1 - x0) <= STRIP[1]]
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


def split_header(gray, cols, strip, header, rows, ys):
    """번호 행의 높이는 용지마다 다르다. 볼카운트선은 타순 행에만 있으므로, 번호 행으로 본 곳에
    그 선이 있으면 거기가 1번 타순이다."""
    bw = _binary(gray)

    def has_strip(y0, y1):
        m = (y1 - y0) // 8
        r = max(2, gray.shape[1] // 600)
        cover = []
        for x0, x1 in cols:
            x = round(x0 + strip * (x1 - x0))
            part = bw[y0 + m:y1 - m, max(0, x - r):x + r + 1]
            cover.append(float((part > 0).any(axis=1).mean()))
        return float(np.median(cover)) > 0.6

    if not has_strip(*header):
        return header, rows[:SLOTS]
    h = header[1] - header[0]
    above = [y for y in ys if 0.5 * h <= header[0] - y <= 2 * h]
    top = max(above) if above else max(0, header[0] - h)
    return (top, header[0]), ([header] + rows)[:SLOTS]


def detect(path, turn=False):
    img = load(path, turn)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    xs, ys = line_positions(gray)
    bw, w = _binary(gray), img.shape[1]
    gap, near = max(3, w // 700), max(1, w // 1200)
    found = []
    for lines in (ys, _cluster(ys + broken_lines(bw.T.copy(), w // 60, near), gap)):
        try:
            found.append((*batter_rows(lines), lines))
        except GridError as e:
            error = e
    if not found:
        raise error
    header, rows, ys = max(found, key=lambda f: len(f[1]))
    y0, y1 = rows[0][0], rows[-1][1]
    joined = _cluster(xs + broken_lines(bw[y0:y1], max(9, (y1 - y0) // 40), near), gap)
    found = []
    for lines in (xs, joined):
        try:
            cols = inning_columns(lines)
            found.append((cols, strip_ratio(lines, cols)))
        except GridError:
            pass
    if not found:
        raise GridError("이닝 열을 찾지 못했습니다")
    cols, strip = max(found, key=lambda f: len(f[0]))  # 같으면 끊기지 않은 선으로 찾은 쪽
    header, rows = split_header(gray, cols, strip, header, rows, ys)
    return Grid(img, cols, header, rows, strip)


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
        part = grid.image[y0 + h // 5:y1 - h // 10, x0 + w // 3:x1 - w // 12]
        hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV)
        blue = (hsv[..., 0] > 85) & (hsv[..., 0] < 130) & (hsv[..., 1] > 50)
        out.append(float(((hsv[..., 2] < 0.75 * np.percentile(hsv[..., 2], 80)) & ~blue).mean()))
    return out


def used_columns(grid, extra=0.03):
    """손글씨가 있는 열. 가장 깨끗한 칸(인쇄만 있는 칸)보다 잉크가 많은지로 본다."""
    ink = [_ink(grid, i) for i in range(len(grid.cols))]
    blank = min(min(c) for c in ink)
    return [i for i, c in enumerate(ink) if max(c) - blank > extra]
