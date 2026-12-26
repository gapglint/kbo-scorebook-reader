"""그림을 돌리고 펴고 키운다. OpenCV의 warpAffine, warpPerspective, INTER_CUBIC은 판마다 픽셀 사이 값을 다르게 반올림해 판독이 달라진다.

그래서 원본의 어느 자리를 읽을지를 여기서 정수로 정하고, OpenCV에는 그 자리의 값을 섞는 일만 맡긴다.
"""
import cv2
import numpy as np

FINE, PART = 10, 5  # 자리는 1/2^10 픽셀까지 셈하고, 섞을 때는 1/2^5 픽셀로 맞춘다
ROWS = 32           # 캐시에 들어가게 몇 줄씩 한다


def _fixed(v, bits):
    return np.floor(v * (1 << bits) + .5).astype(np.int32)


def _blend(img, x, y, out):
    """x, y: 원본의 자리(1/2^PART 픽셀 단위 정수). 서로 넓혀 맞출 수 있는 모양이면 된다."""
    at, low = np.empty((*out.shape[:2], 2), np.int16), (1 << PART) - 1
    at[..., 0], at[..., 1] = x >> PART, y >> PART
    part = np.empty(out.shape[:2], np.uint16)
    part[...] = (y & low) << PART | (x & low)
    cv2.remap(img, at, part, cv2.INTER_LINEAR, dst=out, borderMode=cv2.BORDER_REPLICATE)


def _new(img, size):
    return np.empty((size[1], size[0], *img.shape[2:]), img.dtype)


def affine(img, m, size):
    """cv2.warpAffine(img, m, size, borderMode=BORDER_REPLICATE)와 같은 일"""
    a, b, c, d, e, f = (float(v) for v in np.ravel(m))
    det = a * e - b * d
    a, b, d, e, c, f = e / det, -b / det, -d / det, a / det, (b * f - e * c) / det, (d * c - a * f) / det
    out, x, y = _new(img, size), np.arange(size[0])[None], np.arange(size[1])[:, None]
    half, down = 1 << (FINE - PART - 1), FINE - PART
    if b == d == 0:  # 옮기고 키우기만 하면 가로와 세로를 따로 셈할 수 있다
        _blend(img, (_fixed(a * x, FINE) + _fixed(np.float64(c), FINE) + half) >> down, (_fixed(e * y, FINE) + _fixed(np.float64(f), FINE) + half) >> down, out)
        return out
    xa, xd, yb, ye = _fixed(a * x, FINE), _fixed(d * x, FINE), _fixed(b * y + c, FINE) + half, _fixed(e * y + f, FINE) + half
    for i in range(0, size[1], ROWS):
        _blend(img, (xa + yb[i:i + ROWS]) >> down, (xd + ye[i:i + ROWS]) >> down, out[i:i + ROWS])
    return out


def perspective(img, m, size):
    """cv2.warpPerspective(img, m, size, borderMode=BORDER_REPLICATE)와 같은 일"""
    (a, b, c), (d, e, f), (g, h, i) = np.float64(m).tolist()
    # 거꾸로 가는 변환. 3x3이라 식으로 바로 푼다. 전체에 곱해진 수는 나눌 때 없어진다
    t = (e * i - f * h, c * h - b * i, b * f - c * e), (f * g - d * i, a * i - c * g, c * d - a * f), (d * h - e * g, b * g - a * h, a * e - b * d)
    t = np.float64(t) / t[2][2]
    out, x = _new(img, size), np.arange(size[0], dtype=np.float64)[None]
    xs = [(v[0] * x).astype(np.float32) for v in t]  # 1/2^PART 픽셀까지는 32비트 실수로 넉넉하다
    for r in range(0, size[1], ROWS):
        y = np.arange(r, min(size[1], r + ROWS), dtype=np.float64)[:, None]
        sx, sy, w = (p + (v[1] * y + v[2]).astype(np.float32) for p, v in zip(xs, t))
        np.divide(np.float32(1 << PART), w, out=w)
        for s in (sx, sy):
            s *= w
            s += np.float32(.5)
            np.floor(s, out=s)
        _blend(img, sx.astype(np.int32), sy.astype(np.int32), out[r:r + ROWS])
    return out


def _taps(n, scale, last):
    """새 자리마다 섞을 원본 네 자리와 무게(합이 2048)"""
    at = ((np.arange(n) + .5) * scale - .5).astype(np.float32)
    i = np.floor(at).astype(np.int64)
    t, a = at - i.astype(np.float32), np.float32(-.75)
    u, v = t + 1, 1 - t
    c = [((a * u - 5 * a) * u + 8 * a) * u - 4 * a, ((a + 2) * t - (a + 3)) * t * t + 1, ((a + 2) * v - (a + 3)) * v * v + 1]
    c = np.rint(np.stack([*c, 1 - c[0] - c[1] - c[2]]) * 2048).astype(np.int32)
    return [np.clip(i + k, 0, last) for k in (-1, 0, 1, 2)], c


def cubic(img, size=None, k=None):
    """cv2.resize(img, size, fx=k, fy=k, interpolation=INTER_CUBIC)와 같은 일. 8비트 그림만 된다."""
    h, w = img.shape[:2]
    W, H = size or (round(w * k), round(h * k))
    xs, cx = _taps(W, 1 / k if k else w / W, w - 1)
    ys, cy = _taps(H, 1 / k if k else h / H, h - 1)
    out, more = _new(img, (W, H)), (1,) * (img.ndim - 2)
    for r in range(0, H, ROWS):
        rows = [y[r:r + ROWS] for y in ys]
        low, high = rows[0][0], rows[3][-1] + 1
        part = img[low:high].astype(np.int32)
        across = sum(np.take(part, x, axis=1) * c.reshape(1, W, *more) for x, c in zip(xs, cx))
        v = sum(across[y - low] * c[r:r + ROWS].reshape(-1, 1, *more) for y, c in zip(rows, cy))
        out[r:r + ROWS] = np.clip((v + (1 << 21)) >> 22, 0, 255)
    return out
