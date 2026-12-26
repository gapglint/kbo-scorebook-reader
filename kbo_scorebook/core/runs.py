"""흑백 그림에서 긴 선을 찾는다. OpenCV로 해도 결과는 같지만 큰 사진에서는 이쪽이 몇 배 빠르다."""
import cv2
import numpy as np

ROWS = 16  # 캐시에 들어가게 몇 줄씩 한다


def _window(a, k, op, axis, outside):
    """자리마다 [i - k//2, i - k//2 + k)에 든 값을 모두 op로 묶는다. 묶은 것끼리 다시 묶어 k번이 아니라 log k번에 끝낸다."""
    pad = [(0, 0), (0, 0)]
    pad[axis] = k // 2, k - 1 - k // 2
    b, s = np.pad(a, pad, constant_values=outside), 1
    while s < k:
        d = min(s, k - s)
        b = op(b[:-d], b[d:]) if axis == 0 else op(b[:, :-d], b[:, d:])
        s += d
    return b


def _long(a, k, axis):
    return _window(_window(a, k, np.bitwise_and, axis, 255), k, np.bitwise_or, axis, 0)


def tall(bw, k):
    """세로로 k픽셀 넘게 이어진 곳만 남긴다. MORPH_OPEN을 (1, k) 네모로 한 것과 같다. bw는 0과 255"""
    return np.unpackbits(_long(np.packbits(bw, axis=1), k, 0), axis=1, count=bw.shape[1]) * np.uint8(255)


def wide(bw, k):
    """가로로 k픽셀 넘게 이어진 곳만 남긴다."""
    out = np.empty_like(bw)
    for i in range(0, len(bw), ROWS):
        out[i:i + ROWS] = _long(bw[i:i + ROWS], k, 1)
    return out


def _used(mask, axis):
    """무언가 있는 줄의 번호. 두 줄씩 묶어 고르고, 떨어진 것이 붙지 않게 사이에 빈 줄을 남긴다."""
    n = mask.shape[axis]
    some = mask.any(axis=1) if axis == 0 else np.bitwise_or.reduce(mask, axis=0) > 0
    pair = np.append(some, False)[:n + n % 2].reshape(-1, 2).any(axis=1)
    pair[1:] |= pair[:-1].copy()
    return np.nonzero(np.repeat(pair, 2)[:n])[0]


def pieces(mask):
    """이어진 조각마다 [x, y, 너비, 높이]와 그 조각의 그림. 빈 줄을 빼고 찾는다."""
    ys, xs = _used(mask, 0), _used(mask, 1)
    if not len(ys):
        return []
    small = mask[ys].take(xs, axis=1)
    n, lab, st, _ = cv2.connectedComponentsWithStats(small, None, None, None, 8, cv2.CV_16U)  # 16비트가 두 배 빠르다
    if n >= 60000:  # 16비트에 다 담기지 않는다
        n, lab, st, _ = cv2.connectedComponentsWithStats(small)
    return [((int(xs[x]), int(ys[y]), w, h), lab[y:y + h, x:x + w], i) for i, (x, y, w, h) in enumerate(st[1:, :4].tolist(), 1)]
