"""칸 이미지를 모델 입력으로 바꾼다. 학습과 사용이 반드시 이 코드를 함께 쓴다.

입력은 (2, SIZE, SIZE) uint8: 0번은 검은 필기, 1번은 빨간 필기(잔루·이닝 종료·교체 표시).
인쇄선은 모든 칸의 픽셀별 중앙값으로 빈 양식을 복원해 뺀다.
"""
import cv2
import numpy as np

from .grid import TONES, brightest, median, paper, redness

SIZE = 128
MARGIN = 0.05  # 글씨가 칸 밖으로 조금 나가는 것을 담는다
RED = np.clip((TONES - 20) / 60, 0, 1)  # 빨강이 센 정도 -> 빨간 필기의 짙기
RED_BYTE = (RED * 255).astype(np.uint8)


def darkness(form, value):
    """빈 양식보다 어두운 정도(0~255)"""
    d = form - value
    d -= 0.08
    d /= 0.35
    np.clip(d, 0, 1, out=d)
    d *= 255
    return d.astype(np.uint8)


def _raw(grid, col, row):
    x0, x1 = grid.cols[col]
    y0, y1 = grid.rows[row]
    x0 += round(grid.strip * (x1 - x0))
    mx, my = round((x1 - x0) * MARGIN), round((y1 - y0) * MARGIN)
    h, w = grid.image.shape[:2]
    c = grid.image[max(0, y0 - my):min(h, y1 + my), max(0, x0 - mx):min(w, x1 + mx)]
    c = cv2.resize(c, (SIZE * 2, SIZE * 2), interpolation=cv2.INTER_AREA)
    grey = brightest(c)
    red = redness(c)
    value = (TONES / paper(grey)).take(grey)  # 값이 256가지뿐이라 표에서 찾는다
    value[RED[red] > 0.2] = 1.0
    return value, red


def cell_inputs(grid):
    """{(열, 행): 입력}. 열·행은 0부터."""
    raw = {(c, r): _raw(grid, c, r) for c in range(len(grid.cols)) for r in range(len(grid.rows))}
    form = median([v for v, _ in raw.values()]).astype(np.float32)
    form = cv2.erode(form, np.ones((7, 7), np.uint8))
    out = {}
    for k, (value, red) in raw.items():
        out[k] = np.stack([cv2.resize(x, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for x in (darkness(form, value), cv2.LUT(red, RED_BYTE))])
    return out
