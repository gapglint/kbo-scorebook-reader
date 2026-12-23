"""투구란(칸 왼쪽의 볼카운트란)의 기호와 모델 입력. 학습과 사용이 함께 쓴다.

입력은 (3, HEIGHT, WIDTH) uint8: 검은 필기, 빨간 필기, 투구란의 위치.
투구란이 넘치면 왼쪽이나 오른쪽 칸의 하단에 이어 적으므로 양옆을 함께 담는다.
"""
import cv2
import numpy as np

from .grid import brightest, paper

HEIGHT, WIDTH = 192, 160
STRIDE = 4      # 출력 지도 한 칸이 입력 몇 픽셀인지
CHANGE_ROWS = HEIGHT // 8  # 타석 도중 교체선의 높이를 나누는 칸 수
MARGIN = 0.06   # 칸 위아래로 더 담는 비율

# 기호: 이름, 뜻
KINDS = {"S": "그대로 보낸 스트라이크 ○", "W": "헛스윙 ⊖", "F": "파울 △", "B": "볼 ∖", "H": "타격 완료 θ",
         "X": "자동 고의4구 ×", "BW": "번트 헛스윙 ●", "BF": "번트 파울 ▲", "V": "시간 위반 볼 v",
         "P1": "1루 견제", "P2": "2루 견제", "P3": "3루 견제",
         "C": "투수 교체 물결선"}  # 이 뒤의 투구부터 새 투수
NAMES = list(KINDS)
PITCHES = ("S", "W", "F", "B", "H", "BW", "BF")  # 투수가 실제로 던진 공(투구수에 든다)
TICK, OVER = len(NAMES), len(NAMES) + 1          # 덧붙는 성질: 주루 가로선, 투구란 밖에 넘쳐 쓴 것
CHANNELS = len(NAMES) + 2


def _raw(grid, col, row):
    x0, x1 = grid.cols[col]
    y0, y1 = grid.rows[row]
    h, half = (y1 - y0) * (1 + 2 * MARGIN), grid.strip * (x1 - x0) / 2
    scale, cx = 2 * HEIGHT / h, x0 + half
    m = np.float32([[scale, 0, WIDTH - cx * scale], [0, scale, -(y0 - (y1 - y0) * MARGIN) * scale]])
    if scale < 1:  # 크게 줄일 때 가는 선이 사라지지 않게
        k = max(1, round(1 / scale))
        a, b = int(max(0, cx - WIDTH / scale)), int(max(0, y0 - h * .1))
        part = grid.image[b:int(y1 + h * .1), a:int(cx + WIDTH / scale) + 2]
        part = cv2.blur(part, (k, k))
        m[:, 2] += m[:, :2] @ np.float32([a, b])
    else:
        part = grid.image
    c = cv2.warpAffine(part, m, (WIDTH * 2, HEIGHT * 2), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    grey = brightest(c)
    red = np.clip((c[..., 2].astype(np.float32) - np.maximum(c[..., 0], c[..., 1]) - 20) / 60, 0, 1)
    return np.where(red > .2, 1.0, grey.astype(np.float32) / paper(grey)), red, half * scale / 2


def strip_mask(half):
    m = np.zeros((HEIGHT, WIDTH), np.uint8)
    m[:, max(0, round(WIDTH / 2 - half)):round(WIDTH / 2 + half)] = 255
    return m


def strip_inputs(grid):
    """{(열, 행): 입력}. 열·행은 0부터."""
    raw = {(c, r): _raw(grid, c, r) for c in range(len(grid.cols)) for r in range(len(grid.rows))}
    form = np.median(np.stack([v[0] for v in raw.values()]), axis=0).astype(np.float32)
    form = cv2.erode(form, np.ones((7, 7), np.uint8))
    out = {}
    for k, (value, red, half) in raw.items():
        dark = np.clip((form - value - .08) / .35, 0, 1)
        out[k] = np.stack([*(cv2.resize((np.clip(x, 0, 1) * 255).astype(np.uint8), (WIDTH, HEIGHT),
                                        interpolation=cv2.INTER_AREA) for x in (dark, red)), strip_mask(half)])
    return out
