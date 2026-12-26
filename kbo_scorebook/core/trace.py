"""2루타·3루타를 나타내는 연필선을 이미지 처리로 찾는다(LLM 호출 없음).

주자가 간 길을 칸의 바깥쪽 대각선으로 긋는다. 오른쪽 꼭짓점→위 꼭짓점이면 2루타,
이어서 왼쪽 꼭짓점까지 내려오면 3루타다.
인쇄선은 모든 칸의 픽셀별 중앙값으로 빈 양식을 복원해 뺀다. 그래서 용지 양식에 매이지 않는다.
"""
import cv2
import numpy as np

from .grid import brightest, median, paper

SIZE = 200
LINE, NO_LINE = 0.8, 0.65  # 이상이면 선 있음, 미만이면 없음, 사이는 사람이 확인
HITS = ("single", "double", "triple")


def _cell(grid, col, row):
    x0, x1 = grid.cols[col]
    y0, y1 = grid.rows[row]
    x0 += round(grid.strip * (x1 - x0))
    c = cv2.resize(grid.image[y0:y1, x0:x1], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    grey = brightest(c)
    c = c.astype(int)
    red = (c[..., 2] - np.maximum(c[..., 0], c[..., 1])) > 30  # 잔루 표시와 투수 교체선
    value = grey / paper(grey)
    return np.where(red, 1.0, value).astype(np.float32)


def ink_masks(grid):
    """{(열, 행): 손글씨 마스크}. 열·행은 0부터."""
    cells = {(c, r): _cell(grid, c, r) for c in range(len(grid.cols)) for r in range(len(grid.rows))}
    form = median(list(cells.values())).astype(np.float32)
    form = cv2.erode(form, np.ones((7, 7), np.uint8))  # 칸마다 몇 픽셀씩 어긋나는 인쇄선까지 덮는다
    return {k: cv2.dilate(((form - v) > 0.2).astype(np.uint8), np.ones((4, 4), np.uint8)) > 0
            for k, v in cells.items()}


def _candidates(xs):
    """후보 직선과 양옆 평행선이 지나는 픽셀의 번호. 모양 (직선 수, 3, 점 수)."""
    t = np.linspace(0.12, 0.88, 60)  # 양 끝은 다른 선과 만나므로 뺀다
    xx, yy = [], []
    for ax in xs:
        for ay in np.linspace(0.40, 0.58, 7):
            for bx in np.linspace(0.42, 0.58, 7):
                for by in np.linspace(-0.04, 0.12, 6):
                    nx, ny = np.array([by - ay, ax - bx]) / np.hypot(bx - ax, by - ay) * 0.08
                    xx.append([ax + d * nx + (bx - ax) * t for d in (0, -1, 1)])
                    yy.append([ay + d * ny + (by - ay) * t for d in (0, -1, 1)])
    yy, xx = (np.clip((np.array(v) * SIZE).astype(int), 0, SIZE - 1) for v in (yy, xx))
    return yy * SIZE + xx


_SECOND = _candidates(np.linspace(0.88, 1.02, 7))
_THIRD = _candidates(np.linspace(-0.02, 0.12, 7))


def line_scores(mask):
    """(1→2루 선, 2→3루 선) 점수(최대 1). 꼭짓점을 조금씩 옮긴 후보 중 가장 잘 이어진 직선을 쓴다.

    점수 = 선이 이어진 정도 - 양옆에 있는 잉크. 장타면 그 칸에 다른 글씨가 없어 선만 남는다.
    한자나 괄호가 빽빽해도 이어진 것처럼 보이므로 양옆을 함께 봐야 한다."""
    out = []
    for at in (_SECOND, _THIRD):
        cover = np.count_nonzero(mask.take(at), axis=2) / at.shape[2]
        out.append(float((cover[:, 0] - cover[:, 1:].mean(axis=1)).max()))
    return tuple(out)


def refine(cell, second, third):
    """선 점수로 안타 종류를 바로잡는다. 안타인지 아닌지는 바꾸지 않고, 어긋나면 unsure에 남긴다."""
    if not cell.get("pa"):
        return
    result = cell.get("result")
    unsure = list(cell.get("unsure") or [])
    if result in HITS:
        if second >= LINE:
            cell["result"] = "triple" if third >= LINE else "double"
            doubt = NO_LINE <= third < LINE
        else:
            doubt = second >= NO_LINE
            if not doubt:
                cell["result"] = "single"
        if doubt:
            unsure.append("result")
    elif result != "home_run" and second >= LINE:
        unsure.append("result")
    cell["unsure"] = sorted(set(unsure))


def refine_all(grid, readings):
    """readings: [(열 번호(0부터), 판독 결과)]. 제자리에서 고친다."""
    masks = ink_masks(grid)
    for col, reading in readings:
        for row in range(len(grid.rows)):
            cell = reading["cells"].get(f"r{row + 1}")
            if cell and cell.get("pa"):
                refine(cell, *line_scores(masks[col, row]))
    return readings
