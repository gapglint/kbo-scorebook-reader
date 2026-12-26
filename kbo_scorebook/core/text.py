"""표 한 칸의 글자(이름, 숫자)를 모델 입력으로 바꾸고, 글자를 자모로 풀고 다시 묶는다."""
import cv2
import numpy as np

from . import warp
from .grid import median

HEIGHT, WIDTH = 48, 192
MARGIN = .18  # 글씨가 칸 위아래로 넘친다

ONSET = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
VOWEL = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
CODA = ("", *"ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")
DIGITS = "0123456789."  # .은 0을 뜻하는 점
# 0번은 CTC의 빈칸. 초성과 종성은 모양과 자리가 달라 따로 둔다
VOCAB = ["", *DIGITS, *("초" + c for c in ONSET), *("중" + c for c in VOWEL), *("종" + c for c in CODA[1:])]
CODE = {v: i for i, v in enumerate(VOCAB)}


def encode(s):
    """글자열 -> 모델 번호. 다루지 않는 글자(한자 등)가 있으면 None"""
    out = []
    for c in s:
        if c in DIGITS:
            out.append(CODE[c])
        elif "가" <= c <= "힣":
            k = ord(c) - 0xAC00
            out += [CODE["초" + ONSET[k // 588]], CODE["중" + VOWEL[k % 588 // 28]]]
            if k % 28:
                out.append(CODE["종" + CODA[k % 28]])
        else:
            return None
    return out


def syllable(o, v, c=""):
    return chr(0xAC00 + ONSET.index(o) * 588 + VOWEL.index(v) * 28 + CODA.index(c))


def column_inputs(image, col, rows):
    """표의 한 열을 행마다 (HEIGHT, WIDTH) uint8 필기로. 인쇄된 글자와 선은 행들의 중앙값으로 지운다."""
    (x0, x1), h = col, rows[0][1] - rows[0][0]
    my, mx = round(h * MARGIN), round(h * .12)
    scale = HEIGHT / (h + 2 * my)
    w = min(WIDTH, round((x1 - x0 + 2 * mx) * scale))
    cells = []
    for y0, y1 in rows:
        c = image[max(0, y0 - my):y1 + my, max(0, x0 - mx):x1 + mx]
        c = cv2.resize(c, (w * 2, HEIGHT * 2), interpolation=cv2.INTER_AREA) if scale < .5 else warp.cubic(c, (w * 2, HEIGHT * 2))
        grey = c.astype(np.float32).max(axis=2)  # 빨간 글씨는 옅어지고 검은 글씨만 남는다
        cells.append(grey / max(1.0, np.percentile(grey, 80)))
    form = cv2.erode(median(cells).astype(np.float32), np.ones((5, 5), np.uint8))
    out = np.zeros((len(rows), HEIGHT, WIDTH), np.uint8)
    for i, c in enumerate(cells):
        ink = np.clip((form - c - .08) / .35, 0, 1)
        out[i, :, :w] = cv2.resize((ink * 255).astype(np.uint8), (w, HEIGHT), interpolation=cv2.INTER_AREA)
    return out
