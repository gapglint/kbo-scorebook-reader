"""한글 이름과 숫자 칸을 그린다. 한글은 공개 손글씨 글꼴(SIL OFL), 숫자는 글꼴과 획 그림을 섞어 쓴다."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..core import text as T
from . import jamo
from .synth import G as _G

K = 2
# 표에서는 숫자를 더 흘려 쓴다. 8은 고리 하나와 긴 꼬리(f 모양), 4와 7은 꼬리가 길다
G = {**_G,
     "8": _G["8"] + [[[(.8, .2), (.6, .0), (.35, .1), (.4, .35), (.55, .6), (.5, .95), (.3, 1.05), (.25, .85), (.5, .6), (.75, .45)]],
                     [[(.75, .25), (.7, .0), (.4, .05), (.45, .4), (.5, .7), (.35, 1.05), (.2, .9), (.4, .6), (.85, .4)]],
                     [[(.7, .3), (.85, .1), (.6, .0), (.45, .2), (.5, .6), (.45, 1.1)], [(.2, .5), (.75, .42)]],
                     [[(.2, .25), (.3, .7), (.6, .95), (.75, .7), (.45, .45), (.5, .1), (.85, .0), (.8, .3), (.3, .6)]]],
     "4": _G["4"] + [[[(.45, 0), (.05, .55), (.95, .5)], [(.75, .1), (.45, 1.3)]], [[(.3, .1), (.1, .55), (.6, .6), (1, .5)], [(.95, -.05), (.45, 1.2)]]],
     "7": _G["7"] + [[[(.05, .3), (.2, .1), (.9, .05), (.6, .6), (.4, 1.4)]], [[(.1, .35), (.15, .05), (.35, .15), (.9, .0), (.45, 1.25)]]]}
SURNAMES = ("김이박최정강조윤장임한오서신권황안송류전홍고문양손배조백허유남심노정하곽성차주우구신임나전민유진지엄채원천방공강현함변염양"
            "변여추노도소신석선설마길주연방위표명기반왕금옥육인맹제모장남탁국여진어은편구용")
GIVEN = ("민준서예도윤시우주원하지호후현건진선우영수성재혁태규상동훈철기용석종호찬승범정환경균근광국권남대덕두명문배병봉빈산삼섭세소순식신안양언"
         "연열오완욱웅원윤은의인일임장제조중지창천청충택필학한해형홍화효휘희강걸결겸곤관구권금길나다담라란람래로룡루류륜률리린마만모무미백별보복"
         "비빛사새샘솔슬승시아애엘여온요운유율을음이자잔잘준채초치탁탄평표하헌혜흠흥")
FOREIGN = "로드리게스페르난데브란켈리알칸타라요키시윌머폰트플렉센니퍼트소사밴헤켄린드블럼루친스키뷰캐넌수아레즈벤자민파노태너반즈와이드너앤더슨엘리아스크로우시라카와맥키넌코너하트네일곤살레산체후라도헤이수스쿠에바멩덴데이비슨레예오스틴"


class Fonts:
    def __init__(self, folder):
        from pathlib import Path
        paths = sorted(Path(folder).rglob("*.woff")) + sorted(Path(folder).rglob("*.ttf"))
        self.hangul, self.digits, self.blank = [], [], {}
        self.near = None  # 앞서 그린 칸. 위아래 행의 글씨가 넘어온 모습에 쓴다
        for p in paths:
            f = ImageFont.truetype(str(p), 64)
            blank = self.blank[id(f)] = np.array(f.getmask("\uffff")).tobytes()
            for text, out in (("김현", self.hangul), ("058", self.digits)):
                if all(np.array(f.getmask(c)).any() and np.array(f.getmask(c)).tobytes() != blank for c in text):
                    out.append(f)
        if not self.hangul or not self.digits:
            raise SystemExit(f"한글·숫자 손글씨 글꼴이 필요합니다: {folder}")


    def has(self, f, s):
        return all(np.array(f.getmask(c)).tobytes() != self.blank[id(f)] for c in s)


def name(r):
    k = r.random()
    if k < .82:
        s = str(r.choice(list(SURNAMES))) + "".join(r.choice(list(GIVEN), 2 if r.random() < .95 else 1))
    elif k < .9:  # 외국인 선수
        n, i = r.integers(2, 6), r.integers(0, len(FOREIGN) - 6)
        s = FOREIGN[i:i + n]
    else:  # 드문 글자
        s = "".join(chr(0xAC00 + int(r.integers(11172))) for _ in range(r.integers(2, 4)))
    return s


def number(r):
    k = r.random()
    if k < .22:
        return "."
    if k < .55:
        return str(r.integers(0, 10))
    return str(r.integers(10, 100)) if k < .9 else str(r.integers(100, 200))


def _glyph(font, c):
    """글자 하나를 잘라낸 그림(흰 글씨)."""
    m = Image.new("L", (128, 128))
    ImageDraw.Draw(m).text((30, 24), c, font=font, fill=255)
    a = np.array(m)
    ys, xs = np.nonzero(a > 60)
    if not len(ys):
        return np.zeros((8, 8), np.uint8)
    a = a[max(0, ys.min() - 3):ys.max() + 4, max(0, xs.min() - 3):xs.max() + 4]
    return a


def _thin(a, width):
    """굵은 글꼴을 뼈대만 남긴 뒤 원하는 굵기로 다시 긋는다. 펜 글씨처럼 굵기가 고르게 된다."""
    b, skel, k = (a > 110).astype(np.uint8) * 255, np.zeros_like(a), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while b.any():
        e = cv2.erode(b, k)
        skel |= cv2.subtract(b, cv2.dilate(e, k))
        b = e
    skel = cv2.morphologyEx(skel, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(cv2.dilate(skel, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))), (3, 3), 0)


def _paste(canvas, g, cx, cy, w, h, r, shear):
    a, b = g.shape
    rot = r.normal(0, .06)
    m = np.array([[w / b, shear * h / a], [0, h / a]])
    m = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]]) @ m
    m = np.hstack([m, (np.array([cx, cy]) - m @ [b / 2, a / 2])[:, None]])
    np.maximum(canvas, cv2.warpAffine(g, m, canvas.shape[::-1], flags=cv2.INTER_AREA), out=canvas)


def _stroke_digit(canvas, c, cx, cy, w, h, thick, r, shear):
    v = G["0" if c == "." else c]
    wob = r.uniform(.01, .07)
    for st in v[r.integers(len(v))]:
        p = np.array(st, float) + r.normal(0, wob, (len(st), 2)) - .5
        if len(p) > 2:
            for _ in range(2):
                q = np.empty((2 * len(p), 2))
                q[0], q[-1] = p[0], p[-1]
                q[1:-1:2], q[2:-1:2] = .75 * p[:-1] + .25 * p[1:], .25 * p[:-1] + .75 * p[1:]
                p = q
        p = p * [w, h]
        p[:, 0] += shear * p[:, 1]
        cv2.polylines(canvas, [np.round((p + [cx, cy]) * 16).astype(np.int32)], False, int(r.uniform(180, 255)), thick, cv2.LINE_AA, 4)


def sample(r, fonts):
    """(입력, 정답 글자열)"""
    H, W = T.HEIGHT * K, T.WIDTH * K
    c = np.zeros((H, W), np.uint8)
    pen = max(1, int(round(K * np.exp(r.uniform(np.log(.8), np.log(2.8))))))
    shear = r.normal(-.2, .18)
    words = r.random() < .6
    s = "" if r.random() < .06 else name(r) if words else number(r)
    cell = r.uniform(.75, 1) * W if words else r.uniform(.2, .45) * W   # 칸 너비
    if words and s:
        by_stroke = jamo.style(r) if r.random() < .6 else None
        f = fonts.hangul[r.integers(len(fonts.hangul))]
        if not by_stroke and not fonts.has(f, s):  # 이 글꼴에 없는 드문 글자
            s = "".join(r.choice(list(GIVEN), len(s)))
        h = H * r.uniform(.42, .78)
        w = h * r.uniform(.65, 1.15)
        room = (cell - w * len(s)) / len(s)
        gap = r.uniform(-.08 * w, max(.0, min(room, 1.6 * w)))
        total = w * len(s) + gap * (len(s) - 1)
        if total > cell * .96:
            w, gap = w * cell * .96 / total, gap * cell * .96 / total
            total = cell * .96
        x = r.uniform(.02 * W, max(.021 * W, cell - total)) + w / 2
        slope = r.normal(0, .02)
        for i, q in enumerate(s):
            if by_stroke:
                jamo.draw(c, q, x + r.normal(0, .05) * w, H * .5 + slope * (x - W / 2) + r.normal(0, .06) * h,
                          w * r.uniform(.8, 1.12), h * r.uniform(.8, 1.12), pen, r, by_stroke)
                x += w + gap
                continue
            g = _glyph(f, q)
            k = max(w / g.shape[1], h / g.shape[0])
            if r.random() < .75:
                g = _thin(g, max(1, int(round(pen / k))))
            _paste(c, g, x + r.normal(0, .05) * w, H * .5 + slope * (x - W / 2) + r.normal(0, .06) * h,
                   w * r.uniform(.8, 1.12), h * r.uniform(.8, 1.12), r, shear + r.normal(0, .05))
            x += w + gap
    elif s:
        h = H * r.uniform(.4, .82)
        w = h * r.uniform(.4, .8)
        gap = r.uniform(-.05, .35) * w
        total = w * len(s) + gap * (len(s) - 1)
        if total > cell * .95:
            w, gap, total = w * cell * .95 / total, gap * cell * .95 / total, cell * .95
        x, y = r.uniform(.01 * W, max(.011 * W, cell - total)) + w / 2, H * r.uniform(.42, .6)
        f = fonts.digits[r.integers(len(fonts.digits))] if r.random() < .5 else None
        for q in s:
            if q == ".":  # 0 대신 찍는 점
                a, b = r.normal(0, .06, 2) * H
                cv2.line(c, (int(x), int(y)), (int(x + a), int(y + abs(b))), 230, pen, cv2.LINE_AA)
            elif f:
                g = _glyph(f, q)
                ww = w * (.35 if q == "1" and g.shape[1] < g.shape[0] * .45 else 1)
                k = max(ww / g.shape[1], h / g.shape[0])
                _paste(c, _thin(g, max(1, int(round(pen / k)))) if r.random() < .7 else g, x, y + r.normal(0, .05) * h,
                       ww * r.uniform(.8, 1.15), h * r.uniform(.8, 1.15), r, shear)
            else:
                _stroke_digit(c, q, x, y + r.normal(0, .05) * h, w * (.5 if q == "1" else r.uniform(.8, 1.15)), h * r.uniform(.8, 1.15), pen, r, shear)
            x += w + gap
    clean = c.copy()
    if fonts.near is not None and r.random() < .6:
        for way in (-1, 1):
            if r.random() < .7:
                d = int(H * r.uniform(.7, .78)) * way
                np.maximum(c, cv2.warpAffine(fonts.near, np.float32([[1, 0, r.normal(0, .02) * W], [0, 1, d]]), (W, H)), out=c)
    if s:
        fonts.near = clean
    # 위아래 행의 글씨, 옆 칸의 글씨, 덜 지워진 선과 인쇄 글자
    for edge in (0, H):
        if r.random() < .2:
            for _ in range(r.integers(1, 5)):
                x = r.uniform(0, cell)
                d = r.uniform(.03, .16) * H * (1 if edge == 0 else -1)
                cv2.line(c, (int(x), edge), (int(x + r.normal(0, .08) * H), int(edge + d)), int(r.uniform(150, 255)), pen, cv2.LINE_AA)
    if r.random() < .3:
        for x in (r.uniform(0, .02) * W, cell - r.uniform(0, .02) * W):
            if r.random() < .5:
                y = r.uniform(.1, .9) * H
                cv2.line(c, (int(x), int(y)), (int(x + r.normal(0, .03) * H), int(y + r.uniform(.1, .4) * H)), 220, pen, cv2.LINE_AA)
    if r.random() < .3:
        v = int(r.uniform(15, 130))
        for y in (.13, .87):
            cv2.line(c, (0, int(y * H)), (int(cell), int(y * H)), v, int(r.integers(1, 4)))
        if r.random() < .5:
            x = int(r.uniform(.3, 1) * cell)
            cv2.line(c, (x, 0), (x, H), v, int(r.integers(1, 4)))
    k = r.uniform(.2, 1.6) * K   # 부드러운 일그러짐
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    mx, my = (g + cv2.resize(r.normal(0, k, (4, 14)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) for g in (gx, gy))
    a = cv2.remap(c, mx, my, cv2.INTER_LINEAR).astype(np.float32)
    if r.random() < .4:
        a *= np.clip(cv2.resize(r.uniform(.4, 1.6, (4, 16)).astype(np.float32), (W, H)), 0, 1)
    if r.random() < .35:
        n = r.uniform(.25, .55)
        a = cv2.resize(cv2.resize(a, None, fx=n, fy=n, interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_CUBIC)
        a = (a - 40) * 1.9
    return cv2.resize(np.clip(a, 0, 255).astype(np.uint8), (T.WIDTH, T.HEIGHT), interpolation=cv2.INTER_AREA), s
