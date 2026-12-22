"""KBO 기록 기호를 획 단위로 그려 정답과 함께 만든다. 글꼴이나 실제 기록지를 쓰지 않는다.

출력은 core/cells.py 의 모델 입력과 같은 모양(검은 필기, 빨간 필기)이다.
"""
import cv2
import numpy as np

from ..core.cells import SIZE
from ..core.labels import BASES, BY_HOW, CENTER, HOW, RESULT

K = 2  # 이 배율로 그린 뒤 줄인다
S = SIZE * K


def _arc(cx, cy, rx, ry, a, b, n=12):
    t = np.radians(np.linspace(a, b, n))
    return [(cx + rx * np.cos(x), cy + ry * np.sin(x)) for x in t]


# 글자 = 여러 필기체 변형, 변형 = 획 목록, 획 = 0~1 상자 안의 점들
_BOX = [[(.1, .1), (.12, .92)], [(.1, .1), (.9, .1), (.88, .92)], [(.12, .9), (.9, .9)]]
G = {
    "1": [[[(.5, 0), (.5, 1)]], [[(.6, 0), (.4, 1)]]],
    "2": [[[(.1, .22), (.35, 0), (.8, .1), (.75, .45), (.1, 1), (.95, .95)]],
          [[(.1, .15), (.6, 0), (.85, .3), (.4, .75), (.1, .95), (.3, .8), (.95, 1)]]],
    "3": [[[(.1, .1), (.6, 0), (.8, .25), (.35, .48), (.85, .65), (.6, 1), (.05, .9)]],
          [[(.1, .05), (.85, .05), (.4, .42), (.85, .65), (.55, 1), (.05, .88)]]],
    "4": [[[(.5, 0), (.1, .62), (.95, .62)], [(.7, .3), (.65, 1)]], [[(.2, 0), (.15, .5), (.9, .5)], [(.75, 0), (.7, 1)]],
          [[(.55, 0), (.05, .7), (.9, .6)], [(.75, .1), (.7, 1)]]],
    "5": [[[(.85, .02), (.25, .05), (.18, .42), (.7, .4), (.85, .7), (.55, 1), (.05, .9)]],
          [[(.25, .05), (.18, .42), (.7, .4), (.85, .7), (.5, 1), (.05, .9)], [(.2, .05), (.95, .0)]]],
    "6": [[[(.7, 0), (.25, .4), (.12, .75), (.45, 1), (.85, .75), (.55, .52), (.15, .7)]]],
    "7": [[[(.05, .05), (.9, .05), (.45, 1)]], [[(.1, .3), (.12, .05), (.9, .05), (.75, .5), (.65, 1)]]],
    "8": [[[(.75, .1), (.3, .05), (.3, .35), (.75, .65), (.6, 1), (.2, .9), (.3, .6), (.75, .3), (.7, .08)]],
          [_arc(.5, .25, .28, .25, 0, 370), _arc(.5, .75, .33, .25, -90, 280)]],
    "9": [[[(.8, .15), (.4, 0), (.15, .3), (.5, .5), (.8, .2), (.75, .6), (.6, 1)]],
          [_arc(.45, .27, .3, .27, 0, 370), [(.77, .2), (.7, 1)]]],
    "B": [[[(.15, 0), (.12, 1)], [(.12, .03), (.7, .05), (.65, .4), (.2, .47), (.85, .6), (.7, .98), (.1, 1)]],
          [[(.1, .05), (.0, 1)], [(.0, .1), (.6, .0), (.7, .25), (.25, .5), (.9, .65), (.75, .95), (.2, .95)]],  # 1과 3처럼 떨어진 모양
          [[(.2, .15), (.1, 1)], [(.1, .1), (.8, .05), (.7, .4), (.3, .48), (1.0, .7), (.5, 1.0)]],
          [[(.3, .1), (.1, .95)], [(.0, .15), (.55, .0), (.95, .12), (.75, .38), (.35, .5)],
           [(.35, .5), (.95, .6), (.9, .85), (.45, 1), (.05, .92)]],
          [[(.25, .0), (.05, 1), (.3, .1), (.85, .05), (.4, .48), (.95, .7), (.5, 1), (.1, .95)]]],
    "K": [[[(.15, 0), (.12, 1)], [(.85, .02), (.15, .55), (.9, 1)]],
          [[(.15, 0), (.12, 1)], [(.9, .0), (.15, .6)], [(.4, .4), (1, 1)]],
          [[(-.4, .3), (-.2, .95), (.6, .1)], [(.6, .1), (.3, .55), (1.3, .95)]],  # 체크 표시와 꺾쇠가 떨어진 필기체
          [[(-.5, .15), (-.25, .9), (.45, .3)], [(.75, .05), (.4, .5), (1.5, .8)]],
          [[(-.1, .2), (.1, 1), (.9, .0)], [(.42, .5), (1.2, 1)]]],
    "H": [[[(.12, 0), (.1, 1)], [(.85, 0), (.85, 1)], [(.1, .5), (.85, .47)]]],
    "P": [[[(.15, 0), (.12, 1.05)], [(.12, .05), (.75, .05), (.75, .42), (.15, .52)]]],
    "F": [[[(.2, .03), (.15, 1)], [(.18, .03), (.95, .0)], [(.17, .48), (.75, .45)]]],
    "f": [[[(.8, .1), (.5, 0), (.4, .3), (.35, 1.1)], [(.1, .45), (.75, .42)]]],
    "L": [[[(.2, 0), (.12, .97), (.85, .95)]]],
    "I": [[[(.5, 0), (.5, 1)], [(.2, .02), (.8, .0)], [(.2, 1), (.8, .98)]]],
    "E": [[[(.85, .03), (.15, .05), (.12, .97), (.9, .95)], [(.14, .48), (.75, .47)]]],
    "S": [[[(.85, .12), (.45, 0), (.15, .22), (.75, .6), (.7, .92), (.1, .95)]],
          [[(.9, .05), (.2, .08), (.15, .4), (.75, .5), (.7, .9), (.05, .98)]]],
    "W": [[[(.0, 0), (.25, 1), (.5, .3), (.72, 1), (1, 0)]]],
    "C": [[[(.85, .12), (.45, 0), (.12, .5), (.45, 1), (.9, .9)]]],
    "T": [[[(.0, .03), (1, .0)], [(.5, .02), (.48, 1)]]],
    "A": [[[(.05, 1), (.5, 0), (.95, 1)], [(.22, .65), (.8, .62)]]],
    "R": [[[(.15, 0), (.12, 1)], [(.12, .05), (.75, .08), (.7, .42), (.15, .5), (.85, 1)]]],
    "G": [[[(.85, .12), (.45, 0), (.12, .5), (.45, 1), (.85, .8), (.85, .55), (.5, .55)]]],
    "0": [[_arc(.5, .5, .35, .5, -80, 290, 16)]],
    "-": [[[(.05, .5), (.95, .47)]], [[(-.1, .5), (.35, .48)], [(.6, .5), (1.1, .47)]], [[(-.3, .52), (1.2, .46)]]],
    "(": [[[(.8, 0), (.3, .3), (.3, .7), (.8, 1)]]],
    ")": [[[(.2, 0), (.7, .3), (.7, .7), (.2, 1)]]],
    "一": [[[(.05, .5), (.95, .47)]]],
    "二": [[[(.2, .22), (.8, .18)], [(.05, .8), (.95, .76)]]],
    "三": [[[(.15, .12), (.85, .08)], [(.2, .5), (.8, .47)], [(.05, .92), (.95, .88)]]],
    "四": [[*_BOX, [(.38, .12), (.36, .6), (.2, .75)], [(.62, .1), (.62, .7), (.85, .7)]],
          [*_BOX, [(.37, .1), (.37, .9)], [(.63, .1), (.63, .9)]],
          [*_BOX, [(.38, .1), (.35, .7)], [(.62, .1), (.65, .7)]]],
    "五": [[[(.12, .05), (.88, .02)], [(.5, .05), (.38, .95)], [(.2, .45), (.8, .42), (.75, .95)], [(.0, .97), (1, .94)]],
          [[(.12, .05), (.88, .02)], [(.5, .05), (.48, .95)], [(.2, .5), (.8, .47)], [(.8, .47), (.78, .95)],
           [(.0, .97), (1, .94)]]],
    "六": [[[(.5, 0), (.52, .2)], [(.05, .38), (.95, .35)], [(.38, .55), (.1, 1)], [(.6, .55), (.92, 1)]],
          [[(.48, 0), (.5, .3)], [(.0, .35), (1, .3)], [(.3, .5), (.05, .95)], [(.62, .45), (.95, .85)]],
          [[(.5, .05), (.48, .38)], [(.1, .42), (.92, .38)], [(.35, .6), (.2, .95)], [(.65, .6), (.8, .95)]]],
    "七": [[[(.02, .5), (.98, .33)], [(.42, 0), (.42, .85), (.55, .97), (.95, .9)]]],
    "八": [[[(.38, .1), (.3, .55), (.05, .95)], [(.58, .08), (.7, .55), (.98, .92)]],
          [[(.35, .2), (.1, .85)], [(.62, .15), (.92, .85)]],
          [[(.15, .15), (.1, .7), (.3, .85)], [(.6, .2), (.9, .65)]],  # い 처럼 쓴 것
          [[(.3, .1), (.05, .9)], [(.45, .1), (.7, .15), (.75, .6), (1, .9)]]],
    "九": [[[(.42, 0), (.38, .5), (.05, 1)], [(.05, .32), (.72, .28), (.68, .85), (.8, .98), (1, .8)]],
          [[(.4, 0), (.4, .45), (.1, 1)], [(.0, .4), (.7, .3), (.6, .8), (.95, .95)]],
          [[(.45, .0), (.4, .5), (.0, .95)], [(.0, .3), (.75, .25), (.6, .6), (.65, .95), (1.05, .9), (1.05, .7)]],
          [[(.35, .0), (.3, .6), (.0, 1)], [(.05, .35), (.65, .3), (.65, 1), (1, .95)]]],
}
KANJI = "一二三四五六七八九"
WIDE = {"-": .7, "(": .4, ")": .4, "1": .5, "W": 1.2, "I": .6}


class Pen:
    """기록원 한 명의 버릇(굵기, 기울기, 흔들림)을 정하고 두 장(검정, 빨강)에 그린다."""

    def __init__(self, rng, size=SIZE):
        self.r, self.size = rng, size * K
        self.dark, self.red = np.zeros((self.size, self.size), np.uint8), np.zeros((self.size, self.size), np.uint8)
        # 가는 샤프(약 2px)부터 저해상도 사진의 뭉툭한 글씨(약 7px)까지
        self.thick = K * size / 128 * float(np.exp(rng.uniform(np.log(1.6), np.log(7))))
        self.wide = rng.uniform(.8, 1.35)
        self.aspect = 1.0
        self.shear, self.wob = rng.normal(-.08, .12), rng.uniform(.01, .085)
        self.square = rng.random() < .3

    def stroke(self, pts, red=False, wob=None, thick=1.0, smooth=True):
        p = np.array(pts, float)
        p += self.r.normal(0, self.wob * .35 if wob is None else wob, p.shape)
        if smooth and len(p) > 2:
            for _ in range(2):  # 모서리를 둥글게
                q = np.empty((2 * len(p), 2))
                q[0], q[-1] = p[0], p[-1]
                q[1:-1:2], q[2:-1:2] = .75 * p[:-1] + .25 * p[1:], .25 * p[:-1] + .75 * p[1:]
                p = q
        t = max(1, int(round(self.thick * thick * self.r.uniform(.85, 1.15))))
        ink = int(self.r.uniform(170, 255))
        cv2.polylines(self.red if red else self.dark, [np.round(p * self.size * 16).astype(np.int32)], False, ink, t,
                      cv2.LINE_AA, 4)

    def text(self, s, cx, cy, h, w=None, red=False):
        """가운데가 (cx, cy), 높이 h인 글자들. w를 주면 그 폭에 맞춰 줄인다."""
        sizes = [WIDE.get(c, .72 if c not in KANJI else .95) * h * self.wide for c in s]
        sizes = [v * self.aspect for v in sizes]
        gap = h * self.r.uniform(.02, .2)
        total = sum(sizes) + gap * (len(s) - 1)
        k = min(1, w / total) if w else 1
        x = cx - total * k / 2
        for c, cw in zip(s, sizes):
            v = G[c][self.r.integers(len(G[c]))]
            sx, sy = self.r.uniform(.85, 1.12), self.r.uniform(.85, 1.1)
            rot, oy = self.r.normal(0, .07), self.r.normal(0, .05) * h
            for st in v:
                p = np.array(st, float) + self.r.normal(0, self.wob, (len(st), 2)) - .5
                p = p * [cw * k * sx, h * sy]
                p[:, 0] += (self.shear + self.r.normal(0, .06)) * -p[:, 1]
                p = p @ np.array([[np.cos(rot), np.sin(rot)], [-np.sin(rot), np.cos(rot)]])
                self.stroke(p + [x + cw * k / 2, cy + oy], red, wob=0)
            x += (cw + gap) * k
        return total * k

    def circle(self, cx, cy, rx, ry=None):
        ry, a = ry or rx * self.r.uniform(.8, 1.1), self.r.uniform(-140, -40)
        rx *= self.aspect
        pts = _arc(cx, cy, rx, ry, a, a + self.r.uniform(345, 400), 16)
        self.stroke(np.array(pts) + self.r.normal(0, .004, (16, 2)), wob=.002)

    def arrow(self, a, b, bend=0.0):
        a, b = np.array(a), np.array(b)
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        self.stroke([a, (a + b) / 2 + n * bend, b])
        for s in (-1, 1):
            self.stroke([b, b - d * .06 + n * s * .05])


def _digit(r):
    return str(r.integers(1, 10))


POS = {"second": (.78, .19), "third": (.21, .19), "home": (.21, .8)}


def _move(p, base, how, by):
    r = p.r
    x, y = np.array(POS[base]) + r.normal(0, .02, 2)
    h, kan = r.uniform(.15, .23), KANJI[by - 1] if by else ""
    if how in ("advance", "rbi"):
        g = h * (.75 if how == "rbi" else 1)
        p.text(kan, x, y, g)
        if how == "rbi":
            p.circle(x, y, h * r.uniform(.62, .85))
        else:
            for s, c in ((-1, "("), (1, ")")):
                q = np.array(G[c][0][0]) - .5
                p.stroke(q * [h * .5, h * r.uniform(1.1, 1.6)] + [x + s * h * r.uniform(.6, .85), y])
        return
    if how == "arrow":
        return
    t = {"steal": "S", "wild_pitch": "W", "passed_ball": "P", "balk": "BK"}.get(how)
    if t:
        t += str(by)
    elif how == "error":
        t = r.choice([f"E{_digit(r)}", f"E{_digit(r)}-{_digit(r)}", f"{_digit(r)}-{_digit(r)}E"], p=[.6, .2, .2])
    elif how == "other":
        t = f"{_digit(r)}-{_digit(r)}"
    if how == "other" or r.random() < (.25 if how in ("error", "wild_pitch", "passed_ball") else .06):
        t = f"({t})"
    p.text(t, x, y, h, w=.4)
    if how == "steal" and r.random() < .3:
        p.stroke([(x - .13, y + h * .6), (x + .13, y + h * .58)])


def _out_note(p, base):
    r = p.r
    a, b = _digit(r), _digit(r)
    s = r.choice([f"CS{a}-{b}T", f"{a}-{b}", f"{a}-{b}T", f"{a}T", f"{a}B", f"{a}-{b}-{_digit(r)}"], p=[.25, .3, .15, .1, .1, .1])
    x, y = (.55, .15) if base == "second" else np.array(POS[base])
    p.text(s, x + r.normal(0, .04), y + r.normal(0, .015), r.uniform(.14, .2), w=.75 if base == "second" else .4)


def _ball_type(p, x, y, h, w):
    """타구 방향 점과 종류(땅볼 ⌣, 뜬공 ⌢, 직선 ―)"""
    r = p.r
    k = r.integers(4)
    if k == 0:
        p.stroke(_arc(x, y + h * .45, w * .7, h * .3, 160, 20))
    elif k == 1:
        p.stroke(_arc(x, y - h * .45, w * .7, h * .3, 200, 340))
    elif k == 2:
        p.stroke([(x - w * .5, y - h * .65), (x + w * .5, y - h * .67)])
    if r.random() < .5:
        dx, dy = [(-.65, 0), (.65, 0), (0, .7), (0, -.7)][r.integers(4)]
        q = np.array([x + dx * w, y + dy * h])
        p.stroke([q, q + .006], thick=1.3)


def _result(p, res):
    r = p.r
    x, y, h = .76 + r.normal(0, .03), .8 + r.normal(0, .03), r.uniform(.17, .33)
    d = _digit(r)
    if res in ("hit", "home_run"):
        a, b = (r.normal(.56, .03), r.normal(.99, .02)), (r.normal(.93, .025), r.normal(.53, .03))
        if res == "home_run":
            k = p.hr = r.uniform(.3, .46)  # 연필로 그린 마름모. 인쇄된 것과 크기가 비슷할 수도 있다
            a, b = (.5, .5 + k), (.5 + k, .5)
        p.stroke([a, b])
        s = d if r.random() < .75 else f"{d}{_digit(r)}"
        x, y, h = .83 + r.normal(0, .02), .82 + r.normal(0, .02), h * .8
        w = p.text(s, x, y, h, w=.27)
        if res == "hit" and r.random() < .3:  # 내야안타: 숫자를 감싼 호
            p.stroke([b, (r.normal(1.0, .02), .68), (r.normal(.98, .02), .92), (.8, 1.0), a])
        else:
            _ball_type(p, x, y, h, w * .7)
        return
    if res == "out":
        a, b, c = _digit(r), _digit(r), _digit(r)
        s = r.choice([f"{a}-3", f"{a}-{b}", f"F{a}", f"f{a}", f"L{a}", f"{a}A", f"{a}-{b}-{c}", f"L-{a}", f"IF{a}", f"{a}T"],
                     p=[.28, .08, .27, .08, .09, .06, .05, .03, .03, .03])
    else:
        s = {"strikeout": "K", "walk": "B", "intentional_walk": "IB", "hit_by_pitch": "HP"}.get(res)
        if res == "error":
            s = r.choice([f"E{d}", f"E{d}-{_digit(r)}", f"{d}-{_digit(r)}E"], p=[.6, .25, .15])
        elif res == "fielders_choice":
            s = r.choice([f"{d}-", "FC", d], p=[.6, .15, .25])
        elif res == "sac_bunt":
            s = f"{d}-{_digit(r)}"
        elif res == "sac_fly":
            s = f"F{d}"
    if res in ("out", "strikeout"):
        x, y, h = r.uniform(.55, .83), r.normal(.81, .035), h * r.uniform(.85, 1.2)
    w = p.text(s, x, y, h, w=.55)
    if res in ("out", "error") and r.random() < .3 or res == "fielders_choice" and "F" not in s:
        k = r.uniform(.45, .7)
        p.stroke(_arc(x, y + h * k, w * .5, h * .2, 160, 20))
    if res in ("sac_bunt", "sac_fly"):
        x0, x1, y0, y1 = x - w * .65, x + w * .65, y - h * .75, y + h * .8
        p.stroke([(x0, y1), (x0, y0), (x1, y0), (x1, y1)], smooth=False)
        n = 9
        zig = .02 if res == "sac_bunt" else 0
        p.stroke([(x0 + (x1 - x0) * i / (n - 1), y1 + zig * (-1) ** i) for i in range(n)])


def _center(p, c, coloured):
    r = p.r
    x, y = .5 + r.normal(0, .025), .48 + r.normal(0, .03)
    if c in ("I", "II", "III"):
        n, h = len(c), r.uniform(.2, .36)
        gap = r.uniform(.05, .08) + p.thick / S * r.uniform(.8, 1.2)  # 굵은 펜일수록 획 사이가 넓다
        x += r.normal(0, .05)
        for i in range(n):
            q = x + (i - (n - 1) / 2) * gap
            p.stroke([(q, y - h / 2), (q + p.shear * -h * .3, y + h / 2)])
        w = (n - 1) * gap / 2
        if r.random() < .93:
            p.stroke([(x - w - r.uniform(.03, .07), y - h / 2), (x + w + r.uniform(.03, .08), y - h / 2 - .01)])
        a, b = r.uniform(.04, .22, 2)
        p.stroke([(x - w - a, y + h / 2), (x + w + b, y + h / 2 + r.normal(0, .01))])
    elif c in ("earned", "unearned", "half"):
        a = r.uniform(.1, .165)
        p.circle(x, y, a)
        if c != "unearned":
            n = r.integers(3, 7)
            for i in range(n):
                t = (i + .5) / n * 1.7 - .85
                if c == "half" and t < 0:
                    continue
                k = a * np.sqrt(1 - t * t)
                p.stroke([(x + t * a + k * .35, y - k * .85), (x + t * a - k * .35, y + k * .85)])
    elif c == "left":
        h = r.uniform(.28, .55)
        q = np.array([(-.35, .32), (.0, .2), (.38, -.3), (.2, -.5), (.02, -.25), (-.05, .3), (.1, .5), (.3, .42)])
        if r.random() < .5:  # 아래로 길게 내려오는 모양
            q = np.array([(-.3, .3), (-.05, .28), (.3, -.25), (.2, -.5), (.0, -.3), (-.08, .2), (-.1, .7)])
        p.stroke(q * [h * .75, h] + [x, y], red=coloured)
    elif c == "end":
        h = r.uniform(.25, .4)
        for s in (0, 1):
            k = h * (1.0 if s == 0 else r.uniform(1, 2))
            q = x - .07 + s * r.uniform(.1, .17)
            p.stroke([(q + .06, y - h * .55), (q + .06 - k * .3, y - h * .55 + k)], red=coloured)
    elif c == "sub":
        if r.random() < .5:
            w, h = r.uniform(.04, .09), r.uniform(.35, .9)
            for s in (-1, 1):
                p.stroke([(x + s * w, y - h / 2), (x + s * w, y + h / 2)], red=coloured)
            for t in np.linspace(-h / 2, h / 2, int(h * 18)):
                p.stroke([(x - w, y + t + .03), (x + w, y + t - .03)], red=coloured)
        else:
            p.text("R", x + r.normal(0, .06), y, r.uniform(.3, .4), red=coloured)
            q = x + r.uniform(.12, .3)
            p.stroke([(q, y - .4), (q + r.normal(0, .02), y + .45)], red=coloured)
            if r.random() < .3:
                p.stroke([(x - .1, y - .2), (x - .25, y + .25)], red=coloured)


def _noise(p):
    """옆 열의 투구 기록, 남은 인쇄선, 투수 교체 물결선, 얼룩"""
    r = p.r
    if r.random() < .8:  # 오른쪽 끝에 걸친 다음 열의 투구 기록
        for y in np.arange(.08, .95, .16) + r.normal(0, .03):
            if r.random() < .55:
                x = r.uniform(.9, 1.05)
                if r.random() < .5:
                    p.circle(x + .03, y, .05)
                else:
                    a, b = r.normal(0, .05, 2)
                    p.stroke([(x, y - a), (x + r.uniform(.04, .1), y - b)])
                    if r.random() < .4:
                        p.stroke([(x, y - a + .04), (x + .07, y - b + .04)])
    if r.random() < .3:
        for x in r.choice([.04, .96], r.integers(1, 3)):
            p.stroke([(x, 0), (x + r.normal(0, .004), 1)], thick=.3)
    if r.random() < .15:  # 위아래 칸에서 넘어온 글씨
        y = r.choice([.0, 1.0])
        for _ in range(r.integers(1, 4)):
            x = r.uniform(.1, .95)
            p.stroke([(x, y - .03), (x + r.normal(0, .06), y + .03)])
    if r.random() < .12:
        y, x = np.linspace(0, 1, 22), r.choice([.02, .98])
        w = r.uniform(.01, .03) * np.sin(np.arange(22) * 1.3)
        red = r.random() < .7
        p.stroke(np.stack([y, r.choice([.02, .98]) + w], 1), red=red)
        if r.random() < .6:
            p.stroke(np.stack([x + w, y], 1), red=red)
    if r.random() < .08:
        x, y = r.uniform(.05, .95, 2)
        p.stroke([(x, y), (x + .01, y + .01)], thick=1.5, red=r.random() < .3)


def _printed(p):
    """덜 지워진 다이아몬드와 십자선"""
    r = p.r
    if r.random() < .5:
        a = r.uniform(.2, .36)
        v = int(r.uniform(15, 80) if r.random() < .8 else r.uniform(80, 190))  # 가끔은 거의 안 지워진 경우
        c = [(.5, .5 - a), (.5 + a, .5), (.5, .5 + a), (.5 - a, .5)]
        lines = [(c[i], c[(i + 1) % 4]) for i in range(4)] + [((.5, 0), c[0]), (c[1], (1, .5)), (c[2], (.5, 1)), ((0, .5), c[3])]
        gap = r.uniform(.03, .13)  # 점선부터 실선까지
        for a, b in lines:
            for t in np.arange(0, 1, .12):
                q = [np.array(a) + (np.array(b) - a) * u for u in (t, t + gap)]
                cv2.line(p.dark, *(tuple(int(z * S) for z in w) for w in q), v, 1)


def _finish(p, clean=False):
    r, out = p.r, []
    blur = r.random() < .3 and not clean
    n = r.integers(34, 70)
    m = cv2.getRotationMatrix2D((S / 2, S / 2), r.normal(0, 1.2), r.uniform(.95, 1.05))
    m[:, 2] += r.normal(0, .012 * S, 2)
    k = r.uniform(0, .022) * S  # 전체를 부드럽게 일그러뜨린다
    gx, gy = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32))
    mx, my = (g + cv2.resize(r.normal(0, k, (5, 5)).astype(np.float32), (S, S), interpolation=cv2.INTER_CUBIC) for g in (gx, gy))
    drop = cv2.resize(r.uniform(.45, 1.6, (12, 12)).astype(np.float32), (S, S)) if r.random() < .4 else None
    for a in (p.dark, p.red):
        a = cv2.remap(cv2.warpAffine(a, m, (S, S)), mx, my, cv2.INTER_LINEAR).astype(np.float32)
        if drop is not None:  # 연필이 흐린 부분
            a *= np.clip(drop, 0, 1)
        if blur:  # 저해상도 사진
            a = cv2.resize(cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA), (S, S), interpolation=cv2.INTER_CUBIC)
            a = (a - 50) * 2.2
        out.append(cv2.resize(np.clip(a, 0, 255).astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    return np.stack(out)


def _pick(r, table):
    k = list(table)
    w = np.array([table[x] for x in k], float)
    return k[r.choice(len(k), p=w / w.sum())]


def sample(rng, style=None, clean=False, aspect=None):
    """(모델 입력, 정답 번호 dict). 정답 형식은 labels.targets 와 같다.

    style: 같은 숫자를 주면 같은 필기 버릇을 쓴다. clean: 인쇄선과 사진 손상을 넣지 않는다(실제 용지에 얹을 때).
    aspect: 칸의 세로/가로. 납작한 칸(작은 값)은 정사각형으로 늘리면 글씨가 홀쭉해진다. 용지마다 0.7~1.15.
    """
    r, p = rng, Pen(rng)
    if style is not None:
        q = Pen(np.random.default_rng(style))
        p.thick, p.wide, p.shear, p.wob = q.thick, q.wide, q.shear, q.wob
    p.aspect = aspect or (r.uniform(.85, 1.15) if r.random() < .7 else r.uniform(.62, .85))
    coloured = r.random() < .6
    if not clean:
        _printed(p)
    how, by, second_line, third_line = dict.fromkeys(BASES, "none"), dict.fromkeys(BASES), False, False
    center = _pick(r, {"none": 7, "I": 9, "II": 9, "III": 9, "earned": 16, "unearned": 16, "half": 3, "left": 14, "end": 6, "sub": 4})
    if center in ("none", "end", "sub"):
        res = "empty"
    else:
        outs = center in ("I", "II", "III")
        reach = {"hit": 34, "walk": 14, "intentional_walk": 5, "hit_by_pitch": 9, "error": 13, "fielders_choice": 12}
        if outs and r.random() < .7:
            res = _pick(r, {"out": 50, "strikeout": 20, "sac_bunt": 8, "sac_fly": 8})
        else:
            if not outs and center != "left":
                reach["home_run"] = 7
            res = _pick(r, reach)
            if res != "home_run":
                n = {"left": r.choice([0, 1, 2], p=[.35, .4, .25])}.get(center, 3)
                if outs:
                    n = r.integers(1, 4)
                start = 0
                if res == "hit" and r.random() < .3:
                    second_line = True
                    third_line = r.random() < .4
                    start = 2 if third_line else 1
                last = r.integers(1, 10)
                i = start
                while i < n:
                    b = BASES[i]
                    if outs and i == n - 1:
                        how[b] = "out"
                        break
                    w = {"advance": 40, "steal": 14, "wild_pitch": 7, "passed_ball": 6, "balk": 4, "error": 8, "other": 3}
                    if center in ("earned", "unearned", "half"):
                        w["rbi"] = 70 if i == 2 else 16
                    if i == 2 and r.random() < .1:
                        break  # 홈에 아무것도 안 적힌 득점
                    how[b] = _pick(r, w)
                    if how[b] in BY_HOW:
                        by[b] = int(r.integers(1, 10))
                    if how[b] == "rbi" or r.random() < .08:
                        for j in range(i + 1, 3):
                            if j < n:
                                how[BASES[j]] = "arrow"
                        i = 3
                    i += 1
    _center(p, center, coloured)
    if res != "empty":
        _result(p, res)
    if second_line:
        j = r.normal(0, .015, 6)
        p.stroke([(.94 + j[0], .47 + j[1]), (.51 + j[2], .06 + j[3])])
        if third_line:
            p.stroke([(.51 + j[2], .06 + j[3]), (.07 + j[4], .48 + j[5])])
    if res == "home_run":
        j, k = r.normal(0, .012, (3, 2)), p.hr
        c = np.array([(.5 + k, .5), (.5, .5 - k), (.5 - k, .5)]) + j
        p.stroke([c[0], c[1]])
        p.stroke([c[1], c[2]])
        p.stroke([c[2], (.5, .5 + k)])
        if r.random() < .8:
            p.text(r.choice(["GH", f"1{r.integers(10, 40)}", f"1{r.integers(0, 4)}0"]), .84, .12, .13, w=.3)
            how["second"] = None
    for b in BASES:
        if how[b] == "out":
            _out_note(p, b)
        elif how[b] not in (None, "none"):
            _move(p, b, how[b], by[b])
    if how["home"] == "arrow":
        if how["third"] == "arrow":
            p.stroke([(.6, .1), (.3, .12), (.2, .3)])
        p.arrow((.18 + r.normal(0, .02), .33), (.17 + r.normal(0, .02), r.uniform(.55, .72)))
    elif how["third"] == "arrow":
        p.arrow((r.uniform(.4, .5), .18), (r.uniform(.12, .22), r.uniform(.16, .24)))
    _noise(p)
    y = {"center": CENTER.index(center), "result": RESULT.index(res)}
    for b in BASES:
        y[b] = None if how[b] is None else HOW.index(how[b])
        y[b + "_by"] = by[b]
    return _finish(p, clean), y
