"""투구란 한 칸을 획 단위로 그려 정답 위치와 함께 만든다. 글꼴이나 실제 기록지를 쓰지 않는다."""
import cv2
import numpy as np

from ..core import pitches as P
from .synth import KANJI, K, Pen, _arc

S = P.HEIGHT * K
CUT = (S - P.WIDTH * K) // 2          # 정사각형에 그린 뒤 좌우를 자른다
TOP, BOTTOM = P.MARGIN / (1 + 2 * P.MARGIN), (1 + P.MARGIN) / (1 + 2 * P.MARGIN)  # 칸의 위아래


def _sequence(r):
    """그럴듯한 투구 순서. [(기호, 가로선)]"""
    if r.random() < .13:
        return []
    if r.random() < .03:
        return [("X", r.random() < .2)]
    long = r.random() < .35  # 긴 승부를 자주 보여 준다
    out, b, s = [], 0, 0
    w = dict(S=17, W=12, F=20 if long else 14, B=40 if long else 34, H=5 if long else 20, BW=1.2, BF=1.6, V=.7)
    names, prob = list(w), np.array(list(w.values())) / sum(w.values())
    wild = r.random() < .06  # 규칙에 안 맞게 적힌 칸
    stop = r.integers(1, 6) if r.random() < .07 else 99  # 주자 아웃으로 이닝이 끝나 중간에 멈춘 칸
    run = r.random() < .35
    while len(out) < min(stop, 12):
        if r.random() < .015:
            out.append((f"P{r.integers(1, 4)}", False))
            continue
        k = names[r.choice(len(names), p=prob)]
        out.append((k, bool(run and r.random() < .3)))
        b += k in "BV"
        s = s + 1 if k in ("S", "W", "BW", "BF") else min(2, s + 1) if k == "F" else s
        if k == "H" or not wild and (b == 4 or s == 3) or r.random() < .01:
            break
    if r.random() < .03:  # 중간에 자동 고의4구
        out[-1] = ("X", False)
    return out


class Hand:
    """기록원 한 명이 기호를 쓰는 버릇"""

    def __init__(self, r):
        self.r = r
        self.kind_h = r.choice(4, p=[.2, .2, .15, .45])  # θ: 흘려 쓴 고리, 기운 타원과 선, 인쇄체, 길쭉한 고리에 \\
        self.tall = r.uniform(1.0, 1.75)
        self.lean = r.uniform(.15, 1.2)                  # 볼의 기울기(세로/가로)
        self.tick = r.normal(.35, .25)                   # 가로선 기울기
        self.w, self.h = r.uniform(.55, .95), r.uniform(.62, .98)
        self.bar = r.uniform(.42, 1.1)                   # 헛스윙 선 길이
        self.slash = r.uniform(.5, 1.3) if r.random() < .25 else 0  # 헛스윙을 ⊘로 쓰는 사람
        self.jit = r.uniform(.02, .09)

    def draw(self, p, k, x, y, w, h, red=False):
        r = self.r
        w, h = w * self.w * r.uniform(.85, 1.15), h * self.h * r.uniform(.85, 1.12)
        c = np.array([x, y])

        def st(pts, thick=1.0, smooth=True):
            q = np.array(pts, float) + r.normal(0, self.jit * .6, (len(pts), 2))
            p.stroke(q * [w, h] + c, red, wob=0, thick=thick, smooth=smooth)

        def ring(rx=.5, ry=.5):
            a = r.uniform(-150, -30)
            st(_arc(0, 0, rx, ry, a, a + r.uniform(330, 410), 14))

        if k in ("S", "W", "BW"):
            f = r.uniform(.85, 1.0)
            ring(.5 * f, .5)
            if k != "S":
                a, t = self.bar * r.uniform(.8, 1.3), r.normal(0, .08)
                u, v, k_ = r.uniform(.7, 1.1), r.uniform(.8, 1.3), self.slash * r.uniform(.8, 1.2) * .8
                st([(-a * u, t + a * u * k_ + r.normal(0, .06)), (a * v * (.8 if k_ else 1), t - a * v * k_ * .8 + r.normal(0, .06))])
            if k == "BW":
                for t in np.linspace(-.4, .4, 7):
                    st([(-.45 * np.sqrt(1 - (2 * t) ** 2), t), (.45 * np.sqrt(1 - (2 * t) ** 2), t + .04)], thick=1.5)
        elif k in ("F", "BF"):
            top, a, b = (r.normal(0, .08), -.5), (-.5, r.uniform(.35, .5)), (r.uniform(.45, .6), r.uniform(.35, .55))
            if r.random() < .5:  # 한붓으로 그리며 끝이 삐져나온다
                st([top, a, b, (top[0] - .1, -.5 - r.uniform(0, .15))], smooth=False)
            else:
                st([top, a], smooth=False)
                st([(top[0] - .05, top[1] - r.uniform(0, .15)), (b[0] + r.uniform(0, .25), b[1] + r.uniform(0, .2))], smooth=False)
                st([(a[0] - r.uniform(0, .15), a[1]), (b[0], b[1] - r.uniform(0, .15))], smooth=False)
            if k == "BF":
                for t in np.linspace(-.3, .4, 6):
                    q = .5 * (t + .5)
                    st([(-q, t), (q, t + .03)], thick=1.5)
        elif k == "B":
            a = np.array([.5, .5 * self.lean * r.uniform(.7, 1.3)])
            a *= min(1, .5 / a[1]) * r.uniform(.8, 1.15)
            bend = r.normal(0, .06)
            st([-a, (bend, -bend), a])
        elif k == "V":
            st([(-.4, -.4), (r.normal(0, .05), .4), (.45, -.45)], smooth=False)
        elif k == "X":
            st([(-.45, -.4), (.45, .4)])
            st([(.45, -.4), (-.45, .4)])
        elif k == "H":
            v = self.kind_h if r.random() < .85 else r.integers(4)
            if v == 3:
                h *= self.tall * r.uniform(.85, 1.1)
                q = np.array(_arc(0, 0, r.uniform(.3, .42), .5, -60, 300 + r.uniform(-15, 40), 16))
                q[:, 0] -= q[:, 1] * r.uniform(.25, .75)  # 위가 오른쪽으로 기운다
                st(q)
                if r.random() < .6:  # 위로 삐친 시작
                    st([(r.uniform(.2, .5), r.uniform(-.75, -.6)), (r.uniform(.0, .2), -.42)])
                y = r.uniform(-.25, .05)
                st([(r.uniform(-.35, -.1), y), (.1, y + .22), (r.uniform(.4, .68), y + r.uniform(.3, .5))])
            elif v == 0:
                h *= r.uniform(1, 1.35)
                # 위에서 시작해 왼쪽 아래로 돌아 올라와 오른쪽 아래로 빠진다
                st([(.3, -.65), (.0, -.3), (-.42, .2), (-.38, .55), (-.05, .4), (.38, -.1), (.35, -.42), (.0, -.42), (-.2, -.2),
                    (.1, .1), (.55, r.uniform(.2, .45))])
            else:
                q = np.array(_arc(0, 0, .36 if v == 1 else .42, .55, -80, 290, 14))
                t = r.uniform(.25, .7) if v == 1 else r.normal(0, .1)
                q = q @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
                st(q)
                a, z = r.uniform(-.35, .35), r.uniform(.28, .62)
                st([(-z, -a), (r.uniform(.28, .62), a)] if r.random() < .8 else [(-.3, 0), (.3, 0)])
        elif k[0] == "P":  # 길게 비낀 선에 짧은 획을 견제한 루만큼 긋는다
            g = r.uniform(.05, .3)
            st([(-.75, g), (.8, -g)])
            n = int(k[1])
            for i in range(n):
                q = (i - (n - 1) / 2) * .28
                st([(q - .16, -g * q - r.uniform(.2, .32)), (q + .16, -g * q + r.uniform(.2, .32))])


def _around(p, sx, half):
    """양옆 칸에 적힌 것: 진루 기호, 타구 숫자, 원, 화살표, 인쇄된 타순 번호, 남은 선"""
    r = p.r
    left, right = sx - half, sx + half
    words = ["B", "HP", "K", f"{r.integers(1, 10)}", f"{r.integers(1, 10)}-3", f"E{r.integers(1, 10)}", f"F{r.integers(1, 10)}",
             f"{r.integers(1, 10)}-", f"S{r.integers(1, 10)}", f"W{r.integers(1, 10)}", "BK", f"({r.integers(1, 10)}-{r.integers(1, 10)})"]

    def word(x, y, side):
        s = words[r.integers(len(words))]
        h = r.uniform(.12, .24)
        x += side * r.uniform(.0, .12)
        if r.random() < .45:
            c = KANJI[r.integers(9)]
            p.text(c, x, y, h * .8)
            if r.random() < .5:
                p.circle(x, y, h * r.uniform(.6, .8))
            else:
                for q in (-1, 1):
                    p.stroke([(x + q * h * .5, y - h * .7), (x + q * h * .8, y), (x + q * h * .5, y + h * .7)])
        else:
            p.text(s, x, y, h)
            if r.random() < .3:  # 안타의 빗금과 호
                p.stroke([(x - h * .9, y + h * .7), (x + h * .2, y - h * .9)])
            if r.random() < .3:
                p.stroke(_arc(x, y + h * .5, h * .6, h * .3, 160, 20))
    if r.random() < .22:  # 첫 열 왼쪽의 인쇄된 타순 번호
        n = r.integers(1, 10)
        for i, y in enumerate((.2, .5, .8)):
            p.text(f"{i or ''}{n}", left - r.uniform(.1, .22), y, r.uniform(.08, .13))
        for y in (.36, .64):
            if r.random() < .5:
                p.stroke([(0, y), (left, y)], thick=.6)
    else:
        if r.random() < .45:
            word(left - r.uniform(.14, .2), r.uniform(.17, .3), -1)
        if r.random() < .6:
            word(left - r.uniform(.14, .2), r.uniform(.68, .85), -1)
        if r.random() < .3:  # 아웃 표시의 밑줄이나 잔루 꼬리
            p.stroke([(left - .3, r.uniform(.4, .6)), (left - r.uniform(-.01, .1), r.uniform(.45, .55))], red=r.random() < .3)
    if r.random() < .5:
        word(right + r.uniform(.14, .2), r.uniform(.17, .3), 1)
    if r.random() < .45:
        word(right + r.uniform(.15, .22), r.uniform(.7, .85), 1)
    elif r.random() < .3:
        x = right + r.uniform(.08, .2)
        p.arrow((x, .35), (x + r.normal(0, .02), r.uniform(.6, .8)))
    if r.random() < .3:  # 양옆 칸의 빨간 표시: 잔루, 이닝 종료, 대타·대주자
        x, h = r.choice([left - r.uniform(.1, .3), right + r.uniform(.2, .35)]), r.uniform(.25, .5)
        k = r.integers(3)
        if k == 0:
            p.stroke(np.array([(-.35, .32), (.0, .2), (.38, -.3), (.2, -.5), (.02, -.25), (-.05, .3), (.1, .5)]) * [h * .5, h] + [x, .5], red=True)
        elif k == 1:
            for q in (0, r.uniform(.05, .1)):
                p.stroke([(x + q + .06, .5 - h * .6), (x + q - .06, .5 + h * r.uniform(.5, .9))], red=True)
        else:
            q = left - r.uniform(.0, .1) if x < .5 else x + .1
            p.stroke([(q, r.uniform(.02, .2)), (q + r.normal(0, .01), r.uniform(.8, 1))], red=True)
            p.text("R", q - .06, .5, r.uniform(.2, .35), red=True)
    for x in (left, right):  # 덜 지워진 세로선
        if r.random() < .25:
            v = int(r.uniform(20, 140))
            cv2.line(p.dark, (int(x * S), 0), (int(x * S), S), v, int(r.integers(1, 5)), cv2.LINE_AA)
    if r.random() < .3:
        v = int(r.uniform(15, 120))
        for a, b in ((.0, left), (right, 1.)):
            for t in np.arange(a, b, .03):
                cv2.line(p.dark, (int(t * S), S // 2), (int((t + .015) * S), S // 2), v, 1)
    if r.random() < .3:
        v = int(r.uniform(20, 160))
        for y in (TOP, BOTTOM):
            cv2.line(p.dark, (0, int(y * S)), (S, int(y * S)), v, int(r.integers(1, 5)), cv2.LINE_AA)
    if r.random() < .12:
        x, y = r.uniform(.1, .9, 2)
        p.stroke([(x, y), (x + .008, y + .008)], thick=1.3)


class Wave:
    """투수 교체 물결선. 새 투수가 처음 상대한 타자 칸의 위쪽과 왼쪽에 긋고, 타석 도중이면 투구란을 가로지른다."""

    def __init__(self, p):
        r = self.r = p.r
        self.p, self.red = p, r.random() < .7
        self.amp, self.length, self.thick = r.uniform(.004, .032), r.uniform(.07, .3), r.uniform(.55, 1.2)

    def line(self, a, b):
        a, b = np.array(a, float), np.array(b, float)
        d = np.linalg.norm(b - a)
        n = max(6, int(d / self.length * 6))
        t = np.linspace(0, 1, n)
        w = self.amp * np.sin(t * d / self.length * 2 * np.pi + self.r.uniform(0, 6)) + self.r.normal(0, self.amp * .3, n)
        side = np.array([-(b - a)[1], (b - a)[0]]) / max(d, 1e-6)
        self.p.stroke(a + t[:, None] * (b - a) + w[:, None] * side, red=self.red, wob=0, thick=self.thick)

    def change(self, left, right, top, height):
        """칸 전체의 교체 표시. top: 칸 위쪽 선의 위치"""
        r = self.r
        self.line((left + r.normal(0, .015), top + r.normal(0, .01)), (r.uniform(right, 1.05), top + r.normal(0, .012)))
        if r.random() < .93:
            self.line((left + r.normal(0, .02), top + r.normal(0, .01)), (left + r.normal(-.005, .02), top + height * r.uniform(.5, 1.15)))

    def inside(self, left, right, y):
        """타석 도중 교체: 투구란 오른쪽 선을 따라 내려와 가로지르고 왼쪽 선을 따라 내려간다."""
        r = self.r
        if r.random() < .8:
            self.line((right, TOP), (r.uniform(right + .1, 1.05), TOP))
            self.line((right + r.normal(0, .008), TOP), (right, y))
        self.line((left - r.uniform(-.005, .04), y + r.normal(0, .008)), (right + r.uniform(-.005, .04), y + r.normal(0, .008)))
        if r.random() < .8:
            self.line((left + r.normal(0, .008), y), (left, BOTTOM + r.uniform(-.1, .05)))


def _changes(p, left, right):
    """이 칸에 그린 교체 종류. 아래 칸이나 옆 칸의 교체선은 이 칸의 것이 아니다."""
    r, h = p.r, BOTTOM - TOP
    if r.random() < .09:
        Wave(p).change(left, right, BOTTOM, h)            # 아래 칸
    if r.random() < .05:                                  # 왼쪽 칸의 위나 아래
        y = r.choice([TOP, BOTTOM])
        Wave(p).line((0, y), (left + r.uniform(-.03, .06), y + r.normal(0, .01)))
    if r.random() < .04:                                  # 위 칸에서 내려온 꼬리
        Wave(p).line((left + r.normal(0, .02), 0), (left + r.normal(-.01, .02), TOP + r.uniform(.03, .25)))
    k = r.random()
    if k < .17:
        Wave(p).change(left, right, TOP, h)
        return "top"
    return "inside" if k < .22 else None


def _finish(p, r, pts, mask):
    m = cv2.getRotationMatrix2D((S / 2, S / 2), r.normal(0, 1.0), r.uniform(.96, 1.05))
    m[:, 2] += r.normal(0, .008 * S, 2)
    k = r.uniform(0, .008) * S
    gx, gy = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32))
    mx, my = (g + cv2.resize(r.normal(0, k, (5, 5)).astype(np.float32), (S, S), interpolation=cv2.INTER_CUBIC) for g in (gx, gy))
    blur, n = r.random() < .35, r.uniform(.22, .5)
    drop = cv2.resize(r.uniform(.45, 1.6, (12, 12)).astype(np.float32), (S, S)) if r.random() < .4 else None
    out = []
    for a in (p.dark, p.red):
        a = cv2.remap(cv2.warpAffine(a, m, (S, S)), mx, my, cv2.INTER_LINEAR).astype(np.float32)[:, CUT:S - CUT]
        if drop is not None:
            a *= np.clip(drop[:, CUT:S - CUT], 0, 1)
        if blur:  # 저해상도 사진
            a = cv2.resize(cv2.resize(a, None, fx=n, fy=n, interpolation=cv2.INTER_AREA), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_CUBIC)
            a = (a - 40) * 1.9
        out.append(cv2.resize(np.clip(a, 0, 255).astype(np.uint8), (P.WIDTH, P.HEIGHT), interpolation=cv2.INTER_AREA))
    q = pts * S @ m[:, :2].T + m[:, 2] - [CUT, 0] if len(pts) else pts
    return np.stack([*out, mask]), q / K


def sample(r):
    """(입력, [(종류 번호, 가로선, 넘침, x, y)]) — 적은 순서대로"""
    p, hand = Pen(r, P.HEIGHT), Hand(r)
    p.thick *= .72
    p.aspect = 1.0
    seq = _sequence(r)
    h = BOTTOM - TOP
    half = h * r.uniform(.08, .125) if r.random() < .8 else h * r.uniform(.05, .08)   # 투구란 너비의 절반
    sx = .5
    _around(p, sx, half)
    fit = int(r.integers(5, 8))                        # 투구란에 몇 개까지 적는 사람인지
    step = h / (fit + r.uniform(.1, .5)) * r.uniform(.85, 1)
    if len(seq) <= 4 and r.random() < .3:
        step *= r.uniform(1, 1.25)
    y, side, marks = TOP + step * r.uniform(.45, .8), r.choice([-1, 1]), []
    dx = r.normal(0, .15) * half
    change = _changes(p, sx - half, sx + half)
    if change == "top":
        marks.append((P.NAMES.index("C"), False, False, sx, TOP))
    cut = int(r.integers(1, min(len(seq), fit))) if change == "inside" and min(len(seq), fit) > 1 else -1
    for i, (k, run) in enumerate(seq):
        over = i >= fit
        if i == cut:  # 앞 투구와 이 투구 사이를 벌려 가로지른다
            z = y - step * .5 + step * (.12 if step * (len(seq) + .5) < h else 0)
            Wave(p).inside(sx - half, sx + half, z)
            marks.append((P.NAMES.index("C"), False, False, sx, z))
            y += step * .24 if step * (len(seq) + .5) < h else 0
        if not over:
            x = sx + dx + r.normal(0, .12) * half
            q = step * (.72 if k == "B" else 1) * r.uniform(.88, 1.1)
            if y + .3 * step > BOTTOM:
                over = True
                fit = i
        if over:
            j = i - fit
            x = sx + side * (half * r.uniform(1.25, 1.9) + step * r.uniform(.0, .8 if j else 1.1))
            if side > 0 and j == 0 and r.random() < .3:
                x = sx + half * r.uniform(.75, 1.2)
            if j == 0:
                y = BOTTOM - step * r.uniform(.4, .75)
            q = -step * r.uniform(.85, 1.1)
        hand.draw(p, k, x, y, 2 * half if not over else max(2 * half, step), step)
        if run:  # 주루 시점: 그 투구 바로 아래를 가로지르는 선
            a = half * r.uniform(1.0, 2.2)
            sl = np.clip(hand.tick + r.normal(0, .12), -.15, .9)
            c = np.array([x + r.normal(0, .3) * half, y + step * (r.uniform(.12, .45) if k in "BV" else r.uniform(.4, .6))])
            p.stroke([c + [-a * r.uniform(.6, 1.1), a * sl * .8], c + [a, -a * sl * .8]], wob=.003)
        marks.append((P.NAMES.index(k), run, over, x, y))
        y += q
    for edge, e in ((TOP, -1), (BOTTOM, 1)):  # 위아래 칸의 투구 기록이 걸쳐 보인다
        if r.random() < .55:
            hand.draw(p, r.choice(["S", "W", "F", "B", "H"]), sx + r.normal(0, .3) * half, edge + e * step * r.uniform(.42, .75), 2 * half, step)
    pts = np.array([[m[3], m[4]] for m in marks]).reshape(-1, 2)
    x, q = _finish(p, r, pts, P.strip_mask(half * P.HEIGHT))
    return x, [(*m[:3], float(a), float(b)) for m, (a, b) in zip(marks, q)]


def target(marks):
    """(지도, 성질을 배울 자리)"""
    H, W = P.HEIGHT // P.STRIDE, P.WIDTH // P.STRIDE
    heat, mask = np.zeros((P.CHANNELS, H, W), np.float32), np.zeros((2, H, W), np.float32)
    gy, gx = np.mgrid[:H, :W]
    for k, run, over, x, y in marks:
        cx, cy = int(np.clip(x / P.STRIDE, 0, W - 1)), int(np.clip(y / P.STRIDE, 0, H - 1))
        d = (gx - cx) ** 2 + (gy - cy) ** 2
        heat[k] = np.maximum(heat[k], np.exp(-d / 2.4))
        near = d <= 2
        mask[:, near] = 1
        heat[P.TICK][near], heat[P.OVER][near] = run, over
    return heat, mask
