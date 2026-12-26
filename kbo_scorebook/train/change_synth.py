"""투수 교체선 표본. 투구란 생성기를 그대로 쓰되 교체선의 모양을 더 넓게 바꾸고, 절반은 흑백으로 옮긴 모습으로 만든다."""
import numpy as np

from ..core import pitches as P
from . import pitch_synth as Y


class WideWave(Y.Wave):
    """세 가지 모양: 잔물결, 붉은 펜의 큰 물결(흑백으로 옮기면 흐린 회색), 인쇄선에 붙어 거의 곧은 물결"""

    def __init__(self, p):
        super().__init__(p)
        r = self.r
        self.red = r.random() < .85     # 흑백본에서는 붉은 선도 뒤에서 회색이 된다
        self.kind = r.choice(["small", "big", "hug"], p=[.25, .4, .35])
        if self.kind == "big":
            self.amp, self.length, self.thick = r.uniform(.012, .045), r.uniform(.2, .5), r.uniform(.35, 1)
        elif self.kind == "hug":
            self.amp, self.length, self.thick = r.uniform(.003, .012), r.uniform(.12, .4), r.uniform(.8, 1.5)
        self.ink = r.uniform(.3, .85) if self.kind == "big" and r.random() < .75 else 1

    def line(self, a, b):
        r, before = self.r, (self.p.red if self.red else self.p.dark).copy()
        a, b = np.array(a, float), np.array(b, float)
        d = np.linalg.norm(b - a)
        t = np.linspace(0, 1, max(8, int(d / self.length * 10)))
        turn = np.cumsum(r.uniform(.7, 1.3, len(t)))        # 물결의 간격이 고르지 않다
        s = np.sin(turn / turn[-1] * d / self.length * 2 * np.pi + r.uniform(0, 6))
        if r.random() < .45:                                # 꼭지가 뾰족한 { 모양
            s = 1 - 2 * np.abs(s) ** r.uniform(.6, 1.2)
        side = np.array([-(b - a)[1], (b - a)[0]]) / max(d, 1e-6)
        w = self.amp * s * (1 if r.random() < .5 else -1) + r.normal(0, self.amp * .15, len(t))
        self.p.stroke(a + t[:, None] * (b - a) + w[:, None] * side, wob=0, thick=self.thick, red=self.red)
        if self.ink < 1:
            now = self.p.red if self.red else self.p.dark
            now[...] = np.where(now > before, np.maximum(before, (now * self.ink).astype(np.uint8)), now)

    def change(self, left, right, top, height):
        r = self.r
        hug = self.kind == "hug"
        # 위쪽 선이 굵은 인쇄선과 겹치면 양식을 지울 때 함께 사라진다
        if r.random() < (.7 if hug else .95):
            self.line((left + r.normal(-.01, .02), top + r.normal(0, .012)), (r.uniform(right + .1, 1.05), top + r.normal(0, .015)))
        x = left + (r.normal(-.012, .008) if hug else r.normal(-.03, .025))
        end = x + r.normal(0, .006) if hug else x + r.normal(.015, .03)
        cut = top + height * r.uniform(.75, 1.1) if hug else top + height * r.uniform(.45, 1.15)
        self.line((x, top + r.normal(0, .015)), (end, cut))


    def inside(self, left, right, y):
        """타석 도중 교체. 좁은 투구란에서도 물결이 보이게 잘게 긋는다."""
        r = self.r
        self.amp, self.length = r.uniform(.006, .02), r.uniform(.05, .16)
        if r.random() < .75:
            a = right + r.normal(.01, .015)
            if r.random() < .85:
                self.line((a, Y.TOP + r.normal(0, .01)), (r.uniform(right + .1, 1.05), Y.TOP + r.normal(0, .015)))
            self.line((a, Y.TOP), (right + r.normal(.01, .015), y))
        tilt = r.normal(0, .012)
        self.line((left - r.uniform(-.01, .1), y - tilt), (right + r.uniform(-.01, .1), y + tilt))
        if r.random() < .75:
            x = left + r.normal(-.01, .015)
            self.line((x, y), (x + r.normal(0, .015), Y.BOTTOM - r.uniform(-.05, .3)))


def _changes(p, left, right):
    """타석 도중 교체를 더 자주 보여 준다."""
    if p.r.random() < .3:
        return _other(p, left, right)
    return "inside" if p.r.random() < .28 else _usual(p, left, right)


def _other(p, left, right):
    """투수 교체가 아닌 선. 타자를 바꿀 때 칸 왼쪽에 긋는 세로선, 남은 인쇄선, 위 칸의 주루선, 빗금"""
    r, t, b = p.r, Y.TOP, Y.BOTTOM
    red, thick = r.random() < .6, r.uniform(.5, 1.3)
    k = r.choice(["line", "wave", "top", "slash"], p=[.35, .35, .2, .1])
    x = left + r.normal(0, .015)
    # 한 칸만 긋기도 하고 위아래 칸까지 이어 긋기도 한다. 위쪽 가로선이 없는 것이 투수 교체와 다르다
    a, z = (0 if r.random() < .6 else t + r.normal(0, .015)), (1 if r.random() < .6 else b + r.normal(0, .02))
    if k == "line":
        p.stroke(np.array([(x, a), (x + r.normal(0, .008), z)]), wob=.003, thick=thick, red=red)
    elif k == "wave":
        w = WideWave(p)
        w.red = red
        w.line((x, a), (x + r.normal(0, .008), z))
    elif k == "top":
        p.stroke(np.array([(left - r.uniform(0, .12), t + r.normal(0, .015)), (right + r.uniform(0, .3), t + r.normal(0, .02))]), wob=.004, thick=thick, red=False)
    else:
        for d in (0, .03):
            p.stroke(np.array([(left + d - .02, t + .08), (right + d + .03, t - .05)]), wob=.004, thick=thick, red=red)
    return None


_usual = Y._changes


def _residue(x, r):
    """덜 지워진 인쇄선: 투구란 양옆의 가는 점선. 교체선으로 잘못 읽기 쉽다."""
    left = int(np.argmax(x[2][0] > 0))
    right = left + int((x[2][0] > 0).sum())
    for c in (left, right):
        if r.random() < .3:
            c = int(np.clip(c + r.integers(-4, 3), 0, P.WIDTH - 3))
            on = np.repeat(r.random(P.HEIGHT // 4 + 1) < r.uniform(.3, 1), 4)[:P.HEIGHT]
            w = int(r.integers(1, 4))
            x[0][on, c:c + w] = np.maximum(x[0][on, c:c + w], int(r.uniform(60, 230)))


def sample(r):
    """(입력, 새 타자부터 교체인지, 타석 도중 교체선의 높이 또는 None)"""
    before = Y.Wave, Y._changes
    Y.Wave, Y._changes = WideWave, _changes
    try:
        x, marks = Y.sample(r)
    finally:
        Y.Wave, Y._changes = before
    c = P.NAMES.index("C")
    at = [(i, m[4]) for i, m in enumerate(marks) if m[0] == c]
    top = any(i == 0 for i, _ in at)
    if r.random() < .6:  # 흑백 복사본
        x[0] = np.maximum(x[0], (x[1] * r.uniform(.4, 1)).astype(np.uint8))
        x[1] = 0
    _residue(x, r)
    return x, top, next((y for i, y in at if i), None)


def target(y):
    """높이 -> (없음, 높이별) 확률. 경계에 걸친 높이는 두 칸에 나눈다."""
    t = np.zeros(P.CHANGE_ROWS + 1, np.float32)
    if y is None:
        t[0] = 1
    else:
        q = float(np.clip(y / 8 - .5, 0, P.CHANGE_ROWS - 1.001))
        t[1 + int(q)], t[2 + int(q)] = 1 - q % 1, q % 1
    return t
