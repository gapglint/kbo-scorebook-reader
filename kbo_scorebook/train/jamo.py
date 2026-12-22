"""자모를 획으로 이어 한글 한 글자를 쓴다. 글꼴에 없는 흘림과 비율을 얼마든지 만들 수 있다."""
import cv2
import numpy as np

from ..core import text as T
from .synth import _arc

# 1×1 상자 안의 획들. 모양이 여럿이면 하나를 고른다
C = {
    "ㄱ": [[[(.1, .1), (.85, .08), (.7, .55), (.45, 1)]], [[(.05, .15), (.9, .05), (.3, 1)]]],
    "ㄴ": [[[(.15, 0), (.12, .8), (.95, .75)]], [[(.2, .05), (.1, .9), (.4, .9), (1, .6)]]],
    "ㄷ": [[[(.1, .1), (.9, .05)], [(.15, .1), (.1, .9), (.95, .85)]], [[(.85, .05), (.15, .15), (.1, .85), (.95, .85)]]],
    "ㄹ": [[[(.1, .05), (.85, .05), (.8, .45), (.15, .5), (.1, .95), (.95, .9)]], [[(.1, .1), (.9, .05), (.15, .5), (.8, .5), (.1, .95), (.95, .9)]]],
    "ㅁ": [[[(.15, .1), (.12, .9)], [(.15, .1), (.88, .08), (.85, .9)], [(.12, .88), (.88, .88)]],
          [[(.15, .1), (.12, .9), (.85, .88), (.9, .1), (.1, .12)]]],
    "ㅂ": [[[(.15, 0), (.15, 1)], [(.85, 0), (.85, 1)], [(.15, .5), (.85, .5)], [(.15, .95), (.85, .95)]],
          [[(.12, 0), (.15, .95), (.85, .9), (.85, 0)], [(.15, .5), (.85, .45)]]],
    "ㅅ": [[[(.55, .05), (.4, .6), (.05, 1)], [(.48, .45), (.95, .95)]], [[(.6, 0), (.05, .95)], [(.35, .5), (.9, .8)]]],
    "ㅇ": [[_arc(.5, .5, .42, .45, -80, 290)], [_arc(.5, .5, .42, .45, -120, 230)], [[(.5, 0)], _arc(.5, .55, .4, .42, -60, 320)]],
    "ㅈ": [[[(.08, .12), (.9, .08)], [(.55, .1), (.4, .6), (.05, 1)], [(.45, .5), (.95, .95)]],
          [[(.05, .12), (.9, .08), (.1, .98)], [(.5, .5), (.95, .9)]]],
    "ㅎ": [[[(.4, 0), (.6, .1)], [(.05, .27), (.95, .25)], _arc(.5, .68, .33, .3, -80, 290)],
          [[(.35, .02), (.65, .05)], [(.05, .3), (.9, .22), (.3, .6), (.4, .95), (.75, .85), (.7, .5), (.4, .5)]]],
    "ㅋ": [[[(.1, .1), (.85, .08), (.7, .55), (.45, 1)], [(.1, .5), (.75, .42)]]],
    "ㅌ": [[[(.1, .05), (.9, .05)], [(.1, .45), (.85, .42)], [(.12, .05), (.1, .92), (.95, .9)]],
          [[(.1, .05), (.9, .03)], [(.85, .25), (.15, .3), (.1, .9), (.95, .88)], [(.15, .58), (.8, .55)]]],
    "ㅍ": [[[(.08, .1), (.92, .08)], [(.33, .1), (.36, .85)], [(.67, .1), (.64, .85)], [(.03, .9), (.97, .87)]]],
}
C["ㅊ"] = [[[(.4, 0), (.6, .1)]] + [[(x, .22 + .78 * y) for x, y in s] for s in v] for v in C["ㅈ"]]
C["ㅊ"].append([[(.3, .05), (.65, .08)], [(.05, .32), (.9, .28), (.1, 1)], [(.35, .65), (.95, .75)]])
DOUBLE = {"ㄲ": "ㄱㄱ", "ㄸ": "ㄷㄷ", "ㅃ": "ㅂㅂ", "ㅆ": "ㅅㅅ", "ㅉ": "ㅈㅈ", "ㄳ": "ㄱㅅ", "ㄵ": "ㄴㅈ", "ㄶ": "ㄴㅎ", "ㄺ": "ㄹㄱ", "ㄻ": "ㄹㅁ",
          "ㄼ": "ㄹㅂ", "ㄽ": "ㄹㅅ", "ㄾ": "ㄹㅌ", "ㄿ": "ㄹㅍ", "ㅀ": "ㄹㅎ", "ㅄ": "ㅂㅅ"}
TALL = {"ㅣ": "", "ㅏ": "r", "ㅑ": "rr", "ㅓ": "l", "ㅕ": "ll", "ㅐ": "r|", "ㅒ": "rr|", "ㅔ": "l|", "ㅖ": "ll|"}
FLAT = {"ㅡ": "", "ㅗ": "u", "ㅛ": "uu", "ㅜ": "d", "ㅠ": "dd"}
BOTH = {"ㅘ": "ㅗㅏ", "ㅙ": "ㅗㅐ", "ㅚ": "ㅗㅣ", "ㅝ": "ㅜㅓ", "ㅞ": "ㅜㅔ", "ㅟ": "ㅜㅣ", "ㅢ": "ㅡㅣ"}


def _put(strokes, x0, y0, x1, y1):
    return [[(x0 + a * (x1 - x0), y0 + b * (y1 - y0)) for a, b in s] for s in strokes]


def _consonant(c, r):
    if c in DOUBLE:
        a, b = DOUBLE[c]
        return _put(_consonant(a, r), 0, 0, .5, 1) + _put(_consonant(b, r), .52, 0, 1, 1)
    return C[c][r.integers(len(C[c]))]


def _tall(v, r):
    k = TALL[v]
    out, x = [], .35 if "l" in k else .15
    if "|" in k:
        x = .3 if "l" in k else .1
    ys = [r.uniform(.35, .55)] if k.strip("|") in "rl" else [r.uniform(.25, .4), r.uniform(.5, .65)]
    end = r.uniform(.95, 1.25)  # 기둥을 길게 내려 긋는 사람이 많다
    out.append([(x + r.uniform(-.05, .08), 0), (x, end)])
    if "|" in k:
        out.append([(.85, -.05), (.85, end + r.uniform(-.1, .1))])
    for y in ys if k.strip("|") else []:
        to = (.85 if "|" in k else .95) if "r" in k else x - r.uniform(.3, .5)
        out.append([(x, y), (to, y + r.uniform(-.08, .08))])
    if k == "ll" and r.random() < .3:  # ㅕ의 두 점을 이어 쓴다
        out = [out[0], [(x - .4, ys[0]), (x, ys[0]), (x - .35, ys[1]), (x, ys[1])]]
    return out


def _flat(v, r):
    k = FLAT[v]
    y = .8 if "u" in k else .15 if "d" in k else .5
    out = [[(0, y + r.uniform(-.05, .1)), (1, y + r.uniform(-.1, .05))]]
    for x in ([.5] if len(k) == 1 else [.33, .67] if k else []):
        out.append([(x, y - r.uniform(.6, .9)), (x, y)] if "u" in k else [(x, y), (x - r.uniform(-.05, .15), y + r.uniform(.6, 1.1))])
    return out


def strokes(ch, r):
    """글자 하나의 획들(0~1 상자, 조금 넘칠 수 있다)"""
    k = ord(ch) - 0xAC00
    o, v, c = T.ONSET[k // 588], T.VOWEL[k % 588 // 28], T.CODA[k % 28]
    j = lambda s=.035: r.normal(0, s)
    bottom = r.uniform(.56, .68) + j() if c else 1.0   # 받침이 시작되는 높이
    out = []
    if v in TALL:
        x = r.uniform(.5, .62)
        out += _put(_consonant(o, r), j(), bottom * .08 + j(), x + j(), bottom * r.uniform(.75, .95))
        out += _put(_tall(v, r), x + j(), j(), 1 + j(), bottom * .95)
    elif v in FLAT:
        y = bottom * r.uniform(.5, .62)
        out += _put(_consonant(o, r), .15 + j(), j(), .85 + j(), y * .95)
        out += _put(_flat(v, r), j(), y + j(.02), 1 + j(), bottom * .97)
    else:
        f, t = BOTH[v]
        x, y = r.uniform(.62, .72), bottom * r.uniform(.5, .62)
        out += _put(_consonant(o, r), .08 + j(), j(), x - .06, y * .95)
        out += _put(_flat(f, r), j(), y + j(.02), x + j(), bottom * .92)
        out += _put(_tall(t, r), x + j(), j(), 1 + j(), bottom)
    if c:
        out += _put(_consonant(c, r), .15 + j(.06), bottom + .03 + j(), r.uniform(.75, .95), 1 + j(.05))
    return out


def style(r):
    """한 사람의 버릇: 흔들림, 기울기, 획을 이어 쓰는 정도"""
    return {"wob": r.uniform(.008, .045), "lean": r.normal(-.1, .2), "join": r.uniform(0, .35) if r.random() < .6 else 0, "rise": r.normal(.05, .1)}


def draw(canvas, ch, cx, cy, w, h, thick, r, s):
    last = None
    for st in strokes(ch, r):
        p = np.array(st, float)
        p = p + r.normal(0, s["wob"], p.shape) - .5
        if last is not None and r.random() < s["join"]:
            p = np.vstack([last, p])
        last = p[-1:]
        for _ in range(2 if len(p) > 2 else 0):
            q = np.empty((2 * len(p), 2))
            q[0], q[-1] = p[0], p[-1]
            q[1:-1:2], q[2:-1:2] = .75 * p[:-1] + .25 * p[1:], .25 * p[:-1] + .75 * p[1:]
            p = q
        p = p @ np.array([[1, -s["rise"]], [s["lean"], 1]]) * [w, h]
        cv2.polylines(canvas, [np.round((p + [cx, cy]) * 16).astype(np.int32)], False, int(r.uniform(180, 255)), thick, cv2.LINE_AA, 4)
