"""연습용 기록지 한 장을 그린다. 용지, 경기, 이름이 모두 지어낸 것이고 실제 기록지나 양식을 베끼지 않는다.

  python -m kbo_scorebook.train.practice 연습/넣기/연습용-기록지.jpg --font 한글글꼴 --answer 연습/정답.txt --seed 4
그린 뒤 정답과 지금 모델의 판독을 견줘 보여 준다. 글꼴은 인쇄된 제목에만 쓴다.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..core import pitches as P
from . import jamo, pitch_synth, synth

WIDTH, HEIGHT = 3400, 2420
LEFT, COL, INNINGS, STRIP = 420, 208, 12, .22
TOP, HEAD, ROW = 210, 100, 165
BLUE, PENCIL, RED = (200, 150, 85), (72, 66, 64), (62, 52, 205)
NAMES = ("홍길동", "김연습", "박견본")  # 지어낸 투수
FIELDS = (("투수", 300), ("회", 60), ("1/3", 60), ("타자", 60), ("투구", 60), ("타수", 60), ("안타", 60), ("홈런", 60), ("희타", 60), ("희비", 60),
          ("4구", 60), ("고4", 60), ("사구", 60), ("삼진", 60), ("폭투", 60), ("보크", 60), ("실점", 60), ("자책", 60))
KEYS = ("batters", "pitches", "ab", "hits", "hr", "sh", "sf", "bb", "ibb", "hbp", "so", "wp", "bk", "r", "er")


def throws(r, result):
    """결과에 맞는 투구 순서"""
    if result == "walk":
        end, balls, strikes = "B", 3, int(r.integers(0, 3))
    elif result == "strikeout":
        end, balls, strikes = r.choice(["S", "W"]), int(r.integers(0, 4)), 2
    else:
        end, balls, strikes = "B" if result == "hit_by_pitch" else "H", int(r.integers(0, 3)), int(r.integers(0, 3))
    out = ["B"] * balls + [str(r.choice(["S", "W", "F"], p=[.4, .25, .35])) for _ in range(strikes)]
    r.shuffle(out)
    if strikes == 2 and r.random() < .3:  # 2스트라이크 뒤의 파울
        out += ["F"] * int(r.integers(1, 3))
    return [*out, str(end)]


def play(r):
    """9이닝을 진행한다. ({(이닝, 타순): 칸}, 이닝이 끝난 칸들, 투수별 기록) 또는 규칙에 안 맞게 길어지면 None"""
    cells, ends, slot, now = {}, [], 1, 0
    staff = [dict.fromkeys((*KEYS, "outs"), 0) for _ in NAMES]
    for inning in range(1, 10):
        outs, missed, runners, seen = 0, 0, {}, 0  # runners: 루 -> (칸, 투수, 비자책)
        while outs < 3:
            if (inning, slot) in cells or seen == 8:
                return None
            change = (inning, seen) in ((5, 2), (8, 0))
            now += change
            me = staff[now]
            w = {"out": 48, "strikeout": 19, "single": 17, "walk": 9, "hit_by_pitch": 1.5, "error": 2.5}
            if not runners:
                w.update(double=4, home_run=2)
            result = synth._pick(r, w)
            c = cells[inning, slot] = {"result": result, "center": "left", "second": None, "third": None, "home": None, "pitches": throws(r, result),
                                       "ticks": set(), "change": change}
            seen += 1

            def score(who, how):
                cell, owner, soft = who
                cell["home"] = how
                soft = soft or outs + missed >= 3
                cell["center"] = "unearned" if soft else "earned"
                staff[owner]["r"] += 1
                staff[owner]["er"] += not soft
            if 1 in runners and 2 not in runners and len(c["pitches"]) > 2 and r.random() < .3:
                k = int(r.integers(0, len(c["pitches"]) - 1))
                c["ticks"].add(k)
                runners[2] = runners.pop(1)
                runners[2][0]["second"] = ("steal", slot)
            me["batters"] += 1
            me["pitches"] += len(c["pitches"])
            me["ab"] += result not in ("walk", "hit_by_pitch")
            for k, v in (("hits", ("single", "double", "home_run")), ("hr", ("home_run",)), ("bb", ("walk",)), ("hbp", ("hit_by_pitch",)),
                         ("so", ("strikeout",))):
                me[k] += result in v
            if result in ("out", "strikeout"):
                outs += 1
                me["outs"] += 1
                c["center"] = "I" * outs
            elif result == "home_run":
                score((c, now, False), None)
            else:
                forced = result in ("walk", "hit_by_pitch")
                missed += result == "error"
                for base in (3, 2, 1):
                    if base not in runners or forced and not all(b in runners for b in range(1, base)):
                        continue
                    who = runners.pop(base)
                    if base == 3:
                        score(who, ("advance" if result == "error" else "rbi", slot))
                    else:
                        who[0]["second" if base == 1 else "third"] = ("advance", slot)
                        runners[base + 1] = who
                runners[2 if result == "double" else 1] = (c, now, result == "error")
            slot = slot % 9 + 1
        if (inning, slot) in cells:
            return None
        ends.append((inning, slot))
    return cells, ends, staff


class Writer:
    """한 사람의 글씨로 종이에 쓴다."""

    def __init__(self, paper, r):
        self.paper, self.r, self.hand, self.word = paper, r, pitch_synth.Hand(r), jamo.style(r)
        self.hand.kind_h, self.hand.tall, self.hand.lean, self.hand.jit = 3, 1.3, .75, .03
        self.hand.slash, self.hand.bar, self.hand.w, self.hand.h, self.hand.tick = 0, .85, .72, .8, .3
        self.word.update(wob=.012, lean=-.1, join=0)

    def pen(self, height, size=384):
        """종이에서 높이가 height인 칸에 쓸 펜. 굵기는 종이에서 늘 같다."""
        p = synth.Pen(self.r, size)
        p.wide, p.shear, p.wob, p.thick = 1.0, -.1, .02, 4.2 * p.size / height
        return p

    def lay(self, p, x0, y0, x1, y1):
        """펜으로 그린 것을 종이의 네모에 얹는다."""
        x0, y0, x1, y1 = (int(round(v)) for v in (x0, y0, x1, y1))
        for ink, colour in ((p.dark, PENCIL), (p.red, RED)):
            a = cv2.resize(ink, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32)[max(0, -y0):, max(0, -x0):, None] / 255
            part = self.paper[max(0, y0):y1, max(0, x0):x1]
            a = a[:part.shape[0], :part.shape[1]] * .9
            part[:] = part * (1 - a) + np.array(colour) * a

    def cell(self, c, x, y):
        """타석 칸. (x, y): 칸의 왼쪽 위"""
        p, left, r = self.pen(ROW), x + COL * STRIP, self.r
        p.aspect = ROW / (COL * (1 - STRIP))
        synth._center(p, c["center"], True)
        res = c["result"]
        synth._result(p, "hit" if res in ("single", "double") else res)
        if res == "double":
            p.stroke([(.94, .47), (.51, .06)], thick=1.2)
        if res == "home_run":
            k = p.hr
            for a, b in (((.5 + k, .5), (.5, .5 - k)), ((.5, .5 - k), (.5 - k, .5)), ((.5 - k, .5), (.5, .5 + k))):
                p.stroke([a, b])
        for b in ("second", "third", "home"):
            if c[b]:
                synth._move(p, b, *c[b])
        self.lay(p, left, y, x + COL, y + ROW)
        self.strip(c, x, y)

    def end(self, x, y):
        p = self.pen(ROW)
        synth._center(p, "end", True)
        self.lay(p, x + COL * STRIP, y, x + COL, y + ROW)

    def strip(self, c, x, y):
        high = ROW * (1 + 2 * P.MARGIN)
        p, r = self.pen(high), self.r
        top, half = pitch_synth.TOP, STRIP * COL / 2 / high
        fit, h = 6, 1 - 2 * pitch_synth.TOP
        step = h / 6.3
        at = top + step * .62
        if c["change"]:  # 붉은 물결선: 칸의 위쪽과 왼쪽
            w = pitch_synth.Wave(p)
            w.red, w.amp, w.length, w.thick = True, .014, .13, .9
            w.line((.5 - half, top), (1.0, top))
            w.line((.5 - half, top), (.5 - half, 1 - top - .06))
        for i, k in enumerate(c["pitches"]):
            j = i - fit
            px = .5 + r.normal(0, .05) * half + (0 if j < 0 else half * 2.05 + step * .1 * j)
            py = at if j < 0 else 1 - top - step * (.6 + .95 * j)
            self.hand.draw(p, k, px, py, 2 * half, step)
            if i in c["ticks"]:
                q = py + step * (.3 if k == "B" else .5)
                p.stroke([(px - half * 1.35, q + .012), (px + half * 1.5, q - .016)], wob=.002)
            at += step * (.8 if k == "B" else 1)
        self.lay(p, x + COL * STRIP / 2 - high / 2, y - ROW * P.MARGIN, x + COL * STRIP / 2 + high / 2, y + ROW * (1 + P.MARGIN))

    def number(self, s, x0, y0, x1, y1):
        p = self.pen(y1 - y0)
        p.aspect = (y1 - y0) / (x1 - x0)
        if s == "0":
            p.stroke([(.48, .5), (.52, .53)], thick=1.3)
        else:
            p.text(s, .5, .5, .62, w=.86)
        self.lay(p, x0, y0, x1, y1)

    def name(self, s, x0, y0, x1, y1):
        k = 4
        a = np.zeros(((y1 - y0) * k, (x1 - x0) * k), np.uint8)
        w = 58 * k
        for i, ch in enumerate(s):
            jamo.draw(a, ch, (45 + 68 * i) * k, a.shape[0] / 2, w * .8, a.shape[0] * .66, 4 * k, self.r, self.word)
        a = cv2.resize(a, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255 * .9
        part = self.paper[y0:y1, x0:x1]
        part[:] = part * (1 - a) + np.array(PENCIL) * a


def form(font):
    """빈 용지와 투수 기록표의 자리 (x, y, 제목 높이, 행 높이)"""
    img = np.full((HEIGHT, WIDTH, 3), (246, 251, 252), np.uint8)
    line = lambda a, b, t=2: cv2.line(img, a, b, BLUE, t, cv2.LINE_AA)

    def dash(a, b, n=14):
        a, b = np.array(a, float), np.array(b, float)
        for i in range(n):
            line(*(tuple(int(v) for v in a + (b - a) * t) for t in (i / n, (i + .5) / n)), 1)
    right, bottom = LEFT + COL * INNINGS, TOP + HEAD + ROW * 9
    edge = WIDTH - 60
    for i in range(10):
        line((60, TOP + HEAD + ROW * i), (edge, TOP + HEAD + ROW * i), 4 if i in (0, 9) else 3)
    line((60, TOP), (edge, TOP), 4)
    for x in (60, 120, edge, *range(right + 86, edge - 20, 86)):
        line((x, TOP), (x, bottom), 4 if x in (60, edge) else 2)
    for i in range(INNINGS + 1):
        x = LEFT + COL * i
        line((x, TOP), (x, bottom), 4)
        if i == INNINGS:
            break
        s = int(x + COL * STRIP)
        line((s, TOP + HEAD), (s, bottom))
        for j in range(9):
            y = TOP + HEAD + ROW * j
            cx, cy, a, b = (s + x + COL) // 2, y + ROW // 2, 40, 40
            pts = [(cx, cy - b), (cx + a, cy), (cx, cy + b), (cx - a, cy)]
            for k in range(4):
                dash(pts[k], pts[(k + 1) % 4], 6)
            dash((cx, y), pts[0], 5), dash(pts[1], (x + COL, cy), 5), dash(pts[2], (cx, y + ROW), 5), dash((s, cy), pts[3], 5)
    tx, ty, th, tr = edge - sum(w for _, w in FIELDS), bottom + 90, 100, 62
    x = tx
    for _, w in (*FIELDS, (None, 0)):
        line((x, ty), (x, ty + th + tr * 6), 4 if x in (tx, edge) else 2)
        x += w
    for y in (ty, *range(ty + th, ty + th + tr * 6 + 1, tr)):
        line((tx, y), (edge, y), 4 if y in (ty, ty + th, ty + th + tr * 6) else 2)
    pic = Image.fromarray(img[..., ::-1])
    d = ImageDraw.Draw(pic)
    say = lambda x, y, s, size, colour=BLUE, anchor="mm": d.text((x, y), s, font=ImageFont.truetype(font, size), fill=colour[::-1], anchor=anchor)
    for i in range(INNINGS):
        say(LEFT + COL * i + COL // 2, TOP + HEAD // 2, str(i + 1), 56)
    for j in range(9):
        say(90, TOP + HEAD + ROW * j + ROW // 2, str(j + 1), 48)
    say((120 + LEFT) // 2, TOP + HEAD // 2, "타자", 44)
    for i, s in enumerate(("타수", "득점", "안타", "타점", "도루")):
        say(right + 43 + 86 * i, TOP + HEAD // 2, s, 34)
    x = tx
    for s, w in FIELDS:
        say(x + w // 2, ty + th // 2, s, 40 if w > 100 else 26)
        x += w
    say(60, 105, "연습용 기록지", 104, RED, "lm")
    say(720, 118, "실제 경기가 아닙니다. 선수와 기록은 모두 지어냈고, 글씨는 프로그램이 그렸습니다.", 48, PENCIL, "lm")
    d.rectangle((60, ty, 1240, ty + 300), outline=RED[::-1], width=8)
    say(650, ty + 105, "연 습 용", 130, RED)
    say(650, ty + 225, "kbo-scorebook-reader에 딸린 예시", 50, RED)
    return np.array(pic)[..., ::-1].astype(np.float32), (tx, ty, th, tr)


def draw(seed, font):
    """(그림, 칸들, 투수 기록)"""
    r = np.random.default_rng(seed)
    while (game := play(r)) is None:
        pass
    cells, ends, staff = game
    paper, (tx, ty, th, tr) = form(font)
    w = Writer(paper, r)
    place = lambda inning, slot: (LEFT + COL * (inning - 1), TOP + HEAD + ROW * (slot - 1))
    for k, c in cells.items():
        w.cell(c, *place(*k))
    for k in ends:
        w.end(*place(*k))
    for i, (name, t) in enumerate(zip(NAMES, staff)):
        x, y = tx, ty + th + tr * i
        t["ip"], t["third"] = divmod(t["outs"], 3)
        w.name(name, x, y, x + 300, y + tr)
        for j, key in enumerate(("ip", "third", *KEYS)):
            if key != "third" or t[key]:
                w.number(str(t[key]), x + 300 + 60 * j, y, x + 360 + 60 * j, y + tr)
    img = cv2.GaussianBlur(np.clip(paper + r.normal(0, 1.5, paper.shape[:2])[..., None], 0, 255).astype(np.uint8), (0, 0), .6)
    return img, cells, staff


def strip_text(c):
    return " ".join(["C"] * c["change"] + [p + "-" * (i in c["ticks"]) for i, p in enumerate(c["pitches"])])


def answer(cells, staff):
    """사람이 견줘 볼 정답"""
    out = ["연습용 기록지의 정답. 실제 경기가 아니다. AI는 답을 쓰기 전에 열지 않는다.", "", "투수별 투구수"]
    out += [f"  {n} {t['pitches']}개, 상대한 타자 {t['batters']}명" for n, t in zip(NAMES, staff)]
    out += ["", "이닝 타순 | 투구 | 결과 | 가운데 | 2루 3루 홈 (-는 주자가 뛴 투구, C는 투수 교체)"]
    show = lambda v: "-" if not v else " ".join(map(str, v))
    out += [f"{i}회 {s}번 | {strip_text(c)} | {c['result']} | {c['center']} | " + ", ".join(show(c[b]) for b in ("second", "third", "home"))
            for (i, s), c in cells.items()]
    return "\n".join(out) + "\n"


def main():
    from ..core import grid
    from ..predict import model, pitches
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--font", required=True)
    ap.add_argument("--answer", help="정답을 적을 파일")
    ap.add_argument("--seed", type=int, default=4)
    a = ap.parse_args()
    img, cells, staff = draw(a.seed, a.font)
    cv2.imencode(Path(a.out).suffix, img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(a.out)
    if a.answer:
        Path(a.answer).write_text(answer(cells, staff), encoding="utf-8")
    g = grid.detect(a.out)
    read = {(c + 1, int(k[1:])): v for c, x in model.read_sheet(g) for k, v in x["cells"].items() if v.get("pa")}
    strips = {(c + 1, s + 1): pitches.text(v) for (c, s), v in pitches.read_pitches(g, {(c - 1, s - 1): v["result"] for (c, s), v in read.items()}).items()}
    good = 0
    for k, c in cells.items():
        want = strip_text(c)
        v = read.get(k, {})
        if want == strips.get(k) and (c["result"], c["center"]) == (v.get("result"), v.get("center")):
            good += 1
        else:
            print(f"{k}: 정답 {want} {c['result']} {c['center']} | 판독 {strips.get(k)} {v.get('result')} {v.get('center')}")
    print(f"모두 맞은 칸 {good}/{len(cells)}, 격자 {len(g.cols)}열 {len(g.rows)}행, 투구수 {[t['pitches'] for t in staff]}")


if __name__ == "__main__":
    main()
