"""사람이 보지 않고 확정된 투구 칸을 무작위로 뽑아 확인한다. 모델이 틀리고도 확신하는 비율은 이것으로만 알 수 있다.

뽑은 칸과 답은 확인/표본.json에 남는다. 다시 켜면 같은 칸을 이어서 보고, 틀린 칸은 결과에도 고쳐진다.
"""
import difflib
import math
import random
from collections import Counter

from ..core import labels
from . import queue
from .desk import Desk

NO_MARK, AGREED = "확인 표시 없음", "AI와 일치"


class Sample(Desk):
    """검수 화면에 표본만 보여 준다."""

    def __init__(self, root):
        super().__init__(root)
        self.place = self.root / "표본"
        self.rows = queue.load(self.sampled) if self.sampled.exists() else []

    def draw(self, size, seed=None):
        """모자란 만큼 더 뽑는다. 이미 뽑은 칸은 바꾸지 않는다."""
        have, pool = {q["id"] for q in self.rows}, []
        photos = {p.stem for p in self.photos()}
        for path in sorted(self.check.glob("*/항목.json")):
            game = path.parent.name
            if game not in photos:
                continue
            d, items = labels.load_sheet(path.with_name("초벌.json")), {q["key"]: q for q in super(Sample, self).items(game) if q["field"] == "strip"}
            for key, v in d["pitches"].items():
                q = items.get(key)
                if q is None and "?" not in v.split() or q is not None and queue.settled(q)[1] == "모델과 AI 일치":
                    q = queue.item(game, "투구", key, "strip", v if q is None else q["model"]) | {"game": game, "how": NO_MARK if q is None else AGREED}
                    if q["id"] not in have and q["model"]:
                        pool.append(q)
        more = min(max(0, size - len(self.rows)), len(pool))
        self.rows += random.Random(seed).sample(pool, more)
        self.save()
        return len(self.rows)

    def save(self):
        queue.save(self.sampled, self.rows)

    def items(self, game):
        return [q for q in self.rows if q["game"] == game]

    def games(self):
        photos = {p.stem: p for p in self.photos()}
        return {g: (photos[g], self.items(g)) for g in dict.fromkeys(q["game"] for q in self.rows) if g in photos}

    def choose(self, game, item, value):
        with self.lock:
            next(q for q in self.rows if q["id"] == item)["human"] = value
            self.save()

    def settle(self, game):
        pass  # 결과는 화면을 닫은 뒤 한꺼번에 새로 쓴다


def interval(bad, n):
    """틀린 비율의 95% 범위(윌슨)"""
    if not n:
        return 0.0, 1.0
    p, z = bad / n, 1.96
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (mid - half) / (1 + z * z / n)), min(1.0, (mid + half) / (1 + z * z / n))


def differences(read, right):
    """[(읽은 기호, 맞는 기호)]. 없으면 '없음'. 뒤에 붙은 -는 주루다."""
    a, b, out = read.split(), right.split(), []
    for how, i, j, k, m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if how != "equal":
            x, y = a[i:j], b[k:m]
            n = max(len(x), len(y))
            out += zip(x + ["없음"] * (n - len(x)), y + ["없음"] * (n - len(y)))
    return out


def report(rows):
    """경기와 선수 이름이 들어가지 않은 글"""
    seen = [q for q in rows if q["human"] is not None]
    known = [q for q in seen if q["human"] != queue.UNKNOWN]
    out = [f"뽑은 칸 {len(rows)}개 가운데 {len(seen)}개 확인(사람도 못 읽음 {len(seen) - len(known)}개)"]
    for name in (NO_MARK, AGREED):
        part = [q for q in known if q["how"] == name]
        if part:
            bad = sum(q["human"] != q["model"] for q in part)
            low, high = interval(bad, len(part))
            out.append(f"{name}: {len(part)}칸 가운데 {bad}칸 틀림({bad / len(part):.1%}). 전체로는 {low:.1%}~{high:.1%}로 본다")
    wrong = Counter(d for q in known for d in differences(q["model"], q["human"]))
    if wrong:
        out.append("읽은 기호 → 맞는 기호: " + ", ".join(f"{a} → {b} {n}번" for (a, b), n in wrong.most_common()))
    return "\n".join(out) + "\n"
