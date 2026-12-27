"""작업 폴더 하나. 읽는 쪽과 검수 화면이 동시에 돌아도 되게 쓰는 파일을 나눈다.

  확인/경기/항목.json  애매한 항목과 모델·AI의 값. 읽는 쪽만 쓴다
  확인/경기/사람.json  사람이 고른 값. 검수 화면만 쓴다
  확인/규칙.json       모델과 AI가 다른 칸의 종류마다 누가 맞았는지 센 것
"""
from pathlib import Path
from threading import RLock

from ..core import grid, labels
from ..train.label import IMAGES
from . import compare, queue, result, trust


class Desk:
    def __init__(self, root, rules=True):
        self.root = self.place = Path(root)  # place: 어느 검수 화면인지 가리는 자리
        self.inbox, self.check, self.out, self.study = (self.root / n for n in ("넣기", "확인", "결과", "학습자료"))
        for p in (self.inbox, self.check, self.out, self.study):
            p.mkdir(parents=True, exist_ok=True)
        self.sampled = self.check / "표본.json"
        self.refs = compare.load(self.root)  # 기존 기록
        if not (self.root / "대조").exists():  # 위 폴더의 것이면 이 묶음의 경기만
            mine = {p.stem for p in self.photos()}
            self.refs = {g: r for g, r in self.refs.items() if g in mine}
        self._fixed = 0, {}
        self.rules = rules  # False면 규칙으로 정하지 않고 모두 사람이 본다
        self.table = {}
        self.near()
        self.grids, self.lock = {}, RLock()

    def photos(self):
        return sorted(p for p in self.inbox.iterdir() if p.suffix.lower() in IMAGES)

    def items(self, game):
        out, chosen = queue.load(self.check / game / "항목.json"), self.check / game / "사람.json"
        chosen = queue.load(chosen) if chosen.exists() else {}
        for q in out:
            q["human"] = chosen.get(q["id"], q["human"])
        have = {q["id"]: q for q in out}
        for s in self.fixed().get(game, ()):  # 표본에서 틀린 것으로 드러난 칸
            q = have.get(s["id"])
            if q is None:
                out.append({k: s[k] for k in ("id", "kind", "key", "field", "model", "ai", "human")})
            elif q["human"] is None:
                q["human"] = s["human"]
        trust.mark(out, self.table if self.rules else {})
        return out

    def near(self):
        """옆 폴더에서 사람이 고른 것도 센다. 다른 모델로 읽은 폴더는 빼고."""
        mine, model = self.check / "규칙.json", self.check / "모델.json"
        self.model = queue.load(model) if model.exists() else None
        self.others, own = [], {}
        for p in sorted(self.root.resolve().parent.glob("*/확인/규칙.json")):
            v = queue.load(p)
            if v["모델"] != self.model or "경기별" not in v or p.parts[-3] == "연습":  # 연습용은 그린 글씨다
                continue
            if p == mine.resolve():
                own = v["경기별"]
            else:
                self.others.append(v["경기별"])
        self.table = trust.add([own, *self.others])

    def learn(self, games):
        """사람이 고른 답으로 종류마다 다시 세고, 확인된 종류를 항목에 적는다."""
        picked = {q["id"]: q["human"] for q in queue.load(self.sampled) if q["human"] is not None} if self.sampled.exists() else {}
        known = self.check / "정답.json"
        own = trust.count({g: items for g, (_, items) in games.items()}, picked, queue.load(known) if known.exists() else None)
        path = self.check / "규칙.json"
        if own and (not path.exists() or queue.load(path) != {"모델": self.model, "경기별": own}):
            queue.save(path, {"모델": self.model, "경기별": own})
        self.table = trust.add([own, *self.others])
        for _, items in games.values():
            trust.mark(items, self.table if self.rules else {})
        return games

    def stale(self):
        """결과를 쓴 뒤에 다른 폴더의 검수로 확인된 종류가 달라졌는지"""
        path = self.check / "쓴규칙.json"
        return (queue.load(path) if path.exists() else {}) != self.proven()

    def proven(self):
        return trust.proven(self.table) if self.rules else {}

    def fixed(self):
        """{경기: 표본 확인에서 고친 칸들}"""
        when = self.sampled.stat().st_mtime_ns if self.sampled.exists() else 0
        if when != self._fixed[0]:
            rows = {}
            for q in queue.load(self.sampled):
                if q["human"] not in (None, queue.UNKNOWN, q["model"]):
                    rows.setdefault(q["game"], []).append(q)
            self._fixed = when, rows
        return self._fixed[1]

    def games(self):
        """읽기를 마친 경기만 {경기: (사진, 항목들)}"""
        return self.learn({p.stem: (p, self.items(p.stem)) for p in self.photos() if (self.check / p.stem / "항목.json").exists()})

    def grid(self, game):
        with self.lock:
            if game not in self.grids:
                while len(self.grids) >= 6:  # 사진은 메모리를 많이 쓴다
                    self.grids.pop(next(iter(self.grids)))
                photo = next(p for p in self.photos() if p.stem == game)
                self.grids[game] = grid.detect(photo, labels.load_sheet(self.check / game / "초벌.json").get("turned", False))
            return self.grids[game]

    def choose(self, game, item, value):
        path = self.check / game / "사람.json"
        with self.lock:
            queue.save(path, {**(queue.load(path) if path.exists() else {}), item: value})

    def settle(self, game):
        """정해진 값으로 결과와 학습 자료를 쓰고 요약 한 줄을 돌려준다."""
        items = self.items(game)
        d, ref = labels.load_sheet(self.check / game / "초벌.json"), self.refs.get(game)
        wrong = compare.check(d, items, ref) if ref else None
        d = queue.apply(d, items)
        compare.drop_changes(d, items, ref)
        line = result.write(self.out, game, d, items, wrong, compare.listed(ref))
        for q in items:
            if queue.running(q):  # 가로선이 있는지 모르는 칸은 학습에 쓰지 않는다
                d["pitches"][q["key"]] += " ?"
        done = all(q["human"] is not None or queue.settled(q)[1] for q in items)  # 사람도 모르는 값은 그 값만 학습에서 빠진다
        d.update(reviewed=done, labeler="model+ai+human" if any(q["ai"] for q in items) else "model+human")
        queue.save(self.study / f"{game}.json", d)
        return line

    def waiting(self):
        """{경기: 사람이 아직 고르지 않은 항목 수}"""
        return {g: n for g, (_, items) in self.games().items() if (n := sum(q["human"] is None and queue.settled(q)[1] is None for q in items))}
