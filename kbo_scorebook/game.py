"""열별 판독 결과를 이닝·타자 성적으로 조립하고 야구 규칙으로 검산한다."""
from dataclasses import dataclass, field

SLOTS = 9
HITS = {"single": 1, "double": 2, "triple": 3, "home_run": 4}
WALKS = {"walk", "intentional_walk"}
NO_AT_BAT = WALKS | {"hit_by_pitch", "interference", "sac_bunt", "sac_fly"}
RESULTS = set(HITS) | NO_AT_BAT | {"out", "strikeout", "strikeout_reached", "error", "fielders_choice"}
OUTS = {"I": 1, "II": 2, "III": 3}
RUNS = {"earned", "unearned", "half"}
BASES = ("second", "third", "home")


@dataclass
class PA:
    slot: int
    column: int
    result: str
    center: str = None
    raw: str = ""
    moves: dict = field(default_factory=dict)
    pitcher_change: bool = False
    unsure: list = field(default_factory=list)
    inning: int = 0

    @property
    def scored(self):
        return self.center in RUNS

    @property
    def at_bat(self):
        return self.result not in NO_AT_BAT

    @property
    def driven_in_by(self):
        """득점시킨 타순(타점). 동그라미 한자는 화살표와 함께 2·3루 칸에 있을 수도 있다."""
        if not self.scored:
            return None
        if self.result == "home_run":
            return self.slot
        for b in reversed(BASES):
            m = self.moves.get(b)
            if m and m.get("how") == "rbi":
                return m.get("by")
        return None


def plate_appearances(column, reading):
    out = []
    for slot in range(1, SLOTS + 1):
        c = reading["cells"].get(f"r{slot}") or {}
        if not c.get("pa"):
            continue
        out.append(PA(slot, column, c.get("result") if c.get("result") in RESULTS else "unknown",
                      c.get("center"), c.get("raw") or "",
                      {b: c[b] for b in BASES if isinstance(c.get(b), dict)},
                      bool(c.get("pitcher_change")), list(c.get("unsure") or [])))
    return out


def assemble(readings):
    """readings: [(열 번호, 판독 결과)]. 타자일순이면 다음 열이 같은 이닝을 잇는다."""
    out, inning, outs, due, prev = [], 0, 0, 1, set()
    for col, reading in readings:
        pas = plate_appearances(col, reading)
        if not pas:
            continue
        if not (out and outs < 3 and due in prev):
            inning, outs = inning + 1, 0
        pas.sort(key=lambda p: (p.slot - due) % SLOTS)
        for p in pas:
            p.inning = inning
        out += pas
        outs = max([outs] + [OUTS.get(p.center, 0) for p in pas])
        due, prev = pas[-1].slot % SLOTS + 1, {p.slot for p in pas}
    return out


def line_score(pas):
    runs = [0] * max((p.inning for p in pas), default=0)
    for p in pas:
        runs[p.inning - 1] += p.scored
    return runs


def batting(pas):
    keys = "PA AB H 2B 3B HR BB IBB HBP SO R RBI SB".split()
    table = {s: dict.fromkeys(keys, 0) for s in range(1, SLOTS + 1)}
    for p in pas:
        t = table[p.slot]
        t["PA"] += 1
        t["AB"] += p.at_bat
        t["H"] += p.result in HITS
        for k, r in (("2B", "double"), ("3B", "triple"), ("HR", "home_run"), ("IBB", "intentional_walk"),
                     ("HBP", "hit_by_pitch")):
            t[k] += p.result == r
        t["BB"] += p.result in WALKS
        t["SO"] += p.result in ("strikeout", "strikeout_reached")
        t["R"] += p.scored
        t["SB"] += sum(m.get("how") == "steal" for m in p.moves.values())
        if p.driven_in_by in table:
            table[p.driven_in_by]["RBI"] += 1
    return table


def check(pas, readings, expected=None):
    """규칙 위반과 기록지 숫자 불일치. 값을 고치지는 않는다."""
    issues = []
    for inning in range(1, max((p.inning for p in pas), default=0) + 1):
        ps = [p for p in pas if p.inning == inning]
        outs = sorted(OUTS[p.center] for p in ps if p.center in OUTS)
        if outs != [1, 2, 3]:
            issues.append(f"{inning}회: 아웃 표시가 {outs} (1·2·3이어야 함)")
        for p in ps:
            if "result" in p.unsure:
                issues.append(f"{inning}회 {p.slot}번: 타석 결과가 불확실함({p.result})")
            if p.center is None:
                issues.append(f"{inning}회 {p.slot}번: 아웃·득점·잔루 표시 없음")
            if p.result in ("out", "strikeout", "sac_bunt", "sac_fly") and p.center not in OUTS:
                issues.append(f"{inning}회 {p.slot}번: 결과는 아웃인데 가운데 표시는 {p.center}")
    if any(a.slot % SLOTS + 1 != b.slot for a, b in zip(pas, pas[1:])):
        issues.append("타순이 이어지지 않는 곳이 있음")
    last_col = {}
    for p in pas:
        last_col[p.inning] = p.column
    header = {c: r.get("header") or {} for c, r in readings}
    total = 0
    for inning, col in last_col.items():
        total += sum(p.at_bat for p in pas if p.inning == inning)
        want = header.get(col, {}).get("cumulative")
        if isinstance(want, int) and want != total:
            issues.append(f"{inning}회까지 누적 타수 {total}, 기록지는 {want}")
    if expected and line_score(pas) != expected:
        issues.append(f"이닝별 득점 {line_score(pas)}, 점수표는 {expected}")
    return issues
