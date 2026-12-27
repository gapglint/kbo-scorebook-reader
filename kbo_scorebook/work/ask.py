"""애매한 칸을 모은 그림을 만들고 AI의 답을 받는다. API 키 없이, 켜 둔 AI가 직접 읽거나 로그인된 CLI를 부른다.

토큰을 아끼려고 그림 한 장에 칸을 많이 담고, 번호는 그림이 바뀌어도 이어지며, 답은 한 줄에 하나씩 짧게 받는다.
모델이 읽은 값은 알려 주지 않는다. 알려 주면 따라 읽어서 두 판독을 견주는 뜻이 없어진다.
"""
import base64
import json
import os
import re
import shlex
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from pathlib import Path

import cv2
import numpy as np

from ..core import grid, labels, pitcher_table
from . import crops, queue
from .queue import UNKNOWN

# 질문은 표준 입력으로 넘긴다. {image}는 그림 경로로, {name}은 그림 이름으로 바뀐다(그림이 있는 폴더에서 부른다).
# 윈도우의 codex.cmd는 경로에 &나 %가 있으면 잘못 알아들어 이름만 넘긴다
# claude는 그림을 읽는 데 필요 없는 도구 설명과 기본 지시문을 빼고, 그림을 질문에 붙여 한 번에 답하게 한다.
# 답은 그대로인데 한 번 부를 때 드는 토큰이 9분의 1쯤이 된다
CLI = {"claude": "claude -p --input-format stream-json --output-format stream-json --verbose --tools= --strict-mcp-config --disable-slash-commands --setting-sources user"
                 " --system-prompt '그림 속 야구 기록 기호를 읽어 지시한 형식으로만 답한다.'", "codex": "codex exec -i {name} --skip-git-repo-check -s read-only -", "gemini": "gemini"}
OLD = {"claude": "claude -p --allowedTools Read"}  # 위의 선택 항목을 모르는 예전 판
AGAIN = "다시"  # 모델과 AI가 다르게 읽은 투구 칸을 크게 한 번 더 묻는 묶음
SIZE = {"투구": (40, 8, 280), "타석": (16, 4, 340), "기록표": (40, 5, 270), AGAIN: (20, 5, 420)}  # 한 장의 칸 수, 한 줄의 칸 수, 칸의 높이

HEAD = """KBO 방식 손글씨 야구 기록지에서 잘라낸 칸들을 읽는다. 칸마다 왼쪽 위에 #번호가 있다. 흐린 부분은 이웃 칸이니 읽지 않는다.
보이는 대로 읽고, 확실하지 않으면 추측하지 말고 ?로 답한다. 그림은 한 번만 본다. 확대하거나 다른 파일을 열지 않는다.
답은 설명 없이 한 줄에 하나씩 "번호 답"으로 쓴다.
"""
ASK = {"투구": """[투구] 왼쪽의 좁은 세로 띠에 적힌 투구를 던진 순서대로. 띠에 투구가 하나도 없으면 none. 위에서 아래로 읽고, 띠가 넘치면 왼쪽이나 오른쪽 칸의 하단에서 위로 이어진다.
S ○ 빈 원 / W ⊖ ⊘ 곧은 선이 원을 가로지름 / F △ / B \\ 짧은 빗금 / H θ 기울고 길쭉한 고리에 꼬리가 교차, &나 8처럼도 보임(대개 마지막)
X × 고의4구 / BW ● / BF ▲ / V v / P1 P2 P3 짧은 획 1~3개가 붙은 선(견제)
C 투수 교체: 물결선이 칸의 위쪽과 왼쪽을 따라 있으면 맨 앞에, 투구란을 가로지르면 그 자리에
투구 바로 아래에 띠 밖까지 길게 그은 가로선이 있으면 그 투구 뒤에 -를 붙인다. 헛스윙의 짧은 가로선과 다르다.
이 선은 바로 위 투구의 것이다. 볼의 아래쪽 끝에 닿으면 Y처럼 보이고 그 볼이 B-다. 볼의 위쪽 끝에 닿으면 <처럼 보이고 앞 투구에 -를 붙인다.
타구 숫자, 한자, 원 안의 글자는 투구가 아니다. 예: 12 C B S- F H
""",
       "타석": """[타석] #번호 옆에 적힌 항목만, 적힌 순서대로 ; 로 나눠 답한다. 예: "#31 center 2nd" -> 31 left; steal 4
result(오른쪽 아래): out(6-3, F8, L4) strikeout(K) single(/와 숫자) double triple home_run walk(B) intentional_walk(IB) hit_by_pitch(HP) error(E6) fielders_choice sac_bunt sac_fly
  2루타·3루타는 마름모 바깥을 따라 위쪽까지, 왼쪽까지 이어 그은 굵은 선으로 안다. 안타 뒤에 주자로 아웃돼도 single이다.
center(가운데): I II III(아웃) earned(빗금 친 원) unearned(빈 원) half(반만 칠한 원) left(흘려 쓴 l) none
2nd(오른쪽 위) 3rd(왼쪽 위) home(왼쪽 아래): 종류와 타순. 숫자는 한자다(一1 二2 三3 四4 五5 六6 七7 八8 九9).
  advance N (한자) / rbi N 원 안의 한자 / steal N S숫자 / wild_pitch N W숫자 / passed_ball N P숫자 / balk N BK / error E / arrow 앞 베이스에서 온 화살표 / out 그 베이스에서 아웃 / none
""",
       "기록표": """[기록표] 숫자는 정수로, 점(.)이나 빈칸은 0. 8을 f처럼, 4와 7을 꼬리를 길게 쓰기도 한다. name은 한글 이름. 예: 40 85
"""}
# 사람도 함께 보는 타석 결과를 알려 준다. 모델이 읽은 투구는 여전히 알려 주지 않는다.
# 볼넷은 알려 주지 않는다. 볼이 3개만 적힌 칸에 없는 볼을 채워 넣은 적이 있다
MORE = """번호 옆에 영어가 있으면 이 타석의 마지막 투구에 대한 것이다: hit 타구(마지막이 H) / K 삼진(마지막이 S나 W). 읽은 것이 이와 맞지 않으면 띠 양옆에 넘쳐 적은 투구를 빠뜨리지 않았는지, H와 W를 바꿔 읽지 않았는지 다시 본다. 그래도 다르면 보이는 대로 쓴다. 볼카운트에 맞추려고 없는 투구를 넣지 않는다. 실제로 덜 적힌 칸도 있다. 영어는 답에 쓰지 않는다.
"""
ENDS = {None: "", "walk": "", "hit_by_pitch": "", "intentional_walk": "", "strikeout": " K"}  # 나머지는 hit
TAGS = {"second": "2nd", "third": "3rd"}


def question(kinds):
    return HEAD + "".join(ASK[k] for k in ASK if k in kinds) + (ASK["투구"] + MORE if AGAIN in kinds else "")


def _batches(folder):
    return [(p, queue.load(p)) for p in sorted(Path(folder).glob("묶음*.목록.json"))]


def asked(folder, again=False):
    """이미 그림에 넣은 항목의 이름들. again: 다시 물은 것만"""
    return {i for _, b in _batches(folder) if (b["kind"] == AGAIN) == again for ids in b["asked"].values() for i in ids}


def split_over(q):
    """모델과 AI가 다르게 읽어 아직 정해지지 않은 투구 칸인지"""
    return q["kind"] == "투구" and q["ai"] is not None and q["human"] is None and queue.settled(q)[1] is None


def answers(folder):
    """{번호: 답}. 답 파일은 '답'으로 시작하는 txt면 몇 개든 된다."""
    out = {}
    for p in sorted(Path(folder).glob("답*.txt")):
        out.update(_read(p))
    return out


def _by(folder):
    """{번호: 답한 AI}. 부른 답 파일의 끝에 적혀 있다. 켜 둔 AI가 직접 쓴 답에는 없다"""
    out = {}
    for p in sorted(Path(folder).glob("답*.txt")):
        last = p.read_text(encoding="utf-8-sig").rstrip().rpartition("\n")[2]
        out.update(dict.fromkeys(_read(p), last[5:] if last.startswith("# AI ") else None))
    return out


def _read(path):
    found = (re.match(r"\s*#?(\d+)(?:\s*[:.)]\s*|\s+|$)(.*)", line) for line in path.read_text(encoding="utf-8-sig").splitlines())
    return {int(m[1]): m[2].strip() for m in found if m}


def _key(q):
    """타석은 한 칸의 항목들을 한 그림에 함께 묻는다"""
    return q["kind"], q["key"], None if q["kind"] == "타석" else q["field"]


def cut(folder, g, items, names=False, kinds=tuple(ASK)):
    """물어볼 칸을 미리 잘라 둔다. 사진을 읽을 때 하면 격자를 다시 찾지 않아도 된다."""
    table = pitcher_table.find(g) if any(q["kind"] == "기록표" for q in items) else None
    for k in {_key(q) for q in items if q["kind"] in kinds and not q.get("ref") and (names or q["field"] != "name")}:
        crops.write(crops.tile(folder, *k), crops.crop(g, *k, table, SIZE[AGAIN if k[0] == "투구" else k[0]][2]))


def sweep(folder, games):
    """다시 물을 일이 없는 칸의 그림을 지운다."""
    for g, (_, items) in games.items():
        box = Path(folder).parent / g / "칸"
        if box.is_dir():
            for q in items:
                if q["kind"] == "투구" and q["ai"] is not None and not (split_over(q) and "first" not in q):
                    crops.tile(box.parent, *_key(q)).unlink(missing_ok=True)
            if not any(box.iterdir()):
                box.rmdir()


def build(folder, games, names=False, kinds=tuple(ASK), full=False, again=False):
    """아직 묻지 않은 항목으로 그림을 만들고, 답이 없는 그림들을 돌려준다. games: {경기: (사진, 항목들)}. 이름은 names=True일 때만 넣는다.
    full: 그림 한 장을 채우지 못하는 나머지는 다음으로 미룬다. 덜 찬 그림도 부르는 값은 비슷하다.
    again: 새 항목 대신, 모델과 AI가 다르게 읽은 투구 칸을 크게 한 번 더 묻는다."""
    folder, todo = Path(folder), {}
    old, already = _batches(folder), asked(folder, again)
    for game, (_, items) in games.items():
        for q in items:
            fresh = split_over(q) if again else q["ai"] is None and q["human"] is None and not q.get("ref")
            if fresh and q["id"] not in already and q["kind"] in kinds and (names or q["field"] != "name"):
                kind, *rest = _key(q)
                kind = AGAIN if again else kind
                todo.setdefault((kind, game, *rest), []).append(q)
    number = max((int(n) for _, b in old for n in b["asked"]), default=0)
    made, last, used = len(old), (None, None, None), []
    for kind, (size, across, height) in SIZE.items():
        mine = [(k, v) for k, v in todo.items() if k[0] == kind]
        for i in range(0, len(mine) // size * size if full else len(mine), size):
            tiles, asks = [], {}
            for (_, game, key, field), qs in mine[i:i + size]:
                kind = qs[0]["kind"]
                path = crops.tile(folder.parent / game, kind, key, field)
                if path.exists():
                    tile = cv2.imdecode(np.fromfile(str(path), np.uint8), 1)
                    if tile.shape[0] != height and kind == "투구":
                        tile = cv2.resize(tile, (round(tile.shape[1] * height / tile.shape[0]), height), interpolation=cv2.INTER_AREA)
                    if kind != "투구" or again:  # 처음 묻는 투구 칸은 다시 물을 수 있으니 남긴다(sweep)
                        used.append(path)
                else:
                    if last[0] != game:
                        g = grid.detect(games[game][0], labels.load_sheet(folder.parent / game / "초벌.json").get("turned", False))
                        last = game, g, pitcher_table.find(g)
                    tile = crops.crop(last[1], kind, key, field, last[2], height)
                number += 1
                tag = ("" if not again else ENDS.get(qs[0].get("result"), " hit")) if kind == "투구" else " " + " ".join(TAGS.get(q["field"], q["field"]) for q in qs)
                tiles.append((f"#{number}{tag}", tile))
                asks[number] = [q["id"] for q in qs]
            made += 1
            crops.write(folder / f"묶음{made:03d}.png", crops.sheet(tiles, across))
            queue.save(folder / f"묶음{made:03d}.목록.json", {"kind": AGAIN if again else kind, "asked": asks})
    for path in used:
        path.unlink()
    for box in {path.parent for path in used}:
        if not any(box.iterdir()):
            box.rmdir()
    done = answers(folder)
    need = {q["id"] for _, items in games.values() for q in items if q["human"] is None and (q["ai"] is None or split_over(q))}  # 그사이 사람이 정한 것은 묻지 않는다
    left = [(p.with_name(p.name.replace(".목록.json", ".png")), b) for p, b in _batches(folder)
            if any(int(n) not in done and not need.isdisjoint(ids) for n, ids in b["asked"].items())]
    return [(p, b["kind"], [int(n) for n in b["asked"]]) for p, b in left]


LIMIT = re.compile(r"limit|429|한도|quota|529|overloaded", re.I)  # 기다리면 풀리는 것. 529는 서버가 붐빈다는 뜻
STOP = re.compile(r"weekly limit|spend limit|budget|credit|log ?in|logged in|authenticat", re.I)  # 몇 시간 기다려서 풀리지 않는 것


def _attached(image, text):
    """그림을 붙인 질문 한 줄(claude의 stream-json)"""
    data, kind = image.read_bytes(), "png"
    if len(data) > 3_000_000:  # 5MB가 넘으면 받지 않는다
        data, kind = cv2.imencode(".jpg", cv2.imdecode(np.frombuffer(data, np.uint8), 1), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes(), "jpeg"
    source = {"type": "base64", "media_type": f"image/{kind}", "data": base64.b64encode(data).decode()}
    return json.dumps({"type": "user", "message": {"role": "user", "content": [{"type": "image", "source": source}, {"type": "text", "text": text}]}}) + "\n"


def _result(text):
    """stream-json 출력에서 마지막 답. 그런 줄이 없으면 받은 글 그대로"""
    for line in reversed(text.splitlines()):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict) and d.get("type") == "result":
            return str(d.get("result") or d.get("subtype") or "")
    return text


def _split(command):
    return shlex.split(command.replace("\\", "\\\\") if os.name == "nt" else command)


def _find(name):
    """실행할 파일. 없으면 None"""
    found = shutil.which(name)
    if name == "claude" and os.name == "nt" and (found is None or "windowsapps" in found.lower()):
        # 설치 프로그램은 PATH를 바꾸지 않고, 예전 데스크톱 앱은 같은 이름으로 먼저 잡혀 채팅 창이 열린다
        own = Path.home() / ".local" / "bin" / "claude.exe"
        return str(own) if own.exists() else None
    return found


class Crew:
    """AI CLI 여럿을 동시에 부른다. 사진을 읽는 동안에도 묶음을 맡길 수 있다. 실패한 묶음은 답이 없는 채로 남아 다음에 다시 묻는다."""
    WAIT, PATIENCE = 20 * 60, 24  # per_hour를 정했으면 한도에 닿았을 때 이만큼(초) 쉬고 다시, 잇달아 몇 번까지
    GIVE_UP = 5  # 이만큼 잇달아 실패하면 그만 부른다. 대개 사용 한도나 로그인 문제다

    def __init__(self, cli, at_once=3, timeout=600, per_hour=None):
        self.parts, self.old, self.timeout = _split(CLI.get(cli, cli)), _split(OLD.get(cli, "")), timeout
        self.name = Path(self.parts[0]).stem
        self.program = _find(self.parts[0])
        if self.program is None:
            raise SystemExit(f"AI CLI를 찾을 수 없습니다: {self.parts[0]}. 설치하고 로그인했는지 확인하세요")
        if self.parts[0] == "claude" and os.environ.get("ANTHROPIC_API_KEY"):
            print("ANTHROPIC_API_KEY가 설정돼 있어 구독이 아니라 API 요금으로 나갈 수 있습니다", flush=True)
        self.pool, self.work, self.failed = ThreadPoolExecutor(at_once), {}, 0
        self.gap, self.next, self.rests, self.rested, self.gate = 3600 / per_hour if per_hour else 0, 0, 0, 0, Lock()

    def send(self, batches):
        """아직 맡기지 않은 묶음만 맡긴다."""
        for b in batches:
            if b[0] not in self.work:
                self.work[b[0]] = self.pool.submit(self._try, b)

    def finish(self):
        """맡긴 것이 모두 끝나기를 기다린다. [오류]"""
        errors = [f.result() for f in self.work.values()]
        self.work = {}
        skipped = errors.count("")
        if skipped:
            errors.append(f"AI가 답하지 못해 {skipped}묶음은 묻지 않았습니다. 사용 한도에 닿았거나 로그인이 풀렸을 수 있습니다. 나중에 같은 명령을 다시 돌리면 남은 것만 묻습니다")
        return [e for e in errors if e]

    def _try(self, batch):
        while self.failed < self.GIVE_UP and self.rests <= self.PATIENCE:
            with self.gate:
                start = self.next = max(self.next + self.gap, time.time())
            time.sleep(max(0, start - time.time()))
            error = self._ask(*batch)
            if error and STOP.search(error):
                self.failed = self.GIVE_UP
                return error
            if error and self.gap and LIMIT.search(error):
                self._rest(start)
                continue
            self.failed = self.failed + 1 if error else 0
            self.rests = self.rests if error else 0
            return error
        return ""

    def _rest(self, start):
        """한도에 닿았으니 모두 쉰다. 쉬기로 하기 전에 떠난 다른 호출이 뒤늦게 실패해도 두 번 쉬지 않는다."""
        with self.gate:
            if start >= self.rested:
                self.rests, self.rested = self.rests + 1, time.time() + self.WAIT
                self.next = self.rested - self.gap
                print(f" 사용 한도에 닿았거나 서버가 붐벼 {self.WAIT // 60}분 쉬었다가 이어서 합니다. 이 창을 닫지 마세요", flush=True)

    def _ask(self, image, kind, numbers):
        parts = self.parts
        args = [self.program, *(x.replace("{image}", str(image.resolve())).replace("{name}", image.name) for x in parts[1:])]
        attach = "stream-json" in parts
        ask = _attached(image, question([kind])) if attach else ("그림은 붙여 두었다. 명령을 실행하거나 파일을 찾지 않는다.\n" if "{name}" in parts else f"그림: {image.resolve()}\n") + question([kind])
        try:
            r = subprocess.run(args, input=ask, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=self.timeout, cwd=image.parent,
                               env={"DISABLE_PROMPT_CACHING": "1"} | os.environ)  # 한 번 묻고 끝이라 저장해 두면 값만 두 배가 된다
        except subprocess.TimeoutExpired:
            return f"{image.stem}: {self.timeout}초 안에 답이 없습니다"
        if r.returncode and self.old and parts != self.old and "unknown option" in r.stderr + r.stdout:
            self.parts = self.old
            return self._ask(image, kind, numbers)
        said = _result(r.stdout) if attach else r.stdout
        part = image.with_name(f"받는중{image.stem[2:]}.txt")  # 다른 묶음이 쓰다 만 답을 읽지 않게 다 쓴 뒤에 이름을 바꾼다
        part.write_text(f"{said.rstrip()}\n# AI {self.name}\n", encoding="utf-8")
        got = len(set(numbers) & set(_read(part)))
        if r.returncode or not got:
            part.unlink()
            return f"{image.stem}: 답을 받지 못했습니다. {' '.join(t.strip()[-300:] for t in (r.stderr, said) if t.strip())}"
        part.replace(image.with_name(f"답{image.stem[2:]}.txt"))
        print(f" {image.stem} 답 {got}/{len(numbers)}칸", flush=True)
        return None


def run(batches, cli, at_once=3, timeout=600):
    crew = Crew(cli, at_once, timeout)
    crew.send(batches)
    try:
        return crew.finish()
    finally:
        crew.pool.shutdown()


def collect(folder, games):
    """답을 항목에 넣는다. 형식에 맞지 않는 답은 '?'가 되어 사람에게 간다."""
    index, done = {q["id"]: q for _, items in games.values() for q in items}, answers(folder)
    by, first = _by(folder), {}
    for _, b in _batches(folder):
        for n, ids in b["asked"].items():
            if int(n) not in done:
                continue
            values = [v.strip() for v in done[int(n)].split(";")]
            values = values if len(values) == len(ids) else ["?"] * len(ids)
            for i, v in zip(ids, values):
                if i in index:
                    q, v = index[i], queue.clean(index[i]["field"], v)
                    if b["kind"] == AGAIN:  # 크게 보고 읽은 답을 쓴다. 이번에도 모르면 앞의 답을 둔다
                        q["first"] = first.get(i, UNKNOWN)
                        if v == UNKNOWN:
                            continue
                    else:
                        first[i] = v
                    q["ai"], q["by"] = v, by[int(n)]
