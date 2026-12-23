"""애매한 칸을 묶음 그림으로 만들어 AI CLI에 묻는다. API 키 없이 그 컴퓨터에 로그인된 CLI를 쓴다.

묶음마다 '묶음001.png'와 '묶음001.질문.txt'를 만들고 답은 '묶음001.답.json'에 둔다. CLI를 돌리는 대신 AI가 직접 답 파일을 써도 된다.
모델이 읽은 값은 알려 주지 않는다. 알려 주면 따라 읽어서 두 판독을 견주는 뜻이 없어진다.
"""
import json
import shlex
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..core import grid, pitcher_table
from ..predict.pitcher_table import TITLES
from . import crops, queue

# 질문은 표준 입력으로 넘긴다. {image}는 그림 경로로 바뀐다
CLI = {"claude": "claude -p --allowedTools Read", "codex": "codex exec --skip-git-repo-check -i {image} -", "gemini": "gemini"}
SIZE = {"투구": (8, 4), "타석": (6, 3), "기록표": (16, 4)}  # 한 묶음의 칸 수, 한 줄의 칸 수

HEAD = """그림 파일을 열어 KBO 방식 손글씨 야구 기록지의 칸들을 읽어라: {image}
칸마다 왼쪽 위에 #번호가 있다. 흐린 부분은 이웃 칸이니 읽지 않는다. 보이는 대로 읽고, 확실하지 않으면 추측하지 말고 "?"로 답한다.
파일을 고치거나 다른 파일을 읽지 않는다. 설명 없이 JSON 하나만 답한다.
"""
ASK = {"투구": """각 칸 왼쪽의 좁은 세로 띠(투구란)에 적힌 투구를 던진 순서대로 읽는다. 위에서 아래로 읽고, 띠가 넘치면 왼쪽이나 오른쪽 칸의 하단에서 위로 이어진다.
S = ○ 빈 원(루킹 스트라이크) / W = ⊖ 또는 ⊘ 곧은 선이 원을 가로지름(헛스윙) / F = △(파울) / B = \\ 짧은 빗금(볼)
H = θ 기울고 길쭉한 고리에 꼬리가 교차, "&"나 "8"처럼도 보임(타격. 대개 마지막에 온다)
X = ×(고의4구) / BW = ●(번트 헛스윙) / BF = ▲(번트 파울) / V = v(투구 시간 위반) / P1 P2 P3 = 짧은 획 1~3개가 붙은 선(견제)
C = 투수 교체. 물결선이 칸의 위쪽과 왼쪽을 따라 있으면 맨 앞에, 투구란을 가로지르면 그 자리에 넣는다.
투구 바로 아래에 띠 밖까지 길게 그은 가로선(주루 표시)이 있으면 그 투구 뒤에 -를 붙인다. 헛스윙의 짧은 가로선과 다르다.
이 선은 바로 위 투구의 것이다. 볼의 아래쪽 끝에 닿으면 Y처럼 보이고 그 볼이 B-다. 볼의 위쪽 끝에 닿으면 <처럼 보이고 앞 투구에 -를 붙인다.
타구 숫자, 한자, 원 안의 글자는 투구가 아니다.
답의 형식: {"1": "B S- F H", "2": "C S W B H", "3": "?"}
""",
       "타석": """칸 가운데 마름모를 기준으로 오른쪽 아래 = 타석 결과, 오른쪽 위 = 2루까지, 왼쪽 위 = 3루까지, 왼쪽 아래 = 홈까지의 진루, 가운데 = 그 선수의 결말이다.
result: out(6-3, F8, L4 등) / strikeout(K) / single(/와 숫자) / double / triple / home_run / walk(B) / intentional_walk(IB) / hit_by_pitch(HP) / error(E6) / fielders_choice / sac_bunt / sac_fly
  2루타·3루타는 마름모 바깥을 따라 위쪽까지, 왼쪽까지 이어 그은 굵은 선으로 안다. 안타 뒤에 주자로 아웃돼도 single이다.
center: I / II / III(몇 번째 아웃) / earned(빗금 친 원) / unearned(빈 원) / half(반만 칠한 원) / left(흘려 쓴 l, 잔루) / none
second, third, home: "종류 타순" 형식. 숫자는 한자로 적는다(一1 二2 三3 四4 五5 六6 七7 八8 九9).
  advance N = (한자) 괄호 / rbi N = 원 안의 한자(그 타자의 타점) / steal N = S와 숫자 / wild_pitch N = W와 숫자 / passed_ball N = P와 숫자 / balk N = BK
  error = E가 있는 진루 / arrow = 앞 베이스에서 화살표로 이어짐 / out = 그 베이스에서 아웃 / none = 아무것도 없음
답의 형식: {"1": {"result": "single", "center": "earned", "second": "advance 3", "third": "none", "home": "rbi 5"}, "2": {"result": "out", "center": "?", "second": "none", "third": "none", "home": "none"}}
""",
       "기록표": """투수 기록표에서 잘라낸 칸들이다. 숫자는 정수로 읽고, 점(.)이나 빈칸은 0이다. 이 표에서는 8을 f처럼, 4와 7을 꼬리를 길게 쓰기도 한다. 이름은 한글로 읽는다.
칸의 항목: %s
답의 형식: {"1": "85", "2": "0", "3": "?"}
"""}


def build(folder, games, names=False):
    """아직 AI에게 묻지 않은 항목으로 묶음을 만든다. games: {경기: (사진, 항목들)}. 이름은 names=True일 때만 넣는다."""
    folder, todo, seen = Path(folder), [], set()
    asked = {k for p in folder.glob("*.목록.json") for k in queue.load(p)["asked"]}
    for game, (image, items) in games.items():
        for q in items:
            key = q["id"].rsplit("|", 1)[0] if q["kind"] == "타석" else q["id"]
            if q["ai"] is None and q["human"] is None and key not in seen and key not in asked and (names or q["field"] != "name"):
                seen.add(key)
                todo.append((q["kind"], game, q["key"], q["field"], key))
    number = max((int(p.name[2:5]) for p in folder.glob("묶음*.목록.json")), default=0)
    grids, tables = {}, {}
    for kind, (size, across) in SIZE.items():
        mine = [t for t in todo if t[0] == kind]
        for i in range(0, len(mine), size):
            tiles, part = [], mine[i:i + size]
            for n, (_, game, key, field, _) in enumerate(part, 1):
                if game not in grids:
                    grids[game] = grid.detect(games[game][0])
                    tables[game] = pitcher_table.find(grids[game])
                tiles.append((n, crops.crop(grids[game], kind, key, field, tables[game])))
            number += 1
            base = folder / f"묶음{number:03d}"
            crops.write(base.with_suffix(".png"), crops.sheet(tiles, across))
            ask = ASK[kind].replace("%s", ", ".join(f"#{n} {TITLES.get(t[3], '이름')}" for n, t in enumerate(part, 1)))
            Path(f"{base}.질문.txt").write_text(HEAD.format(image=base.with_suffix(".png").resolve()) + ask, encoding="utf-8")
            queue.save(f"{base}.목록.json", {"kind": kind, "asked": [t[4] for t in part]})
    return [p for p in sorted(folder.glob("묶음*.목록.json")) if not Path(str(p).replace(".목록.json", ".답.json")).exists()]


def parse(out):
    """CLI가 앞뒤에 말을 덧붙여도 마지막 JSON 객체를 찾는다."""
    decoder, found, i = json.JSONDecoder(), None, out.find("{")
    while i >= 0:
        try:
            v, n = decoder.raw_decode(out[i:])
            found, i = (v if isinstance(v, dict) and v else found), i + n
        except ValueError:
            i += 1
        i = out.find("{", i)
    return found


def run(batches, cli, at_once=3, timeout=600):
    """묶음마다 CLI를 한 번씩 부른다. 실패한 묶음은 답이 없는 채로 남아 다음에 다시 묻는다."""
    parts = shlex.split(CLI.get(cli, cli))
    program = shutil.which(parts[0])
    if program is None:
        raise SystemExit(f"AI CLI를 찾을 수 없습니다: {parts[0]}. 설치하고 로그인했는지 확인하세요")

    def one(p):
        base = str(p)[:-len(".목록.json")]
        args = [program, *(x.replace("{image}", base + ".png") for x in parts[1:])]
        try:
            r = subprocess.run(args, input=Path(base + ".질문.txt").read_text(encoding="utf-8"), capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=timeout, cwd=p.parent)
        except subprocess.TimeoutExpired:
            return f"{Path(base).name}: {timeout}초 안에 답이 없습니다"
        answer = parse(r.stdout)
        if r.returncode or answer is None:
            return f"{Path(base).name}: 답을 받지 못했습니다. {(r.stderr or r.stdout).strip()[-200:]}"
        queue.save(base + ".답.json", answer)
        print(f" {Path(base).name} 답 {len(answer)}개", flush=True)
        return None
    with ThreadPoolExecutor(at_once) as ex:
        return [e for e in ex.map(one, batches) if e]


def collect(folder, games):
    """답 파일들을 항목에 넣는다."""
    index = {}
    for _, items in games.values():
        for q in items:
            index.setdefault(q["id"].rsplit("|", 1)[0] if q["kind"] == "타석" else q["id"], []).append(q)
    for p in sorted(Path(folder).glob("묶음*.답.json")):
        answer, asked = queue.load(p), queue.load(str(p).replace(".답.json", ".목록.json"))["asked"]
        for n, key in enumerate(asked, 1):
            v = answer.get(str(n), answer.get(f"#{n}", queue.UNKNOWN))
            for q in index.get(key, ()):
                q["ai"] = queue.clean(q["field"], v.get(q["field"], "?") if isinstance(v, dict) else v if q["kind"] != "타석" else "?")
