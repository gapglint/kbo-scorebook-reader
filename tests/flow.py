"""연습용 기록지로 처음부터 끝까지 돌려 본다. 진짜 AI 대신 모델의 값을 되풀이하는 가짜 명령을 쓴다.

  python tests/flow.py [처음에 실행할 명령...]
명령을 주면(예: cmd /c run.bat) 그것으로 돌리고, 없으면 지금 파이썬으로 돌린다. 윈도우 시험에도 쓴다.
"""
import csv
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
RUN = sys.argv[1:] or [sys.executable, "-m", "kbo_scorebook.work"]
COUNTS = "92 · 55 · 31"
FAKE = '''import base64, json, re, sys
from pathlib import Path
text = sys.stdin.buffer.read().decode("utf-8")
claude = "claude" in sys.argv
if claude:  # 붙인 그림과 똑같은 파일을 찾는다
    picture, words = json.loads(text)["message"]["content"]
    data = base64.b64decode(picture["source"]["data"])
    image = next(p for p in Path.cwd().glob("*.png") if p.read_bytes() == data)
    assert "[" in words["text"]
else:
    image = Path(re.search("그림: (.+)", text)[1].strip())
assert image.exists(), image
if "claude" in sys.argv:
    assert sys.argv[-1].endswith("답한다.") and sys.argv[-2] == "--system-prompt", sys.argv
if "codex" in sys.argv:
    assert Path(sys.argv[sys.argv.index("-i") + 1]) == image, sys.argv
asked = json.loads(image.with_name(image.stem + ".목록.json").read_text(encoding="utf-8"))["asked"]
values = {q["id"]: q["model"] for p in image.parent.parent.glob("*/항목.json") for q in json.loads(p.read_text(encoding="utf-8"))}
out = "".join(f"{n} {'; '.join(values[i] for i in ids)}\\n" for n, ids in asked.items() if int(n) % 3)
sys.stdout.buffer.write((json.dumps({"type": "result", "result": out}) if claude else out).encode("utf-8"))
'''


def run(*args):
    env = os.environ | {"PATH": str(BIN) + os.pathsep + os.environ["PATH"], "PYTHONUTF8": "1"}
    r = subprocess.run([*RUN, *map(str, args)], cwd=HERE, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    print(f"$ {' '.join(map(str, args))}\n{r.stdout[-1500:]}{r.stderr[-1500:]}", flush=True)
    assert r.returncode == 0, r.returncode
    return r.stdout


def review(*args):
    """검수 화면을 켜고 남은 칸을 모두 모델의 값으로 고른 뒤 마친다."""
    env = os.environ | {"PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
    p = subprocess.Popen([*RUN, *map(str, args), "--no-browser", "--port", "0"], cwd=HERE, env=env, stdout=subprocess.PIPE, text=True, encoding="utf-8")
    address = next(m[1] for line in p.stdout if (m := re.search(r"(http://127\S+)", line)))
    token = re.search('T="(.+?)"', urllib.request.urlopen(address).read().decode())[1]

    def call(path, data=None):
        return urllib.request.urlopen(urllib.request.Request(address + path, data, {"X-Token": token})).read()

    items = json.loads(call("items"))
    for q in items:
        assert call(f"image/{urllib.request.quote(q['id'], safe='')}/{token}")[:4] == b"\x89PNG"
        value = q["model"] if q["model"] != "?" else next(iter(q["choices"])) if q["choices"] else "S H" if q["field"] == "strip" else "홍길동" if q["field"] == "name" else "1"
        call("answer", json.dumps({"id": q["id"], "value": value}).encode())
    call("finish", b"{}")
    rest = p.communicate(timeout=300)[0]
    print(f"$ {' '.join(map(str, args))}\n{len(items)}칸을 골랐다\n{rest[-800:]}", flush=True)
    assert p.returncode == 0
    return len(items)


def table(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


with tempfile.TemporaryDirectory() as t:
    root, BIN = Path(t).resolve() / "기록지 시험", Path(t).resolve() / "bin"
    BIN.mkdir()
    (BIN / "fake.py").write_text(FAKE, encoding="utf-8")
    for name in ("claude", "codex"):
        if os.name == "nt":
            (BIN / f"{name}.cmd").write_text(f'@echo off\r\n"{sys.executable}" "%~dp0fake.py" {name} %*\r\n', encoding="utf-8")
        else:
            (BIN / name).write_text(f'#!/bin/sh\nexec "{sys.executable}" "{BIN / "fake.py"}" {name} "$@"\n')
            (BIN / name).chmod(stat.S_IRWXU)
    photo = HERE / "연습/넣기/연습용-기록지.jpg"
    a, b = root / "가 폴더", root / "나"
    for d in (a, b):
        (d / "넣기").mkdir(parents=True)
    shutil.copy(photo, a / "넣기/2001 첫 경기.jpg")
    upside = cv2.rotate(cv2.imdecode(np.fromfile(str(photo), np.uint8), 1), cv2.ROTATE_180)
    cv2.imencode(".jpg", upside)[1].tofile(str(a / "넣기/거꾸로.jpg"))
    (a / "넣기/깨진 사진.jpg").write_bytes(b"no")
    shutil.copy(photo, b / "넣기/둘째 경기.jpg")

    run("--pitches", "--ai", "claude", a, b)
    rows = {q["경기"]: q for q in table(root / "모은결과/전체요약.csv")}
    assert len(rows) == 4 and rows["깨진 사진"]["상태"] == "읽지 못함", rows
    for g in ("2001 첫 경기", "거꾸로", "둘째 경기"):
        assert rows[g]["투수별 투구수"] == COUNTS, rows[g]
    assert len(table(root / "모은결과/투수별투구수.csv")) == 9
    left = review("--review", "--pitches", b)
    assert table(b / "결과/전체요약.csv")[0]["남은 확인"] == "0"
    assert review("--sample", "5", b) == 5
    assert "5개 확인" in (b / "결과/표본정확도.txt").read_text(encoding="utf-8")

    (b / "대조").mkdir()  # 이름만 있는 대조 파일
    (b / "대조/투수.csv").write_text("경기,순번,이름\n둘째 경기,1,가나다\n둘째 경기,2,라마바\n둘째 경기,3,사아자\n", encoding="utf-8")
    run("--pitches", b)
    assert [(q["이름"], q["투구란에서 센 투구수"]) for q in table(b / "결과/투수별투구수.csv")] == list(zip(("가나다", "라마바", "사아자"), COUNTS.split(" · ")))
    assert {q["투수 이름"] for q in table(b / "결과/투구.csv")} == {"가나다", "라마바", "사아자"}

    origin = root / "원본"
    for year in ("2001", "2002"):
        (origin / year).mkdir(parents=True)
        shutil.copy(photo, origin / year / "개막전.jpg")
    run("--split", origin, "--size", "1", root / "나눔")
    assert [p.relative_to(root / "나눔").as_posix() for p in sorted((root / "나눔").glob("*/넣기/*.jpg"))] == ["묶음001/넣기/2001_개막전.jpg", "묶음002/넣기/2002_개막전.jpg"]
    assert "0장을 새로" in run("--split", origin, "--size", "1", root / "나눔")
    (root / "나눔/대조").mkdir()
    (root / "나눔/대조/투수.csv").write_text("경기,순번,이름\n" + "".join(f"{g},{i},{g[:4]}투수{i}\n" for g in ("2001_개막전", "2002_개막전", "없는 경기") for i in (1, 2, 3)), encoding="utf-8")
    out = run("--pitches", "--ai", "claude", "--per-hour", "3600", root / "나눔" / "묶음*")
    assert {q["이름"] for q in table(root / "나눔/모은결과/투수별투구수.csv")} == {f"{y}투수{i}" for y in (2001, 2002) for i in (1, 2, 3)}
    assert out.index("읽기 2/2") < out.index("답 ")
    assert [q["폴더"] for q in table(root / "나눔/모은결과/전체요약.csv")] == ["묶음001", "묶음002"]

    assert run("--left", root / "나눔" / "묶음*").count("검수할 항목") == 2
    c = root / "전부"
    (c / "넣기").mkdir(parents=True)
    shutil.copy(photo, c / "넣기/셋째 경기.jpg")
    run("--ai", "codex", c)
    review("--review", c)
    assert table(c / "결과/전체요약.csv")[0]["남은 확인"] == "0"
    assert "묻는 중" not in run("--ai", "codex", c)  # 사람이 정한 칸은 다시 묻지 않는다
    run("--clean", c)
    assert not list((c / "확인/AI").glob("*.png"))
    print("모두 통과")
