"""사람이 고친 기록지로 추가 학습하고, 채점해서 나아졌을 때만 새 모델로 바꾼다.

기록지의 5분의 1은 채점용으로 떼어 두고 학습에 쓰지 않는다. 한번 채점용이 된 기록지는 계속 채점용이다.
"""
import importlib.util
import math
import shutil
import subprocess
import sys
from pathlib import Path

from .. import predict, score
from ..core import grid, labels
from . import queue, tidy

ENOUGH = 5


def split(names, before):
    """(학습용, 채점용). before: 이미 채점용으로 정해 둔 이름"""
    test = [n for n in before if n in names]
    rest = [n for n in names if n not in before]
    need = max(0, math.ceil(len(names) / 5) - len(test))
    step = max(1, len(rest) // need) if need else 1
    test += rest[step - 1::step][:need]
    return [n for n in names if n not in test], sorted(test)


def better(old, new):
    """투구를 더 틀리거나 표시 없이 틀린 칸이 늘면 바꾸지 않는다. 그 밖에는 전체 틀린 수가 줄어야 한다."""
    miss = lambda n, *keys: sum(n[k + "/"] - n[k] for k in keys)
    hidden = lambda n: n["cell hidden"] + n["strip hidden"] + n["table hidden"]
    extra = lambda n: n["빈 칸인데 읽은 투구란"] + n["없는 교체를 읽음"] + n["타석이 없는데 읽은 칸"]
    every = "result", "center", "rbi", "pitch", "line", "change", "number"
    return (miss(new, "pitch", "change") <= miss(old, "pitch", "change") and hidden(new) <= hidden(old)
            and miss(new, *every) + extra(new) < miss(old, *every) + extra(old))


def tools():
    """학습에만 필요한 것을 받는다."""
    if any(importlib.util.find_spec(m) is None for m in ("torch", "onnx", "PIL")):
        print("학습 도구를 설치합니다(처음 한 번, 몇 분)", flush=True)
        pip = [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check"]
        # 리눅스는 그냥 받으면 그래픽카드용 몇 GB가 딸려 온다
        subprocess.run([*pip, "torch", *(["--index-url", "https://download.pytorch.org/whl/cpu"] if sys.platform == "linux" else [])], check=True)
        subprocess.run([*pip, "-r", str(Path(__file__).parents[2] / "requirements-train.txt")], check=True)


def prepare(fonts):
    """글꼴까지 받는다. 못 받으면 글자 모델만 건너뛴다."""
    tools()
    return subprocess.run([sys.executable, "-m", "kbo_scorebook.train.fonts", str(fonts)]).returncode == 0


def run(root, names=(), quick=False, enough=ENOUGH):
    study, photos, now, new = root / "학습자료", root / "넣기", root / "모델", root / "모델후보"
    sheets = {}
    for p in sorted(study.glob("*.json")):
        d = labels.load_sheet(p)
        if d["reviewed"] and (photos / d["image"]).exists():
            sheets[p.stem] = d
    if len(sheets) < enough:
        print(f"검수를 마친 기록지가 {len(sheets)}장입니다. {enough}장부터 학습합니다. 많을수록 좋고, 여러 사람이 쓴 기록지가 섞이면 더 좋습니다")
        return False
    listed = root / "확인" / "채점용.json"
    train, test = split(list(sheets), queue.load(listed) if listed.exists() else [])
    queue.save(listed, test)
    parts = root / "확인" / "학습용"
    shutil.rmtree(parts, ignore_errors=True)
    parts.mkdir(parents=True)
    for n in train:
        shutil.copy(study / f"{n}.json", parts)
    print(f"학습 {len(train)}장, 채점 {len(test)}장: {', '.join(test)}", flush=True)
    fonts = root / "글꼴"
    ready = prepare(fonts)
    shutil.rmtree(new, ignore_errors=True)
    subprocess.run([sys.executable, "-m", "kbo_scorebook.train.tune", "--labels", str(parts), "--images", str(photos), "--out", str(new),
                    *(["--fonts", str(fonts)] if ready else []), *(["--quick"] if quick else [])], check=True)
    if now.is_dir():
        for p in now.iterdir():
            if not (new / p.name).exists():
                shutil.copy(p, new)
    marks = [(n, sheets[n], grid.detect(photos / sheets[n]["image"], sheets[n].get("turned", False))) for n in test]
    quiet = lambda *_: None
    if now.is_dir():
        predict.use(now)
    old = score.run(marks, names, quiet)
    predict.use(new)
    got = score.run(marks, names, quiet)
    text = tidy.table(len(marks), [("지금 모델", old), ("새 모델", got)])
    print("\n" + text)
    if not better(old, got):
        print(f"나아지지 않아 바꾸지 않았습니다. 새 모델은 {new} 에 남겨 두었습니다")
        return False
    if now.is_dir():
        last = root / "모델이전"
        shutil.rmtree(last, ignore_errors=True)
        now.rename(last)
    new.rename(now)
    (now / tidy.SCORE).write_text(text, encoding="utf-8")
    print(f"나아져서 새 모델로 바꿨습니다: {now}. 다음에 넣는 기록지부터 씁니다" + (" (전 모델은 모델이전)" if (root / "모델이전").is_dir() else ""))
    return True
