"""다 쓴 그림을 지우고, 학습된 모델만 압축한다."""
import contextlib
import io
import subprocess
import zipfile
from pathlib import Path

from .. import predict, score
from ..core import grid, labels
from . import ask, queue

NAMES = [n + end for n in ("base", "base2", "pitches", "pitches2", "change", "text") for end in (".onnx", ".npz", ".json")]
SCORE = "점수표.txt"


def clean(root):
    """답을 모두 받았거나 사람이 이미 정한 질문 그림만 지운다. 목록과 답은 다음 실행에 쓰이므로 남긴다. (지운 수, 바이트, 남은 수)"""
    folder, count, size, left = Path(root) / "확인" / "AI", 0, 0, 0
    done, chosen = ask.answers(folder), {i for p in (Path(root) / "확인").glob("*/사람.json") for i in queue.load(p)}
    for image in sorted(folder.glob("묶음*.png")):
        listed = image.with_name(image.stem + ".목록.json")
        if listed.exists() and all(int(n) in done or chosen.issuperset(ids) for n, ids in queue.load(listed)["asked"].items()):
            size += image.stat().st_size
            image.unlink()
            count += 1
        else:
            left += 1
    return count, size, left


def table(size, results):
    """점수표를 글로 돌려준다. 경기와 선수 이름은 들어가지 않는다."""
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        score.report(size, results)
    return text.getvalue().strip() + "\n"


def measure(root, names=()):
    """점수표 없이 만들어진 모델을 채점용 기록지로 다시 잰다. 잴 기록지가 없으면 None"""
    root, sheets = Path(root), []
    listed = root / "확인" / "채점용.json"
    for n in queue.load(listed) if listed.exists() else ():
        path = root / "학습자료" / f"{n}.json"
        d = labels.load_sheet(path) if path.exists() else {"reviewed": False}
        if d["reviewed"] and (root / "넣기" / d["image"]).exists():
            sheets.append((n, d, grid.detect(root / "넣기" / d["image"], d.get("turned", False))))
    if not sheets:
        return None
    quiet = lambda *_: None
    old = score.run(sheets, names, quiet)
    predict.use(root / "모델")
    return table(len(sheets), [("기본 모델", old), ("새 모델", score.run(sheets, names, quiet))])


def version():
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent)
        return r.stdout.strip() or "모름"
    except OSError:
        return "모름"


def export(root, names=()):
    """(압축 파일, 점수표). 정해진 이름의 모델 파일과 점수표만 담는다."""
    root, folder = Path(root), Path(root) / "모델"
    files = [folder / n for n in NAMES if (folder / n).is_file()]
    if not any(p.suffix == ".onnx" for p in files):
        raise SystemExit("학습된 모델이 없습니다. 학습해서 점수가 올랐을 때만 생깁니다")
    saved = folder / SCORE
    if saved.exists():
        text = saved.read_text(encoding="utf-8")
    else:
        print("채점하는 중", flush=True)
        text = measure(root, names) or "채점할 기록지가 없어 재지 못했습니다\n"
    info = queue.load(folder / "base.json") if (folder / "base.json").exists() else {}
    text += f"\n학습한 기록지 {info.get('real_sheets', '모름')}장\n프로그램 {version()}\n"
    path = root / "모델공유.zip"
    part = path.with_name(path.name + ".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.name)
        z.writestr(SCORE, text)
    part.replace(path)
    return path, text
