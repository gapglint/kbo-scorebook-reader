"""이미 있는 투구 기록을 정답으로 투구 모델을 더 가르치고, 학습에 쓰지 않은 사진으로 채점해 나아졌을 때만 채택한다.

  python -m kbo_scorebook.work --teach 학습정답.csv --exam 채점폴더 --truth 채점정답.csv 학습폴더 [학습폴더 ...]

학습 폴더와 채점 폴더는 먼저 --pitches로 읽어 둔다. 정답 파일의 모양은 work/truth.py에 있다.
1. 모든 학습 사진에서 모델이 자신 없어 하거나 확인 표시를 단 칸, 사람이 확인해 모델이 틀렸다고 밝혀진 칸(어려운 칸)은 모두, 쉬운 칸은 조금만 고른다.
2. 지금 모델을 어려운 칸 위주로 더 가르친다. 따로 처음부터 배운 둘째 모델도 만든다.
3. 학습 사진의 10분의 1을 떼어 둔 것으로 어느 조합을 쓸지 고르고, 채점 사진은 마지막에 한 번만 쓴다.
중간에 꺼지면 같은 명령으로 이어서 한다. 배우던 모델 하나는 처음부터 다시 배운다.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..core import grid, labels, pitches as P
from ..predict import pitches as R
from ..work import truth
from .real import align, shifted

EASY = 40000            # 쉬운 칸은 이만큼만. 이미 아는 것을 잊지 않게 섞는 몫이다
SHAPE = 3, P.HEIGHT, P.WIDTH
SIZES = {"pitches": ["--cells", "96000", "--lr", "6e-4", "--seed", "11"], "pitches2": ["--cells", "256000", "--lr", "3e-3", "--seed", "12"]}
WAYS = {"지금 모델": ("now",), "더 가르친 모델": ("pitches",), "더 가르친 모델 + 둘째": ("pitches", "pitches2"), "지금 모델 + 둘째": ("base", "pitches2")}


def _share(name):
    """이름마다 늘 같은 0~1의 수"""
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) / 16 ** 8


def held(name):
    """조합을 고르는 데 쓰려고 떼어 둔 학습 사진인지"""
    return _share("떼어둠" + name) < .1


def place(found, words, gone, dashes):
    """정답의 투구마다 자리를 찾아 [(종류 번호, 가로선, 넘침, x, y)]. 자신 있게 맞출 수 없으면 None.

    정답에 없는 표시(교체, 견제, 가로선)는 지금 모델이 본 대로 둔다. 가르치지 않은 것을 잊지 않게 한다."""
    kind = lambda o: P.NAMES[int(np.argmax(o[0]))]
    spot = lambda k, o, line: (P.NAMES.index(k), bool(line), bool(o[2] > .5), o[3] * P.STRIDE + 2., o[4] * P.STRIDE + 2.)
    keep = [o for o in found if kind(o)[0] in gone and o[0].max() > .5]
    if "C" not in gone and "C" in words:  # 교체선의 자리까지 맞추는 일은 하지 않는다
        return None
    rest = [o for o in found if not any(o is q for q in keep) and kind(o) != "C"]
    got = align(rest, words) if words else []
    if got is None:
        return None
    out = [spot(kind(o), o, False) for o in keep]
    for w, o in got:
        names = sorted(w.rstrip("-").split("/"), key=lambda n: -o[0][P.NAMES.index(n)])
        if len(names) > 1 and o[0][P.NAMES.index(names[1])] > .25 * o[0][P.NAMES.index(names[0])]:
            return None  # 정답도 모델도 어느 쪽인지 모른다
        out.append(spot(names[0], o, w.endswith("-") if dashes else o[1] > .5))
    return out


def _open(folder, name, d):
    return grid.detect(Path(folder) / "넣기" / d["image"], d.get("turned", False))


def _quiet():
    import cv2
    cv2.setNumThreads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    from ..predict import text
    text.THREADS = 1


def pick(folder, name, right, gone, dashes, out, easy, seen=()):
    """사진 하나에서 학습할 칸을 골라 저장한다. seen: 사람이 확인한 칸. (어려운 칸, 쉬운 칸, 자리를 못 찾은 칸)"""
    d = labels.load_sheet(Path(folder) / "확인" / name / "초벌.json")
    inputs = P.strip_inputs(_open(folder, name, d))
    want, kinds = [], {"칸": right, "없음": gone}
    for (c, r) in inputs:
        key = f"{c + 1}-{r + 1}"
        if key not in right:
            continue
        read = d["pitches"].get(key, "").split()
        flagged, good = "?" in read, truth.same(" ".join(w for w in read if w != "?"), right[key], kinds)
        hard = flagged or key in seen and not good
        if hard or good and _share(f"{name}|{key}") < easy:  # 표시 없이 틀린 칸은 기록이 틀린 것일 수도 있어, 사람이 확인하지 않았으면 가르치지 않는다
            want.append(((c, r), right[key].split(), hard))
    lost, blobs, notes = 0, [], []
    maps = R.PitchModel().maps(np.stack([inputs[k] for k, *_ in want])) if want else []
    for (k, words, hard), m in zip(want, maps):
        marks = place(R.peaks(m, .06), words, gone, dashes)
        if marks is None:
            lost += 1
            continue
        blobs.append(zlib.compress(inputs[k].astype(np.uint8).tobytes(), 1))
        notes.append([marks, hard])
    part = Path(out) / f"{name}.part"
    with zipfile.ZipFile(part, "w") as z:
        z.writestr("칸.json", json.dumps({"notes": notes, "sizes": [len(b) for b in blobs], "lost": lost}))
        z.writestr("칸.bin", b"".join(blobs))
    part.replace(Path(out) / f"{name}.zip")
    return sum(h for _, h in notes), sum(not h for _, h in notes), lost


class Picked:
    """골라 둔 칸들. 압축한 채로 들고 있어 몇만 칸도 메모리를 적게 쓴다."""

    def __init__(self, folder):
        self.hard, self.easy = [], []
        for p in sorted(Path(folder).glob("*.zip")):
            with zipfile.ZipFile(p) as z:
                d, blob, at = json.loads(z.read("칸.json")), z.read("칸.bin"), 0
            for (marks, hard), n in zip(d["notes"], d["sizes"]):
                (self.hard if hard else self.easy).append((blob[at:at + n], marks))
                at += n
        if not len(self):
            raise SystemExit("학습할 칸이 없습니다")

    def __len__(self):
        return len(self.hard) + len(self.easy)

    def mix(self, x, heat, mask, r, share):
        from .pitch_synth import target
        for i in range(int(len(x) * share)):
            pool = self.hard if self.hard and (not self.easy or r.random() < .5) else self.easy
            blob, marks = pool[r.integers(len(pool))]
            x[i], dx, dy = shifted(np.frombuffer(zlib.decompress(blob), np.uint8).reshape(SHAPE), r)
            heat[i], mask[i] = target([(k, run, over, u + dx, v + dy) for k, run, over, u, v in marks])


def mark(folder, name, right, gone, ways):
    """사진 하나를 여러 모델로 읽어 {모델: Counter}"""
    from ..work.sample import differences
    d, known = labels.load_sheet(Path(folder) / "확인" / name / "초벌.json"), {"칸": right, "없음": gone}
    g = _open(folder, name, d)
    results = {(int(c) - 1, int(r[1:]) - 1): v.get("result") if v.get("pa") else None for c, q in d["columns"].items() for r, v in q["cells"].items()}
    out = {}
    for way, files in ways.items():
        n, got = Counter(), R.read_pitches(g, results, R.PitchModel(files), {c for c, _ in results})
        for (c, r), v in got.items():
            key = f"{c + 1}-{r + 1}"
            if key not in right:
                continue
            text, good = R.text(v), truth.same(R.text(v), right[key], known)
            n["칸"] += 1
            n["확인"] += v["unsure"]
            n["틀림"] += not good
            n["표시 없이 틀림"] += not good and not v["unsure"]
            if not good:
                have = " ".join(w.rstrip("-") for w in text.split() if w[0] not in gone)
                for a, b in differences(have, " ".join(w.rstrip("-") for w in right[key].split() if w[0] not in gone)):
                    if a not in b.split("/"):
                        n[f"{a} → {b}"] += 1
        out[way] = n
    return out


def _each(work, jobs, name, todo):
    """사진마다 나눠 돌리고 결과를 하나씩 낸다. 읽지 못한 사진은 건너뛰고, 일꾼이 꺼지면(대개 메모리) 줄여서 이어 한다."""
    left, bad, done = list(todo), 0, 0
    while left:
        try:
            with ProcessPoolExecutor(min(jobs, len(left)), mp_context=get_context("spawn"), initializer=_quiet) as ex:
                waiting = {ex.submit(work, *q): q for q in left}
                for f in as_completed(waiting):
                    try:
                        got = f.result()
                    except BrokenProcessPool:
                        raise
                    except Exception as e:  # 사진 한 장 때문에 몇 시간짜리 일이 멈추지 않게
                        got, bad = None, bad + 1
                        if bad <= 3:
                            print(f"  건너뜀: {type(e).__name__}: {e}", flush=True)
                    left.remove(waiting[f])
                    done += 1
                    if got is not None:
                        yield got
                    if done % 200 == 0:
                        print(f"  {name} {done}/{len(todo)}장", flush=True)
        except BrokenProcessPool:
            if jobs == 1:
                raise SystemExit(f"{name}: 프로그램이 자꾸 꺼집니다. 메모리가 모자랄 수 있습니다. 같은 명령으로 이어서 할 수 있습니다")
            jobs = max(1, jobs // 2)
            print(f"  일꾼이 꺼져 {jobs}장씩으로 줄여 이어서 합니다", flush=True)
    if bad:
        print(f"  {name}: {bad}장을 건너뛰었습니다", flush=True)
        if bad == len(todo):
            raise SystemExit(f"{name}: 모든 사진에서 실패했습니다")


def read_names(folders, known):
    """{사진 이름: 폴더}. 읽어 두었고 정답도 있는 사진들"""
    return {p.parent.name: Path(f) for f in folders for p in sorted((Path(f) / "확인").glob("*/초벌.json")) if p.parent.name in known["칸"]}


def total(where, names, known, ways, jobs, name):
    out = {w: Counter() for w in ways}
    for got in _each(mark, jobs, name, [(str(where[n]), n, known["칸"][n], known["없음"], ways) for n in names]):
        for w, n in got.items():
            out[w].update(n)
    return out


def cost(n):
    """작을수록 좋다. 표시 없이 틀린 칸은 아무도 못 고치므로 무겁게 본다."""
    return n["확인"] + n["틀림"] + 10 * n["표시 없이 틀림"]


def better(old, new):
    return all(new[k] <= old[k] for k in ("확인", "틀림", "표시 없이 틀림")) and cost(new) < .98 * cost(old)


def table(got):
    out = ["| 모델 | 칸 | 확인 표시 | 틀린 칸 | 표시 없이 틀린 칸 |", "|---|---|---|---|---|"]
    return out + [f"| {w} | {n['칸']} | {n['확인']} | {n['틀림']} | {n['표시 없이 틀림']} |" for w, n in got.items()]


def confusions(n):
    return ", ".join([f"{k} {v}번" for k, v in n.most_common() if "→" in k][:30]) or "없음"


def run(folders, right, exam, exam_right, jobs, quick=False):
    """folders: 학습할 사진의 작업 폴더들. 결과는 첫 폴더에 둔다."""
    folder, exam = Path(folders[0]), Path(exam)
    known, asked = truth.load(right), truth.load(exam_right)
    if exam.resolve() in [Path(f).resolve() for f in folders]:
        raise SystemExit("학습 폴더와 채점 폴더가 같습니다. 채점 사진으로는 학습하지 않습니다")
    where, tests = read_names(folders, known), read_names([exam], asked)
    seen = set(prints(tests).values())
    shared = {n for n, h in prints(where).items() if n in tests or h in seen}
    names = [n for n in where if n not in shared]
    if shared:
        print(f"채점 사진과 같은 {len(shared)}장은 학습에서 뺍니다")
    if not names or not tests:
        raise SystemExit("읽어 둔 사진 가운데 정답이 있는 것이 없습니다. 두 폴더를 먼저 ./run.sh --pitches 폴더 로 읽고, 정답의 경기 이름이 사진 파일 이름과 같은지 보세요")
    dev, train = [n for n in names if held(n)], [n for n in names if not held(n)]
    if not dev or not train:
        dev, train = names[:1], names[1:]
    print(f"학습 {len(train)}장, 고르기 {len(dev)}장, 채점 {len(tests)}장", flush=True)
    new, box = folder / "모델후보", folder / "확인" / "학습칸"
    new.mkdir(exist_ok=True)
    box.mkdir(parents=True, exist_ok=True)
    dashes = any("-" in v for g in known["칸"].values() for v in g.values())
    easy = min(1, EASY / max(1, sum(len(known["칸"][n]) for n in train)))
    same = hashlib.sha256(json.dumps([known, train, quick, [hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in R.files()]], sort_keys=True).encode()).hexdigest()
    note = box / "조건.txt"
    if not note.exists() or note.read_text() != same:  # 정답이나 사진, 출발 모델이 바뀌었으면 만들던 것을 이어 쓰지 않는다
        for p in [*box.glob("*.zip"), *new.glob("*.done")]:
            p.unlink()
        note.write_text(same)
    todo = [n for n in train if not (box / f"{n}.zip").exists()]
    print(f"1/4 학습할 칸 고르기: {len(todo)}장", flush=True)
    for _ in _each(pick, jobs, "고르기", [(str(where[n]), n, known["칸"][n], known["없음"], dashes, str(box), easy, known["사람"].get(n, ())) for n in todo]):
        pass
    print("2/4 학습", flush=True)
    now = R.files()
    cpu = os.cpu_count() or 1
    more = ["--workers", str(max(1, min(12, cpu - cpu // 2))), "--threads", str(max(1, min(8, cpu // 2)))]
    for name, size in SIZES.items():
        if (new / f"{name}.done").exists():
            continue
        size = [*size[:1], "1920", *size[2:]] if quick else size
        start = ["--base", str(Path(now[0]).with_suffix(""))] if name == "pitches" else []
        print(f"  {name}", flush=True)
        subprocess.run([sys.executable, "-m", "kbo_scorebook.train.pitch_fit", "--picked", str(box), "--share", ".5", "--out", str(new / name), *start, *size, *more], check=True)
        (new / f"{name}.done").touch()
    models = {"now": ",".join(map(str, now)), "base": str(now[0]), **{n: str(new / f"{n}.onnx") for n in SIZES}}
    ways = {w: ",".join(models[p] for p in parts) for w, parts in WAYS.items()}
    print("3/4 떼어 둔 사진으로 조합 고르기", flush=True)
    tried = total(where, dev, known, ways, jobs, "고르기")
    first, *others = ways
    best = min(others, key=lambda w: cost(tried[w]))
    print("4/4 채점", flush=True)
    got = total(tests, list(tests), asked, {w: ways[w] for w in (first, best)}, jobs, "채점")
    good = better(got[first], got[best])
    lines = [f"# 투구 모델 추가 학습 결과: {'나아져서 채택' if good else '채택하지 않음'}", "",
             f"학습 {len(train)}장(어려운 칸을 골라 배움), 고르기 {len(dev)}장, 채점 {len(tests)}장. 채점 사진은 학습과 고르기에 쓰지 않았다.", "",
             "## 고르기", *table(tried), "", f"고른 조합: {best}", "", "## 채점", *table(got), "",
             "## 읽은 기호 → 정답 기호", f"- {first}: {confusions(got[first])}", f"- {best}: {confusions(got[best])}", ""]
    if known["없음"]:
        lines.append("정답에 없어 보지 않은 표시: " + ", ".join(truth.EXTRA[k] for k in known["없음"]))
    (folder / "결과").mkdir(exist_ok=True)
    text = "\n".join(lines) + "\n"
    (folder / "결과" / "추가학습.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    if good:
        chosen = folder / "채택모델"
        shutil.rmtree(chosen, ignore_errors=True)
        chosen.mkdir()
        for at, part in enumerate(WAYS[best]):
            source = Path(now[0]) if part == "base" else new / f"{part}.onnx"
            for end in (".onnx", ".npz"):
                shutil.copy(source.with_suffix(end), chosen / f"pitches{'2' if at else ''}{end}")
        print(f"새 모델: {chosen}. 쓰려면 --models \"{chosen}\"")
    share = folder / "학습공유.zip"
    with zipfile.ZipFile(share, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("추가학습.md", text)
        for name in SIZES:
            for end in (".onnx", ".npz"):
                z.write(new / f"{name}{end}", f"{name}{end}")
    print(f"전달할 파일: {share} (모델과 점수뿐이고 사진, 경기, 선수 이름은 없습니다)")
    return good


def prints(where):
    """{이름: 사진 내용의 지문}"""
    out = {}
    for f in set(where.values()):
        for p in (f / "넣기").iterdir():
            if p.is_file() and where.get(p.stem) == f:
                out[p.stem] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out
