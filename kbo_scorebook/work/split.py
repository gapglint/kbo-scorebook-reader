"""많은 사진을 작업 폴더 여러 개로 나눠 담는다. 원본은 옮기거나 지우지 않는다."""
import os
import re
import shutil
from collections import Counter
from pathlib import Path

from ..train.label import IMAGES


def names(files, source):
    """{사진: 새 이름}. 이름이 겹치면 하위 폴더 이름을 앞에 붙인다. 기존 기록과 이름으로 짝짓도록 겹치지 않으면 그대로 둔다."""
    many = Counter(p.stem.lower() for p in files)
    out = {p: p.name if many[p.stem.lower()] == 1 else "_".join(p.relative_to(source).with_suffix("").parts) + p.suffix for p in files}
    again = Counter(Path(n).stem.lower() for n in out.values())
    twice = [str(p.relative_to(source)) for p, n in out.items() if again[Path(n).stem.lower()] > 1]
    if twice:
        raise SystemExit(f"확장자만 다른 같은 이름의 사진이 있습니다. 하나만 남기거나 이름을 바꿔 주세요: {', '.join(twice[:5])}")
    return out


def place(old, new):
    """디스크를 더 쓰지 않게 같은 파일을 가리키게 하고, 안 되면(다른 드라이브) 복사한다."""
    try:
        os.link(old, new)
    except OSError:
        part = new.with_name(new.name + ".part")
        shutil.copy2(old, part)
        part.replace(new)  # 복사하다 꺼져도 반쪽 사진이 남지 않는다


def split(source, root, size):
    """[작업 폴더]. 이미 담은 사진은 건너뛰므로 원본에 사진이 늘면 다시 돌린다."""
    source, root = Path(source).resolve(), Path(root).resolve()
    if not source.is_dir():
        raise SystemExit(f"폴더가 없습니다: {source}")
    files = sorted(p for p in source.rglob("*") if p.suffix.lower() in IMAGES and p.is_file() and root not in p.parents)
    boxes = sorted((p for p in root.glob("묶음*") if re.fullmatch(r"묶음\d+", p.name)), key=lambda p: int(p.name[2:]))
    held = {b: {p.name for p in (b / "넣기").glob("*") if p.suffix.lower() in IMAGES} for b in boxes}
    have = {n for v in held.values() for n in v}
    todo = [(p, n) for p, n in names(files, source).items() if n not in have]
    print(f"사진 {len(files)}장 가운데 {len(todo)}장을 새로 담습니다", flush=True)
    for p, n in todo:
        if not boxes or len(held[boxes[-1]]) >= size:
            box = root / f"묶음{int(boxes[-1].name[2:]) + 1 if boxes else 1:03d}"
            (box / "넣기").mkdir(parents=True)
            boxes.append(box)
            held[box] = set()
        place(p, boxes[-1] / "넣기" / n)
        held[boxes[-1]].add(n)
    return boxes
