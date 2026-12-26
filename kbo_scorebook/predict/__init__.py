"""학습된 모델로 판독한다."""
import hashlib
from pathlib import Path


def use(folder):
    """기본 모델 대신 이 폴더의 모델을 쓴다. 폴더에 없는 모델은 기본 모델을 그대로 쓴다."""
    from . import model, pitches, text
    folder, found = Path(folder), []
    if not folder.is_dir():
        raise SystemExit(f"모델 폴더가 없습니다: {folder}")
    if (folder / "base.onnx").exists():
        second = folder / "base2.onnx"
        model.BASE_MODEL = f"{folder / 'base.onnx'},{second if second.exists() else model.MODELS / 'base2.onnx'}"
        found.append("base")
    for name, module, key in (("pitches", pitches, "BASE_MODEL"), ("change", pitches, "CHANGE_MODEL"), ("text", text, "BASE_MODEL")):
        if (folder / f"{name}.onnx").exists():
            setattr(module, key, folder / f"{name}.onnx")
            found.append(name)
    if not found:
        raise SystemExit(f"{folder}에 모델(base, pitches, change, text .onnx)이 없습니다")
    return found


def mark():
    """지금 쓰는 모델들의 지문. 한 폴더를 서로 다른 모델로 읽었는지 알아보는 데 쓴다."""
    from . import model, pitches, text
    files = [*model.BASE_MODEL.split(","), pitches.BASE_MODEL, pitches.CHANGE_MODEL, text.BASE_MODEL]
    return hashlib.sha256(b"".join(hashlib.sha256(Path(f).read_bytes()).digest() for f in files if Path(f).exists())).hexdigest()[:16]
