"""검수한 기록지로 네 모델을 추가 학습한다. 기본 모델은 바꾸지 않고 새 폴더에 저장한다.

  python -m kbo_scorebook.train.tune --labels 학습라벨 --images 사진 --out 우리모델 [--fonts 손글씨글꼴] [--only pitches,change]
"""
import argparse
import subprocess
import sys
from pathlib import Path

from ..predict.model import MODELS

# 모델: (학습 프로그램, 기본 크기). CPU 4개에서 모두 30분 안팎이다
JOBS = {"base": ("fit", ["--synthetic", "15000", "--epochs", "4"]), "pitches": ("pitch_fit", ["--cells", "32000", "--lr", "6e-4"]),
        "change": ("change_fit", ["--cells", "32000", "--lr", "8e-4"]), "text": ("text_fit", ["--cells", "64000", "--lr", "5e-4"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True, help="새 모델을 담을 폴더")
    ap.add_argument("--from", dest="start", default=str(MODELS), help="출발할 모델 폴더(없으면 기본 모델)")
    ap.add_argument("--fonts", help="글자 모델에 필요한 손글씨 글꼴 폴더. 없으면 글자 모델은 건너뛴다")
    ap.add_argument("--only", help="쉼표로 고르기: " + ",".join(JOBS))
    ap.add_argument("--quick", action="store_true", help="동작 확인용으로 아주 조금만 학습한다")
    a = ap.parse_args()
    names = a.only.split(",") if a.only else list(JOBS)
    if set(names) - set(JOBS):
        ap.error(f"모르는 모델: {set(names) - set(JOBS)}")
    if Path(a.out).resolve() == MODELS.resolve():
        ap.error("기본 모델 폴더에는 저장하지 않습니다. 다른 폴더를 주세요")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for name in names:
        program, size = JOBS[name]
        if name == "text" and not a.fonts:
            print("text: --fonts 가 없어 건너뜁니다")
            continue
        if a.quick:
            size = ["--synthetic", "1280", "--epochs", "1"] if name == "base" else ["--cells", "3200", "--lr", "1e-4"]
        start = Path(a.start) / name
        if not start.with_suffix(".npz").exists():
            start = MODELS / name
        print(f"== {name}: {start}에서 시작", flush=True)
        subprocess.run([sys.executable, "-m", f"kbo_scorebook.train.{program}", "--base", str(start), "--labels", a.labels,
                        "--images", a.images, "--out", str(Path(a.out) / name), *size, *(["--fonts", a.fonts] if name == "text" else [])],
                       check=True)
    print(f"\n끝났습니다. 채점: python -m kbo_scorebook.score --labels 채점라벨 --images 사진 --models {a.out}")


if __name__ == "__main__":
    main()
