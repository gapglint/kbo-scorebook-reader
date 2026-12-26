"""글자 모델 학습에 쓰는 공개 손글씨 글꼴(SIL OFL)을 npm의 @fontsource에서 받는다. 이 단계에만 인터넷이 필요하다.

  python -m kbo_scorebook.train.fonts 글꼴폴더
"""
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

KOREAN = ("cute-font", "dokdo", "east-sea-dokdo", "gaegu", "gamja-flower", "hi-melody", "kirang-haerang", "nanum-brush-script",
          "nanum-pen-script", "poor-story", "single-day", "yeon-sung")
LATIN = ("architects-daughter", "caveat", "covered-by-your-grace", "gaegu", "gamja-flower", "gochi-hand", "hi-melody", "homemade-apple",
         "indie-flower", "kalam", "nanum-pen-script", "nothing-you-could-do", "patrick-hand", "poor-story", "reenie-beanie",
         "shadows-into-light")

MAJOR = "5."  # 6판부터는 여기서 쓰는 .woff가 들어 있지 않다


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name in sorted({*KOREAN, *LATIN}):
        want = [f"{name}-{s}-400-normal.woff" for s, names in (("korean", KOREAN), ("latin", LATIN)) if name in names]
        if all((out / w).exists() for w in want):
            continue
        versions = json.loads(get(f"https://registry.npmjs.org/@fontsource/{name}"))["versions"]
        info = versions[max((v for v in versions if v.startswith(MAJOR) and "-" not in v), key=lambda v: [int(n) for n in v.split(".")])]
        with tarfile.open(fileobj=io.BytesIO(get(info["dist"]["tarball"]))) as t:
            for w in want:
                (out / w).write_bytes(t.extractfile(f"package/files/{w}").read())
            (out / f"{name}-LICENSE").write_bytes(t.extractfile("package/LICENSE").read())
        print(name, info["version"])


if __name__ == "__main__":
    main()
