#!/bin/sh
# 처음 한 번은 설치하고, 그다음부터는 바로 돌린다. 윈도우의 Git Bash에서도 쓴다. 예: ./run.sh --review
cd "$(dirname "$0")" || exit 1
export PYTHONUTF8=1
find_python() { for p in .venv/bin/python .venv/Scripts/python.exe; do [ -x "$p" ] && echo "$p" && return; done; }
fits() { "$@" -c "import sys; sys.exit(not (3,11) <= sys.version_info[:2] <= (3,14))" 2>/dev/null; }  # onnxruntime이 나와 있는 버전
PY=$(find_python)
if [ -n "$PY" ] && ! "$PY" -c "import cv2, onnxruntime" 2>/dev/null && ! fits "$PY"; then rm -rf .venv; PY=; fi
if [ -z "$PY" ]; then
  for v in 3.13 3.12 3.14 3.11; do
    if fits py -$v; then py -$v -m venv .venv && break; fi
    if fits python$v; then python$v -m venv .venv 2>/dev/null && break; fi
  done
  for p in python3 python; do [ -z "$(find_python)" ] && fits $p && $p -m venv .venv; done
  PY=$(find_python)
  [ -n "$PY" ] || { echo "파이썬 3.11~3.14가 필요합니다. 3.13을 설치하고 다시 실행하세요: https://www.python.org/downloads/"; exit 1; }
fi
"$PY" -c "import cv2, onnxruntime" 2>/dev/null || "$PY" -m pip install -q --disable-pip-version-check -r requirements.txt || exit 1
exec "$PY" -m kbo_scorebook.work "$@"
