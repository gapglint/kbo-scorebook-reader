#!/bin/sh
# 처음 한 번은 설치하고, 그다음부터는 바로 돌린다. 윈도우의 Git Bash에서도 쓴다. 예: ./run.sh --review
cd "$(dirname "$0")" || exit 1
export PYTHONUTF8=1
find_python() { for p in .venv/bin/python .venv/Scripts/python.exe; do [ -x "$p" ] && echo "$p" && return; done; }
if [ -z "$(find_python)" ]; then
  py -3 -m venv .venv 2>/dev/null || python3 -m venv .venv 2>/dev/null || python -m venv .venv || { echo "파이썬 3을 먼저 설치하세요"; exit 1; }
fi
PY=$(find_python)
"$PY" -c "import cv2, onnxruntime" 2>/dev/null || "$PY" -m pip install -q --disable-pip-version-check -r requirements.txt || exit 1
exec "$PY" -m kbo_scorebook.work "$@"
