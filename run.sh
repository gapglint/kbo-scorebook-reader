#!/bin/sh
# ./run.sh --ai claude --review
cd "$(dirname "$0")" || exit 1
[ -x .venv/bin/python ] || { python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; } || exit 1
exec .venv/bin/python -m kbo_scorebook.work "$@"
