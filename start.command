#!/bin/bash
# Double-click on a Mac, or run ./start.command. Sets everything up the first time.
cd "$(dirname "$0")" || exit 1
fail() { echo; echo "$1"; read -r -p "Press Enter to close."; exit 1; }
if [ ! -x .venv/bin/python ]; then
  for p in python3.13 python3.12 python3.11 python3.10 python3 "$HOME/miniconda3/bin/python3"; do
    "$p" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null && PY="$p" && break
  done
  [ -n "$PY" ] || fail "Python 3.10 or newer is needed: https://www.python.org/downloads/"
  echo "First start: setting up (a minute or two)..."
  "$PY" -m venv .venv || fail "Could not create .venv"
fi
if ! cmp -s dashboard/requirements.txt .venv/dashboard-requirements.txt; then
  .venv/bin/python -m pip install --quiet -r dashboard/requirements.txt || fail "Installing the packages failed."
  cp dashboard/requirements.txt .venv/dashboard-requirements.txt
fi
.venv/bin/python -m dashboard.app --open || fail "The dashboard stopped."
