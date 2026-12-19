#!/usr/bin/env bash
# Set up critique's decision-flow framework in ./.venv and check that it runs.
#
#   ./scripts/setup.sh              full install (pip install -e .), then doctor and a free rehearsal
#   ./scripts/setup.sh --minimal    only what the framework needs (pydantic, pyyaml)
#   ./scripts/setup.sh --skills     also install the /decision and decision-flow skills
#   ./scripts/setup.sh --dev        also the test and lint tools (pip install -e ".[dev]")
#
# Safe to run again. Picks the newest Python 3.10+ it can find (Homebrew's first on a Mac),
# and never touches the system Python's own packages.
set -euo pipefail

cd "$(dirname "$0")/.."
MINIMAL=0
SKILLS=0
DEV=0
for arg in "$@"; do
  case "$arg" in
    --minimal) MINIMAL=1 ;;
    --skills) SKILLS=1 ;;
    --dev) DEV=1 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

version_ok() {  # $1 = python; true for 3.10 or later
  "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null
}

PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
  for candidate in /opt/homebrew/bin/python3 /usr/local/bin/python3 python3.14 python3.13 \
                   python3.12 python3.11 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1 && version_ok "$candidate"; then
      PYTHON="$(command -v "$candidate")"
      break
    fi
  done
fi
if [ -z "$PYTHON" ]; then
  echo "No Python 3.10 or later found. Install one (on a Mac: brew install python), or set" >&2
  echo "PYTHON=/path/to/python3 and run this again." >&2
  exit 1
fi
echo "Using $PYTHON ($("$PYTHON" -c 'import platform; print(platform.python_version())'))"

if [ -x .venv/bin/python ] && ! version_ok .venv/bin/python; then
  echo "The existing .venv uses Python older than 3.10; moving it to .venv.old"
  rm -rf .venv.old && mv .venv .venv.old
fi
[ -x .venv/bin/python ] || "$PYTHON" -m venv .venv
VENV_PY="$PWD/.venv/bin/python"

# Old pips (the Mac's built-in Python ships pip 21) can't do an editable install without these.
"$VENV_PY" -m pip install --quiet --upgrade pip setuptools wheel
if [ "$MINIMAL" = 1 ]; then
  "$VENV_PY" -m pip install --quiet pydantic pyyaml
  "$VENV_PY" -m pip install --quiet --no-deps -e .
elif [ "$DEV" = 1 ]; then
  "$VENV_PY" -m pip install --quiet -e ".[dev]"
else
  "$VENV_PY" -m pip install --quiet -e .
fi

CF="$PWD/.venv/bin/critique-flow"
echo
"$CF" doctor
echo
echo "Rehearsing a decision with the free offline model..."
echo "Should we move our nightly batch jobs to the new scheduler this quarter?" > /tmp/critique-setup-q.txt
"$CF" run --style council -f /tmp/critique-setup-q.txt --fake --no-save --json >/dev/null
echo "Rehearsal OK."

if [ "$SKILLS" = 1 ]; then
  "$CF" install-skill
fi

cat <<'DONE'

Ready. In each new terminal: source .venv/bin/activate (your prompt then starts with (.venv)).
  critique-flow ui                 the app, at http://127.0.0.1:8765
  critique-flow styles             the ways of deciding
  critique-flow install-skill      /decision in Claude Code (start a new session after)
Docs: docs/framework/README.md
DONE
