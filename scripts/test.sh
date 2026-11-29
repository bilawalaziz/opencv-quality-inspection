#!/usr/bin/env bash
# Runs the test suite.
#   test.sh unit [pytest args]          tests that need no database
#   test.sh integration [pytest args]   API and database tests against PostgreSQL
#   test.sh all [pytest args]           both (default)
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -x .venv/Scripts/python ]; then PY=.venv/Scripts/python; else PY=.venv/bin/python; fi
[ -x "$PY" ] || { echo "virtual environment missing; run scripts/setup.sh" >&2; exit 1; }

mode="${1:-all}"
[ $# -gt 0 ] && shift

case "$mode" in
  unit) exec "$PY" -m pytest -m "not integration" "$@" ;;
  integration) exec "$PY" -m pytest -m integration "$@" ;;
  all) exec "$PY" -m pytest "$@" ;;
  *) echo "usage: $0 [unit|integration|all] [pytest args]" >&2; exit 2 ;;
esac
