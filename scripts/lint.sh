#!/usr/bin/env bash
# Runs the pre-commit checks.
#   lint.sh          staged files (used by the git pre-commit hook)
#   lint.sh all      every file
set -euo pipefail
cd "$(dirname "$0")/.."

# Microsoft Store Python redirects virtualenv's cache to a path longer than Windows allows; a short one avoids WinError 206.
export VIRTUALENV_OVERRIDE_APP_DATA="${VIRTUALENV_OVERRIDE_APP_DATA:-$HOME/.cache/virtualenv}"

if [ -x .venv/Scripts/pre-commit ]; then PRE_COMMIT=.venv/Scripts/pre-commit; else PRE_COMMIT=.venv/bin/pre-commit; fi
[ -x "$PRE_COMMIT" ] || { echo "pre-commit not found; run scripts/setup.sh" >&2; exit 1; }

case "${1:-staged}" in
  staged) "$PRE_COMMIT" run ;;
  all) "$PRE_COMMIT" run --all-files --show-diff-on-failure ;;
  *) echo "usage: $0 [staged|all]" >&2; exit 2 ;;
esac
