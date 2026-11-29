#!/usr/bin/env bash
# Creates the virtual environment, installs the package with dev tools and installs the git pre-commit hook.
# Safe to rerun.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python}"
[ -d .venv ] || "$PYTHON" -m venv .venv
if [ -x .venv/Scripts/python ]; then VENV_PY=.venv/Scripts/python; else VENV_PY=.venv/bin/python; fi

"$VENV_PY" -m pip install --quiet --upgrade pip
"$VENV_PY" -m pip install --quiet -e ".[dev]"

# The hook goes through scripts/lint.sh so it gets the same environment fixes as a manual run.
hook="$(git rev-parse --git-path hooks)/pre-commit"
printf '#!/usr/bin/env bash\nexec bash scripts/lint.sh staged\n' > "$hook"
chmod +x "$hook"

echo "Ready: $("$VENV_PY" --version), hook installed at $hook"
