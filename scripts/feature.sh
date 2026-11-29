#!/usr/bin/env bash
# Starts or finishes a feature branch from docs/tickets.yaml.
#   feature.sh start F2    branch off the integration branch, mark the first open ticket in-progress, print the ACs
#   feature.sh finish F2   gates: clean tree, review verdict for HEAD, tests, lint; then tickets done and merge --no-ff
#
# The review gate reads .scratchpad/reviews/<feature>.md, which must contain "Reviewed: <full HEAD sha>" and end
# with "VERDICT: PASS". Set INTEGRATION_BRANCH to merge somewhere other than v1.
set -euo pipefail
cd "$(dirname "$0")/.."

INTEGRATION="${INTEGRATION_BRANCH:-v1}"
if [ -x .venv/Scripts/python ]; then PY=.venv/Scripts/python; else PY=.venv/bin/python; fi
tickets() { "$PY" scripts/tickets.py "$@"; }
die() { echo "feature.sh: $*" >&2; exit 1; }

require_clean() {
  git diff --quiet && git diff --cached --quiet || die "working tree has uncommitted changes; commit or stash them first"
}

[ $# -eq 2 ] || die "usage: feature.sh start|finish <feature id, e.g. F2>"
action="$1"
feature="$2"
branch="$(tickets branch "$feature")"

case "$action" in
  start)
    require_clean
    if git show-ref --verify --quiet "refs/heads/$branch"; then
      git switch "$branch"
    else
      git switch "$INTEGRATION"
      git switch -c "$branch"
    fi
    if next="$(tickets next "$feature" 2>/dev/null)"; then
      tickets set "$next" in-progress
      # Committed right away so a later `start` (to resume) still sees a clean tree.
      git diff --quiet -- docs/tickets.yaml || git commit -q -m "Start $next" -- docs/tickets.yaml
    fi
    tickets acs "$feature"
    ;;

  finish)
    [ "$(git branch --show-current)" = "$branch" ] || die "switch to $branch first"
    require_clean

    review=".scratchpad/reviews/$feature.md"
    head_sha="$(git rev-parse HEAD)"
    [ -f "$review" ] || die "no review at $review; run the feature review first"
    grep -qx "Reviewed: $head_sha" "$review" || die "$review does not cover HEAD $head_sha; review again"
    [ "$(grep -v '^[[:space:]]*$' "$review" | tail -n 1)" = "VERDICT: PASS" ] || die "$review does not end with VERDICT: PASS"

    bash scripts/test.sh all -q
    bash scripts/lint.sh all
    tickets check

    tickets set done --feature "$feature"
    if ! git diff --quiet -- docs/tickets.yaml; then
      git commit -q -m "Mark the $feature tickets done" -- docs/tickets.yaml
    fi
    git switch "$INTEGRATION"
    git merge --no-ff "$branch" -m "Merge branch '$branch' into $INTEGRATION"
    echo "Merged $branch into $INTEGRATION. If GitHub is connected: python scripts/tickets.py sync"
    ;;

  *) die "unknown action $action (start|finish)" ;;
esac
