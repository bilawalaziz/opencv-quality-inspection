#!/usr/bin/env bash
# Starts, publishes or finishes a feature branch from docs/tickets.yaml.
#   feature.sh start F2    branch off the integration branch, mark the first open ticket in-progress, print the ACs
#   feature.sh pr F2       open a pull request into the integration branch with the generated body (branch pushed)
#   feature.sh finish F2   gates: clean tree, review verdict for HEAD, tests, lint; then tickets done and merge --no-ff
#
# The review gate reads .scratchpad/reviews/<feature>.md, which must contain "Reviewed: <full HEAD sha>" and end
# with "VERDICT: PASS". When the GitHub CLI is signed in, ticket status is mirrored to the Project on start and
# finish, and the merge commit carries "Closes #N" for every ticket and bug of the feature.
# Set INTEGRATION_BRANCH to merge somewhere other than v1, NO_GITHUB=1 to skip every GitHub call.
set -euo pipefail
cd "$(dirname "$0")/.."

INTEGRATION="${INTEGRATION_BRANCH:-v1}"
if [ -x .venv/Scripts/python ]; then PY=.venv/Scripts/python; else PY=.venv/bin/python; fi
tickets() { "$PY" scripts/tickets.py "$@"; }
die() { echo "feature.sh: $*" >&2; exit 1; }

require_clean() {
  git diff --quiet && git diff --cached --quiet || die "working tree has uncommitted changes; commit or stash them first"
}

# Mirrors tickets to GitHub when possible; a missing or signed-out gh only prints a note.
sync_github() {
  [ "${NO_GITHUB:-0}" = 1 ] && return 0
  tickets sync || echo "feature.sh: GitHub not updated; run scripts/tickets.py sync later" >&2
}

commit_tickets() {
  git diff --quiet -- docs/tickets.yaml || git commit -q -m "$1" -- docs/tickets.yaml
}

[ $# -eq 2 ] || die "usage: feature.sh start|pr|finish <feature id, e.g. F2>"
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
      sync_github
      # Committed right away so a later `start` (to resume) still sees a clean tree.
      commit_tickets "Start $next"
    fi
    tickets acs "$feature"
    ;;

  pr)
    [ "$(git branch --show-current)" = "$branch" ] || die "switch to $branch first"
    git rev-parse --verify --quiet "origin/$branch" >/dev/null || die "push $branch first: git push -u origin $branch"
    title="$feature: $(tickets title "$feature")"
    body="$(tickets pr-body "$feature")"
    gh_bin="$(command -v gh || echo "C:/Program Files/GitHub CLI/gh.exe")"
    "$gh_bin" pr create --base "$INTEGRATION" --head "$branch" --title "$title" --body "$body"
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
    # Sync before committing so issues created for unsynced tickets or bugs are recorded on the branch.
    sync_github
    commit_tickets "Mark the $feature tickets done"

    closes="$(tickets refs "$feature")"
    git switch "$INTEGRATION"
    if [ -n "$closes" ]; then
      git merge --no-ff "$branch" -m "Merge branch '$branch' into $INTEGRATION" -m "$closes"
    else
      git merge --no-ff "$branch" -m "Merge branch '$branch' into $INTEGRATION"
    fi
    echo "Merged $branch into $INTEGRATION."
    ;;

  *) die "unknown action $action (start|pr|finish)" ;;
esac
