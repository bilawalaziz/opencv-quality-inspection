"""Ticket tracking for this repository.

docs/tickets.yaml is the source of tickets, features and acceptance criteria. `sync` mirrors it to
GitHub Issues and a GitHub Project through the `gh` CLI; every other command works offline.

  tickets.py list [--feature F2] [--status todo]
  tickets.py show T6
  tickets.py acs F2                     acceptance criteria of a feature, as Markdown
  tickets.py branch F2                  the feature's branch name
  tickets.py next F2                    first ticket of the feature that is not done
  tickets.py title F2                   the feature's title
  tickets.py set T6 in-review           or: set --feature F2 done
  tickets.py add --feature F3 --title "..." [--type bug] [--ac "..."]...
  tickets.py check                      validate the file and compare it with the table in docs/SPEC.md
  tickets.py import-spec [--dry-run]    add new features/tickets from the SPEC tables, update changed ones
  tickets.py pr-body F2                 pull request body: Closes lines, acceptance criteria, evidence
  tickets.py refs F2|T6 [--keyword K]   "Closes #N" lines for a feature or ticket (for commit messages)
  tickets.py sync [--dry-run]           create missing issues, add them to the Project, mirror status
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
TICKETS_FILE = Path(os.environ.get("TICKETS_FILE", ROOT / "docs" / "tickets.yaml"))
SPEC_FILE = Path(os.environ.get("TICKETS_SPEC_FILE", ROOT / "docs" / "SPEC.md"))

STATUSES = ["todo", "in-progress", "in-review", "done"]
TYPES = ["feature", "bug", "chore"]
# GitHub Project "Status" option for each local status. A missing option falls back to the next entry.
PROJECT_STATUS = {
    "todo": ["Todo"],
    "in-progress": ["In Progress"],
    "in-review": ["In Review", "In Progress"],
    "done": ["Done"],
}
# Default install location of the GitHub CLI on Windows, for shells whose PATH predates the install.
WINDOWS_GH = "C:/Program Files/GitHub CLI/gh.exe"
LABEL_COLORS = {"ticket": "0e8a16", "bug": "d73a4a", "chore": "c5def5", "feature": "5319e7"}
HEADER = (
    "# Tickets, features and acceptance criteria. Edit with scripts/tickets.py where possible;\n"
    "# `issue` and `project_item` are filled in by `tickets.py sync`.\n"
)


class TicketError(Exception):
    """A user-facing error: bad input or an inconsistent tickets file."""


# --- file access -------------------------------------------------------------------------------------------


def load(path: Path | None = None) -> dict:
    with open(path or TICKETS_FILE, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    data.setdefault("features", {})
    data.setdefault("tickets", [])
    data.setdefault("github", {})
    return data


def save(data: dict, path: Path | None = None) -> None:
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=1000)
    with open(path or TICKETS_FILE, "w", encoding="utf-8", newline="") as fh:
        fh.write(HEADER + text)


def find(data: dict, ticket_id: str) -> dict:
    for ticket in data["tickets"]:
        if ticket["id"] == ticket_id:
            return ticket
    raise TicketError(f"unknown ticket {ticket_id}")


def feature(data: dict, feature_id: str) -> dict:
    if feature_id not in data["features"]:
        raise TicketError(f"unknown feature {feature_id}")
    return data["features"][feature_id]


def tickets_of(data: dict, feature_id: str) -> list[dict]:
    feature(data, feature_id)
    return [t for t in data["tickets"] if t["feature"] == feature_id]


def issue_title(ticket: dict) -> str:
    return f"{ticket['id']}: {ticket['title']}"


def feature_label(data: dict, feature_id: str) -> str:
    return "feature:" + feature(data, feature_id)["branch"].removeprefix("feature/")


# --- offline commands --------------------------------------------------------------------------------------


def cmd_list(data: dict, args: argparse.Namespace) -> None:
    rows = [
        t
        for t in data["tickets"]
        if (not args.feature or t["feature"] == args.feature)
        and (not args.status or t["status"] == args.status)
    ]
    for t in rows:
        issue = f"#{t['issue']}" if t.get("issue") else "-"
        print(f"{t['id']:<5} {t['feature']:<3} {t['status']:<12} {issue:<6} {t['title']}")


def cmd_show(data: dict, args: argparse.Namespace) -> None:
    t = find(data, args.id)
    f = feature(data, t["feature"])
    print(f"{issue_title(t)}\nfeature: {t['feature']} {f['title']} ({f['branch']})\ntype: {t['type']}")
    print(f"status: {t['status']}\nissue: {t.get('issue') or '-'}\nacceptance:")
    for ac in t["acceptance"]:
        print(f"  - {ac}")


def acs_markdown(data: dict, feature_id: str) -> str:
    f = feature(data, feature_id)
    lines = [f"# {feature_id} {f['title']} (`{f['branch']}`)", ""]
    for t in tickets_of(data, feature_id):
        lines.append(f"## {issue_title(t)}")
        lines.extend(f"- [ ] {ac}" for ac in t["acceptance"])
        lines.append("")
    return "\n".join(lines)


def cmd_acs(data: dict, args: argparse.Namespace) -> None:
    print(acs_markdown(data, args.feature))


def cmd_branch(data: dict, args: argparse.Namespace) -> None:
    print(feature(data, args.feature)["branch"])


def cmd_title(data: dict, args: argparse.Namespace) -> None:
    print(feature(data, args.feature)["title"])


def cmd_next(data: dict, args: argparse.Namespace) -> None:
    for t in tickets_of(data, args.feature):
        if t["status"] != "done":
            print(t["id"])
            return
    raise TicketError(f"every ticket of {args.feature} is done")


def cmd_set(data: dict, args: argparse.Namespace) -> None:
    if args.status not in STATUSES:
        usage = "usage: set <id> <status> | set <status> --feature F2"
        raise TicketError(f"status must be one of {', '.join(STATUSES)} ({usage})")
    if bool(args.id) == bool(args.feature):
        raise TicketError("give either a ticket id or --feature")
    targets = tickets_of(data, args.feature) if args.feature else [find(data, args.id)]
    for t in targets:
        t["status"] = args.status
    save(data)
    print(f"{', '.join(t['id'] for t in targets)} -> {args.status}")


def next_id(data: dict, prefix: str) -> str:
    numbers = [
        int(t["id"][1:]) for t in data["tickets"] if t["id"].startswith(prefix) and t["id"][1:].isdigit()
    ]
    return f"{prefix}{max(numbers, default=0 if prefix == 'B' else -1) + 1}"


def cmd_add(data: dict, args: argparse.Namespace) -> None:
    feature(data, args.feature)
    if args.type not in TYPES:
        raise TicketError(f"type must be one of {', '.join(TYPES)}")
    if not args.ac:
        raise TicketError("give at least one --ac")
    ticket = {
        "id": next_id(data, "B" if args.type == "bug" else "T"),
        "feature": args.feature,
        "type": args.type,
        "title": args.title,
        "status": "todo",
        "issue": None,
        "acceptance": list(args.ac),
    }
    data["tickets"].append(ticket)
    save(data)
    note = "" if args.type == "bug" else " (add it to the ticket table in docs/SPEC.md too)"
    print(f"added {ticket['id']}{note}")


def spec_tickets(spec_text: str) -> dict[str, str]:
    """Ticket id -> title from the ticket table in the spec."""
    return dict(re.findall(r"^\| (T\d+) \| ([^|]+?) \|", spec_text, flags=re.MULTILINE))


def problems(data: dict, spec_text: str | None) -> list[str]:
    found = []
    ids = [t.get("id") for t in data["tickets"]]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        found.append(f"duplicate ticket id {dup}")
    for fid, f in data["features"].items():
        if not str(f.get("branch", "")).startswith("feature/"):
            found.append(f"{fid}: branch must start with feature/")
    for t in data["tickets"]:
        tid = t.get("id", "?")
        if not re.fullmatch(r"[TB]\d+", str(tid)):
            found.append(f"{tid}: id must look like T7 or B2")
        if t.get("feature") not in data["features"]:
            found.append(f"{tid}: unknown feature {t.get('feature')}")
        if t.get("status") not in STATUSES:
            found.append(f"{tid}: status {t.get('status')!r} not in {STATUSES}")
        if t.get("type") not in TYPES:
            found.append(f"{tid}: type {t.get('type')!r} not in {TYPES}")
        if not t.get("acceptance"):
            found.append(f"{tid}: no acceptance criteria")
    if spec_text is not None:
        in_spec = spec_tickets(spec_text)
        in_file = {t["id"]: t["title"] for t in data["tickets"] if str(t.get("id", "")).startswith("T")}
        for tid in sorted(set(in_spec) - set(in_file), key=lambda i: int(i[1:])):
            found.append(f"{tid} is in SPEC.md but not in tickets.yaml")
        for tid in sorted(set(in_file) - set(in_spec), key=lambda i: int(i[1:])):
            found.append(f"{tid} is in tickets.yaml but not in SPEC.md")
        for tid in sorted(set(in_spec) & set(in_file), key=lambda i: int(i[1:])):
            if in_spec[tid].strip() != in_file[tid].strip():
                found.append(
                    f"{tid}: title differs (SPEC.md {in_spec[tid]!r}, tickets.yaml {in_file[tid]!r})"
                )
    return found


def cmd_check(data: dict, args: argparse.Namespace) -> None:
    spec_text = SPEC_FILE.read_text(encoding="utf-8") if SPEC_FILE.exists() else None
    found = problems(data, spec_text)
    if found:
        raise TicketError("tickets.yaml has problems:\n  " + "\n  ".join(found))
    print(f"ok: {len(data['tickets'])} tickets in {len(data['features'])} features")


def spec_features(spec_text: str) -> dict[str, dict]:
    """Feature id -> {branch, title, tickets} from the feature table in the spec.

    The tickets column lists ids and ranges, e.g. "T0, T1" or "T2–T8" (en dash or hyphen).
    """
    features = {}
    pattern = r"^\| (F\d+) \| `([^`]+)` \| ([^|]+?) \| ([^|]+?) \|\s*$"
    for fid, branch, title, ids in re.findall(pattern, spec_text, flags=re.MULTILINE):
        members = []
        for part in ids.split(","):
            bounds = re.findall(r"T(\d+)", part)
            if len(bounds) == 2 and int(bounds[0]) <= int(bounds[1]):
                members += [f"T{n}" for n in range(int(bounds[0]), int(bounds[1]) + 1)]
            elif len(bounds) == 1 and re.fullmatch(r"\s*T\d+\s*", part):
                members.append(f"T{bounds[0]}")
            else:
                raise TicketError(f"{fid}: cannot read ticket list {part.strip()!r} (use T2, T3 or T2–T8)")
        features[fid] = {"branch": branch, "title": title.strip(), "tickets": members}
    return features


def spec_ticket_rows(spec_text: str) -> dict[str, dict]:
    """Ticket id -> {title, acceptance} from the ticket table; criteria are separated by "; "."""
    rows = {}
    for line in spec_text.splitlines():
        if not re.match(r"^\| T\d+ ", line):
            continue
        match = re.fullmatch(r"\| (T\d+) \| ([^|]+?) \| (.+) \|\s*", line)
        if not match:
            raise TicketError(f"cannot read ticket row: {line[:60]!r} (titles may not contain '|')")
        tid, title, acs = match.groups()
        if tid in rows:
            raise TicketError(f"{tid} appears twice in the ticket table")
        rows[tid] = {"title": title.strip(), "acceptance": split_criteria(acs)}
    return rows


def split_criteria(cell: str) -> list[str]:
    """Split a criteria cell on "; ", except inside `code spans`."""
    parts, current, in_code = [], "", False
    i = 0
    while i < len(cell):
        if cell[i] == "`":
            in_code = not in_code
        if not in_code and cell.startswith("; ", i):
            parts.append(current.strip())
            current, i = "", i + 2
            continue
        current += cell[i]
        i += 1
    parts.append(current.strip())
    return [p for p in parts if p]


def import_changes(data: dict, spec_text: str) -> list[str]:
    """Apply the SPEC tables to data in place and describe each change. Never deletes anything."""
    changes = []
    features = spec_features(spec_text)
    rows = spec_ticket_rows(spec_text)
    owner_of = {tid: fid for fid, f in features.items() for tid in f["tickets"]}
    for fid, f in features.items():
        entry = {"branch": f["branch"], "title": f["title"]}
        if fid not in data["features"]:
            changes.append(f"add feature {fid} {f['title']} ({f['branch']})")
            data["features"][fid] = entry
        elif data["features"][fid] != entry:
            changes.append(f"update feature {fid}: {data['features'][fid]} -> {entry}")
            data["features"][fid] = entry
    for tid in sorted(set(owner_of) - set(rows), key=lambda i: int(i[1:])):
        changes.append(f"note: {tid} is listed for {owner_of[tid]} but has no row in the ticket table")
    known = {t["id"]: t for t in data["tickets"]}
    for tid, row in rows.items():
        if tid not in owner_of:
            raise TicketError(f"{tid} is in the ticket table but in no row of the feature table")
        if tid not in known:
            changes.append(
                f"add ticket {tid}: {row['title']} ({owner_of[tid]}, {len(row['acceptance'])} criteria)"
            )
            data["tickets"].append({
                "id": tid, "feature": owner_of[tid], "type": "feature", "title": row["title"],
                "status": "todo", "issue": None, "acceptance": row["acceptance"],
            })  # fmt: skip
            continue
        t = known[tid]
        for key, value in (
            ("title", row["title"]),
            ("acceptance", row["acceptance"]),
            ("feature", owner_of[tid]),
        ):
            if t[key] != value:
                changes.append(f"update {tid} {key}")
                t[key] = value
    for tid in sorted(set(known) - set(rows), key=lambda i: (i[0], int(i[1:]))):
        if tid.startswith("T"):
            changes.append(f"note: {tid} is not in SPEC.md (kept; remove it by hand if it was dropped)")
    data["tickets"].sort(key=lambda t: (t["id"][0] != "T", int(t["id"][1:])))
    return changes


def cmd_import_spec(data: dict, args: argparse.Namespace) -> None:
    changes = import_changes(data, SPEC_FILE.read_text(encoding="utf-8"))
    for change in changes:
        print(("would " if args.dry_run else "") + change)
    if not changes:
        print("tickets.yaml already matches SPEC.md")
    elif not args.dry_run:
        save(data)


def refs(data: dict, target: str, keyword: str = "Closes") -> list[str]:
    targets = tickets_of(data, target) if target in data["features"] else [find(data, target)]
    return [f"{keyword} #{t['issue']}" for t in targets if t.get("issue")]


def cmd_refs(data: dict, args: argparse.Namespace) -> None:
    print("\n".join(refs(data, args.target, args.keyword)))


def cmd_pr_body(data: dict, args: argparse.Namespace) -> None:
    lines = refs(data, args.feature) or ["(tickets not synced to GitHub yet)"]
    print("\n".join([
        "## Tickets", *lines, "", acs_markdown(data, args.feature).replace("# ", "## ", 1), "## Evidence",
        "- [ ] `scripts/test.sh all`: <passed / total>", "- [ ] `scripts/lint.sh all` clean",
        "- [ ] `scripts/tickets.py check` ok", "- [ ] Local stack smoke test, if runtime behaviour changed",
    ]))  # fmt: skip


# --- GitHub ------------------------------------------------------------------------------------------------


class GitHub:
    """Thin wrapper over the gh CLI. In dry-run mode write commands are printed instead of run."""

    def __init__(self, dry_run: bool):
        self.dry_run = dry_run
        override = os.environ.get("TICKETS_GH")
        self.gh = shutil.which(override) if override else shutil.which("gh") or shutil.which(WINDOWS_GH)

    def ready(self) -> bool:
        if not self.gh:
            return False
        return subprocess.run([self.gh, "auth", "status"], capture_output=True).returncode == 0

    def read(self, *args: str) -> str:
        proc = subprocess.run([self.gh, *args], capture_output=True, text=True, encoding="utf-8")
        if proc.returncode != 0:
            raise TicketError(f"gh {' '.join(args)} failed: {proc.stderr.strip()}")
        return proc.stdout

    def write(self, *args: str) -> str:
        if self.dry_run:
            print("would run: gh " + " ".join(_quote(a) for a in args))
            return ""
        return self.read(*args)


def _quote(arg: str) -> str:
    return arg if re.fullmatch(r"[\w@:/.,=+-]+", arg) else json.dumps(arg)


def issue_body(data: dict, ticket: dict) -> str:
    f = feature(data, ticket["feature"])
    checks = "\n".join(f"- [ ] {ac}" for ac in ticket["acceptance"])
    return (
        f"Feature: {ticket['feature']} {f['title']} (`{f['branch']}`)\n"
        f"Spec: `docs/SPEC.md`, section 11\n\n## Acceptance criteria\n{checks}\n"
    )


def issue_labels(data: dict, ticket: dict) -> list[str]:
    kind = "bug" if ticket["type"] == "bug" else "ticket"
    labels = [kind, feature_label(data, ticket["feature"])]
    if ticket["type"] == "chore":
        labels.append("chore")
    return labels


def project_status_option(fields: dict, status: str) -> tuple[str, str] | None:
    """(field id, option id) of the Project Status option for a local status; None if the board lacks it."""
    for field in fields.get("fields", []):
        if field.get("name") == "Status":
            options = {o["name"]: o["id"] for o in field.get("options", [])}
            for name in PROJECT_STATUS[status]:
                if name in options:
                    return field["id"], options[name]
    return None


def cmd_sync(data: dict, args: argparse.Namespace) -> None:
    gh = GitHub(args.dry_run)
    if not gh.ready():
        if not args.dry_run:
            raise TicketError(
                "gh is not installed or not authenticated; run `gh auth login` or use --dry-run"
            )
        print("gh not available: showing the commands a real sync would start with")
        gh.gh = gh.gh or "gh"
        _sync_offline_preview(data, gh)
        return

    cfg = data["github"]
    owner = cfg.get("owner") or "@me"
    repo = cfg.get("repo") or json.loads(gh.read("repo", "view", "--json", "nameWithOwner"))["nameWithOwner"]

    wanted = {"ticket", "bug", "chore", *(feature_label(data, fid) for fid in data["features"])}
    # Existing labels (such as GitHub's default "bug") are left exactly as the repository has them.
    present = {
        lb["name"]
        for lb in json.loads(gh.read("label", "list", "--repo", repo, "--json", "name", "--limit", "200"))
    }
    for label in sorted(wanted - present):
        color = LABEL_COLORS.get(label, LABEL_COLORS["feature"])
        gh.write("label", "create", label, "--repo", repo, "--color", color)

    number = cfg.get("project_number")
    if not number:
        out = gh.write(
            "project",
            "create",
            "--owner",
            owner,
            "--title",
            cfg.get("project_title", repo),
            "--format",
            "json",
        )
        if args.dry_run:
            print("stopping the dry run here: later steps need the new project's number")
            return
        number = json.loads(out)["number"]
        cfg["project_number"] = number
        save(data)  # before linking, so a failed link never leads to a second project on the next run
    if not cfg.get("project_linked"):
        # `project link` wants the owner's login, not @me, and the bare repository name.
        repo_owner, repo_name = repo.split("/", 1)
        gh.write("project", "link", str(number), "--owner", repo_owner, "--repo", repo_name)
        if not args.dry_run:
            cfg["project_linked"] = True
            save(data)
    project_id = json.loads(gh.read("project", "view", str(number), "--owner", owner, "--format", "json"))[
        "id"
    ]
    fields = json.loads(gh.read("project", "field-list", str(number), "--owner", owner, "--format", "json"))

    existing = json.loads(
        gh.read(
            "issue",
            "list",
            "--repo",
            repo,
            "--state",
            "all",
            "--limit",
            "500",
            "--json",
            "number,title,state,body",
        )
    )
    by_title = {i["title"]: i for i in existing}
    by_number = {i["number"]: i for i in existing}

    for t in data["tickets"]:
        title = issue_title(t)
        if not t.get("issue") and title in by_title:
            t["issue"] = by_title[title]["number"]
        if not t.get("issue"):
            label_args = [a for label in issue_labels(data, t) for a in ("--label", label)]
            body = issue_body(data, t)
            url = gh.write(
                "issue", "create", "--repo", repo, "--title", title, "--body", body, *label_args
            ).strip()
            if args.dry_run:
                continue
            t["issue"] = int(url.rstrip("/").rsplit("/", 1)[-1])
            by_number[t["issue"]] = {"number": t["issue"], "title": title, "state": "OPEN"}
            save(data)
        else:
            if by_number.get(t["issue"], {}).get("title") not in (None, title):
                gh.write("issue", "edit", str(t["issue"]), "--repo", repo, "--title", title)
            current = by_number.get(t["issue"], {}).get("body")
            wanted_body = issue_body(data, t)
            if current is not None and _unticked(current) != _unticked(wanted_body):
                new_body = _keep_ticks(current, wanted_body)
                gh.write("issue", "edit", str(t["issue"]), "--repo", repo, "--body", new_body)
        issue_url = f"https://github.com/{repo}/issues/{t['issue']}"
        if not t.get("project_item"):
            out = gh.write(
                "project", "item-add", str(number), "--owner", owner, "--url", issue_url, "--format", "json"
            )
            if not args.dry_run:
                t["project_item"] = json.loads(out)["id"]
                save(data)
        option = project_status_option(fields, t["status"])
        if option and t.get("project_item"):
            field_id, option_id = option
            gh.write(
                "project", "item-edit", "--id", t["project_item"], "--project-id", project_id,
                "--field-id", field_id, "--single-select-option-id", option_id,
            )  # fmt: skip
        elif not option:
            print(f"warning: the Project has no Status option for {t['status']!r}; {t['id']} left as is")
        state = by_number.get(t["issue"], {}).get("state", "OPEN")
        if t["status"] == "done" and state == "OPEN":
            gh.write("issue", "close", str(t["issue"]), "--repo", repo, "--reason", "completed")
        elif t["status"] != "done" and state == "CLOSED":
            gh.write("issue", "reopen", str(t["issue"]), "--repo", repo)
    print(f"synced {len(data['tickets'])} tickets with {repo}, project {number}")


def _unticked(body: str) -> str:
    # GitHub may return bodies edited in the web UI with CRLF line endings.
    return body.replace("\r\n", "\n").replace("- [x] ", "- [ ] ").replace("- [X] ", "- [ ] ").strip()


def _keep_ticks(current: str, new: str) -> str:
    """New body, with boxes ticked on GitHub kept ticked when their criterion text is unchanged."""
    ticked = Counter(line[6:] for line in current.splitlines() if line.lower().startswith("- [x] "))
    lines = []
    for line in new.splitlines():
        if line.startswith("- [ ] ") and ticked[line[6:]] > 0:
            ticked[line[6:]] -= 1  # each tick is used once, so duplicate criteria keep their own state
            line = f"- [x] {line[6:]}"
        lines.append(line)
    return "\n".join(lines) + "\n"


def _sync_offline_preview(data: dict, gh: GitHub) -> None:
    for t in data["tickets"]:
        if not t.get("issue"):
            label_args = [a for label in issue_labels(data, t) for a in ("--label", label)]
            gh.write(
                "issue", "create", "--title", issue_title(t), "--body", "<acceptance criteria>", *label_args
            )


# --- entry point -------------------------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Ticket tracking for this repository")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("list")
    s.add_argument("--feature")
    s.add_argument("--status", choices=STATUSES)
    sub.add_parser("show").add_argument("id")
    sub.add_parser("acs").add_argument("feature")
    sub.add_parser("branch").add_argument("feature")
    sub.add_parser("next").add_argument("feature")
    sub.add_parser("title").add_argument("feature")
    s = sub.add_parser("set")
    s.add_argument("id", nargs="?")
    s.add_argument("status")
    s.add_argument("--feature")
    s = sub.add_parser("add")
    s.add_argument("--feature", required=True)
    s.add_argument("--title", required=True)
    s.add_argument("--type", default="feature")
    s.add_argument("--ac", action="append")
    sub.add_parser("check")
    sub.add_parser("import-spec").add_argument("--dry-run", action="store_true")
    sub.add_parser("pr-body").add_argument("feature")
    s = sub.add_parser("refs")
    s.add_argument("target")
    s.add_argument("--keyword", default="Closes", choices=["Closes", "Fixes", "Refs"])
    sub.add_parser("sync").add_argument("--dry-run", action="store_true")
    return p


COMMANDS = {
    "list": cmd_list, "show": cmd_show, "acs": cmd_acs, "branch": cmd_branch, "next": cmd_next,
    "title": cmd_title,
    "set": cmd_set, "add": cmd_add, "check": cmd_check, "sync": cmd_sync,
    "import-spec": cmd_import_spec, "pr-body": cmd_pr_body, "refs": cmd_refs,
}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        COMMANDS[args.command](load(), args)
    except TicketError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
