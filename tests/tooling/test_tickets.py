"""Tests for scripts/tickets.py: file validation, status changes and the GitHub sync (gh is faked)."""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("tickets", ROOT / "scripts" / "tickets.py")
tickets = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tickets)

SPEC = """## 11. Tickets
| # | Ticket | Acceptance criteria |
|---|--------|---------------------|
| T0 | Workflow tooling | tooling works |
| T1 | Python scaffold | pytest runs |
"""


def base_data():
    return {
        "github": {"owner": "@me", "repo": "me/qc", "project_title": "QC", "project_number": None},
        "features": {"F1": {"branch": "feature/foundation", "title": "Foundation"}},
        "tickets": [
            {"id": "T0", "feature": "F1", "type": "chore", "title": "Workflow tooling", "status": "done",
             "issue": None, "acceptance": ["tooling works"]},
            {"id": "T1", "feature": "F1", "type": "feature", "title": "Python scaffold",
             "status": "in-review", "issue": None, "acceptance": ["pytest runs"]},
        ],
    }  # fmt: skip


@pytest.fixture
def files(tmp_path, monkeypatch):
    path = tmp_path / "tickets.yaml"
    spec = tmp_path / "SPEC.md"
    tickets.save(base_data(), path)
    spec.write_text(SPEC, encoding="utf-8")
    monkeypatch.setattr(tickets, "TICKETS_FILE", path)
    monkeypatch.setattr(tickets, "SPEC_FILE", spec)
    return path, spec


def run(*argv):
    return tickets.main(list(argv))


def test_check_passes_when_file_matches_spec(files, capsys):
    assert run("check") == 0
    assert "ok: 2 tickets" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d["tickets"][1].update(title="Scaffold"), "T1: title differs"),
        (lambda d: d["tickets"].pop(), "T1 is in SPEC.md but not in tickets.yaml"),
        (lambda d: d["tickets"][1].update(id="T0"), "duplicate ticket id T0"),
        (lambda d: d["tickets"][0].update(status="doing"), "status 'doing'"),
        (lambda d: d["tickets"][0].update(feature="F9"), "unknown feature F9"),
        (lambda d: d["tickets"][0].update(acceptance=[]), "no acceptance criteria"),
    ],
)
def test_check_reports_drift_and_invalid_entries(files, capsys, mutate, message):
    path, _ = files
    data = tickets.load(path)
    mutate(data)
    tickets.save(data, path)
    assert run("check") == 1
    assert message in capsys.readouterr().err


def test_set_changes_one_ticket_or_a_whole_feature(files):
    path, _ = files
    assert run("set", "T1", "done") == 0
    assert tickets.load(path)["tickets"][1]["status"] == "done"
    assert run("set", "todo", "--feature", "F1") == 0
    assert {t["status"] for t in tickets.load(path)["tickets"]} == {"todo"}


def test_set_rejects_unknown_status(files, capsys):
    assert run("set", "T1", "finished") == 1
    assert "status must be one of" in capsys.readouterr().err


def test_add_numbers_bugs_and_tickets_separately(files):
    path, _ = files
    assert run("add", "--feature", "F1", "--type", "bug", "--title", "Crash", "--ac", "no crash") == 0
    assert run("add", "--feature", "F1", "--title", "More", "--ac", "works") == 0
    ids = [t["id"] for t in tickets.load(path)["tickets"]]
    assert ids[-2:] == ["B1", "T2"]


def test_next_skips_done_tickets(files, capsys):
    assert run("next", "F1") == 0
    assert capsys.readouterr().out.strip() == "T1"


class FakeGh:
    """Records gh calls and answers them like a repository with one pre-existing issue titled 'T1: ...'."""

    def __init__(self, with_review_option=False):
        self.calls = []
        self.next_issue = 10
        options = [{"id": "o-todo", "name": "Todo"}, {"id": "o-prog", "name": "In Progress"}]
        if with_review_option:
            options.append({"id": "o-rev", "name": "In Review"})
        options.append({"id": "o-done", "name": "Done"})
        self.fields = {"fields": [{"id": "f-status", "name": "Status", "options": options}]}
        self.issues = [{"number": 3, "title": "T1: Python scaffold", "state": "CLOSED"}]

    def __call__(self, cmd, **kwargs):
        args = cmd[1:]
        self.calls.append(args)
        out = ""
        if args[:2] == ["project", "create"]:
            out = json.dumps({"number": 7})
        elif args[:2] == ["project", "view"]:
            out = json.dumps({"id": "PVT_1"})
        elif args[:2] == ["project", "field-list"]:
            out = json.dumps(self.fields)
        elif args[:2] == ["label", "list"]:
            out = json.dumps([{"name": "bug"}])
        elif args[:2] == ["issue", "list"]:
            out = json.dumps(self.issues)
        elif args[:2] == ["issue", "create"]:
            title = args[args.index("--title") + 1]
            self.issues.append({"number": self.next_issue, "title": title, "state": "OPEN"})
            out = f"https://github.com/me/qc/issues/{self.next_issue}\n"
            self.next_issue += 1
        elif args[:2] == ["project", "item-add"]:
            out = json.dumps({"id": f"item-{len(self.calls)}"})
        return subprocess.CompletedProcess(cmd, 0, out, "")

    def made(self, *prefix):
        return [c for c in self.calls if c[: len(prefix)] == list(prefix)]


@pytest.fixture
def fake_gh(monkeypatch):
    fake = FakeGh()
    monkeypatch.setattr(tickets.shutil, "which", lambda name: "gh")
    monkeypatch.setattr(tickets.subprocess, "run", fake)
    return fake


def test_sync_creates_missing_issues_and_adopts_existing_ones(files, fake_gh):
    path, _ = files
    assert run("sync") == 0
    data = tickets.load(path)

    created = fake_gh.made("issue", "create")
    assert len(created) == 1, "T1 already exists on GitHub and must not be duplicated"
    t0 = created[0]
    assert t0[t0.index("--title") + 1] == "T0: Workflow tooling"
    assert {"chore", "ticket", "feature:foundation"} <= set(t0)
    assert "- [ ] tooling works" in t0[t0.index("--body") + 1]

    assert [t["issue"] for t in data["tickets"]] == [10, 3]
    assert all(t["project_item"] for t in data["tickets"])
    assert data["github"]["project_number"] == 7
    assert fake_gh.made("project", "link", "7", "--owner", "me", "--repo", "qc")
    assert data["github"]["project_linked"] is True


def test_sync_creates_only_missing_labels(files, fake_gh):
    run("sync")
    created = {c[2] for c in fake_gh.made("label", "create")}
    assert created == {"ticket", "chore", "feature:foundation"}, (
        "the existing 'bug' label must not be touched"
    )
    assert not [c for c in fake_gh.made("label", "create") if "--force" in c]


def test_sync_mirrors_status_and_issue_state(files, fake_gh):
    run("sync")
    edits = {
        c[c.index("--id") + 1]: c[c.index("--single-select-option-id") + 1]
        for c in fake_gh.made("project", "item-edit")
    }
    assert sorted(edits.values()) == ["o-done", "o-prog"], (
        "in-review falls back to In Progress when the board lacks it"
    )
    assert fake_gh.made("issue", "close", "10")
    assert fake_gh.made("issue", "reopen", "3"), "a closed issue whose ticket is not done is reopened"


def test_sync_is_idempotent(files, fake_gh):
    run("sync")
    fake_gh.calls.clear()
    run("sync")
    assert not fake_gh.made("issue", "create")
    assert not fake_gh.made("project", "create")
    assert not fake_gh.made("project", "item-add")
    assert not fake_gh.made("project", "link")


def test_sync_retries_a_failed_link_without_creating_another_project(files, fake_gh):
    path, _ = files
    data = tickets.load(path)
    data["github"]["project_number"] = 7  # created earlier, link never succeeded
    tickets.save(data, path)
    run("sync")
    assert not fake_gh.made("project", "create")
    assert fake_gh.made("project", "link", "7")


def test_sync_uses_in_review_option_when_present(files, monkeypatch):
    fake = FakeGh(with_review_option=True)
    monkeypatch.setattr(tickets.shutil, "which", lambda name: "gh")
    monkeypatch.setattr(tickets.subprocess, "run", fake)
    run("sync")
    options = {c[c.index("--single-select-option-id") + 1] for c in fake.made("project", "item-edit")}
    assert "o-rev" in options


def test_dry_run_writes_nothing(files, fake_gh, capsys):
    path, _ = files
    before = path.read_text(encoding="utf-8")
    assert run("sync", "--dry-run") == 0
    assert path.read_text(encoding="utf-8") == before
    writes = {"create", "close", "reopen", "item-add", "item-edit", "link"}
    assert not [c for c in fake_gh.calls if writes & set(c[:2])]
    assert "would run: gh project create" in capsys.readouterr().out


def test_sync_without_gh_fails_clearly(files, monkeypatch, capsys):
    monkeypatch.setattr(tickets.shutil, "which", lambda name: None)
    assert run("sync") == 1
    assert "gh is not installed or not authenticated" in capsys.readouterr().err


def test_repository_tickets_file_is_consistent_with_spec():
    data = yaml.safe_load((ROOT / "docs" / "tickets.yaml").read_text(encoding="utf-8"))
    data.setdefault("github", {})
    assert tickets.problems(data, (ROOT / "docs" / "SPEC.md").read_text(encoding="utf-8")) == []
