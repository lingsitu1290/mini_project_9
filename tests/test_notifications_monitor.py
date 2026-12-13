"""Notification Manager (rules, cooldown, rate limit, dry-run channels) and Issue Monitor (polling)."""
import json
from datetime import datetime, timedelta

from conftest import T0

from triage_copilot.db import AlertRule
from triage_copilot.monitor import IssueMonitor
from triage_copilot.notifications import NotificationManager


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def issue(key="SPARK-9", priority="Critical", summary="Executor OOM", project="SPARK"):
    return {"key": key, "priority": priority, "summary": summary, "description": "", "project_key": project}


def test_rule_conditions_all_must_match():
    r = AlertRule(name="r", priority_threshold="Critical", issue_categories=["memory"], projects=["SPARK"],
                  summary_pattern="(?i)oom", channels=["slack"], recipients=["#x"])
    assert NotificationManager.matches(r, issue(), "memory")
    assert not NotificationManager.matches(r, issue(priority="Major"), "memory")
    assert not NotificationManager.matches(r, issue(), "networking")
    assert not NotificationManager.matches(r, issue(project="KAFKA"), "memory")
    assert not NotificationManager.matches(r, issue(summary="slow"), "memory")


def test_dry_run_payloads_for_each_channel(db, settings):
    nm = NotificationManager(db, settings, clock=Clock(T0))
    with db.session() as s:
        s.add(AlertRule(name="all", channels=["slack", "email", "pagerduty"], recipients=["#c", "a@b.c", "svc"],
                        cooldown_minutes=5, max_alerts_per_hour=10))
    out = nm.alert(issue(), "memory")
    assert [n.status for n in out] == ["dry_run"] * 3
    pd = json.loads((settings.outbox_dir / "pagerduty.jsonl").read_text().splitlines()[0])
    assert pd["event_action"] == "trigger" and pd["payload"]["summary"]
    slack = json.loads((settings.outbox_dir / "slack.jsonl").read_text().splitlines()[0])
    assert slack["blocks"][0]["type"] == "header"


def test_cooldown_and_hourly_limit(db, settings):
    clock = Clock(T0)
    nm = NotificationManager(db, settings, clock=clock)
    with db.session() as s:
        s.add(AlertRule(name="r", channels=["slack"], recipients=["#c"], cooldown_minutes=5, max_alerts_per_hour=3))
    assert nm.alert(issue("A-1"), None)[0].status == "dry_run"
    clock.t += timedelta(minutes=1)
    assert nm.alert(issue("A-2"), None)[0].status == "suppressed"          # cooldown
    for i in range(3, 6):
        clock.t += timedelta(minutes=6)
        nm.alert(issue(f"A-{i}"), None)
    statuses = [n.status for n in nm.history() if n.issue_key == "A-5"]
    assert statuses == ["suppressed"]                                      # 3 per hour reached


def test_default_rules_installed_once(db, settings):
    nm = NotificationManager(db, settings)
    nm.ensure_default_rules()
    nm.ensure_default_rules()
    assert len(nm.rules()) == 4


def test_monitor_detects_every_issue_once(db):
    m = IssueMonitor(db, ["SPARK", "KAFKA", "HDFS", "HADOOP"])
    m.reset(T0 - timedelta(days=1))
    seen = []
    for day in range(0, 40, 7):
        for r in m.poll(T0 + timedelta(days=day)):
            seen += [i["key"] for i in r.new_issues]
    assert sorted(seen) == sorted(set(seen)) and len(seen) == 8


def test_monitor_window_counts_match_sql(db):
    m = IssueMonitor(db, ["SPARK"])
    m.reset(T0 + timedelta(days=1))
    res = m.poll(T0 + timedelta(days=31))[0]
    assert len(res.new_issues) == m.expected("SPARK", T0 + timedelta(days=1), T0 + timedelta(days=31))
    assert [i["key"] for i in res.bugs] == ["SPARK-3", "SPARK-2"]
