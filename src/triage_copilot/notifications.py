"""Notification Manager: alert rules, rate limiting, multi-channel delivery.

Channels build the real payloads (Slack incoming-webhook JSON, an RFC 5322
email, a PagerDuty Events API v2 event). They only *send* when configured
(TC_SLACK_WEBHOOK_URL / TC_SMTP_HOST / TC_PAGERDUTY_ROUTING_KEY); otherwise the
payload is written to data/outbox/<channel>.jsonl and the notification is
recorded with status "dry_run". Nothing is sent on anyone's behalf by default.

Rule conditions (all must match): priority_threshold, issue_categories,
projects, summary_pattern, description_pattern. Rate limiting per rule:
cooldown_minutes between alerts and max_alerts_per_hour; suppressed alerts are
recorded too (status "suppressed"), so the history shows what was held back.
"""
from __future__ import annotations

import json
import re
import smtplib
import time
from datetime import datetime, timedelta
from email.message import EmailMessage
from pathlib import Path

from sqlalchemy import func, select

from .db import AlertRule, Database, Notification
from .models import PRIORITY_ORDER

DEFAULT_RULES = [
    {"name": "critical-bugs", "priority_threshold": "Critical", "issue_categories": [], "projects": [],
     "channels": ["slack", "pagerduty"], "recipients": ["#infra-oncall"], "alert_priority": "high"},
    {"name": "memory-and-concurrency", "priority_threshold": "Major", "issue_categories": ["memory", "concurrency"],
     "projects": [], "channels": ["slack", "email"], "recipients": ["#runtime-team", "runtime-team@example.org"]},
    {"name": "security", "priority_threshold": None, "issue_categories": ["security"], "projects": [],
     "channels": ["email", "slack"], "recipients": ["security@example.org", "#security"], "alert_priority": "high"},
    {"name": "data-corruption", "priority_threshold": None, "issue_categories": [], "projects": [],
     "summary_pattern": r"(?i)corrupt|data loss|lost data", "channels": ["pagerduty", "slack"],
     "recipients": ["#storage-oncall"], "alert_priority": "high"},
]


class Channel:
    name = "base"

    def __init__(self, outbox: Path):
        self.outbox = outbox

    def configured(self) -> bool:
        return False

    def build(self, subject: str, body: str, recipient: str, meta: dict) -> dict:
        raise NotImplementedError

    def send(self, payload: dict) -> None:
        raise NotImplementedError

    def deliver(self, subject: str, body: str, recipient: str, meta: dict) -> tuple[str, dict, str | None]:
        payload = self.build(subject, body, recipient, meta)
        if not self.configured():
            self.outbox.mkdir(parents=True, exist_ok=True)
            with (self.outbox / f"{self.name}.jsonl").open("a") as f:
                f.write(json.dumps({"ts": datetime.utcnow().isoformat(), **payload}, default=str) + "\n")
            return "dry_run", payload, None
        try:
            self.send(payload)
            return "sent", payload, None
        except Exception as exc:          # a broken channel must not break triage
            return "failed", payload, f"{type(exc).__name__}: {exc}"


class SlackChannel(Channel):
    name = "slack"

    def __init__(self, outbox: Path, webhook_url: str = ""):
        super().__init__(outbox)
        self.url = webhook_url

    def configured(self) -> bool:
        return bool(self.url)

    def build(self, subject, body, recipient, meta):
        return {"channel": recipient, "text": subject,
                "blocks": [{"type": "header", "text": {"type": "plain_text", "text": subject[:150]}},
                           {"type": "section", "text": {"type": "mrkdwn", "text": body[:2900]}}]}

    def send(self, payload):
        import httpx
        httpx.post(self.url, json=payload, timeout=10).raise_for_status()


class EmailChannel(Channel):
    name = "email"

    def __init__(self, outbox: Path, host: str = "", port: int = 587, sender: str = "triage-copilot@localhost"):
        super().__init__(outbox)
        self.host, self.port, self.sender = host, port, sender

    def configured(self) -> bool:
        return bool(self.host)

    def build(self, subject, body, recipient, meta):
        return {"from": self.sender, "to": recipient, "subject": subject, "body": body}

    def send(self, payload):
        msg = EmailMessage()
        msg["From"], msg["To"], msg["Subject"] = payload["from"], payload["to"], payload["subject"]
        msg.set_content(payload["body"])
        with smtplib.SMTP(self.host, self.port, timeout=10) as s:
            s.starttls()
            s.send_message(msg)


class PagerDutyChannel(Channel):
    name = "pagerduty"
    URL = "https://events.pagerduty.com/v2/enqueue"

    def __init__(self, outbox: Path, routing_key: str = ""):
        super().__init__(outbox)
        self.key = routing_key

    def configured(self) -> bool:
        return bool(self.key)

    def build(self, subject, body, recipient, meta):
        sev = {"high": "critical", "normal": "warning"}.get(meta.get("alert_priority", "normal"), "info")
        return {"routing_key": self.key or "<unset>", "event_action": "trigger",
                "dedup_key": meta.get("dedup_key"),
                "payload": {"summary": subject[:1024], "source": meta.get("project", "apache-jira"),
                            "severity": sev, "custom_details": {"body": body[:3000], **meta}}}

    def send(self, payload):
        import httpx
        httpx.post(self.URL, json=payload, timeout=10).raise_for_status()


class NotificationManager:
    def __init__(self, db: Database, settings, clock=datetime.utcnow):
        self.db, self.clock = db, clock
        out = Path(settings.outbox_dir)
        self.channels: dict[str, Channel] = {
            "slack": SlackChannel(out, settings.slack_webhook_url),
            "email": EmailChannel(out, settings.smtp_host, settings.smtp_port, settings.smtp_from),
            "pagerduty": PagerDutyChannel(out, settings.pagerduty_routing_key)}
        self.default_cooldown = settings.cooldown_minutes
        self.default_max = settings.max_alerts_per_hour

    # ------------------------------------------------------------------ rules
    def ensure_default_rules(self) -> None:
        with self.db.session() as s:
            have = {r.name for r in s.scalars(select(AlertRule))}
            for r in DEFAULT_RULES:
                if r["name"] not in have:
                    s.add(AlertRule(cooldown_minutes=self.default_cooldown, max_alerts_per_hour=self.default_max, **r))

    def rules(self) -> list[AlertRule]:
        with self.db.session() as s:
            return list(s.scalars(select(AlertRule).where(AlertRule.is_active)))

    @staticmethod
    def matches(rule: AlertRule, issue: dict, category: str | None) -> bool:
        if rule.priority_threshold and PRIORITY_ORDER.get(issue.get("priority") or "", 0) < \
                PRIORITY_ORDER.get(rule.priority_threshold, 0):
            return False
        if rule.issue_categories and category not in rule.issue_categories:
            return False
        if rule.projects and issue.get("project_key") not in rule.projects:
            return False
        if rule.summary_pattern and not re.search(rule.summary_pattern, issue.get("summary") or ""):
            return False
        if rule.description_pattern and not re.search(rule.description_pattern, issue.get("description") or ""):
            return False
        return True

    def _limited(self, s, rule: AlertRule) -> str | None:
        now = self.clock()
        last = s.scalar(select(func.max(Notification.created_at)).where(
            Notification.rule_id == rule.id, Notification.status.in_(["sent", "dry_run"])))
        if last and now - last < timedelta(minutes=rule.cooldown_minutes):
            return f"cooldown ({rule.cooldown_minutes:g} min) since {last:%H:%M:%S}"
        n = s.scalar(select(func.count(func.distinct(Notification.issue_key))).where(
            Notification.rule_id == rule.id, Notification.status.in_(["sent", "dry_run"]),
            Notification.created_at >= now - timedelta(hours=1))) or 0
        if n >= rule.max_alerts_per_hour:
            return f"rate limit ({rule.max_alerts_per_hour}/h)"
        return None

    # ------------------------------------------------------------------ dispatch
    def alert(self, issue: dict, category: str | None = None, root_cause: str | None = None,
              detected_at: datetime | None = None) -> list[Notification]:
        """Evaluate every rule for a newly detected issue and deliver matching alerts."""
        out = []
        for rule in self.rules():
            if not self.matches(rule, issue, category):
                continue
            subject = f"[{issue['project_key']}] {issue.get('priority')} {category or ''} bug: {issue['key']}"
            body = (f"*{issue['key']}*: {issue['summary']}\nPriority: {issue.get('priority')} | Category: {category}\n"
                    f"Rule: {rule.name}\n" + (f"Initial root cause: {root_cause}\n" if root_cause else ""))
            out += self._deliver(rule, subject, body, issue_key=issue["key"], event_at=detected_at,
                                 meta={"project": issue["project_key"], "alert_priority": rule.alert_priority,
                                       "dedup_key": f"{rule.name}:{issue['key']}"})
        return out

    def approval_request(self, action) -> list[Notification]:
        """Approval-needed notification for a MEDIUM/HIGH triage action (never rate limited away)."""
        subject = f"Approval needed: {action.impact_level} {action.action_type} on {', '.join(action.target_issue_keys[:5])}"
        body = (f"Action #{action.id}: {action.description}\nImpact: {action.impact_level} "
                f"({'; '.join(action.impact_reasons)})\nPreview: {json.dumps(action.preview_json, default=str)[:1500]}\n"
                f"Approve: `triage approve {action.id} --as <you>`")
        rule = AlertRule(id=None, name="approvals", channels=["slack", "email"],
                         recipients=["#triage-approvals", "triage-leads@example.org"], cooldown_minutes=0,
                         max_alerts_per_hour=10_000, alert_priority="normal")
        return self._deliver(rule, subject, body, issue_key=action.target_issue_keys[0], action_id=action.id,
                             meta={"project": action.target_project, "dedup_key": f"action:{action.id}"},
                             rate_limit=False)

    def _deliver(self, rule: AlertRule, subject: str, body: str, issue_key: str | None, meta: dict,
                 event_at: datetime | None = None, action_id: int | None = None,
                 rate_limit: bool = True) -> list[Notification]:
        out = []
        with self.db.session() as s:
            why = self._limited(s, rule) if (rate_limit and rule.id) else None
            for ch_name, recipient in zip(rule.channels, rule.recipients + [None] * len(rule.channels)):
                t0 = time.perf_counter()
                if why:
                    status, payload, err = "suppressed", {}, why
                else:
                    status, payload, err = self.channels[ch_name].deliver(subject, body, recipient or "", meta)
                n = Notification(rule_id=rule.id, channel=ch_name, recipient=recipient, subject=subject, body=body,
                                 payload_json=payload, issue_key=issue_key, action_id=action_id, status=status,
                                 reason=err, event_at=event_at, created_at=self.clock(),
                                 latency_ms=round((time.perf_counter() - t0) * 1000, 2))
                s.add(n)
                out.append(n)
        return out

    def history(self, limit: int = 200) -> list[Notification]:
        with self.db.session() as s:
            return list(s.scalars(select(Notification).order_by(Notification.id.desc()).limit(limit)))
