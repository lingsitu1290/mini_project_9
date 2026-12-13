"""SQLAlchemy ORM schema (14 tables) and session helpers.

The schema is created and upgraded only through Alembic (`alembic upgrade head`);
`init_db()` runs the migrations programmatically so scripts and tests share them.
Indexes cover the columns the spec says are queried most: project_key,
created_at, status (pitfall #1), plus issue_key on every child table.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from sqlalchemy import (JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text, create_engine,
                        event)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from .config import ROOT, get_settings


class Base(DeclarativeBase):
    pass


# --------------------------------------------------------------------------- JIRA data (ingested)
class JiraIssue(Base):
    __tablename__ = "jira_issue"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)          # JIRA's own numeric id
    key: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    summary: Mapped[str] = mapped_column(Text, default="")
    description: Mapped[str | None] = mapped_column(Text)
    issuetype: Mapped[str] = mapped_column(String(32), index=True)
    priority: Mapped[str | None] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(32), index=True)
    status_category: Mapped[str | None] = mapped_column(String(16))
    resolution: Mapped[str | None] = mapped_column(String(32))
    project_key: Mapped[str] = mapped_column(String(16), index=True)
    project_name: Mapped[str] = mapped_column(String(64))
    reporter: Mapped[str | None] = mapped_column(String(32))
    assignee: Mapped[str | None] = mapped_column(String(32))
    labels: Mapped[list] = mapped_column(JSON, default=list)
    components: Mapped[list] = mapped_column(JSON, default=list)        # rebuilt from changelog
    created_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime)
    votes: Mapped[int] = mapped_column(Integer, default=0)
    watches: Mapped[int] = mapped_column(Integer, default=0)
    classification: Mapped[str | None] = mapped_column(String(32), index=True)
    classification_confidence: Mapped[float | None] = mapped_column(Float)
    classification_method: Mapped[str | None] = mapped_column(String(16))
    signature_hash: Mapped[str | None] = mapped_column(String(16), index=True)

    __table_args__ = (Index("ix_issue_project_created", "project_key", "created_at"),)


class IssueComment(Base):
    __tablename__ = "issue_comment"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    issue_key: Mapped[str] = mapped_column(String(32), index=True)
    author: Mapped[str | None] = mapped_column(String(32))
    body: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime)
    contains_error: Mapped[bool] = mapped_column(Boolean, default=False)
    contains_stacktrace: Mapped[bool] = mapped_column(Boolean, default=False)
    contains_fix: Mapped[bool] = mapped_column(Boolean, default=False)
    contains_root_cause: Mapped[bool] = mapped_column(Boolean, default=False)


class StatusTransition(Base):
    __tablename__ = "status_transition"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    issue_key: Mapped[str] = mapped_column(String(32), index=True)
    author: Mapped[str | None] = mapped_column(String(32))
    field: Mapped[str] = mapped_column(String(32), index=True)
    from_value: Mapped[str | None] = mapped_column(Text)
    to_value: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, index=True)


class IssueLink(Base):
    __tablename__ = "issue_link"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    jira_link_id: Mapped[int | None] = mapped_column(Integer)
    source_key: Mapped[str] = mapped_column(String(32), index=True)
    target_key: Mapped[str] = mapped_column(String(32), index=True)
    link_type: Mapped[str] = mapped_column(String(32), index=True)       # Duplicate, Blocker, Reference, ...
    direction: Mapped[str] = mapped_column(String(8))                    # inward | outward
    relation: Mapped[str | None] = mapped_column(String(64))             # e.g. "is duplicated by"
    target_status: Mapped[str | None] = mapped_column(String(32))
    target_priority: Mapped[str | None] = mapped_column(String(16))
    target_issuetype: Mapped[str | None] = mapped_column(String(32))


# --------------------------------------------------------------------------- triage state (produced)
class Incident(Base):
    __tablename__ = "incident"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    external_id: Mapped[str] = mapped_column(String(16), unique=True)    # INC-001
    title: Mapped[str] = mapped_column(Text)
    description: Mapped[str | None] = mapped_column(Text)
    severity: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(16), default="open", index=True)
    source_project: Mapped[str] = mapped_column(String(16), index=True)
    detected_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime)
    root_cause: Mapped[str | None] = mapped_column(Text)
    root_cause_json: Mapped[dict | None] = mapped_column(JSON)
    classification: Mapped[str | None] = mapped_column(String(32))
    error_signature: Mapped[str | None] = mapped_column(String(16))
    is_recurring: Mapped[bool] = mapped_column(Boolean, default=False)
    jira_issue_key: Mapped[str] = mapped_column(String(32), index=True)
    resolutions: Mapped[list["Resolution"]] = relationship(back_populates="incident")


class Resolution(Base):
    __tablename__ = "resolution"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    external_id: Mapped[str] = mapped_column(String(16), unique=True)    # RES-001
    incident_id: Mapped[int] = mapped_column(ForeignKey("incident.id"), index=True)
    title: Mapped[str] = mapped_column(Text)
    description: Mapped[str | None] = mapped_column(Text)
    steps_json: Mapped[list] = mapped_column(JSON, default=list)
    priority: Mapped[str | None] = mapped_column(String(16))
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    based_on_issues: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    incident: Mapped[Incident] = relationship(back_populates="resolutions")
    actions: Mapped[list["ResolutionAction"]] = relationship(back_populates="resolution")


class ResolutionAction(Base):
    __tablename__ = "resolution_action"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    resolution_id: Mapped[int | None] = mapped_column(ForeignKey("resolution.id"), index=True)
    action_type: Mapped[str] = mapped_column(String(32), index=True)
    description: Mapped[str] = mapped_column(Text)
    target_project: Mapped[str] = mapped_column(String(16))
    target_issue_keys: Mapped[list] = mapped_column(JSON, default=list)
    params_json: Mapped[dict] = mapped_column(JSON, default=dict)
    impact_level: Mapped[str] = mapped_column(String(8), index=True)
    impact_reasons: Mapped[list] = mapped_column(JSON, default=list)
    status: Mapped[str] = mapped_column(String(16), default="pending", index=True)
    preview_json: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    created_by: Mapped[str] = mapped_column(String(64), default="triage-copilot")
    approved_at: Mapped[datetime | None] = mapped_column(DateTime)
    approved_by: Mapped[str | None] = mapped_column(String(64))
    executed_at: Mapped[datetime | None] = mapped_column(DateTime)
    execution_result: Mapped[dict | None] = mapped_column(JSON)
    error_message: Mapped[str | None] = mapped_column(Text)
    revert_json: Mapped[dict | None] = mapped_column(JSON)
    resolution: Mapped[Resolution | None] = relationship(back_populates="actions")


class ErrorSignature(Base):
    __tablename__ = "error_signature"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    signature_hash: Mapped[str] = mapped_column(String(16), unique=True)
    pattern: Mapped[str] = mapped_column(Text)
    sample_message: Mapped[str | None] = mapped_column(Text)
    error_type: Mapped[str | None] = mapped_column(String(128), index=True)
    classification: Mapped[str | None] = mapped_column(String(32))
    known_cause: Mapped[str | None] = mapped_column(Text)
    suggested_fix: Mapped[str | None] = mapped_column(Text)
    first_seen_at: Mapped[datetime | None] = mapped_column(DateTime)
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime)
    occurrence_count: Mapped[int] = mapped_column(Integer, default=0)
    projects: Mapped[list] = mapped_column(JSON, default=list)
    issue_keys: Mapped[list] = mapped_column(JSON, default=list)
    resolved_issue_keys: Mapped[list] = mapped_column(JSON, default=list)
    is_resolved: Mapped[bool] = mapped_column(Boolean, default=False)


class KnowledgeBase(Base):
    __tablename__ = "knowledge_base"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text)
    entry_type: Mapped[str] = mapped_column(String(24), index=True)     # resolution_pattern | known_issue | doc
    category: Mapped[str | None] = mapped_column(String(32), index=True)
    tags_json: Mapped[list] = mapped_column(JSON, default=list)
    error_patterns: Mapped[list] = mapped_column(JSON, default=list)
    source_issue_key: Mapped[str | None] = mapped_column(String(32), index=True)
    project_key: Mapped[str | None] = mapped_column(String(16))
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime, index=True)
    usage_count: Mapped[int] = mapped_column(Integer, default=0)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


class Report(Base):
    __tablename__ = "report"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    report_type: Mapped[str] = mapped_column(String(8))                  # daily | weekly
    title: Mapped[str] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text)
    summary: Mapped[str | None] = mapped_column(Text)
    period_start: Mapped[datetime] = mapped_column(DateTime)
    period_end: Mapped[datetime] = mapped_column(DateTime)
    metrics_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    project_key: Mapped[str | None] = mapped_column(String(16), index=True)


class AlertRule(Base):
    __tablename__ = "alert_rule"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(64), unique=True)
    priority_threshold: Mapped[str | None] = mapped_column(String(16))   # alert at this priority or above
    issue_categories: Mapped[list] = mapped_column(JSON, default=list)
    projects: Mapped[list] = mapped_column(JSON, default=list)
    summary_pattern: Mapped[str | None] = mapped_column(String(256))
    description_pattern: Mapped[str | None] = mapped_column(String(256))
    channels: Mapped[list] = mapped_column(JSON, default=list)            # slack | email | pagerduty
    recipients: Mapped[list] = mapped_column(JSON, default=list)
    alert_priority: Mapped[str] = mapped_column(String(8), default="normal")
    cooldown_minutes: Mapped[float] = mapped_column(Float, default=5.0)
    max_alerts_per_hour: Mapped[int] = mapped_column(Integer, default=20)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


class Notification(Base):
    __tablename__ = "notification"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    rule_id: Mapped[int | None] = mapped_column(ForeignKey("alert_rule.id"), index=True)
    channel: Mapped[str] = mapped_column(String(16))
    recipient: Mapped[str | None] = mapped_column(String(128))
    subject: Mapped[str] = mapped_column(Text)
    body: Mapped[str] = mapped_column(Text)
    payload_json: Mapped[dict] = mapped_column(JSON, default=dict)
    issue_key: Mapped[str | None] = mapped_column(String(32), index=True)
    action_id: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16))                      # sent | dry_run | suppressed | failed
    reason: Mapped[str | None] = mapped_column(Text)
    event_at: Mapped[datetime | None] = mapped_column(DateTime)          # when the triggering event happened
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, index=True)
    latency_ms: Mapped[float | None] = mapped_column(Float)


class AuditLog(Base):
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, index=True)
    actor: Mapped[str] = mapped_column(String(64))
    event: Mapped[str] = mapped_column(String(32))
    action_id: Mapped[int | None] = mapped_column(Integer, index=True)
    issue_key: Mapped[str | None] = mapped_column(String(32))
    details_json: Mapped[dict] = mapped_column(JSON, default=dict)


class MonitorState(Base):
    __tablename__ = "monitor_state"
    project_key: Mapped[str] = mapped_column(String(16), primary_key=True)
    watermark: Mapped[datetime | None] = mapped_column(DateTime)
    last_polled_at: Mapped[datetime | None] = mapped_column(DateTime)
    issues_seen: Mapped[int] = mapped_column(Integer, default=0)


# --------------------------------------------------------------------------- engine / session
def make_engine(path: Path | str | None = None):
    path = Path(path or get_settings().db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{path}", future=True, connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _pragmas(dbapi_conn, _):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()
    return engine


def run_migrations(db_path: Path | str) -> None:
    """`alembic upgrade head` against db_path (programmatic, used by scripts and tests)."""
    from alembic import command
    from alembic.config import Config
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path}")
    command.upgrade(cfg, "head")


class Database:
    def __init__(self, path: Path | str | None = None, migrate: bool = True):
        self.path = Path(path or get_settings().db_path)
        if migrate:
            run_migrations(self.path)
        self.engine = make_engine(self.path)
        self.Session = sessionmaker(self.engine, expire_on_commit=False, future=True)

    @contextmanager
    def session(self):
        s = self.Session()
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()
