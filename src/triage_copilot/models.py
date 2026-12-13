"""Pydantic models: validation of every ingested record, and the typed objects the
services and agents exchange (classification, similar issues, root cause, ...)."""
from __future__ import annotations

import json
from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ----------------------------------------------------------------------------- taxonomy
CATEGORIES = ["data_processing", "concurrency", "configuration", "memory", "networking", "api_interface",
              "compatibility", "security", "performance", "storage", "serialization", "deployment",
              "documentation"]
Category = Literal["data_processing", "concurrency", "configuration", "memory", "networking", "api_interface",
                   "compatibility", "security", "performance", "storage", "serialization", "deployment",
                   "documentation"]
PRIORITY_ORDER = {"Blocker": 5, "Critical": 4, "Major": 3, "Minor": 2, "Trivial": 1}


def _parse_ts(v):
    if v is None or isinstance(v, datetime):
        return v
    s = str(v).strip()
    if not s or s.lower() in ("nan", "nat", "none"):
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", ""))
    except ValueError:
        return None


def _parse_list(v):
    if v is None:
        return []
    if isinstance(v, list):
        return v
    s = str(v).strip()
    if not s or s in ("[]", "nan"):
        return []
    try:
        out = json.loads(s.replace("'", '"'))
        return [str(x) for x in out] if isinstance(out, list) else [str(out)]
    except ValueError:
        return [x.strip(" '\"") for x in s.strip("[]").split(",") if x.strip(" '\"")]


# ----------------------------------------------------------------------------- ingested records
class JiraIssueRecord(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    id: int
    key: str = Field(pattern=r"^[A-Z][A-Z0-9_]+-\d+$")
    summary: str = ""
    description: str | None = None
    issuetype: str
    priority: str | None = None
    status: str
    status_category: str | None = None
    resolution: str | None = None
    project_key: str
    project_name: str
    reporter: str | None = None
    assignee: str | None = None
    labels: list[str] = Field(default_factory=list)
    components: list[str] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime | None = None
    resolved_at: datetime | None = None
    votes: int = 0
    watches: int = 0

    @field_validator("created_at", "updated_at", "resolved_at", mode="before")
    @classmethod
    def _ts(cls, v):
        return _parse_ts(v)

    @field_validator("labels", "components", mode="before")
    @classmethod
    def _ls(cls, v):
        return _parse_list(v)

    @field_validator("votes", "watches", mode="before")
    @classmethod
    def _int(cls, v):
        try:
            return int(float(v))
        except (TypeError, ValueError):
            return 0

    @field_validator("summary", mode="before")
    @classmethod
    def _summary(cls, v):
        return "" if v is None else str(v)


class IssueCommentRecord(BaseModel):
    id: int
    issue_key: str = Field(pattern=r"^[A-Z][A-Z0-9_]+-\d+$")
    author: str | None = None
    body: str = ""
    created_at: datetime
    updated_at: datetime | None = None
    @field_validator("created_at", "updated_at", mode="before")
    @classmethod
    def _ts(cls, v):
        return _parse_ts(v)

    @field_validator("body", mode="before")
    @classmethod
    def _body(cls, v):
        return "" if v is None else str(v)


class StatusTransitionRecord(BaseModel):
    issue_key: str = Field(pattern=r"^[A-Z][A-Z0-9_]+-\d+$")
    author: str | None = None
    field: str
    from_value: str | None = None
    to_value: str | None = None
    created_at: datetime
    @field_validator("created_at", mode="before")
    @classmethod
    def _ts(cls, v):
        return _parse_ts(v)


class IssueLinkRecord(BaseModel):
    jira_link_id: int | None = None
    source_key: str
    target_key: str
    link_type: str
    direction: Literal["inward", "outward"]
    relation: str | None = None
    target_status: str | None = None
    target_priority: str | None = None
    target_issuetype: str | None = None


# ----------------------------------------------------------------------------- service objects
class Confidence(str, Enum):
    high = "high"
    medium = "medium"
    low = "low"


class Classification(BaseModel):
    category: Category
    confidence: float = Field(ge=0, le=1)
    level: Confidence
    method: Literal["keyword", "pattern", "component", "llm", "default"]
    evidence: list[str] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)


class SimilarIssue(BaseModel):
    key: str
    summary: str
    project_key: str
    score: float
    semantic: float = 0.0
    lexical: float = 0.0
    status: str | None = None
    resolution: str | None = None
    classification: str | None = None
    resolution_excerpt: str | None = None


class LLMClassification(BaseModel):
    category: Category
    confidence: float = Field(ge=0, le=1, description="0-1, how sure you are")
    reason: str = Field(description="one sentence")


class RootCauseLLM(BaseModel):
    """Structured output of the Root Cause Analyst."""
    what_is_failing: str
    why_it_is_failing: str
    evidence: list[str] = Field(description="short quotes from the description/comments that support the diagnosis")
    root_cause: str = Field(description="one or two sentences: the most likely root cause")
    resolution_steps: list[str] = Field(description="2-5 concrete next steps to try")
    confidence: float = Field(ge=0, le=1)
    related_issue_keys: list[str] = Field(default_factory=list,
                                          description="keys of the similar/linked issues that informed the diagnosis")


class RootCause(RootCauseLLM):
    issue_key: str
    category: str
    seconds: float = 0.0
    context_chars: int = 0
    used_similar: list[str] = Field(default_factory=list)
    evidence_verified: float = 0.0     # share of evidence quotes actually found in the issue text


class ResolutionSuggestion(BaseModel):
    issue_key: str
    category: str
    title: str
    template_steps: list[str]
    similar_fix_steps: list[str] = Field(default_factory=list)
    based_on_issues: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    known_issue: str | None = None
