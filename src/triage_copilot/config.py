"""Settings (pydantic-settings). Every value can be overridden with an environment
variable prefixed `TC_` (e.g. `TC_LLM_MODEL=groq/llama-3.3-70b-versatile`) or in `.env`.
Non-obvious defaults name the ITERATION_LOG.md entry that chose them."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]

TARGET_PROJECTS = ["SPARK", "FLINK", "HBASE", "HIVE", "AMBARI", "IGNITE", "CASSANDRA", "HADOOP", "HDFS", "KAFKA"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TC_", env_file=ROOT / ".env", extra="ignore")

    # --- data -----------------------------------------------------------------
    db_path: Path = ROOT / "data" / "triage.db"
    projects: list[str] = Field(default_factory=lambda: list(TARGET_PROJECTS))
    cache_dir: Path = ROOT / "data" / "cache"
    outbox_dir: Path = ROOT / "data" / "outbox"

    # --- models ---------------------------------------------------------------
    # The spec names Groq (llama-3.3-70b); no Groq key is available, so Claude Haiku is
    # used through LiteLLM. TC_LLM_MODEL=groq/llama-3.3-70b-versatile switches back.
    llm_model: str = "anthropic/claude-haiku-5-5"
    judge_model: str = "anthropic/claude-haiku-5-5"   # cheap default; TC_JUDGE_MODEL=anthropic/claude-sonnet-5-5 for a stronger judge
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- classification -------------------------------------------------------
    llm_fallback: bool = True
    llm_fallback_below: float = 0.75       # rule confidence under which the LLM decides

    # --- similarity / knowledge base -----------------------------------------
    similar_k: int = 5
    similarity_semantic_weight: float = 0.7   # cosine(embeddings) vs Jaccard(tokens)
    same_project_boost: float = 0.05
    duplicate_threshold: float = 0.85

    # --- root cause analysis --------------------------------------------------
    rca_comment_hours: float = 72.0       # triage-time context: comments within N hours of creation
    rca_max_comments: int = 6
    rca_similar_issues: int = 5

    # --- workflow / notifications --------------------------------------------
    critical_projects: list[str] = Field(default_factory=lambda: ["SPARK", "KAFKA", "HDFS"])
    cooldown_minutes: float = 5.0
    max_alerts_per_hour: int = 20
    auto_execute_low: bool = False         # LOW actions are auto-approved; executing them is opt-in (preview first)
    slack_webhook_url: str = ""
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_from: str = "triage-copilot@localhost"
    pagerduty_routing_key: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
