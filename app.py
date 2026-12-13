"""Streamlit triage cockpit: 10 pages.

    streamlit run app.py

Home · Project Status · Text Analysis · Incidents · Reports · Resolutions ·
Classification · Projects · Issue Links · Metrics
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import text

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from triage_copilot.config import get_settings  # noqa: E402
from triage_copilot.db import Database  # noqa: E402
from triage_copilot.models import CATEGORIES  # noqa: E402

PAGES = ["Home", "Project Status", "Text Analysis", "Incidents", "Reports", "Resolutions", "Classification",
         "Projects", "Issue Links", "Metrics"]
st.set_page_config(page_title="Apache Triage Copilot", page_icon="🛠️", layout="wide")


# ----------------------------------------------------------------------------- shared resources
@st.cache_resource
def get_db() -> Database:
    return Database(get_settings().db_path, migrate=False)


@st.cache_resource(show_spinner="Loading triage services (similarity index, models)...")
def get_service():
    from triage_copilot.service import TriageService
    return TriageService(db=get_db())


def q(sql: str, **params) -> pd.DataFrame:
    with get_db().engine.connect() as c:
        return pd.read_sql(text(sql), c, params=params)


@st.cache_data(ttl=600)
def cached(sql: str, **params) -> pd.DataFrame:
    return q(sql, **params)


@st.cache_data(ttl=3600)
def data_end() -> datetime:
    return pd.to_datetime(cached("SELECT max(created_at) m FROM jira_issue")["m"][0]).to_pydatetime()


def health(project_window_end: datetime, days: int) -> pd.DataFrame:
    from triage_copilot.reporting import HealthTracker
    ht = HealthTracker(get_db(), get_settings().projects)
    return pd.DataFrame(ht.compare(project_window_end - timedelta(days=days), project_window_end))


# ----------------------------------------------------------------------------- pages
def page_home():
    st.title("Apache Infrastructure Triage Copilot")
    st.caption("Monitors 10 Apache projects, analyses bug reports, diagnoses root causes and proposes "
               "resolutions with approval-gated actions.")
    k = cached("""SELECT count(*) issues, sum(issuetype='Bug') bugs,
                  sum(issuetype='Bug' AND resolved_at IS NULL) open_bugs FROM jira_issue""").iloc[0]
    inc = q("SELECT count(*) n FROM incident")["n"][0]
    pend = q("SELECT count(*) n FROM resolution_action WHERE status='awaiting_approval'")["n"][0]
    notes = q("SELECT count(*) n FROM notification")["n"][0]
    c = st.columns(6)
    for col, (label, val) in zip(c, [("Issues", k.issues), ("Bugs", k.bugs), ("Open bugs", k.open_bugs),
                                     ("Incidents", inc), ("Awaiting approval", pend), ("Notifications", notes)]):
        col.metric(label, f"{int(val):,}")
    st.subheader("Recent incidents")
    st.dataframe(q("""SELECT external_id, jira_issue_key, source_project, severity, classification, is_recurring,
                      substr(root_cause,1,160) root_cause, detected_at FROM incident ORDER BY id DESC LIMIT 10"""),
                 hide_index=True, use_container_width=True)
    rep = q("SELECT title, content FROM report ORDER BY id DESC LIMIT 1")
    if len(rep):
        with st.expander(f"Latest report: {rep.title[0]}"):
            st.markdown(rep.content[0])


def page_project_status():
    st.title("Project Status")
    end = st.date_input("Window end", data_end().date())
    days = st.select_slider("Window (days)", [1, 7, 30, 90, 365], value=30)
    df = health(datetime.combine(end, datetime.min.time()) + timedelta(days=1), days)
    st.plotly_chart(px.bar(df.sort_values("health_score"), x="health_score", y="project", orientation="h",
                           range_x=[0, 100], title=f"Health score, {days} days to {end}",
                           color="health_score", color_continuous_scale="RdYlGn"), use_container_width=True)
    st.dataframe(df[["project", "new_issues", "new_bugs", "bug_rate", "high_priority_bugs", "fixed_bugs",
                     "median_resolution_days", "open_bug_backlog", "recurring_share", "health_score"]],
                 hide_index=True, use_container_width=True)


def page_text_analysis():
    from triage_copilot.text_analysis import analyze, error_signature
    st.title("Text Analysis")
    key = st.text_input("Issue key", "CASSANDRA-17908").strip().upper()
    issue = q("SELECT key, summary, description, project_key FROM jira_issue WHERE key=:k", k=key)
    if not len(issue):
        st.warning("Unknown issue key")
        return
    a = analyze(issue.description[0])
    sig = error_signature(a)
    st.subheader(issue.summary[0])
    c = st.columns(3)
    c[0].metric("Errors extracted", len(a.errors))
    c[1].metric("Stack trace", "yes" if a.has_stacktrace else "no")
    c[2].metric("Signature", sig[0] if sig else "-")
    if sig:
        st.code(sig[1])
    st.dataframe(pd.DataFrame([{"kind": e.kind, "type": e.error_type, "message": e.message[:200],
                                "caused_by": e.root_cause} for e in a.errors]), hide_index=True, use_container_width=True)
    if a.config_keys:
        st.write("Config keys:", ", ".join(a.config_keys))
    st.subheader("Comment mining")
    st.dataframe(q("""SELECT created_at, contains_error, contains_stacktrace, contains_root_cause, contains_fix,
                      substr(body,1,240) body FROM issue_comment WHERE issue_key=:k ORDER BY created_at""", k=key),
                 hide_index=True, use_container_width=True)
    st.subheader("Error pattern frequency by project (bugs with a signature)")
    prof = cached("""SELECT e.error_type, j.project_key, count(*) n FROM jira_issue j JOIN error_signature e
                     ON e.signature_hash = j.signature_hash WHERE j.issuetype='Bug' AND e.error_type IS NOT NULL
                     GROUP BY 1, 2""")
    top = prof.groupby("error_type")["n"].sum().nlargest(15).index
    st.plotly_chart(px.bar(prof[prof.error_type.isin(top)], x="n", y="error_type", color="project_key",
                           orientation="h", title="Top 15 error types"), use_container_width=True)


def page_incidents():
    st.title("Incidents")
    with st.form("triage"):
        key = st.text_input("Triage an issue", "SPARK-30000").strip().upper()
        use_llm = st.checkbox("LLM root-cause analysis", value=True)
        go = st.form_submit_button("Run triage")
    if go:
        t0 = time.time()
        try:
            r = get_service().triage(key, use_llm=use_llm)
        except KeyError:
            st.error("Unknown issue key")
            return
        st.success(f"{r.incident_id}: {r.classification.category} ({r.classification.level.value}, "
                   f"{r.classification.confidence:.2f}) in {time.time() - t0:.1f}s")
        if r.root_cause:
            st.markdown(f"**Root cause** ({r.root_cause.confidence:.2f}): {r.root_cause.root_cause}")
            st.markdown("**Steps**\n" + "\n".join(f"1. {s}" for s in r.root_cause.resolution_steps))
            st.caption(f"evidence verified in issue text: {r.root_cause.evidence_verified:.0%}")
        if r.error:
            st.warning(r.error)
        st.write("Known issue:", r.known_issue["source_issue_key"] if r.known_issue else "none",
                 "| recurring:", r.recurring, "| possible duplicate:", r.duplicate_of["key"] if r.duplicate_of else "none")
        st.dataframe(pd.DataFrame(r.similar)[["key", "score", "summary", "resolution_excerpt"]] if r.similar else
                     pd.DataFrame(), hide_index=True, use_container_width=True)
        st.write("Proposed actions:", r.actions)
    st.subheader("All incidents")
    st.dataframe(q("""SELECT external_id, jira_issue_key, source_project, severity, status, classification,
                      is_recurring, error_signature, substr(root_cause,1,200) root_cause, detected_at
                      FROM incident ORDER BY id DESC LIMIT 500"""), hide_index=True, use_container_width=True)


def page_reports():
    st.title("Reports")
    c = st.columns(3)
    rtype = c[0].selectbox("Type", ["daily", "weekly"], index=1)
    end = c[1].date_input("Period end", data_end().date())
    proj = c[2].selectbox("Project", ["(all)"] + get_settings().projects)
    if st.button("Generate report"):
        from triage_copilot.reporting import HealthTracker, ReportGenerator
        gen = ReportGenerator(get_db(), HealthTracker(get_db(), get_settings().projects))
        out = gen.generate(rtype, datetime.combine(end, datetime.min.time()) + timedelta(days=1),
                           None if proj == "(all)" else proj)
        st.markdown(out["content"])
    st.subheader("Saved reports")
    reps = q("SELECT id, report_type, title, summary, created_at FROM report ORDER BY id DESC LIMIT 50")
    st.dataframe(reps, hide_index=True, use_container_width=True)


def page_resolutions():
    from triage_copilot.workflow import WorkflowError
    st.title("Resolutions & approvals")
    svc_ex = None
    acts = q("""SELECT id, action_type, impact_level, status, target_issue_keys, description, created_by,
                approved_by, executed_at, error_message FROM resolution_action ORDER BY id DESC LIMIT 300""")
    st.dataframe(acts, hide_index=True, use_container_width=True)
    if len(acts):
        c = st.columns(4)
        aid = c[0].number_input("Action id", min_value=1, value=int(acts.id.max()))
        who = c[1].text_input("Your name (approver)", "")
        op = c[2].selectbox("Operation", ["preview", "approve", "reject", "execute", "revert"])
        if c[3].button("Apply"):
            from triage_copilot.notifications import NotificationManager
            from triage_copilot.workflow import ResolutionExecutor
            s = get_settings()
            svc_ex = ResolutionExecutor(get_db(), NotificationManager(get_db(), s), s.critical_projects,
                                        s.cooldown_minutes)
            try:
                a = svc_ex.get(int(aid))
                if op == "preview":
                    st.json(a.preview_json)
                elif op == "approve":
                    st.success(f"#{aid} {svc_ex.approve(int(aid), who).status}")
                elif op == "reject":
                    st.info(f"#{aid} {svc_ex.reject(int(aid), who or 'unknown').status}")
                elif op == "execute":
                    r = svc_ex.execute(int(aid), who or "dashboard")
                    st.write(r.status, r.execution_result or r.error_message)
                else:
                    st.write(svc_ex.revert(int(aid), who or "dashboard").status)
            except WorkflowError as exc:
                st.error(str(exc))
    st.subheader("Audit log")
    st.dataframe(q("SELECT ts, actor, event, action_id, issue_key, details_json FROM audit_log ORDER BY id DESC LIMIT 200"),
                 hide_index=True, use_container_width=True)
    st.subheader("Resolution suggestions")
    st.dataframe(q("""SELECT r.external_id, i.jira_issue_key, r.confidence, r.based_on_issues, r.steps_json
                      FROM resolution r JOIN incident i ON i.id = r.incident_id ORDER BY r.id DESC LIMIT 100"""),
                 hide_index=True, use_container_width=True)


def page_classification():
    st.title("Classification")
    df = cached("""SELECT classification, project_key, classification_method method, count(*) n,
                   avg(CASE priority WHEN 'Blocker' THEN 5 WHEN 'Critical' THEN 4 WHEN 'Major' THEN 3
                       WHEN 'Minor' THEN 2 ELSE 1 END) prio
                   FROM jira_issue WHERE issuetype='Bug' GROUP BY 1, 2, 3""")
    st.plotly_chart(px.bar(df.groupby(["classification", "method"], as_index=False)["n"].sum(), x="n",
                           y="classification", color="method", orientation="h",
                           title="Bugs per category (rule classification, by confidence tier)"),
                    use_container_width=True)
    st.plotly_chart(px.density_heatmap(df, x="project_key", y="classification", z="n", histfunc="sum",
                                       title="Category x project"), use_container_width=True)
    st.subheader("Classify text")
    s = st.text_input("Summary", "Executors lost with GC overhead limit exceeded")
    d = st.text_area("Description", "")
    if st.button("Classify"):
        from triage_copilot.classifier import IssueClassifier
        st.json(IssueClassifier().classify_rules(s, d).model_dump())


def page_projects():
    st.title("Projects")
    df = cached("""SELECT project_key, project_name, count(*) issues, sum(issuetype='Bug') bugs,
                   sum(resolution='Fixed') fixed, sum(resolved_at IS NULL) unresolved, min(created_at) first,
                   max(created_at) last FROM jira_issue GROUP BY 1, 2 ORDER BY issues DESC""")
    st.dataframe(df, hide_index=True, use_container_width=True)
    p = st.selectbox("Project", df.project_key)
    t = cached("""SELECT strftime('%Y', created_at) year, issuetype, count(*) n FROM jira_issue
                  WHERE project_key=:p GROUP BY 1, 2""", p=p)
    st.plotly_chart(px.bar(t, x="year", y="n", color="issuetype", title=f"{p}: issues per year"),
                    use_container_width=True)
    pr = cached("SELECT priority, count(*) n FROM jira_issue WHERE project_key=:p AND issuetype='Bug' GROUP BY 1", p=p)
    st.plotly_chart(px.pie(pr, names="priority", values="n", title=f"{p}: bug priorities"), use_container_width=True)


def page_links():
    st.title("Issue Links")
    df = cached("""SELECT link_type, count(*) n FROM issue_link GROUP BY 1 ORDER BY n DESC""")
    st.plotly_chart(px.bar(df.head(12), x="link_type", y="n", title="Link types"), use_container_width=True)
    key = st.text_input("Issue key", "KAFKA-525").strip().upper()
    st.dataframe(q("""SELECT link_type, relation, target_key, target_issuetype, target_status, target_priority
                      FROM issue_link WHERE source_key=:k""", k=key), hide_index=True, use_container_width=True)
    st.subheader("Cross-project links")
    st.dataframe(cached("""SELECT substr(source_key,1,instr(source_key,'-')-1) src,
                           substr(target_key,1,instr(target_key,'-')-1) dst, link_type, count(*) n FROM issue_link
                           WHERE substr(source_key,1,instr(source_key,'-')-1) != substr(target_key,1,instr(target_key,'-')-1)
                           GROUP BY 1, 2, 3 ORDER BY n DESC LIMIT 30"""), hide_index=True, use_container_width=True)


def page_metrics():
    st.title("Metrics")
    res = ROOT / "results"
    summary = res / "evaluation_summary.json"
    if summary.exists():
        data = json.loads(summary.read_text())
        st.dataframe(pd.DataFrame(data["criteria"]), hide_index=True, use_container_width=True)
    else:
        st.info("Run `python scripts/evaluate.py all` to populate evaluation metrics.")
    st.subheader("Notifications")
    st.dataframe(q("""SELECT created_at, channel, recipient, status, reason, issue_key, action_id, latency_ms,
                      substr(subject,1,120) subject FROM notification ORDER BY id DESC LIMIT 200"""),
                 hide_index=True, use_container_width=True)
    st.subheader("Charts")
    for png in sorted((ROOT / "visualizations").glob("*.png")):
        st.image(str(png), caption=png.stem)


RENDER = dict(zip(PAGES, [page_home, page_project_status, page_text_analysis, page_incidents, page_reports,
                          page_resolutions, page_classification, page_projects, page_links, page_metrics]))

page = st.sidebar.radio("Page", PAGES, key="page")
st.sidebar.caption(f"Data: {len(get_settings().projects)} Apache projects · LLM {get_settings().llm_model}")
RENDER[page]()
