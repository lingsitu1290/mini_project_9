"""The five CrewAI agents, their tools, and the TriageCrew.

    Issue Monitor ──► Issue Text Analyzer ──► Root Cause Analyst ──► Resolution Advisor ──► Reporting
       (scan_new_issues)  (analyze_description,   (classify_issue,         (suggest_resolution,     (project_health,
                           mine_comments,          find_similar_issues,     propose_triage_action)   generate_report)
                           error_profile)          lookup_known_issue,
                                                   diagnose_root_cause)

Each agent only gets its own tools. Tools are thin wrappers over TriageService
and return compact JSON, so the LLM reasons over facts from the dataset rather
than inventing them. Agents can *propose* triage actions, never approve or
execute them: approval is a human step in the workflow (workflow.py).

Two crews (spec: "composable workflows"):
  * full triage: all five agents in sequence, each task receiving the earlier
    outputs as context;
  * duplicate check: Monitor -> Text Analyzer -> Resolution Advisor (skips the
    Root Cause Analyst, as the spec suggests for simple duplicate detection).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

AGENT_SPECS = {
    "Issue Monitor": dict(
        role="Issue Monitor",
        goal="Detect new issues across the monitored Apache projects and hand the relevant bugs to triage.",
        backstory="You watch the JIRA queues of Spark, Kafka, Hadoop, Flink and six other Apache projects. You poll "
                  "by creation timestamp, separate real bugs from feature requests and fetch each bug's details."),
    "Issue Text Analyzer": dict(
        role="Issue Text Analyzer",
        goal="Extract error messages, stack traces, configuration keys and root-cause/fix discussions from the "
             "issue description and its comment thread.",
        backstory="You read thousands of bug reports. You know the richest diagnostic information hides in stack "
                  "traces and in the comment thread, and you report exactly what the text says."),
    "Root Cause Analyst": dict(
        role="Root Cause Analyst",
        goal="Classify the bug into the 13-category taxonomy and diagnose its most likely root cause, with evidence "
             "and a confidence score.",
        backstory="You are a senior infrastructure engineer. You correlate the report with similar resolved tickets "
                  "and known error signatures, and you never claim evidence that is not in the issue."),
    "Resolution Advisor": dict(
        role="Resolution Advisor",
        goal="Suggest concrete fix approaches based on similar resolved tickets and category templates, and "
             "propose safe triage actions.",
        backstory="You turn diagnoses into next steps. You cite the past tickets your advice comes from. You may "
                  "propose actions, but humans approve anything beyond labelling."),
    "Reporting": dict(
        role="Reporting Analyst",
        goal="Summarise the triage outcome and the affected project's health for the team.",
        backstory="You write short, factual triage notes and health summaries that cite issue keys."),
}


@dataclass
class CrewRun:
    query: str
    answer: str
    steps: list[dict] = field(default_factory=list)   # {"agent", "start", "end", "output"}
    total_seconds: float = 0.0
    error: str | None = None
    tool_calls: list[str] = field(default_factory=list)


def _j(obj) -> str:
    return json.dumps(obj, default=str)[:6000]


class TriageCrew:
    def __init__(self, service, llm_model: str | None = None, verbose: bool = False):
        self.svc = service
        self.llm_model = llm_model or service.settings.llm_model
        self.verbose = verbose
        self.tool_calls: list[str] = []

    # ------------------------------------------------------------------ tools
    def tools(self) -> dict[str, list]:
        from crewai.tools import tool
        svc, calls = self.svc, self.tool_calls

        @tool("scan_new_issues")
        def scan_new_issues(project: str, start: str, end: str, bugs_only: bool = True) -> str:
            """List issues created in (start, end] for a project (ISO dates). Returns key, type, priority, summary."""
            calls.append("scan_new_issues")
            rows = svc.repo.created_between(datetime.fromisoformat(start), datetime.fromisoformat(end),
                                            [project.upper()], bugs_only=bugs_only)
            return _j([{"key": r["key"], "type": r["issuetype"], "priority": r["priority"],
                        "summary": r["summary"][:150]} for r in rows[:25]])

        @tool("get_issue")
        def get_issue(issue_key: str) -> str:
            """Details of one issue: summary, type, priority, status, components, created date, description start."""
            calls.append("get_issue")
            i = svc.repo.get(issue_key.strip())
            if not i:
                return f"unknown issue {issue_key}"
            return _j({k: i[k] for k in ("key", "summary", "issuetype", "priority", "status", "resolution",
                                         "components", "created_at")} | {"description": (i["description"] or "")[:1500]})

        @tool("analyze_description")
        def analyze_description(issue_key: str) -> str:
            """Errors, stack-trace presence, config keys and error signature extracted from the issue description."""
            from ..text_analysis import analyze, error_signature
            calls.append("analyze_description")
            i = svc.repo.get(issue_key.strip())
            if not i:
                return f"unknown issue {issue_key}"
            a = analyze(i["description"])
            sig = error_signature(a)
            return _j({"errors": [e.text()[:200] for e in a.errors[:8]], "has_stacktrace": a.has_stacktrace,
                       "config_keys": a.config_keys, "signature": sig[1] if sig else None})

        @tool("mine_comments")
        def mine_comments(issue_key: str) -> str:
            """Triage-time comments of an issue, flagged for errors, stack traces, root-cause and fix language."""
            calls.append("mine_comments")
            i = svc.repo.get(issue_key.strip())
            if not i:
                return f"unknown issue {issue_key}"
            cs = svc.repo.triage_comments(i)
            return _j([{"created": c["created_at"], "error": c["contains_error"], "stacktrace": c["contains_stacktrace"],
                        "root_cause": c["contains_root_cause"], "text": c["body"][:400]} for c in cs])

        @tool("error_profile")
        def error_profile(project: str, days: int = 30, end: str = "") -> str:
            """Most frequent error types in a project's bugs over the last N days before end (ISO date)."""
            calls.append("error_profile")
            e = datetime.fromisoformat(end) if end else svc.monitor.data_range()[1]
            m = svc.health.project_metrics(project.upper(), e - __import__("datetime").timedelta(days=int(days)), e)
            return _j({"top_errors": m["top_errors"], "top_categories": m["top_categories"]})

        @tool("classify_issue")
        def classify_issue(issue_key: str) -> str:
            """Classify an issue into the 13-category taxonomy (keyword/pattern/component rules, LLM fallback)."""
            calls.append("classify_issue")
            i = svc.repo.get(issue_key.strip())
            if not i:
                return f"unknown issue {issue_key}"
            c = svc.classify(i)
            return _j(c.model_dump())

        @tool("find_similar_issues")
        def find_similar_issues(issue_key: str, k: int = 5) -> str:
            """Similar issues resolved *before* this issue was created, with how each was resolved."""
            calls.append("find_similar_issues")
            i = svc.repo.get(issue_key.strip())
            if not i:
                return f"unknown issue {issue_key}"
            return _j([{"key": h["key"], "score": h["score"], "summary": h["summary"][:150],
                        "resolution": (h.get("resolution_excerpt") or "")[:300]} for h in svc.similar(i, int(k))])

        @tool("lookup_known_issue")
        def lookup_known_issue(issue_key: str) -> str:
            """Signature mapper: an earlier Fixed issue with the same error signature, and how it was fixed."""
            from ..text_analysis import analyze, error_signature
            calls.append("lookup_known_issue")
            i = svc.repo.get(issue_key.strip())
            if not i:
                return f"unknown issue {issue_key}"
            sig = error_signature(analyze(i["description"]))
            known = svc.kb.map_signature(sig[0] if sig else None, as_of=i["created_at"], exclude=i["key"])
            dup = svc.find_duplicate(i)
            return _j({"signature": sig[1] if sig else None, "known_issue": known, "possible_duplicate": dup})

        @tool("diagnose_root_cause")
        def diagnose_root_cause(issue_key: str) -> str:
            """LLM root-cause diagnosis with context (description, comments, similar + linked issues). Slow-ish."""
            calls.append("diagnose_root_cause")
            i = svc.repo.get(issue_key.strip())
            if not i:
                return f"unknown issue {issue_key}"
            c = svc.classify(i)
            rc = svc.analyst.diagnose(i, c.category, svc.similar(i))
            return _j(rc.model_dump(exclude={"context_chars"}))

        @tool("suggest_resolution")
        def suggest_resolution(issue_key: str, category: str = "") -> str:
            """Resolution suggestion: category template + fix steps from similar resolved tickets + known issue."""
            from ..text_analysis import analyze, error_signature
            calls.append("suggest_resolution")
            i = svc.repo.get(issue_key.strip())
            if not i:
                return f"unknown issue {issue_key}"
            cat = category.strip() or svc.classify(i).category
            sig = error_signature(analyze(i["description"]))
            known = svc.kb.map_signature(sig[0] if sig else None, as_of=i["created_at"], exclude=i["key"])
            return _j(svc.advisor.suggest(i, cat, None, known).model_dump())

        @tool("propose_triage_action")
        def propose_triage_action(issue_key: str, action_type: str, params_json: str = "{}") -> str:
            """Propose (never execute) a triage action. Types: add_label, adjust_priority, tag_component,
            mark_duplicate, reassign, suggest_resolution, change_status. LOW impact is auto-approved; others wait
            for a human. Returns the action id, impact level and status."""
            from ..workflow import WorkflowError
            calls.append("propose_triage_action")
            try:
                a = svc.executor.create(action_type.strip(), [issue_key.strip()], json.loads(params_json or "{}"),
                                        created_by="agent:resolution-advisor")
                return _j({"id": a.id, "impact": a.impact_level, "status": a.status, "preview": a.preview_json})
            except (WorkflowError, ValueError, KeyError) as exc:
                return f"not proposed: {exc}"

        @tool("project_health")
        def project_health(project: str, days: int = 7, end: str = "") -> str:
            """Health metrics for a project over the last N days before end (ISO date): bug rate, resolution time..."""
            calls.append("project_health")
            e = datetime.fromisoformat(end) if end else svc.monitor.data_range()[1]
            return _j(svc.health.project_metrics(project.upper(), e - __import__("datetime").timedelta(days=int(days)), e))

        return {"Issue Monitor": [scan_new_issues, get_issue],
                "Issue Text Analyzer": [analyze_description, mine_comments, error_profile],
                "Root Cause Analyst": [classify_issue, find_similar_issues, lookup_known_issue, diagnose_root_cause],
                "Resolution Advisor": [suggest_resolution, lookup_known_issue, propose_triage_action],
                "Reporting": [project_health]}

    # ------------------------------------------------------------------ crews
    def _agents(self):
        from crewai import LLM, Agent
        llm = LLM(model=self.llm_model, max_tokens=1500)
        tools = self.tools()
        return {name: Agent(llm=llm, tools=tools[name], verbose=self.verbose, allow_delegation=False, max_iter=5,
                            **spec) for name, spec in AGENT_SPECS.items()}

    def build(self, issue_key: str, workflow: str = "full"):
        from crewai import Crew, Process, Task
        ag = self._agents()
        i = self.svc.repo.get(issue_key)
        if i is None:
            raise KeyError(issue_key)
        when = i["created_at"]
        t_mon = Task(description=f"A new issue {issue_key} was detected in {i['project_key']} at {when:%Y-%m-%d %H:%M}. "
                                 "Fetch its details with get_issue and state whether it is a real bug (defect) or a "
                                 "feature request/improvement, with one sentence of justification.",
                     expected_output="Issue key, type, priority, one-line summary, and 'bug' or 'not a bug' with reason.",
                     agent=ag["Issue Monitor"])
        t_txt = Task(description=f"Analyze {issue_key}: call analyze_description and mine_comments. Report the error "
                                 "messages, whether there is a stack trace, the error signature, config keys, and any "
                                 "root-cause or fix discussion in the triage-time comments.",
                     expected_output="Bullet list of extracted errors, signature and comment findings (quote briefly).",
                     agent=ag["Issue Text Analyzer"], context=[t_mon])
        t_rca = Task(description=f"For {issue_key}: classify_issue, then lookup_known_issue and find_similar_issues, "
                                 "then diagnose_root_cause. Report category + confidence, the root cause, evidence, "
                                 "and which past tickets support it.",
                     expected_output="Category (confidence), root cause, evidence quotes, related past tickets.",
                     agent=ag["Root Cause Analyst"], context=[t_mon, t_txt])
        t_res = Task(description=f"For {issue_key}: call suggest_resolution (pass the category from the analyst), "
                                 "then propose ONE triage action with propose_triage_action: add_label "
                                 "'triage:<category>' (params_json like {{\"label\": \"triage:memory\"}}), or "
                                 "mark_duplicate if lookup_known_issue reports a possible duplicate "
                                 "(params_json {{\"duplicate_of\": \"KEY\"}}). Never claim an action was executed.",
                     expected_output="3-5 resolution steps citing past tickets, and the proposed action's id/impact/status.",
                     agent=ag["Resolution Advisor"], context=[t_mon, t_txt, t_rca] if workflow == "full" else [t_mon, t_txt])
        t_rep = Task(description=f"Write the triage note for {issue_key}: what is failing, likely root cause, "
                                 f"recommended next steps, the proposed action and its approval status, and one line "
                                 f"on {i['project_key']} health (call project_health with end='{when:%Y-%m-%d}').",
                     expected_output="A concise markdown triage note (<= 250 words) citing issue keys.",
                     agent=ag["Reporting"], context=[t_mon, t_txt, t_rca, t_res] if workflow == "full" else [t_mon, t_txt, t_res])
        if workflow == "duplicate":
            t_res.description = (f"For {issue_key}: call lookup_known_issue. If it reports a possible_duplicate, "
                                 "propose mark_duplicate with params_json {\"duplicate_of\": \"KEY\"}; otherwise say "
                                 "it is new and propose nothing.")
            tasks, names = [t_mon, t_txt, t_res, t_rep], ["Issue Monitor", "Issue Text Analyzer", "Resolution Advisor",
                                                          "Reporting"]
        else:
            tasks, names = [t_mon, t_txt, t_rca, t_res, t_rep], list(AGENT_SPECS)
        crew = Crew(agents=[ag[n] for n in names], tasks=tasks, process=Process.sequential, verbose=self.verbose)
        return crew, tasks, names

    def run(self, issue_key: str, workflow: str = "full") -> CrewRun:
        self.tool_calls.clear()
        crew, tasks, names = self.build(issue_key, workflow)
        t0 = time.perf_counter()
        marks: list[float] = []
        for t in tasks:
            t.callback = lambda out, _m=marks: _m.append(time.perf_counter() - t0)
        try:
            answer, err = str(crew.kickoff()), None
        except Exception as exc:     # an LLM outage must not crash the dashboard/CLI
            answer, err = f"The agent crew failed: {type(exc).__name__}: {exc}", str(exc)
        total = time.perf_counter() - t0
        steps, start = [], 0.0
        for name, task, end in zip(names, tasks, marks):
            out = getattr(task, "output", None)
            steps.append({"agent": name, "start": round(start, 3), "end": round(end, 3),
                          "output": str(getattr(out, "raw", "") or "")[:2000]})
            start = end
        return CrewRun(query=f"{workflow} triage of {issue_key}", answer=answer, steps=steps,
                       total_seconds=round(total, 3), error=err, tool_calls=list(self.tool_calls))
