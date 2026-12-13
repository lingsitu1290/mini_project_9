"""`triage` command-line interface.

    triage poll --start 2024-01-01 --end 2024-01-08          # monitor: detect new bugs in a window
    triage triage SPARK-48000                                 # full triage pipeline for one issue
    triage crew SPARK-48000                                   # the 5-agent CrewAI workflow
    triage similar SPARK-48000                                # similar resolved tickets
    triage analyze SPARK-48000                                # text analysis only
    triage report weekly --end 2024-06-01
    triage actions                                            # list triage actions
    triage approve 12 --as alice ; triage execute 12 ; triage revert 12 --as alice
"""
from __future__ import annotations

import json
from datetime import datetime

import typer

app = typer.Typer(help="Apache JIRA triage copilot", no_args_is_help=True)


def _svc(load_index: bool = True):
    from .service import TriageService
    return TriageService(load_index=load_index)


@app.command()
def poll(start: str = typer.Option(..., help="watermark start, ISO date"), end: str = typer.Option(...),
         project: list[str] = typer.Option(None), triage_bugs: bool = typer.Option(False, help="triage each new bug")):
    """Poll for issues created in (start, end] and report new bugs per project."""
    svc = _svc(load_index=triage_bugs)
    svc.monitor.reset(datetime.fromisoformat(start))
    for r in svc.monitor.poll(datetime.fromisoformat(end), project or None):
        typer.echo(f"{r.project:10s} new={len(r.new_issues):4d} bugs={len(r.bugs):4d}")
        if triage_bugs:
            for b in r.bugs:
                t = svc.triage(b["key"], detected_at=datetime.fromisoformat(end))
                typer.echo(f"   {b['key']}: {t.classification.category} -> {t.incident_id}")


@app.command()
def triage(key: str, no_llm: bool = typer.Option(False, help="rules + retrieval only")):
    """Run the triage pipeline for one issue and create an incident."""
    r = _svc().triage(key.upper(), use_llm=not no_llm)
    typer.echo(f"{r.incident_id}  {key}: {r.issue['summary']}")
    typer.echo(f"category: {r.classification.category} ({r.classification.level.value} "
               f"{r.classification.confidence:.2f}, {r.classification.method})")
    typer.echo(f"signature: {r.signature_pattern}  recurring={r.recurring}  "
               f"known={r.known_issue and r.known_issue['source_issue_key']}  duplicate={r.duplicate_of}")
    if r.root_cause:
        typer.echo(f"root cause ({r.root_cause.confidence:.2f}): {r.root_cause.root_cause}")
        for s in r.root_cause.resolution_steps:
            typer.echo(f"  - {s}")
    for h in r.similar:
        typer.echo(f"similar {h['key']} {h['score']:.2f}: {h['summary'][:90]}")
    for a in r.actions:
        typer.echo(f"action {a}")
    typer.echo(f"timings: {r.timings}")


@app.command()
def crew(key: str, workflow: str = typer.Option("full", help="full | duplicate"), verbose: bool = False):
    """Run the five CrewAI agents on one issue."""
    from .agents.crew import TriageCrew
    run = TriageCrew(_svc(), verbose=verbose).run(key.upper(), workflow)
    for s in run.steps:
        typer.echo(f"[{s['agent']}] {s['start']:.1f}-{s['end']:.1f}s")
    typer.echo(run.answer)
    typer.echo(f"tools used: {run.tool_calls}  total {run.total_seconds:.1f}s")


@app.command()
def similar(key: str, k: int = 5):
    """Similar issues resolved before this one was created."""
    svc = _svc()
    for h in svc.similar(svc.repo.get(key.upper()), k):
        typer.echo(f"{h['key']:16s} {h['score']:.3f}  {h['summary'][:80]}\n    {(h['resolution_excerpt'] or '')[:160]}")


@app.command()
def analyze(key: str):
    """Text analysis of an issue description."""
    from .text_analysis import analyze as an, error_signature
    svc = _svc(load_index=False)
    a = an(svc.repo.get(key.upper())["description"])
    typer.echo(json.dumps({"errors": [e.text()[:160] for e in a.errors], "has_stacktrace": a.has_stacktrace,
                           "config_keys": a.config_keys, "signature": error_signature(a)}, indent=2))


@app.command()
def report(kind: str = typer.Argument("weekly"), end: str = typer.Option(...), project: str = None):
    """Generate a daily/weekly health report."""
    out = _svc(load_index=False).reports.generate(kind, datetime.fromisoformat(end), project)
    typer.echo(out["content"])


@app.command()
def actions(status: str = typer.Option(None)):
    """List triage actions."""
    for a in _svc(load_index=False).executor.list(status):
        typer.echo(f"#{a.id:<4} {a.impact_level:6s} {a.status:18s} {a.action_type:20s} {a.target_issue_keys} {a.description[:60]}")


@app.command()
def approve(action_id: int, as_: str = typer.Option(..., "--as", help="your name")):
    """Approve a MEDIUM/HIGH action (humans only)."""
    typer.echo(_svc(load_index=False).executor.approve(action_id, as_).status)


@app.command()
def reject(action_id: int, as_: str = typer.Option(..., "--as"), reason: str = ""):
    typer.echo(_svc(load_index=False).executor.reject(action_id, as_, reason).status)


@app.command()
def execute(action_id: int, as_: str = typer.Option("cli", "--as")):
    """Execute an approved action (shows the preview and asks first)."""
    ex = _svc(load_index=False).executor
    a = ex.get(action_id)
    typer.echo(json.dumps(a.preview_json, indent=2, default=str))
    if typer.confirm(f"Execute {a.impact_level} {a.action_type} on {a.target_issue_keys}?"):
        r = ex.execute(action_id, as_)
        typer.echo(f"{r.status}: {r.execution_result or r.error_message}")


@app.command()
def revert(action_id: int, as_: str = typer.Option(..., "--as")):
    typer.echo(_svc(load_index=False).executor.revert(action_id, as_).status)


if __name__ == "__main__":
    app()
