"""The six required charts (Matplotlib/Seaborn), saved as PNG in visualizations/.

Consistent palette (Set2 + a single sequential map), grid lines, titles, axis
labels, legends, and threshold/target annotations on every chart.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sqlalchemy import text  # noqa: E402

PALETTE = sns.color_palette("Set2", 8)
PROJECT_COLORS = sns.color_palette("tab10", 10)   # 10 projects need 10 distinct colours
SEQ = "YlOrRd"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 13, "axes.labelsize": 11, "figure.dpi": 110,
                     "axes.grid": True, "grid.alpha": 0.35, "savefig.bbox": "tight"})


def _df(db, sql: str) -> pd.DataFrame:
    with db.engine.connect() as c:
        return pd.read_sql(text(sql), c)


def _load(res: Path, name: str):
    p = res / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def chart_classification(db, out: Path):
    df = _df(db, """SELECT classification category, count(*) n,
                    avg(CASE priority WHEN 'Blocker' THEN 5 WHEN 'Critical' THEN 4 WHEN 'Major' THEN 3
                        WHEN 'Minor' THEN 2 WHEN 'Trivial' THEN 1 END) prio
                    FROM jira_issue WHERE issuetype='Bug' GROUP BY 1 ORDER BY n""")
    fig, ax = plt.subplots(figsize=(10, 6.5))
    norm = plt.Normalize(df.prio.min(), df.prio.max())
    cmap = plt.get_cmap(SEQ)
    ax.barh(df.category, df.n, color=cmap(norm(df.prio)), edgecolor="grey")
    for y, (n, p) in enumerate(zip(df.n, df.prio)):
        ax.text(n, y, f" {n:,}  (avg prio {p:.2f})", va="center", fontsize=9)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    fig.colorbar(sm, ax=ax, label="average priority (1 = Trivial ... 5 = Blocker)")
    ax.set(title=f"Issue classification distribution: {df.n.sum():,} bugs, 13 categories (rule-based labels)",
           xlabel="number of bugs", ylabel="category")
    ax.set_xlim(0, df.n.max() * 1.35)
    fig.tight_layout()
    fig.savefig(out / "1_classification_distribution.png")
    plt.close(fig)


def chart_error_patterns(db, out: Path):
    df = _df(db, """SELECT e.error_type, j.project_key project, count(*) n FROM jira_issue j
                    JOIN error_signature e ON e.signature_hash = j.signature_hash
                    WHERE e.error_type IS NOT NULL GROUP BY 1, 2""")
    top = df.groupby("error_type")["n"].sum().nlargest(20).index[::-1]
    piv = df[df.error_type.isin(top)].pivot_table(index="error_type", columns="project", values="n",
                                                    aggfunc="sum", fill_value=0).loc[top]
    fig, ax = plt.subplots(figsize=(11, 7.5))
    piv.plot.barh(stacked=True, ax=ax, color=PROJECT_COLORS[:piv.shape[1]], width=0.8)
    for y, total in enumerate(piv.sum(axis=1)):
        ax.text(total, y, f" {int(total):,}", va="center", fontsize=8)
    ax.set(title="Top 20 error patterns across projects (primary error of each issue)",
           xlabel="issues whose primary error is this type", ylabel="error type")
    ax.legend(title="project", ncol=2, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "2_error_pattern_frequency.png")
    plt.close(fig)


def chart_rca_accuracy(res: Path, out: Path, target: float = 0.70):
    d = _load(res, "rca_eval")
    if not d:
        return
    bc = pd.DataFrame(d["by_category"]).T
    bc = bc[bc.n >= 1].sort_values("accuracy")
    x = np.arange(len(bc))
    fig, ax = plt.subplots(figsize=(11, 6))
    w = 0.38
    ax.bar(x - w / 2, bc.accuracy.astype(float), w, label="diagnosis accuracy (match + 0.5 partial)", color=PALETTE[0])
    ax.bar(x + w / 2, bc.useful.astype(float), w, label="rated useful", color=PALETTE[1])
    ax.axhline(target, ls="--", color="crimson")
    ax.text(len(bc) - 0.5, target + 0.015, f"target {target:.0%}", color="crimson", ha="right")
    for i, n in enumerate(bc.n):
        ax.text(i, 0.02, f"n={int(n)}", ha="center", fontsize=8, color="white")
    ax.set_xticks(x, [c.replace("_", "\n") for c in bc.index], fontsize=9)
    ax.set(title=f"Root cause accuracy by category (LLM-as-judge vs actual resolution, n={int(bc.n.sum())})",
           ylabel="share of issues", ylim=(0, 1.08))
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "3_root_cause_accuracy_by_category.png")
    plt.close(fig)


def chart_relevance_heatmap(res: Path, out: Path):
    d = _load(res, "rca_eval")
    if not d:
        return
    bc = pd.DataFrame(d["by_category"]).T
    cols = {"template": "category template", "similar_fix": "similar-ticket fixes", "rca_steps": "root-cause steps",
            "overall": "overall suggestion", "similar_quality": "similar tickets related"}
    hm = bc[list(cols)].astype(float).rename(columns=cols)
    hm.index = [f"{c} (n={int(n)})" for c, n in zip(hm.index, bc.n)]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    sns.heatmap(hm, annot=True, fmt=".0%", cmap=SEQ + "_r" if False else "RdYlGn", vmin=0, vmax=1, ax=ax,
                cbar_kws={"label": "judged relevant (target 80% overall)"}, linewidths=0.5)
    ax.set(title="Resolution suggestion relevance by category and suggestion type", xlabel="suggestion type",
           ylabel="category")
    fig.tight_layout()
    fig.savefig(out / "4_resolution_relevance_heatmap.png")
    plt.close(fig)


def chart_funnel(db, out: Path):
    df = _df(db, "SELECT impact_level, status FROM resolution_action")
    if df.empty:
        return
    stages = ["created", "approved", "executed", "successful"]
    rows = []
    for lvl in ["LOW", "MEDIUM", "HIGH"]:
        s = df[df.impact_level == lvl].status
        created = len(s)
        approved = s.isin(["auto_approved", "approved", "executed", "failed", "reverted"]).sum()
        executed = s.isin(["executed", "failed", "reverted"]).sum()
        ok = s.isin(["executed", "reverted"]).sum()
        rows.append([lvl, created, approved, executed, ok])
    f = pd.DataFrame(rows, columns=["impact"] + stages).set_index("impact")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=False)
    for ax, (lvl, r), c in zip(axes, f.iterrows(), [PALETTE[0], PALETTE[1], PALETTE[3]]):
        vals = r.values.astype(float)
        mx = max(vals.max(), 1)
        for i, (st, v) in enumerate(zip(stages, vals)):
            ax.barh(len(stages) - 1 - i, v / mx, left=(1 - v / mx) / 2, color=c, edgecolor="grey")
            ax.text(0.5, len(stages) - 1 - i, f"{st}: {int(v)}" + (f" ({v / vals[0]:.0%})" if vals[0] and i else ""),
                    ha="center", va="center", fontsize=9)
        ax.set(title=f"{lvl} impact" + (" (auto-approved)" if lvl == "LOW" else " (human approval)"), xlim=(0, 1),
               xticks=[], yticks=[])
        ax.grid(False)
    fig.suptitle("Approval workflow funnel by impact level: created -> approved -> executed -> successful", fontsize=13)
    fig.text(0.5, 0.01, "successful = executed without a stale-check failure; HIGH actions execute only after a "
                        "named human approves", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out / "5_approval_workflow_funnel.png")
    plt.close(fig)


def chart_radar(res: Path, db, out: Path):
    from ..reporting import HealthTracker
    d = _load(res, "project_health") or {}
    if not d:
        return
    cols = ["bug rate (inverted)", "resolution speed", "classification accuracy", "KB coverage", "fix rate"]
    projects = list(d)
    fig = plt.figure(figsize=(11, 8))
    ax = plt.subplot(111, polar=True)
    ang = np.linspace(0, 2 * np.pi, len(cols), endpoint=False).tolist()
    ang += ang[:1]
    for p, c in zip(projects, PROJECT_COLORS):
        v = [d[p][k] for k in cols]
        ax.plot(ang, v + v[:1], color=c, lw=1.6, label=p)
        ax.fill(ang, v + v[:1], color=c, alpha=0.06)
    ax.set_xticks(ang[:-1], cols)
    ax.set_ylim(0, 1)
    ax.set_title("Project health comparison (2024 bugs; 1 = best on each axis)", pad=22)
    ax.legend(loc="center left", bbox_to_anchor=(1.12, 0.5), fontsize=9, title="project")
    ax.tick_params(axis="x", pad=14)
    fig.tight_layout()
    fig.savefig(out / "6_project_health_radar.png")
    plt.close(fig)
    _ = HealthTracker


def project_health_axes(db, projects: list[str], start: str = "2024-01-01", end: str = "2024-11-07") -> dict:
    df = _df(db, f"""SELECT project_key p, issuetype, resolution, created_at, resolved_at, classification_confidence c,
                     signature_hash FROM jira_issue WHERE created_at >= '{start}' AND created_at < '{end}'""")
    sig = _df(db, "SELECT signature_hash, known_cause IS NOT NULL k FROM error_signature")
    acc = {}
    cls = Path(__file__).resolve().parents[3] / "results" / "classification_eval_final.json"
    if cls.exists():      # per-project classification accuracy from the labelled evaluation sample
        acc = json.loads(cls.read_text()).get("by_project_accuracy", {})
    known = dict(zip(sig.signature_hash, sig.k))
    out = {}
    for p in projects:
        x = df[df.p == p]
        bugs = x[x.issuetype == "Bug"]
        res = bugs.dropna(subset=["resolved_at"])
        days = (pd.to_datetime(res.resolved_at) - pd.to_datetime(res.created_at)).dt.total_seconds() / 86400
        sigs = bugs.signature_hash.dropna()
        out[p] = {"bug rate (inverted)": round(1 - len(bugs) / max(len(x), 1), 3),
                  "resolution speed": round(float(np.clip(1 - (days.median() if len(days) else 90) / 90, 0, 1)), 3),
                  "classification accuracy": acc.get(p, round(float(bugs.c.mean()) if len(bugs) else 0, 3)),
                  "KB coverage": round(float(np.mean([known.get(s, False) for s in sigs])) if len(sigs) else 0, 3),
                  "fix rate": round(float((bugs.resolution == "Fixed").mean()) if len(bugs) else 0, 3),
                  "n_issues": int(len(x)), "n_bugs": int(len(bugs))}
    return out


def make_all(res: Path, out: Path, db) -> None:
    from ..config import get_settings
    out.mkdir(parents=True, exist_ok=True)
    (res / "project_health.json").write_text(json.dumps(project_health_axes(db, get_settings().projects), indent=2))
    chart_classification(db, out)
    chart_error_patterns(db, out)
    chart_rca_accuracy(res, out)
    chart_relevance_heatmap(res, out)
    chart_funnel(db, out)
    chart_radar(res, db, out)
    print("charts:", sorted(p.name for p in out.glob("*.png")))
