"""Root Cause Analyst: context assembly + LLM diagnosis (spec Challenge 4).

Context (all of it available at triage time, never the issue's own fix):
  issue details, triage-time comment excerpts, classification, extracted errors,
  similar *resolved* past tickets with their resolution excerpts, linked issues,
  and the signature mapper's known cause when the error signature has been seen.

The output is validated (pitfall #6): every "evidence" quote is checked against
the issue text, and the share actually found is stored as evidence_verified; the
reported confidence is scaled down when evidence cannot be verified.
"""
from __future__ import annotations

import re
import time

from .models import RootCause, RootCauseLLM
from .repository import _clean
from .text_analysis import analyze

SYSTEM = "You are a senior infrastructure engineer analyzing a bug report. Be specific and evidence-based."

PROMPT = """Project: {project_name}
Issue: {key} - {summary}
Priority: {priority}   Type: {issuetype}   Components: {components}
Description:
{description}

Errors extracted from the description: {errors}
Comments (triage-time excerpts):
{comments}
Classification: {category}
Known issue with the same error signature: {known}
Similar resolved issues:
{past_issues}
Related issues (links):
{linked_issues}

Analyze the root cause systematically:
1. What is failing?
2. Why is it failing?
3. What evidence from the description and comments supports this? (quote short exact phrases)
4. What resolution approach should be tried?

Use the similar/known issues only when they genuinely match; say so in related_issue_keys.
Confidence: how likely your root cause is correct given the evidence (0-1)."""


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


class RootCauseAnalyst:
    def __init__(self, llm, repo, max_desc: int = 3000, comment_hours: float = 72.0, max_comments: int = 6):
        self.llm, self.repo = llm, repo
        self.max_desc, self.hours, self.max_comments = max_desc, comment_hours, max_comments

    def build_context(self, issue: dict, category: str, similar: list[dict], known: dict | None = None,
                      include_comments: bool = True, include_links: bool = True) -> tuple[str, str]:
        comments = self.repo.triage_comments(issue, self.hours, self.max_comments) if include_comments else []
        ctext = "\n".join(f"- {_clean(c['body'], 500)}" for c in comments) or "(none at triage time)"
        links = []
        if include_links:
            for l in self.repo.links(issue["key"])[:8]:
                links.append(f"- {l['relation'] or l['link_type']} {l['target_key']} "
                             f"({l['target_issuetype']}, {l['target_status']})")
        past = []
        for h in similar:
            past.append(f"- {h['key']} (similarity {h['score']:.2f}): {h.get('summary', '')[:160]}\n"
                        f"  how it was resolved: {(h.get('resolution_excerpt') or 'n/a')[:350]}")
        errs = [e.text()[:160] for e in analyze(issue.get("description")).errors[:5]]
        kn = (f"{known['source_issue_key']}: {known['summary'][:120]} -> {known['known_cause'][:300]}"
              if known else "none")
        prompt = PROMPT.format(project_name=issue.get("project_name") or issue["project_key"], key=issue["key"],
                               summary=issue["summary"], priority=issue.get("priority"), issuetype=issue.get("issuetype"),
                               components=", ".join(issue.get("components") or []) or "-",
                               description=_clean(issue.get("description") or "", self.max_desc) or "(empty)",
                               errors="; ".join(errs) or "none", comments=ctext, category=category, known=kn,
                               past_issues="\n".join(past) or "(none found)",
                               linked_issues="\n".join(links) or "(none)")
        evidence_text = (issue["summary"] + "\n" + (issue.get("description") or "") + "\n" +
                         "\n".join(c["body"] for c in comments))
        return prompt, evidence_text

    @staticmethod
    def verify_evidence(evidence: list[str], source: str) -> float:
        if not evidence:
            return 0.0
        src = _norm(source)
        ok = 0
        for q in evidence:
            n = _norm(q.strip('"\' '))
            words = n.split()
            if not words:
                continue
            # accept an exact normalised substring, or >= 80% of a long quote's 4-grams present
            if n in src:
                ok += 1
            elif len(words) >= 6:
                grams = [" ".join(words[i:i + 4]) for i in range(len(words) - 3)]
                if sum(g in src for g in grams) / len(grams) >= 0.8:
                    ok += 1
        return ok / len(evidence)

    def diagnose(self, issue: dict, category: str, similar: list[dict], known: dict | None = None,
                 **ctx_kw) -> RootCause:
        t0 = time.perf_counter()
        prompt, src = self.build_context(issue, category, similar, known, **ctx_kw)
        out: RootCauseLLM = self.llm.structured(prompt, RootCauseLLM, system=SYSTEM)
        verified = self.verify_evidence(out.evidence, src)
        conf = round(out.confidence * (0.5 + 0.5 * verified), 3)
        return RootCause(**{**out.model_dump(), "confidence": conf}, issue_key=issue["key"], category=category,
                         seconds=round(time.perf_counter() - t0, 3), context_chars=len(prompt),
                         used_similar=[h["key"] for h in similar], evidence_verified=round(verified, 3))
