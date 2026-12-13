"""Resolution Template Generator + similar-issue resolution extraction.

A suggestion combines three sources, most specific first:
  1. known issue: the signature mapper found an earlier Fixed ticket with the
     same error signature -> its root cause / fix;
  2. similar resolved tickets (time-aware hybrid retrieval) -> the fix/root-cause
     sentences from their comments;
  3. the category template (13 categories), filled with the issue's component,
     config keys and error type.
"""
from __future__ import annotations

import re

from .models import ResolutionSuggestion
from .text_analysis import analyze

RESOLUTION_TEMPLATES: dict[str, list[str]] = {
    "memory": ["Check heap/off-heap configuration for {component} (executor/task/region-server memory settings).",
               "Capture a heap dump or GC log around the failure and look for the dominant retainer.",
               "Review memory allocation patterns and look for resource leaks in {component} (unclosed iterators, caches without bounds).",
               "If the failure is OutOfMemoryError: {error}, reproduce with a smaller input and compare memory growth."],
    "concurrency": ["Review thread synchronization in {component}; identify shared mutable state touched by the failing path.",
                    "Take thread dumps during the hang/failure and check lock ordering for deadlocks.",
                    "Check for race conditions between the threads involved; add a regression test that interleaves them.",
                    "Prefer immutable state or a single owner thread over additional locks."],
    "configuration": ["Validate the configuration parameters for {component}: {config}.",
                      "Check for deprecated, misspelled or unpropagated config keys (client vs server side, defaults vs site files).",
                      "Confirm which value is actually in effect at runtime (logs / UI environment page).",
                      "Document the correct setting and add validation that fails fast on invalid values."],
    "networking": ["Verify network connectivity, DNS/hostname resolution and firewall rules between the nodes involved.",
                   "Check timeout and retry configuration for {component} (connect, request and session timeouts).",
                   "Inspect the server-side logs at the time of the {error} to see which side closed the connection.",
                   "Make the client retry with backoff on transient connection errors."],
    "api_interface": ["Compare the behaviour of {component} with its documented contract and the previous release.",
                      "Add a test that pins the expected return value / error message of the public API.",
                      "If the change is intentional, deprecate first and document the migration path."],
    "compatibility": ["Identify the versions involved (Java/Scala/Hadoop/client vs server) and reproduce on each.",
                      "Check the dependency tree for conflicting library versions (shading, classpath order) behind {error}.",
                      "Restore backward compatibility or add a compatibility shim; document the supported version matrix.",
                      "Add the failing combination to the compatibility test matrix."],
    "security": ["Check the authentication/authorization configuration for {component} (Kerberos principals, keytabs, ACLs, TLS).",
                 "Reproduce with security debug logging enabled to see which check fails.",
                 "Verify token renewal/expiry handling for long-running jobs.",
                 "If this is a vulnerability, follow the project's private security disclosure process."],
    "performance": ["Profile {component} on a reproducible workload (CPU flame graph, I/O metrics) to find the hot path.",
                    "Compare against the last release that performed well to locate the regression.",
                    "Check for unnecessary work: repeated computation, missing caching, unbounded scans, small-file overheads.",
                    "Add a benchmark to guard the fix."],
    "storage": ["Check disk space, file permissions and the health of the underlying storage for {component}.",
                "Verify file/metadata consistency (fsck, checksums, compaction state) before and after the failure.",
                "Look for partial writes or missing fsync/rename atomicity on the failing path.",
                "Add recovery handling for the corrupted or missing files."],
    "serialization": ["Identify the type that fails to (de)serialize ({error}) and the serializer in use (Kryo/Avro/Java/Protobuf).",
                      "Check schema/class version compatibility between the writer and the reader.",
                      "Register the class or provide a custom serializer; add a round-trip test."],
    "data_processing": ["Reproduce with a minimal query/job and compare the result with the expected output.",
                        "Inspect the optimized/physical plan of {component} for the rule or operator that changes the result.",
                        "Check null handling, type coercion and edge cases (empty input, skew, time zones).",
                        "Add a regression test with the minimal input."],
    "deployment": ["Check the build/packaging/installation logs for {component} and the environment (OS, Java, Python versions).",
                   "Verify scripts, service definitions and permissions used to start the service.",
                   "Reproduce in a clean environment (container) to rule out leftover state.",
                   "Fix the script or packaging and add it to CI."],
    "documentation": ["Update the documentation/javadoc for {component} to match the actual behaviour.",
                      "Add an example and link it from the relevant guide.",
                      "Have a maintainer of {component} review the wording."],
}


def fill_template(category: str, issue: dict) -> list[str]:
    a = analyze(issue.get("description"))
    comp = ", ".join(issue.get("components") or []) or issue.get("project_key", "the affected module")
    err = a.primary_error.short_type if a.primary_error else "the reported error"
    cfg = ", ".join(a.config_keys[:4]) or "the related settings"
    return [s.format(component=comp, error=err, config=cfg) for s in RESOLUTION_TEMPLATES.get(category, [])]


_STEP_SPLIT = re.compile(r"(?<=[.!?])\s+|\s\|\s")


def extract_fix_steps(excerpt: str, max_steps: int = 3) -> list[str]:
    """Turn a resolution excerpt ("[Fixed] The root cause is ... | Committed ...") into short steps."""
    text = re.sub(r"^\[[^\]]+\]\s*", "", excerpt or "")
    out = []
    for s in _STEP_SPLIT.split(text):
        s = s.strip(" |")
        if 25 <= len(s) <= 300 and not re.match(r"(?i)^(thanks|thank you|\+1|lgtm|committed|merged|pushed)", s):
            out.append(s)
        if len(out) >= max_steps:
            break
    return out


class ResolutionAdvisor:
    def __init__(self, repo, index=None, kb=None, k: int = 5):
        self.repo, self.index, self.kb, self.k = repo, index, kb, k

    rerank: bool = False          # boost candidates sharing a component / primary error type (see ITERATION_LOG)
    rerank_bonus: float = 0.05

    def similar_resolved(self, issue: dict, k: int | None = None, min_score: float = 0.0,
                         history_days: float | None = None, rerank: bool | None = None) -> list[dict]:
        """Fixed tickets created *and resolved* before this issue (optionally only the last history_days)."""
        if self.index is None:
            return []
        from datetime import timedelta
        rerank = self.rerank if rerank is None else rerank
        after = issue["created_at"] - timedelta(days=history_days) if history_days else None
        hits = self.index.search(key=issue["key"], k=(k or self.k) * (6 if rerank else 3), before=issue["created_at"],
                                 after=after, fixed_only=True, project=issue["project_key"], min_score=min_score)
        meta = self.repo.get_many([h["key"] for h in hits])
        if rerank:
            comps = set(issue.get("components") or [])
            a = analyze(issue.get("description"))
            err = a.primary_error.short_type if a.primary_error else None
        for h in hits:
            m = meta.get(h["key"], {})
            # only knowledge that existed at triage time: the ticket must have been resolved already
            h["resolved_before"] = bool(m.get("resolved_at") and m["resolved_at"] < issue["created_at"])
            h["summary"] = m.get("summary", "")
            h["resolution_excerpt"] = self.repo.resolution_excerpt(m) if m and h["resolved_before"] else None
            if rerank and m:
                bonus = 0.0
                if comps and comps & set(m.get("components") or []):
                    bonus += self.rerank_bonus
                if err:
                    b = analyze(m.get("description"))
                    if b.primary_error and b.primary_error.short_type == err:
                        bonus += self.rerank_bonus
                h["score"] = round(h["score"] + bonus, 4)
        hits = [h for h in hits if h["resolved_before"]]
        if rerank:
            hits.sort(key=lambda h: -h["score"])
        return hits[:k or self.k]

    def suggest(self, issue: dict, category: str, similar: list[dict] | None = None,
                known: dict | None = None) -> ResolutionSuggestion:
        similar = self.similar_resolved(issue) if similar is None else similar
        steps, based = [], []
        if known:
            steps += [f"Known issue (same error signature as {known['source_issue_key']}): " + s
                      for s in extract_fix_steps(known["known_cause"], 2)]
            based.append(known["source_issue_key"])
        for h in similar[:3]:
            for s in extract_fix_steps(h.get("resolution_excerpt") or "", 1):
                steps.append(f"{h['key']}: {s}")
                based.append(h["key"])
        tpl = fill_template(category, issue)
        top = similar[0]["score"] if similar else 0.0
        conf = round(min(0.95, 0.35 + 0.4 * top + (0.2 if known else 0.0)), 3)
        return ResolutionSuggestion(issue_key=issue["key"], category=category,
                                    title=f"Suggested resolution for {issue['key']} ({category})",
                                    template_steps=tpl, similar_fix_steps=steps, based_on_issues=list(dict.fromkeys(based)),
                                    confidence=conf, known_issue=known["source_issue_key"] if known else None)
