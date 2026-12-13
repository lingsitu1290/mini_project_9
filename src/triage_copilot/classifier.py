"""13-category issue taxonomy: keyword -> pattern -> component -> LLM fallback.

Confidence follows the spec:
  * high   (> 0.9)    a strong keyword (usually an exception type or an unambiguous
                      phrase such as "deadlock" or "OutOfMemoryError") in the summary
                      or the extracted errors;
  * medium (0.6-0.9)  weaker regex patterns or the JIRA component;
  * low    (< 0.6)    the LLM's choice for ambiguous issues (no rule evidence, or
                      rules that disagree).

CATEGORY_DEFINITIONS is shared with the LLM prompt and with the gold-labelling
prompt used in evaluation, so "memory" or "api_interface" mean the same thing to
the rules, the LLM and the judge.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .models import CATEGORIES, Classification, Confidence, LLMClassification
from .text_analysis import analyze

CATEGORY_DEFINITIONS = {
    "data_processing": "wrong or lost results while transforming/querying data: SQL/query planning, joins, "
                       "aggregations, windows, type coercion, null handling, stream processing semantics "
                       "(watermarks, exactly-once), incorrect output",
    "concurrency": "races, deadlocks, thread-safety, locking, ordering between threads/processes, "
                   "ConcurrentModificationException, leader election races",
    "configuration": "a configuration property is ignored, wrong, misnamed, has a bad default, is not "
                     "propagated, or the system misbehaves because of a setting",
    "memory": "OutOfMemoryError, heap/off-heap/direct memory, GC overhead, memory leaks, memory accounting",
    "networking": "connections, sockets, RPC transport, timeouts between nodes, DNS/hostnames, ports, "
                  "connection refused/reset, network partitions",
    "api_interface": "public API, CLI, REST endpoint or UI behaves differently from its contract: wrong "
                     "return value, missing method, bad error message, usability of an interface",
    "compatibility": "breakage across versions or environments: upgrades, Java/Scala/Python/Hadoop "
                     "versions, ClassNotFound/NoSuchMethod, wire/format compatibility, dependency conflicts",
    "security": "authentication, authorization, Kerberos, SSL/TLS, ACLs, tokens, encryption, CVEs, "
                "permission checks",
    "performance": "slowness, latency, throughput, excessive CPU/IO, scalability, inefficient algorithms "
                   "(not memory exhaustion)",
    "storage": "files on disk/HDFS/object stores, blocks, compaction, WAL, data corruption or loss at rest, "
               "disk space, file formats on disk (ORC/Parquet files), metadata stores",
    "serialization": "serializing/deserializing objects or records: Kryo, Avro, Protobuf, Thrift, Java "
                     "serialization, SerDe, JSON/codec encoding errors",
    "deployment": "build, packaging, installation, startup scripts, service management, Docker/Kubernetes/"
                  "YARN deployment, cluster provisioning (Ambari), tests and CI infrastructure",
    "documentation": "documentation, javadoc, website, README, examples, typos in docs or messages",
}

# strong evidence: one hit is enough (high confidence)
KEYWORDS: dict[str, list[str]] = {
    "memory": [r"OutOfMemoryError", r"\bOOM\b", r"heap space", r"GC overhead limit", r"memory leak",
               r"Direct buffer memory", r"Metaspace", r"off-?heap memory", r"leaks? memory"],
    "concurrency": [r"\bdeadlock", r"race condition", r"ConcurrentModificationException", r"thread[- ]safe",
                    r"thread safety", r"\blivelock", r"data race", r"\bracy\b", r"\brace\b"],
    "networking": [r"Connection refused", r"SocketTimeoutException", r"\bConnectException", r"UnknownHostException",
                   r"Connection reset", r"Broken pipe", r"NoRouteToHostException", r"ClosedChannelException",
                   r"network partition", r"SocketException"],
    "compatibility": [r"ClassNotFoundException", r"NoClassDefFoundError", r"NoSuchMethodError",
                      r"IncompatibleClassChangeError", r"UnsupportedClassVersionError", r"NoSuchFieldError",
                      r"backward[s]? compatib", r"binary compatib", r"incompatib", r"\bJDK ?\d+\b", r"Java ?1[1-9]\b",
                      r"Scala 2\.1[0-3]", r"Python 3\.\d+"],
    "security": [r"Kerberos", r"\bSSL\b", r"\bTLS\b", r"\bCVE-\d+", r"vulnerab", r"AccessControlException",
                 r"\bACLs?\b", r"keytab", r"\bSASL\b", r"authenticat", r"authoriz", r"delegation token", r"encrypt"],
    "serialization": [r"NotSerializableException", r"InvalidClassException", r"StreamCorruptedException",
                      r"\bKryo\b", r"\bserializ", r"\bdeserializ", r"SerializationException", r"\bSerDe\b",
                      r"\bProtobuf\b", r"\bAvro\b", r"\bThrift\b"],
    "documentation": [r"\bjavadocs?\b", r"\bdocs?\b", r"documentation", r"\btypos?\b", r"\bREADME\b", r"website"],
    "performance": [r"\bslow(?:er|ness|ly)?\b", r"performance", r"\blatency\b", r"throughput", r"takes (?:too )?long",
                    r"high CPU", r"\bspeed ?up\b", r"\bbottleneck"],
    "configuration": [r"\bconfig(?:uration)? (?:property|key|option|parameter|setting)", r"misconfigur",
                      r"default value", r"-site\.xml", r"\.properties\b", r"\bconf(?:ig)? (?:is|are) (?:ignored|not)"],
    "deployment": [r"\binstall(?:ation|er)?\b", r"\bpackaging\b", r"\bdocker", r"kubernetes|\bk8s\b", r"\bmaven\b",
                   r"\bpom\.xml\b", r"\bbuild (?:fails?|failure|broken)", r"\bRPM\b", r"\bdeb(?:ian)? package",
                   r"start(?:up)? script", r"\bAmbari (?:agent|server)"],
}

# weaker evidence: summed, medium confidence
PATTERNS: dict[str, list[str]] = {
    "memory": [r"\bmemory\b", r"\bheap\b", r"\bGC\b", r"garbage collect", r"\bleak"],
    "concurrency": [r"\block(?:s|ing|ed)?\b", r"\bthreads?\b", r"synchroniz", r"\bconcurren", r"\batomic",
                    r"\bhangs?\b", r"\bstuck\b", r"\bmutex", r"\bvolatile\b"],
    "networking": [r"\btimeout|timed out", r"\bsocket", r"\bnetwork", r"\bRPC\b", r"\bport\b", r"\bhostname",
                   r"\bDNS\b", r"\bnetty\b", r"\bconnection"],
    "configuration": [r"\bconfig", r"\bproperty\b", r"\bproperties\b", r"\bsetting", r"\bparameter", r"\boption\b",
                      r"\bflag\b"],
    "performance": [r"\bfaster\b", r"\boptimi[sz]", r"\befficien", r"\bCPU\b", r"\bperf\b", r"\bbenchmark"],
    "storage": [r"\bdisk\b", r"\bfiles?\b", r"\bHDFS\b", r"\bblocks?\b", r"\bcompaction", r"\bSSTables?\b", r"\bWAL\b",
                r"\bcorrupt", r"\bsnapshot", r"\bmetastore", r"\bORC\b", r"\bParquet\b", r"\bdatanode", r"\bnamenode",
                r"\bregions?\b", r"\bHFile", r"\bfsync", r"\bdirectory"],
    "serialization": [r"\bencod", r"\bdecod", r"\bcodec", r"\bJSON\b", r"\bschema\b"],
    "data_processing": [r"\bquery\b", r"\bjoin", r"\baggregat", r"\bSQL\b", r"\bDataFrame", r"\bDataset\b",
                        r"wrong result", r"incorrect result", r"\bwindow", r"\bwatermark", r"\bpartition",
                        r"\bshuffle", r"\bUDF\b", r"\bcast\b", r"\bNULLs?\b", r"\bdecimal", r"\btimestamp",
                        r"\bstream", r"\bcheckpoint", r"\bplanner", r"\boptimizer", r"\bexpression"],
    "api_interface": [r"\bAPI\b", r"\bREST\b", r"\binterface\b", r"\bCLI\b", r"\bcommand[- ]line", r"\bweb ?UI\b",
                      r"\bUI\b", r"\bendpoint", r"\bmethod\b", r"\bpublic\b", r"\breturns?\b", r"error message",
                      r"\bshell\b", r"\bclient\b"],
    "deployment": [r"\bbuild\b", r"\bdeploy", r"\bupgrade", r"\bservice\b", r"\bscript", r"\bYARN\b", r"\bjars?\b",
                   r"\bdependenc", r"\btests?\b", r"\bflaky\b", r"\bCI\b", r"\bjenkins"],
    "compatibility": [r"\bversion", r"\bupgrad", r"\bmigrat", r"\bdeprecat", r"\bhadoop ?[23]\b"],
    "security": [r"\bsecur", r"\bpermission", r"\btoken", r"\bcredential", r"\bpassword", r"\bprincipal\b"],
    "documentation": [r"\bguide\b", r"\bexample", r"\bcomment\b", r"\bmisleading"],
}

COMPONENTS: list[tuple[str, str]] = [
    (r"doc", "documentation"), (r"security|auth|kerberos|ssl", "security"), (r"sql|optimizer|planner|query|table|"
     r"\bcbo\b|vectoriz|udf|parser", "data_processing"), (r"serde|serial|avro|thrift", "serialization"),
    (r"build|packag|install|deploy|docker|kubernetes|yarn|test|infra|ci\b|scripts?|ambari", "deployment"),
    (r"network|rpc|ipc|netty|transport", "networking"), (r"storage|hdfs|compaction|sstable|wal|regionserver|"
     r"hfile|orc|parquet|metastore|file", "storage"), (r"conf", "configuration"), (r"ui\b|web|rest|cli|shell|api|"
     r"client", "api_interface"), (r"memory", "memory"), (r"perf", "performance"),
]

_KW = {c: [re.compile(p, re.IGNORECASE) for p in ps] for c, ps in KEYWORDS.items()}
_PT = {c: [re.compile(p, re.IGNORECASE) for p in ps] for c, ps in PATTERNS.items()}
_CM = [(re.compile(p, re.IGNORECASE), c) for p, c in COMPONENTS]

PROMPT = """You are triaging a bug report for the Apache {project} project. Classify it into exactly one category.

Categories:
{definitions}

Issue {key} ({issuetype}, priority {priority})
Summary: {summary}
Components: {components}
Errors extracted from the description: {errors}
Description (truncated):
{description}

Rule-based hints (may be wrong): {hints}

Choose the category describing the *nature of the defect* (what is broken), not the component it lives in.
Return the category, a 0-1 confidence and one sentence of reasoning."""


@dataclass
class ClassifierConfig:
    summary_weight: float = 3.0
    error_weight: float = 3.0
    description_weight: float = 1.0
    keyword_margin: float = 2.0          # keyword decision needs this lead over the runner-up
    pattern_min: float = 3.0             # min pattern score for a pattern decision
    pattern_margin: float = 1.5
    llm_fallback: bool = True
    llm_below: float = 0.75              # rule confidence below this -> ask the LLM (0.6 -> 0.75, see ITERATION_LOG)
    use_components: bool = True


class IssueClassifier:
    def __init__(self, llm=None, config: ClassifierConfig | None = None):
        self.llm = llm
        self.cfg = config or ClassifierConfig()

    # ------------------------------------------------------------------ rules
    def rule_scores(self, summary: str, description: str | None, components: list[str] | None = None,
                    issuetype: str | None = None) -> tuple[dict[str, float], dict[str, float], dict[str, list[str]]]:
        c = self.cfg
        desc = (description or "")[:6000]
        errs = " ".join(e.text() for e in analyze(desc).errors[:8])
        kw = {k: 0.0 for k in CATEGORIES}
        pt = {k: 0.0 for k in CATEGORIES}
        ev: dict[str, list[str]] = {k: [] for k in CATEGORIES}
        for cat, rxs in _KW.items():
            for rx in rxs:
                for text, w, where in ((summary, c.summary_weight, "summary"), (errs, c.error_weight, "errors"),
                                       (desc, c.description_weight, "description")):
                    if text and (m := rx.search(text)):
                        kw[cat] += w
                        ev[cat].append(f"keyword '{m.group(0)}' in {where}")
        for cat, rxs in _PT.items():
            for rx in rxs:
                for text, w, where in ((summary, c.summary_weight, "summary"), (desc, c.description_weight * 0.5,
                                                                                "description")):
                    if text and (m := rx.search(text)):
                        pt[cat] += w
                        ev[cat].append(f"pattern '{m.group(0)}' in {where}")
        if c.use_components:
            for comp in components or []:
                for rx, cat in _CM:
                    if rx.search(comp):
                        pt[cat] += 2.0
                        ev[cat].append(f"component '{comp}'")
                        break
        if issuetype == "Documentation":
            kw["documentation"] += 5.0
            ev["documentation"].append("issuetype Documentation")
        return kw, pt, ev

    def classify_rules(self, summary: str, description: str | None, components: list[str] | None = None,
                       issuetype: str | None = None) -> Classification:
        c = self.cfg
        kw, pt, ev = self.rule_scores(summary, description, components, issuetype)
        total = {k: kw[k] * 2 + pt[k] for k in CATEGORIES}
        ranked = sorted(total, key=total.get, reverse=True)
        top, second = ranked[0], ranked[1]
        kw_rank = sorted(kw, key=kw.get, reverse=True)
        scores = {k: round(v, 2) for k, v in total.items() if v}
        if kw[kw_rank[0]] > 0 and kw[kw_rank[0]] - kw[kw_rank[1]] >= c.keyword_margin and kw_rank[0] == top:
            lead = kw[top] - kw[kw_rank[1]]
            conf = min(0.99, 0.91 + 0.02 * lead)
            return Classification(category=top, confidence=conf, level=Confidence.high, method="keyword",
                                  evidence=ev[top][:5], scores=scores)
        if total[top] >= c.pattern_min and total[top] - total[second] >= c.pattern_margin:
            lead = (total[top] - total[second]) / max(total[top], 1e-9)
            conf = round(0.6 + 0.29 * min(1.0, lead), 3)
            method = "component" if any(e.startswith("component") for e in ev[top]) and kw[top] == 0 and \
                not any(e.startswith("pattern") for e in ev[top]) else "pattern"
            return Classification(category=top, confidence=conf, level=Confidence.medium, method=method,
                                  evidence=ev[top][:5], scores=scores)
        conf = 0.3 if total[top] == 0 else round(min(0.55, 0.3 + 0.05 * total[top]), 3)
        return Classification(category=top if total[top] else "data_processing", confidence=conf,
                              level=Confidence.low, method="default", evidence=ev[top][:5], scores=scores)

    # ------------------------------------------------------------------ full classifier
    def classify(self, summary: str, description: str | None = None, components: list[str] | None = None,
                 issuetype: str | None = None, project: str = "", key: str = "", priority: str | None = None,
                 use_llm: bool | None = None) -> Classification:
        rules = self.classify_rules(summary, description, components, issuetype)
        use_llm = self.cfg.llm_fallback if use_llm is None else use_llm
        if not use_llm or self.llm is None or rules.confidence >= self.cfg.llm_below:
            return rules
        hints = ", ".join(f"{k}={v}" for k, v in sorted(rules.scores.items(), key=lambda x: -x[1])[:3]) or "none"
        errs = [e.text()[:150] for e in analyze(description).errors[:4]]
        prompt = PROMPT.format(project=project or "?", key=key or "?", issuetype=issuetype or "?",
                               priority=priority or "?", summary=summary, components=", ".join(components or []) or "-",
                               errors="; ".join(errs) or "none", description=(description or "")[:1800],
                               hints=hints, definitions="\n".join(f"- {k}: {v}" for k, v in CATEGORY_DEFINITIONS.items()))
        try:
            out = self.llm.structured(prompt, LLMClassification)
        except Exception:
            return rules
        # spec: LLM guesses are low-confidence (< 0.6)
        conf = round(0.3 + 0.29 * out.confidence, 3)
        return Classification(category=out.category, confidence=conf, level=Confidence.low, method="llm",
                              evidence=[out.reason[:300]] + rules.evidence[:2], scores=rules.scores)
