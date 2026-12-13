"""Issue text analysis: error extraction, stack traces, comment mining, normalisation.

Everything here is deterministic (regex + rules), so it is fast enough to run on
all 265k issues and 1.6M comments at load time, and its precision can be
measured against labelled samples (scripts/evaluate.py text).

What counts as an "error message" (the unit the precision target is measured on):
  * a Java/Scala/Python exception or error type, optionally with its message
    (``java.io.IOException: Broken pipe``, ``NullPointerException``, ``KeyError: 'x'``);
  * a log line at ERROR/FATAL level (``2020-01-01 ... ERROR [main] Foo: msg``);
  * a Hive/CLI ``FAILED: ...`` line and explicit error/exit/return codes.
Exception names that appear as *code* rather than as a reported error
(``catch (IOException e)``, ``throws IOException``, ``import ...Exception``,
``new FooException(``, ``extends``, ``.class``) are not errors and are skipped.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field

# ----------------------------------------------------------------------------- regexes
_IDENT = r"[A-Za-z_$][\w$]*"
# qualified or bare exception/error type: org.apache.Foo$BarException, OutOfMemoryError, KeyError
EXC_TYPE = rf"(?:{_IDENT}\.)*[A-Z][\w$]*(?:Exception|Error|Throwable|Failure|Fault)\b"
EXC_RE = re.compile(rf"(?P<type>{EXC_TYPE})(?P<msg>:[^\n]{{0,300}})?")
# code contexts where an exception type is *not* a reported error
CODE_CONTEXT_RE = re.compile(
    r"(?:catch\s*\(\s*(?:final\s+)?(?:[\w.$]+\s*\|\s*)*|throws\s+(?:[\w.$]+\s*,\s*)*|import\s+(?:static\s+)?|"
    r"new\s+|extends\s+|implements\s+|instanceof\s+|@throws\s+|@exception\s+|except\s+(?:\(\s*)?|"
    r"raise\s+|class\s+|expected\s*=\s*|assertThrows\(\s*|<\s*|\(\s*Class<[^>]*>\s*)$")
CODE_SUFFIX_RE = re.compile(r"^(?:\.class\b|\.[\w$<>]+\(|\$|\s*\(|\s*>|\s+\w+\s*[=;)]|::)")
# words that end in Error/Exception but are not error types
NOT_ERRORS = {"TypeError", "Error", "Exception", "Throwable", "Failure", "Fault"}  # bare words: too generic
NOT_ERRORS_PREFIX = ("Test", "Mock", "Fake")

STACK_FRAME_RE = re.compile(r"\bat\s+[\w$.<>/]+\.[\w$<>]+\((?:[\w$.\- ]+\.(?:java|scala|kt|groovy)(?::\d+)?|"
                            r"Native Method|Unknown Source|[\w$.\- ]*:\d+)\)")
PY_TRACE_RE = re.compile(r"Traceback \(most recent call last\):")
PY_FRAME_RE = re.compile(r'File "[^"]+", line \d+')
CAUSED_BY_RE = re.compile(rf"Caused by:\s*({EXC_TYPE})(:[^\n]{{0,300}})?")
LOG_ERROR_RE = re.compile(r"^[^\n]{0,80}?(?:\b|\[)(?P<level>ERROR|FATAL|SEVERE)(?:\]|\b)[ :\-\]\[]+(?P<msg>[^\n]{5,300})$",
                          re.MULTILINE)
FAILED_RE = re.compile(r"^\s*(?P<msg>FAILED: [^\n]{5,300})$", re.MULTILINE)
CODE_RE = re.compile(r"\b(?P<msg>(?:return|exit|error|status) code[ :=]+-?\d+|errno[ :=]+\d+|"
                     r"HTTP(?:/\d\.\d)? (?:4|5)\d\d\b[^\n]{0,60}|SQLSTATE[ :=]+\w+)", re.IGNORECASE)
PY_EXC_LINE_RE = re.compile(rf"^(?P<type>(?:{_IDENT}\.)*[A-Z]\w*(?:Error|Exception))(?P<msg>:[^\n]{{0,300}})?$",
                            re.MULTILINE)

# comment mining
FIX_RE = re.compile(
    r"\b(?:committed|commited|pushed (?:to|into)|merged (?:to|into|in)|fixed (?:in|by|via|with)|"
    r"resolved (?:in|by|via)|patch (?:attached|available|committed|looks good|lgtm)|attached (?:a |the )?patch|"
    r"pull request|github\.com/apache/[\w-]+/pull/\d+|\bPR\b|the fix (?:is|was)|fix(?:ed)? (?:it|this) by|"
    r"workaround|work around|as a workaround|backport(?:ed)?|cherry[- ]pick(?:ed)?)", re.IGNORECASE)
ROOT_CAUSE_RE = re.compile(
    r"\b(?:root cause|the cause (?:is|was|of)|is caused by|was caused by|caused by the|"
    r"the (?:problem|issue|bug) (?:is|was) (?:that|in|due|because|caused)|this (?:happens|occurs|fails) (?:because|when)|"
    r"the reason (?:is|was|for)|due to (?:a|the) (?:bug|race|missing|wrong|incorrect)|(?:it|this) (?:is|was) because|"
    r"race condition|deadlock between|(?:it|this) looks like (?:a|the) (?:bug|problem|issue) (?:in|with))",
    re.IGNORECASE)
BOT_RE = re.compile(
    r"^\s*(?:\|\s*-1 overall|\| \+1 overall|:(?:red|green|broken|confetti)_?\w*:|"
    r"(?:SUCCESS|FAILURE|ABORTED|UNSTABLE): Integrated in|Integrated in Jenkins build|"
    r"GitHub user \S+ (?:opened|commented)|Github user \S+ commented|\S+ commented on (?:pull request|PR)|"
    r"\S+ opened a new pull request|\S+ closed pull request|(?:Test|Merged) build #?\d+|"
    r"Commit [0-9a-f]{7,40} in \S+'s branch|FAILURE: Integrated|Hi @?\S+, thanks for the contribution|"
    r"\{color:(?:red|green)\}[-+]1 overall|Refer to this link for build results|"
    r"Hudson-commit|SUCCESS: Integrated|ASF GitHub Bot|\*\*\[Test build|"
    r"I've updated the patch|Hadoop QA|User .?[\w.\-]+.? has created a pull request for this issue|"
    r"Issue resolved by pull request \d+)", re.IGNORECASE)

# normalisation (signatures)
_NORM_SUBS = [
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I), "{uuid}"),
    (re.compile(r"\b\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:[.,]\d+)?Z?\b"), "{ts}"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b"), "{ip}"),
    (re.compile(r"\b0x[0-9a-f]+\b|\b[0-9a-f]{12,}\b", re.I), "{hex}"),
    (re.compile(r"(?:[A-Za-z]:)?(?:/[\w.\-${}]+){2,}/?"), "{path}"),
    (re.compile(r"\b[\w.\-]+:\d{2,5}\b"), "{host}"),
    (re.compile(r"'[^']{1,80}'|\"[^\"]{1,80}\"|`[^`]{1,80}`"), "{str}"),
    (re.compile(r"\b(?:attempt|application|container|job|task|blk|block|region|session|partition)_[\w\-]+", re.I),
     "{id}"),
    (re.compile(r"\b\d+(?:\.\d+)*\b"), "{n}"),
]
_WS = re.compile(r"\s+")


@dataclass
class ExtractedError:
    kind: str                       # exception | log_error | failed | code | python
    error_type: str                 # e.g. java.lang.NullPointerException / ERROR / FAILED
    message: str = ""               # text after the type, trimmed
    root_cause: bool = False        # came from a "Caused by:" line
    line: str = ""

    @property
    def short_type(self) -> str:
        return self.error_type.rsplit(".", 1)[-1].split("$")[-1]

    def text(self) -> str:
        return f"{self.error_type}: {self.message}" if self.message else self.error_type


@dataclass
class TextAnalysis:
    errors: list[ExtractedError] = field(default_factory=list)
    has_stacktrace: bool = False
    stack_frames: list[str] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)
    config_keys: list[str] = field(default_factory=list)

    @property
    def has_error(self) -> bool:
        return bool(self.errors)

    @property
    def primary_error(self) -> ExtractedError | None:
        """The deepest 'Caused by' exception if any (usually the real cause), else the first error."""
        exc = [e for e in self.errors if e.kind in ("exception", "python")]
        roots = [e for e in exc if e.root_cause]
        return roots[-1] if roots else (exc[0] if exc else (self.errors[0] if self.errors else None))


# ----------------------------------------------------------------------------- extraction
def _is_code_context(text: str, start: int, end: int, name: str) -> bool:
    before = text[max(0, start - 60):start]
    after = text[end:end + 30]
    if CODE_CONTEXT_RE.search(before) or CODE_SUFFIX_RE.match(after):
        return True
    # javadoc / annotations / generics usage: Foo<SomeException>, List<Error>
    return before.endswith("<") or before.endswith("@")


def _valid_type(t: str) -> bool:
    short = t.rsplit(".", 1)[-1]
    if short in NOT_ERRORS or short.startswith(NOT_ERRORS_PREFIX):
        return False
    if t.startswith(("java.lang.Error", "org.junit")) and short in ("Error",):
        return False
    # a lower-case-only "error" token or names like "Exception" handled above; need >= 2 chars before suffix
    m = re.match(r"(.*?)(Exception|Error|Throwable|Failure|Fault)$", short)
    return bool(m and len(m.group(1)) >= 2)


def extract_errors(text: str | None) -> list[ExtractedError]:
    if not text:
        return []
    out: list[ExtractedError] = []
    seen: set[tuple[str, str]] = set()

    short_seen: set[str] = set()

    def add(e: ExtractedError):
        k = (e.short_type, e.message[:120])
        # "java.io.IOException" and a later bare "IOException" (no message) are the same error
        if k in seen or (not e.message and e.kind in ("exception", "python") and e.short_type in short_seen):
            return
        seen.add(k)
        short_seen.add(e.short_type)
        out.append(e)

    frame_spans = [m.span() for m in STACK_FRAME_RE.finditer(text)]

    def in_frame(pos: int) -> bool:
        return any(a <= pos < b for a, b in frame_spans)

    for m in CAUSED_BY_RE.finditer(text):
        add(ExtractedError("exception", m.group(1), (m.group(2) or "")[1:].strip(), root_cause=True,
                           line=m.group(0)[:300]))
    for m in EXC_RE.finditer(text):
        t = m.group("type")
        if not _valid_type(t) or in_frame(m.start()) or _is_code_context(text, m.start(), m.end("type"), t):
            continue
        # "FooException" mentioned in prose only counts if Fault/Failure has a qualifier (avoid "NodeFailure")
        if t.endswith(("Failure", "Fault")) and "." not in t:
            continue
        msg = (m.group("msg") or "")[1:].strip()
        if msg.startswith(("//", "/*")):
            msg = ""
        add(ExtractedError("exception", t, msg[:300], line=text[max(0, m.start() - 20):m.end()][:300]))
    if PY_TRACE_RE.search(text):
        for m in PY_EXC_LINE_RE.finditer(text):
            if _valid_type(m.group("type")):
                add(ExtractedError("python", m.group("type"), (m.group("msg") or "")[1:].strip()[:300], line=m.group(0)))
    for m in LOG_ERROR_RE.finditer(text):
        msg = m.group("msg").strip()
        if len(re.sub(r"[^A-Za-z]", "", msg)) < 4:
            continue
        add(ExtractedError("log_error", m.group("level"), msg[:300], line=m.group(0)[:300]))
    for m in FAILED_RE.finditer(text):
        add(ExtractedError("failed", "FAILED", m.group("msg")[8:].strip()[:300], line=m.group(0)[:300]))
    for m in CODE_RE.finditer(text):
        add(ExtractedError("code", "CODE", m.group("msg").strip()[:120], line=m.group(0)))
    return out


def stack_frames(text: str | None) -> list[str]:
    if not text:
        return []
    return [m.group(0) for m in STACK_FRAME_RE.finditer(text)]


def has_stacktrace(text: str | None, min_frames: int = 2) -> bool:
    """A stack trace = >= 2 JVM frames ("at pkg.Class.method(File.java:12)") or a Python traceback."""
    if not text:
        return False
    if PY_TRACE_RE.search(text) and PY_FRAME_RE.search(text):
        return True
    return len(STACK_FRAME_RE.findall(text)) >= min_frames


CONFIG_KEY_RE = re.compile(r"\b(?:spark|hive|hbase|hadoop|dfs|yarn|mapreduce|kafka|flink|cassandra|ignite|fs|io|ipc|"
                           r"zookeeper|log4j|ambari|taskmanager|jobmanager|state|execution|table)\.[a-z][a-zA-Z0-9]*(?:[.\-_][a-z][a-zA-Z0-9]*){1,8}\b(?![.(])")


def analyze(text: str | None) -> TextAnalysis:
    t = text or ""
    frames = stack_frames(t)
    langs = []
    if frames:
        langs.append("jvm")
    if PY_TRACE_RE.search(t):
        langs.append("python")
    return TextAnalysis(errors=extract_errors(t), has_stacktrace=has_stacktrace(t), stack_frames=frames[:40],
                        languages=langs, config_keys=sorted(set(CONFIG_KEY_RE.findall(t)))[:20])


# ----------------------------------------------------------------------------- comments
@dataclass
class CommentFlags:
    contains_error: bool
    contains_stacktrace: bool
    contains_fix: bool
    contains_root_cause: bool
    is_bot: bool


def is_bot_comment(body: str | None) -> bool:
    return bool(body) and bool(BOT_RE.search(body[:400]))


def mine_comment(body: str | None) -> CommentFlags:
    b = body or ""
    bot = is_bot_comment(b)
    prose = STACK_FRAME_RE.sub(" ", b)
    prose = re.sub(r"Caused by:", " ", prose)   # a stack-trace header is not a root-cause discussion
    return CommentFlags(
        contains_error=bool(extract_errors(b)),
        contains_stacktrace=has_stacktrace(b),
        contains_fix=(not bot) and bool(FIX_RE.search(prose)),
        contains_root_cause=(not bot) and bool(ROOT_CAUSE_RE.search(prose)),
        is_bot=bot)


# ----------------------------------------------------------------------------- normalisation / signatures
def normalize(text: str | None, max_len: int = 400) -> str:
    t = (text or "")[:max_len * 3]
    for rx, rep in _NORM_SUBS:
        t = rx.sub(rep, t)
    return _WS.sub(" ", t).strip().lower()[:max_len]


def _hash(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def error_signature(analysis: TextAnalysis) -> tuple[str, str] | None:
    """(hash, pattern) for the issue's primary error: exception type + normalised message + top app frame.

    "NullPointerException in SparkContext.runJob at line 2145" and the same NPE at
    line 2210 map to one signature; a different exception type never does."""
    e = analysis.primary_error
    if e is None:
        return None
    msg = normalize(e.message, 120)
    frame = ""
    for f in analysis.stack_frames:
        m = re.match(r"at\s+([\w$.<>/]+)\.([\w$<>]+)\(", f)
        if m and not m.group(1).startswith(("java.", "javax.", "sun.", "jdk.", "scala.", "com.sun.")):
            cls = m.group(1).rsplit(".", 1)[-1].split("$")[0]
            frame = f"{cls}.{m.group(2)}"
            break
    pattern = f"{e.short_type}: {msg}" + (f" @ {frame}" if frame else "")
    return _hash(pattern), pattern


def fingerprint(summary: str | None, description: str | None = None) -> str:
    """Issue fingerprint on normalised summary (+ first error line of the description)."""
    a = analyze(description) if description else TextAnalysis()
    e = a.primary_error
    base = normalize(summary, 200) + ("|" + e.short_type if e else "")
    return _hash(base)


TOKEN_RE = re.compile(r"[a-z][a-z0-9_]{2,}")
STOP = set("the and for with that this from are was were has have not but can when into its out all any been "
           "should would could there their which will only also than then them they what while where who how why "
           "use used using get set issue bug fix fails failed error exception does doesn don't null after before "
           "via per some more most other such each new old one two may might need needs like just".split())


def tokens(text: str | None) -> set[str]:
    return {w for w in TOKEN_RE.findall((text or "").lower()) if w not in STOP}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def error_profile(texts: list[str], top: int = 20) -> list[tuple[str, int]]:
    c: Counter = Counter()
    for t in texts:
        for e in extract_errors(t):
            if e.kind in ("exception", "python"):
                c[e.short_type] += 1
    return c.most_common(top)
