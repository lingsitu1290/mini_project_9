"""Unit tests for the Issue Text Analyzer's deterministic core."""
from triage_copilot.text_analysis import (analyze, error_signature, extract_errors, fingerprint, has_stacktrace,
                                          mine_comment, normalize)


def types(text):
    return [e.short_type for e in extract_errors(text)]


def test_extracts_qualified_exception_with_message():
    e = extract_errors("Fails with java.io.IOException: Broken pipe while writing")[0]
    assert e.error_type == "java.io.IOException" and e.message.startswith("Broken pipe")


def test_code_contexts_are_not_errors():
    code = "try { x(); } catch (IOException e) { throw new FooException(e); }\nimport org.a.BarException;\n" \
           "public void f() throws TimeoutException {}\nif (e instanceof QuxException) {}"
    assert types(code) == []


def test_class_names_inside_stack_frames_are_not_errors():
    t = "Exception in thread main java.lang.NumberFormatException\n at it.x.FlinkTableApiError.main(FlinkTableApiError.java:466)"
    assert types(t) == ["NumberFormatException"]


def test_caused_by_is_root_and_primary():
    t = "org.a.WrapperException: wrapped\n at a.b.C.d(C.java:1)\n at a.b.C.e(C.java:2)\nCaused by: java.lang.IllegalStateException: Tail not found: 0"
    a = analyze(t)
    assert a.primary_error.short_type == "IllegalStateException" and a.primary_error.root_cause


def test_log_and_failed_lines_and_codes():
    t = "2020-01-01 10:00:00,123 ERROR [main] org.Foo: Could not start server\nFAILED: SemanticException table not found\nexit code 137"
    kinds = {e.kind for e in extract_errors(t)}
    assert {"log_error", "failed", "code"} <= kinds


def test_python_traceback():
    t = 'Traceback (most recent call last):\n  File "x.py", line 3, in <module>\nKeyError: \'foo\''
    assert has_stacktrace(t) and "KeyError" in types(t)


def test_stacktrace_needs_two_frames():
    assert has_stacktrace("at a.b.C.d(C.java:12)\n\tat a.b.C.e(C.java:13)")
    assert not has_stacktrace("look at a.b.C.d(C.java:12) please")


def test_prose_words_are_not_errors():
    assert types("We should improve Error handling and the ExceptionHandler class.") == []


def test_signature_ignores_line_numbers_and_ids():
    a = analyze("java.lang.NullPointerException: null for block blk_123\n at org.x.Foo.bar(Foo.java:10)\n at org.x.Foo.baz(Foo.java:11)")
    b = analyze("java.lang.NullPointerException: null for block blk_999\n at org.x.Foo.bar(Foo.java:99)\n at org.x.Foo.baz(Foo.java:98)")
    assert error_signature(a)[0] == error_signature(b)[0]
    c = analyze("java.lang.IllegalStateException: null\n at org.x.Foo.bar(Foo.java:10)\n at org.x.Foo.baz(Foo.java:11)")
    assert error_signature(c)[0] != error_signature(a)[0]


def test_normalize_and_fingerprint():
    assert "{ip}" in normalize("connect to 10.0.0.1:9092 failed")
    assert fingerprint("NPE at line 2145", None) == fingerprint("NPE at line 2210", None)


def test_comment_mining_flags():
    f = mine_comment("The root cause is that the lock is released before the flush. Committed to trunk.")
    assert f.contains_root_cause and f.contains_fix and not f.is_bot
    assert mine_comment("| -1 overall | some table").is_bot
    assert not mine_comment("Caused by: java.io.IOException\n at a.b(C.java:1)").contains_root_cause
