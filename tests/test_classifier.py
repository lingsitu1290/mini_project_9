"""Issue classifier: rule tiers, confidence levels, LLM fallback (spec Challenge 3)."""
import pytest

from triage_copilot.classifier import CATEGORY_DEFINITIONS, IssueClassifier
from triage_copilot.models import CATEGORIES


@pytest.mark.parametrize("summary,desc,expected", [
    ("Executor OOM", "java.lang.OutOfMemoryError: Java heap space", "memory"),
    ("Deadlock in controller", "threads deadlock", "concurrency"),
    ("Producer fails", "java.net.ConnectException: Connection refused", "networking"),
    ("Job fails on cluster", "java.lang.ClassNotFoundException: org.foo.Bar", "compatibility"),
    ("Kerberos login fails for proxy user", "", "security"),
    ("Task not serializable", "java.io.NotSerializableException: Foo", "serialization"),
    ("Fix typo in javadoc", "", "documentation"),
])
def test_keyword_rules_high_confidence(summary, desc, expected):
    c = IssueClassifier().classify_rules(summary, desc)
    assert c.category == expected and c.level.value == "high" and c.confidence > 0.9 and c.method == "keyword"


def test_ambiguous_issue_is_low_confidence():
    c = IssueClassifier().classify_rules("Something is wrong", "It does not work as expected.")
    assert c.level.value == "low" and c.confidence < 0.6


def test_llm_fallback_used_only_when_rules_unsure(fake_llm):
    clf = IssueClassifier(llm=fake_llm)
    sure = clf.classify("Executor OOM", "java.lang.OutOfMemoryError: Java heap space")
    assert sure.method == "keyword" and fake_llm.usage["calls"] == 0
    unsure = clf.classify("Something is wrong", "It does not work as expected.")
    assert unsure.method == "llm" and unsure.category == "data_processing" and unsure.confidence < 0.6
    assert fake_llm.usage["calls"] == 1


def test_llm_failure_falls_back_to_rules():
    from triage_copilot.llm import FakeLLM
    c = IssueClassifier(llm=FakeLLM(fail=True)).classify("Something is wrong", "?")
    assert c.method == "default"


def test_taxonomy_has_13_categories_with_definitions():
    assert len(CATEGORIES) == 13 and set(CATEGORY_DEFINITIONS) == set(CATEGORIES)
