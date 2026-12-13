"""Gold labels and LLM-as-judge prompts (judge_model: Claude Haiku 5.5 by default for cost; Sonnet 5.5 via TC_JUDGE_MODEL).

Every prompt states its rubric explicitly, and every output is a validated
Pydantic model, so a label is either well-formed or the call fails loudly.
Labels are cached on disk (LLMClient), so re-running the evaluation is free and
the gold sets are fixed once created.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ..classifier import CATEGORY_DEFINITIONS
from ..models import Category

DEFS = "\n".join(f"- {k}: {v}" for k, v in CATEGORY_DEFINITIONS.items())


# ----------------------------------------------------------------------------- monitoring
class DefectLabel(BaseModel):
    is_defect: bool = Field(description="true if the report describes something broken/incorrect (a defect)")
    reason: str


DEFECT_PROMPT = """You review JIRA tickets filed as "Bug". Decide whether the ticket actually reports a DEFECT:
existing behaviour that is broken, incorrect, crashing, flaky, or contradicts documentation.
NOT a defect: a feature request, an improvement/enhancement idea, a refactoring/cleanup task, a question, or a
pure documentation addition.
Project: {project}
Summary: {summary}
Description:
{description}"""


# ----------------------------------------------------------------------------- text analysis
class ExtractedItemJudgement(BaseModel):
    index: int
    is_error: bool = Field(description="true if this is a genuine error/exception/failure message reported or "
                                       "quoted in the text (including in logs or stack traces)")


class ExtractionJudgement(BaseModel):
    items: list[ExtractedItemJudgement]
    missed_error_types: list[str] = Field(description="exception/error type names (e.g. NullPointerException, "
                                                      "KeyError) that ARE reported as errors in the text but are "
                                                      "missing from the extracted list; [] if none")
    has_stack_trace: bool = Field(description="true if the text contains a stack trace: at least two "
                                              "'at package.Class.method(File:line)' frames, or a Python traceback")


EXTRACTION_PROMPT = """You audit an error extractor run on a JIRA issue description.

An item counts as an ERROR if it is an error, exception or failure the text reports or quotes: an exception type
(with or without message) that occurred, a log line at ERROR/FATAL level, a "FAILED:" line, or an explicit error
/exit code. It does NOT count if it is only code (a catch/throws clause, an import, a class definition), a class
name that is not an error (e.g. inside a stack frame), or a generic word.

Description:
<<<
{text}
>>>

Extracted items:
{items}

For each item say whether it is a genuine error. Then list error/exception TYPES that the text reports but the
extractor missed (types only, e.g. "IOException"). Finally say whether the text contains a stack trace."""


class CommentLabel(BaseModel):
    discusses_root_cause: bool = Field(description="true if the comment explains WHY the problem happens "
                                                   "(a cause/mechanism), not just what fails or that it is fixed")
    describes_fix: bool = Field(description="true if the comment describes a fix, patch, workaround or that "
                                            "a change was committed/merged")


COMMENT_PROMPT = """A comment from an Apache JIRA bug discussion:
<<<
{text}
>>>
Label it: does it discuss the ROOT CAUSE (why the bug happens)? Does it describe a FIX/patch/workaround or a
commit/merge of one?"""


# ----------------------------------------------------------------------------- classification
class CategoryLabel(BaseModel):
    primary: Category
    acceptable: list[Category] = Field(default_factory=list, description="other categories that are ALSO a "
                                       "reasonable answer for this ticket (0-2); [] if the primary is clear-cut")
    reason: str


CATEGORY_PROMPT = """Label this Apache {project} bug report with the category that best describes the NATURE OF THE
DEFECT (what is broken), using this taxonomy:
{defs}

If the ticket genuinely fits more than one category, give the best one as primary and list at most two others that
a careful engineer would also accept. Do not list categories that only match the component name.

Summary: {summary}
Components: {components}
Description:
{description}"""


# ----------------------------------------------------------------------------- root cause / resolution
class RCAJudgement(BaseModel):
    clarity: int = Field(ge=1, le=5, description="1-5: is the explanation clear and specific?")
    actionability: int = Field(ge=1, le=5, description="1-5: could an engineer act on the suggested steps?")
    accuracy: Literal["match", "partial", "mismatch"] = Field(
        description="match: same failing component AND same mechanism as the actual root cause; partial: right "
                    "area/component or right mechanism but not both, or correct but incomplete; mismatch: wrong")
    useful: bool = Field(description="would this diagnosis help an engineer starting on the ticket?")
    reason: str


RCA_JUDGE_PROMPT = """You evaluate an AI root-cause diagnosis of an Apache {project} bug against how the bug was
ACTUALLY resolved (the diagnosis was written before the fix, without seeing the resolution).

Issue {key}: {summary}
Description (truncated):
{description}

AI diagnosis:
- what is failing: {what}
- why: {why}
- root cause: {root_cause}
- steps: {steps}

How it was actually resolved (comment thread after triage):
{actual}

Score clarity and actionability (1-5), decide accuracy (match / partial / mismatch) and whether it is useful."""


class RelatedItem(BaseModel):
    key: str
    related: bool = Field(description="true if this past ticket is genuinely related: same bug, same root cause, "
                                      "or the same component+failure mode, so it would help diagnose the new one")


class SimilarJudgement(BaseModel):
    items: list[RelatedItem]


SIMILAR_PROMPT = """A new Apache {project} bug:
{key}: {summary}
{description}

Past resolved tickets retrieved as "similar":
{items}

For each past ticket, is it genuinely related (would looking at it help diagnose or fix the new bug)? Being in the
same project or mentioning the same broad technology is NOT enough."""


class SuggestionJudgement(BaseModel):
    template_relevant: bool = Field(description="are the category template steps applicable to this issue?")
    similar_fix_relevant: bool | None = Field(description="are the steps taken from similar tickets applicable? "
                                                          "null if there are none")
    rca_steps_relevant: bool | None = Field(description="are the root-cause analysis steps applicable? null if none")
    overall_relevant: bool = Field(description="is the suggestion as a whole applicable to the issue?")
    matches_actual: Literal["match", "partial", "mismatch"] = Field(
        description="does the suggested resolution approach match how the issue was actually fixed? "
                    "match: same approach; partial: points in the right direction; mismatch: different")


SUGGESTION_PROMPT = """You evaluate resolution suggestions for an Apache {project} bug.

Issue {key}: {summary}
Description (truncated):
{description}

Suggestion (category {category}):
A. Category template steps:
{template}
B. Steps from similar resolved tickets:
{similar}
C. Root-cause analysis steps:
{rca}

How it was actually resolved:
{actual}

Judge each part's applicability to THIS issue, the suggestion overall, and whether it matches the actual fix."""


class SignatureJudgement(BaseModel):
    applies: bool = Field(description="true if the known cause/fix of the earlier ticket correctly explains or "
                                      "fixes the new ticket (same root cause)")
    reason: str


SIGNATURE_PROMPT = """Two Apache bug tickets share the same normalised error signature: {pattern}

EARLIER ticket {src_key} (resolved): {src_summary}
Its known cause / fix: {known}

NEW ticket {key}: {summary}
Description (truncated): {description}
How the new ticket was actually resolved: {actual}

Does the earlier ticket's known cause / fix correctly map to the new ticket's root cause?"""
