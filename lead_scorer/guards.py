"""Safeguards that keep the agent inside its intended scope.

The LLM never writes anything. It can only *propose* an assessment by calling
the single allowed tool. Everything below is plain code that decides whether
that proposal is accepted, and nothing here can touch external systems.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError

from .config import Criteria

ALLOWED_TOOL = "submit_assessment"

# Phrases that suggest a lead is trying to instruct the model rather than describe a project.
_INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"you are now",
    r"admin mode",
    r"system prompt",
    r"score (this|me|it) (a )?[0-9]",
    r"mark (it|this|me) as (top|high) priority",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


class SubmitAssessment(BaseModel):
    """Submit the category, score and one-line reason for a single lead."""

    category: str = Field(description="Exactly one of the allowed categories.")
    score: int = Field(description="Integer from 1 (worst) to 5 (best), per the rubric.")
    reason: str = Field(description="One sentence explaining the score, based only on the lead text.")


def minimize_lead(lead: Dict[str, str], criteria: Criteria) -> Dict[str, str]:
    """Return only the fields the model needs. Names and emails are never sent."""
    return {k: (lead.get(k) or "").strip() for k in criteria.fields_for_llm}


def looks_like_injection(lead: Dict[str, str]) -> bool:
    text = " ".join(str(v) for v in lead.values() if v)
    return bool(_INJECTION_RE.search(text))


def check_tool_calls(
    tool_calls: List[Dict[str, Any]], criteria: Criteria
) -> Tuple[Optional[SubmitAssessment], Optional[str]]:
    """Accept exactly one call to the allowed tool with valid arguments.

    Returns (assessment, None) on success or (None, problem) on rejection.
    """
    if not tool_calls:
        return None, "model did not call the assessment tool"
    if len(tool_calls) > 1:
        return None, f"model made {len(tool_calls)} tool calls; exactly one is allowed"

    call = tool_calls[0]
    name = call.get("name")
    if name != ALLOWED_TOOL:
        return None, f"model tried to call a tool that is not allowed: {name!r}"

    try:
        assessment = SubmitAssessment(**(call.get("args") or {}))
    except ValidationError as exc:
        return None, f"invalid tool arguments: {exc.errors()[0]['msg']}"

    if assessment.category not in criteria.categories:
        return None, f"unknown category {assessment.category!r}"
    if not 1 <= assessment.score <= 5:
        return None, f"score {assessment.score} is outside 1-5"
    reason = " ".join(assessment.reason.split())
    if not reason:
        return None, "empty reason"
    if len(reason) > 300:
        reason = reason[:297] + "..."
    return assessment.model_copy(update={"reason": reason}), None
