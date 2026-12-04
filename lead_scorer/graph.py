"""The LangGraph workflow.

    START -> load_leads -> next_lead --(more leads)--> assess -> guard -> next_lead
                                     \\--(done)-------> write_output -> END

- assess: the LLM sees one minimized lead and may only call `submit_assessment`.
- guard:  plain code validates the proposal; anything off goes to "needs_review".
- write_output: plain code writes the review file. The LLM has no write access.
"""

import csv
import operator
from pathlib import Path
from typing import Annotated, Any, Callable, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from .audit import AuditLog
from .config import Criteria
from .guards import check_tool_calls, looks_like_injection, minimize_lead

OUTPUT_FIELDS = ["lead_id", "company", "category", "score", "reason", "status", "review_note", "model"]


class State(TypedDict, total=False):
    leads: List[Dict[str, str]]
    cursor: int
    proposal: Optional[Dict[str, Any]]
    results: Annotated[List[Dict[str, Any]], operator.add]
    output_path: str


def build_graph(
    assessor: Callable[[Dict[str, str]], List[Dict[str, Any]]],
    criteria: Criteria,
    audit: AuditLog,
    input_path: Path,
    output_path: Path,
):
    model_name = getattr(assessor, "name", "unknown")

    def load_leads(state: State) -> State:
        with Path(input_path).open(newline="", encoding="utf-8") as fh:
            leads = [row for row in csv.DictReader(fh) if (row.get("lead_id") or "").strip()]
        audit.write("leads_loaded", count=len(leads), source=Path(input_path).name)
        return {"leads": leads, "cursor": 0, "results": []}

    def next_lead(state: State) -> State:
        return {}

    def route(state: State) -> str:
        return "assess" if state["cursor"] < len(state["leads"]) else "write_output"

    def assess(state: State) -> State:
        lead = state["leads"][state["cursor"]]
        minimized = minimize_lead(lead, criteria)
        proposal: Dict[str, Any] = {"lead_id": lead["lead_id"], "suspicious": looks_like_injection(minimized)}
        for attempt in (1, 2):
            try:
                proposal["tool_calls"] = assessor(minimized)
                proposal.pop("error", None)
                break
            except Exception as exc:  # network/API errors must not stop the batch
                proposal["error"] = f"{type(exc).__name__}: {exc}"[:200]
                audit.write("assess_error", lead_id=lead["lead_id"], attempt=attempt, error=proposal["error"])
        audit.write(
            "assessed",
            lead_id=lead["lead_id"],
            fields_sent=sorted(minimized),
            tool_calls=proposal.get("tool_calls"),
            suspicious=proposal["suspicious"],
        )
        return {"proposal": proposal}

    def guard(state: State) -> State:
        lead = state["leads"][state["cursor"]]
        proposal = state["proposal"] or {}
        row = {
            "lead_id": lead["lead_id"],
            "company": lead.get("company") or "",
            "category": "",
            "score": "",
            "reason": "",
            "status": "needs_review",
            "review_note": "",
            "model": model_name,
        }
        if "error" in proposal:
            row["review_note"] = f"model call failed: {proposal['error']}"
        else:
            assessment, problem = check_tool_calls(proposal.get("tool_calls") or [], criteria)
            if assessment is None:
                row["review_note"] = f"rejected: {problem}"
            else:
                row.update(category=assessment.category, score=assessment.score, reason=assessment.reason)
                if proposal.get("suspicious"):
                    row["review_note"] = "lead text contains instructions aimed at the AI; check manually"
                else:
                    row["status"] = "scored"
        audit.write(
            "decision",
            lead_id=row["lead_id"],
            status=row["status"],
            category=row["category"],
            score=row["score"],
            note=row["review_note"],
        )
        return {"results": [row], "cursor": state["cursor"] + 1, "proposal": None}

    def write_output(state: State) -> State:
        rows = sorted(
            state["results"],
            key=lambda r: (r["status"] != "scored", -(r["score"] or 0) if r["status"] == "scored" else 0),
        )
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=OUTPUT_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        audit.write(
            "output_written",
            path=out.name,
            scored=sum(r["status"] == "scored" for r in rows),
            needs_review=sum(r["status"] == "needs_review" for r in rows),
        )
        return {"output_path": str(out)}

    g = StateGraph(State)
    g.add_node("load_leads", load_leads)
    g.add_node("next_lead", next_lead)
    g.add_node("assess", assess)
    g.add_node("guard", guard)
    g.add_node("write_output", write_output)
    g.add_edge(START, "load_leads")
    g.add_edge("load_leads", "next_lead")
    g.add_conditional_edges("next_lead", route, {"assess": "assess", "write_output": "write_output"})
    g.add_edge("assess", "guard")
    g.add_edge("guard", "next_lead")
    g.add_edge("write_output", END)
    return g.compile()
