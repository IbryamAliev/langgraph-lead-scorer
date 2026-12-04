"""Command-line entry point: python -m lead_scorer --help"""

import argparse
import csv
import os
import sys
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path

with warnings.catch_warnings():  # silence noisy third-party import warnings
    warnings.simplefilter("ignore")
    from .assessors import LLMAssessor, MockAssessor
    from .audit import AuditLog
    from .config import Criteria
    from .graph import build_graph

DEFAULT_MODELS = {"anthropic": "claude-haiku-5-5", "openai": "gpt-4o-mini"}
KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


def main(argv=None) -> int:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(prog="lead_scorer", description="Sort and score leads for human review.")
    p.add_argument("--input", type=Path, default=root / "data" / "sample_leads.csv")
    p.add_argument("--criteria", type=Path, default=root / "config" / "criteria.json")
    p.add_argument("--output", type=Path, default=root / "output" / "scored_leads.csv")
    p.add_argument("--logs", type=Path, default=root / "logs")
    p.add_argument("--provider", choices=["mock", "anthropic", "openai"], default="mock")
    p.add_argument("--model", help="Model name (defaults per provider)")
    args = p.parse_args(argv)

    criteria = Criteria.load(args.criteria)
    if args.provider == "mock":
        assessor = MockAssessor(criteria)
    else:
        if not os.environ.get(KEY_ENV[args.provider]):
            print(f"Set {KEY_ENV[args.provider]} first, or use --provider mock.", file=sys.stderr)
            return 2
        assessor = LLMAssessor(args.provider, args.model or DEFAULT_MODELS[args.provider], criteria)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    audit = AuditLog(args.logs / f"run-{run_id}.jsonl", run_id)
    audit.write("run_started", model=assessor.name, input=args.input.name)

    graph = build_graph(assessor, criteria, audit, args.input, args.output)
    final = graph.invoke({}, config={"recursion_limit": 10_000})

    with open(final["output_path"], newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    print(f"\nModel: {assessor.name}   Leads: {len(rows)}   Run: {run_id}\n")
    print(f"{'LEAD':<7}{'SCORE':<7}{'CATEGORY':<21}{'STATUS':<14}REASON / NOTE")
    for r in rows:
        print(f"{r['lead_id']:<7}{r['score'] or '-':<7}{r['category'] or '-':<21}{r['status']:<14}{r['review_note'] or r['reason']}")
    print(f"\nReview file: {final['output_path']}\nAudit log:   {audit.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
