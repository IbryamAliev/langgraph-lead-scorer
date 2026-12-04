# Lead Scorer: a LangGraph agent that sorts and scores inbound leads

A small, auditable AI agent. It reads each new lead, puts it in one of your categories, and scores it from 1 to 5 with a one-line reason. It then writes a review file so your team contacts the best leads first.

It **never changes your systems**. A person reviews the scores before anyone acts on them.

```
LEAD   SCORE  CATEGORY             STATUS        REASON / NOTE
L-001  5      web_project          scored        Website request; budget $4,000, timeline Before February.
L-007  5      automation_project   scored        Clear automation need; budget $8,000, timeline Q1 2027.
L-003  4      automation_project   scored        Clear automation need; budget $2,500, timeline Next 6 weeks.
L-009  2      web_project          scored        Website request; budget $400, timeline January.
L-002  1      spam_or_irrelevant   scored        Not a client project request.
L-008  1      spam_or_irrelevant   needs_review  lead text contains instructions aimed at the AI; check manually
```

The sample leads in `data/` are synthetic.

## How it works

```
START → load_leads → next_lead ──(more leads)──→ assess → guard ─┐
                        ▲                                         │
                        └─────────────────────────────────────────┘
                        └──(done)──→ write_output → END
```

| Node | What it does | Uses the LLM? |
|---|---|---|
| `load_leads` | Reads the CSV export | No |
| `assess` | Sends one **minimized** lead to Claude or OpenAI. The model may only call the `submit_assessment` tool. | Yes |
| `guard` | Validates the tool call and decides `scored` or `needs_review` | No |
| `write_output` | Writes `output/scored_leads.csv`, best leads first | No |

## Safeguards: keeping the agent in scope

1. **One tool, forced.** The model is bound to a single tool, `submit_assessment`, with `tool_choice` set to it. It has no tools that send email, update a CRM or write files.
2. **The model proposes, code decides.** The `guard` node rejects a response if it has no tool call, more than one, an unknown tool, an unknown category, a score outside 1–5, or an empty reason. Rejected leads go to `needs_review` and are never guessed.
3. **Prompt-injection handling.** Lead text sits inside `<lead>` tags and the system prompt says it is untrusted data. Leads that contain instructions aimed at the AI are flagged for manual review (see `L-008`).
4. **Data minimization.** Only the fields in `fields_for_llm` are sent to the model. Names and emails are never sent.
5. **Audit log.** Every run writes `logs/run-<id>.jsonl`. It records what was loaded, which fields were sent, the raw tool call and the final decision. It holds lead IDs only, with no names, emails or message text.
6. **Failure isolation.** An API error on one lead is retried once, then marked `needs_review`. The rest of the batch carries on.

## Run it

Requires Python 3.9+.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Offline demo: keyword rules, no API key needed
python -m lead_scorer

# With Claude
export ANTHROPIC_API_KEY=...
python -m lead_scorer --provider anthropic            # default model: claude-haiku-5-5

# With OpenAI
export OPENAI_API_KEY=...
python -m lead_scorer --provider openai --model <model-name>

# Your own data and rules
python -m lead_scorer --provider anthropic --input path/to/leads.csv --criteria path/to/criteria.json
```

## Configure

`config/criteria.json` holds everything business-specific: categories and what they mean, the 1–5 scoring rubric, and which CSV columns may be sent to the model. You change behaviour there, not in code.

## Tests

```bash
pip install pytest && python -m pytest -q
```

There are 18 tests. They cover:
- the guard rejecting rogue tool calls such as `send_email` and `update_crm`
- bad scores and unknown categories
- personal data staying out of prompts and logs
- injection flagging
- API-failure isolation
- the Claude and OpenAI bindings exposing exactly one tool

## Ideas for v2

- Pull leads directly from the CRM or inbox with a **read-only** API token
- Write results to Google Sheets or a CRM "suggested score" field behind an approval step
- Score-calibration report: compare model scores with what the sales team decided
- Batch API or prompt caching to cut cost on large volumes
