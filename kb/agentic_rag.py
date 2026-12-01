"""Part 3 — Agentic retrieval with a *sufficient context* check.

Flat RAG retrieves once and hopes. Here a cheap controller model looks at the evidence
gathered so far and decides (Joren et al., "Sufficient Context", ICLR 2025):

    sufficient?  -> answer
    otherwise    -> one more action: search(new query) | open_page(slug) | follow_links(slug)

until the evidence is sufficient or the step budget runs out.

    python -m kb.agentic_rag "Can I use the 3D view together with map mode?"
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache

from . import llm
from .crawl import load_pages
from .flat_rag import format_chunks, generate
from .retriever import get_retriever

MAX_EVIDENCE_CHARS = 14000      # what the controller and the generator get to see
PAGE_CHARS = 5000               # open_page truncates long pages
# What to do when the last verdict is NOT sufficient:
#   "generate" - answer normally (ANSWER_SYSTEM already abstains when the context lacks the answer)
#   "hedge"    - answer what the evidence supports, say what is missing, no firm conclusion
#   "abstain"  - refuse: "The documentation does not cover this."
INSUFFICIENT_MODE = "hedge"

JUDGE_SYSTEM = """You control retrieval for a question-answering agent over the Graph Nexus SDK docs.
Look at the question and the evidence collected so far. Evidence is SUFFICIENT only if a careful reader
could answer EVERY part of the question from it alone, without guessing.

Reply with one JSON object and nothing else:
{"sufficient": true|false,
 "missing": "<which part of the question is not yet supported; empty if sufficient>",
 "action": "answer" | "search" | "open_page" | "follow_links",
 "arg": "<search query, or a page slug from the evidence>"}

Actions:
- search: keyword search with a NEW query (name the API symbol or feature for the missing part).
- open_page: read the full page when a snippet is cut off or a section is clearly relevant.
- follow_links: list the pages a given page links to, when the answer is probably one hop away.
- answer: only when sufficient.
Tips: multi-part questions usually need one search per part. For "does X need / support Y" questions,
look for a second page that confirms or contradicts the first. Never repeat a previous action."""


@lru_cache(maxsize=1)
def _pages() -> dict[str, dict]:
    return {p["slug"]: p for p in load_pages()}


# --------------------------------------------------------------------------- tools
def tool_search(query: str, k: int = 4) -> list[dict]:
    return [{"id": c["id"], "slug": c["slug"], "text": c["text"]} for c in get_retriever().search(query, k)]


def tool_open_page(slug: str) -> list[dict]:
    page = _pages().get(slug.strip().strip("[]"))
    if not page:
        return []
    return [{"id": f"{page['slug']}#page", "slug": page["slug"],
             "text": f"{page['title']} (full page)\n\n{page['markdown'][:PAGE_CHARS]}"}]


def tool_follow_links(slug: str) -> list[dict]:
    page = _pages().get(slug.strip().strip("[]"))
    if not page:
        return []
    lines = [f"- {s}: {_pages()[s]['title']}" for s in page["links"] if s in _pages()]
    if page.get("next") in _pages():
        lines.append(f"- {page['next']}: {_pages()[page['next']]['title']} (next page)")
    return [{"id": f"{page['slug']}#links", "slug": page["slug"],
             "text": f"Pages linked from {page['slug']}:\n" + "\n".join(lines)}]


TOOLS = {"search": tool_search, "open_page": tool_open_page, "follow_links": tool_follow_links}


def _context(evidence: dict[str, dict]) -> str:
    text = format_chunks(list(evidence.values()))
    return text[-MAX_EVIDENCE_CHARS:] if len(text) > MAX_EVIDENCE_CHARS else text


# --------------------------------------------------------------------------- agent
def judge(question: str, evidence: dict[str, dict], history: list[dict]) -> dict:
    """Ask the fast model for a sufficiency verdict + next action. Always returns a dict with
    keys sufficient (bool), missing (str), action (str), arg (str)."""
    slugs = ", ".join(dict.fromkeys(it["slug"] for it in evidence.values())) or "(none)"
    done = "\n".join(f"- {h['action']}({h['arg']})" for h in history if h.get("action") != "answer") or "(none)"
    prompt = (f"Question: {question}\n\n"
              f"Evidence collected so far:\n{_context(evidence) or '(none)'}\n\n"
              f"Pages already in the evidence: {slugs}\n\n"
              f"Previous actions (do NOT repeat any of them):\n{done}\n\n"
              "Reply with the JSON object only.")
    raw = llm.parse_json(llm.chat(prompt, system=JUDGE_SYSTEM, tier="fast", max_tokens=400), default={})
    if not isinstance(raw, dict):              # e.g. the model returned a JSON array
        raw = {}

    sufficient = _as_bool(raw.get("sufficient"))
    action = str(raw.get("action") or "").strip()
    arg = str(raw.get("arg") or "").strip()
    # sufficient, unknown action, or a tool call without an argument -> stop and answer
    if sufficient or action not in TOOLS or not arg:
        action = "answer"
    return {"sufficient": sufficient, "missing": str(raw.get("missing") or ""), "action": action,
            "arg": arg if action != "answer" else "", "added": []}


def _as_bool(v) -> bool:
    """bool("false") is True in Python, so parse strings explicitly."""
    if isinstance(v, str):
        return v.strip().lower() in ("true", "yes", "1")
    return v is True


def answer(question: str, max_steps: int = 4) -> dict:
    """Run the loop. Returns {answer, pages, steps, sufficient, trace, context_tokens}.

    1. Start with tool_search(question).
    2. Up to max_steps times: verdict = judge(...); append it to the trace; stop if it says answer;
       otherwise run TOOLS[action](arg) and add new items to the evidence (dedupe by id).
       If an action adds nothing new, stop (the agent is stuck).
    3. generate(question, context). Record whether the last verdict was sufficient: that is the
       signal for *selective generation* (you may abstain when it is False).
    """
    evidence = {it["id"]: it for it in tool_search(question)}
    trace: list[dict] = []
    stop = "max_steps"                                   # (1) budget runs out unless we break
    for _ in range(max_steps):
        verdict = judge(question, evidence, trace)
        trace.append(verdict)
        if verdict["action"] == "answer":                # (2) judge says answer (or invalid verdict)
            stop = "answer"
            break
        new = [it for it in TOOLS[verdict["action"]](verdict["arg"]) if it["id"] not in evidence]
        verdict["added"] = [it["id"] for it in new]
        if not new:                                      # (3) stuck: the action added nothing new
            stop = "stuck"
            break
        evidence.update({it["id"]: it for it in new})
        if len(format_chunks(list(evidence.values()))) > MAX_EVIDENCE_CHARS:
            stop = "context_full"                        # (4) more evidence would push out the oldest
            break

    sufficient = bool(trace and trace[-1]["sufficient"])
    context = _context(evidence)
    missing = trace[-1]["missing"] if trace else ""
    if sufficient or INSUFFICIENT_MODE == "generate":
        text = generate(question, context)
    elif INSUFFICIENT_MODE == "hedge":                   # partial answer, flag the gap, no firm conclusion
        note = ("\n\n[Retrieval note: the evidence above may be incomplete. Still missing: "
                f"{missing or 'unknown'}. Answer only the parts the evidence supports, state clearly "
                "what is missing, and do not draw a firm conclusion beyond the evidence.]")
        text = generate(question, context + note)
    else:                                                # "abstain": selective generation, refuse
        text = "The documentation does not cover this." + (f" (Missing: {missing})" if missing else "")
    return {"answer": text, "pages": list(dict.fromkeys(it["slug"] for it in evidence.values())),
            "steps": len(trace), "sufficient": sufficient, "stop": stop, "trace": trace,
            "context_tokens": llm.approx_tokens(context)}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Can I use the 3D view together with map mode?"
    out = answer(q)
    for i, t in enumerate(out["trace"], 1):
        print(f"step {i}: sufficient={t['sufficient']} -> {t['action']}({t['arg']})  missing: {t['missing'][:80]}")
    print("\n" + out["answer"])
    print("\npages:", ", ".join(out["pages"]))
    print(json.dumps({k: out[k] for k in ("steps", "sufficient", "context_tokens")}))
