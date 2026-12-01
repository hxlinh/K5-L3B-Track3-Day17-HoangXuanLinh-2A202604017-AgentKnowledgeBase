"""Bonus — Global summaries: GraphRAG community reports (Edge et al. 2024, "Global search").

Local GraphRAG (graph_rag.py) starts from the entities named in a question. Questions that ask
about the corpus as a whole ("which measures...", "name at least five...") need a different view:

  1. communities  Louvain on the SEMANTIC part of the knowledge graph (structural edges
                  IN_SECTION / NEXT / MEMBER_OF removed, as in graph_rag.expand), so clusters
                  follow topics instead of the table of contents; RELATED keeps its weight
  2. summarize    one community report per community with >= MIN_SIZE nodes (strong model),
                  built from the community's llm-layer facts, each bullet citing [slug]
  3. answer       BM25 over the reports, top-k reports as context -> the shared generate()

    python -m kb.global_rag --build          # ~22 strong calls, cached; cost -> out/index_costs.json
    python -m kb.global_rag --ask "Which centrality measures take link direction into account?"
    python -m kb.global_rag --eval           # aggregation questions, judged like the benchmark
    python -m kb.global_rag --eval --all     # every question (to see what global search costs elsewhere)

Results of --eval go to out/global_eval.json; out/bench_results.jsonl and benchmark.md are untouched.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from functools import lru_cache

import networkx as nx

from . import config, llm
from .crawl import load_pages
from .flat_rag import generate
from .graph_build import load
from .graph_rag import SKIP_RELATIONS
from .retriever import BM25, tokenize

RESOLUTION = 1.5        # Louvain: higher -> more, smaller communities (1.5 gives ~22, like the 22 wiki topics)
MIN_SIZE = 8            # do not summarize tiny communities
MAX_FACTS = 80          # facts sent per community (the most central ones)
TOP_K = 5               # community reports used as context per question
SUMMARY_FILE = config.OUT / "community_summaries.json"

COMMUNITY_SYSTEM = """You write a community report for a knowledge graph built from the Graph Nexus
JavaScript SDK documentation. A community is a cluster of closely connected features, APIs and pages.
Use ONLY the facts provided. Format:
# <short title naming the main features / APIs of the community>
<3-5 sentence overview of what the community covers and how its parts relate>
## Key entities
- <comma-separated list of the most important features, methods, options>
## Key facts
- <one self-contained fact per bullet, ending with its source slug(s) in square brackets, e.g. [graph-nexus-features-pdf-export]>
Keep exact API names, option names, defaults, version numbers, lists and limitations. At most 25 bullets.
If facts from different pages disagree, add a bullet "CONFLICT: <claim A> [slug-a] vs <claim B> [slug-b]"."""


# --------------------------------------------------------------------------- 1. communities
def semantic_graph(g: nx.MultiDiGraph) -> nx.Graph:
    """Undirected weighted view without structural edges; parallel edges add up their weight."""
    G = nx.Graph()
    for u, v, d in g.edges(data=True):
        if d.get("relation") in SKIP_RELATIONS or u == v:
            continue
        w = float(d.get("weight", 1))
        if G.has_edge(u, v):
            G[u][v]["weight"] += w
        else:
            G.add_edge(u, v, weight=w)
    return G


def communities(g: nx.MultiDiGraph) -> tuple[nx.Graph, list[list[str]]]:
    G = semantic_graph(g)
    found = nx.community.louvain_communities(G, weight="weight", resolution=RESOLUTION, seed=17)
    keep = [sorted(c) for c in found if len(c) >= MIN_SIZE]
    keep.sort(key=len, reverse=True)
    return G, keep


# --------------------------------------------------------------------------- 2. summarize
def community_facts(g: nx.MultiDiGraph, G: nx.Graph, members: list[str]) -> tuple[list[str], list[str]]:
    """(pages of the community as 'slug: title', llm facts inside it, most central first)."""
    inside = set(members)
    pages = [f"{n[5:]}: {g.nodes[n].get('title', '')}" for n in members if n.startswith("page:")]
    facts = []
    for u, v, d in g.edges(data=True):
        if d.get("layer") == "llm" and u in inside and v in inside:
            centrality = G.degree(u) + G.degree(v)
            line = (f"{g.nodes[u].get('label', u)} -[{d['relation']}]-> {g.nodes[v].get('label', v)}"
                    f"   [{d.get('source', '')}] \"{d.get('evidence', '')}\"")
            facts.append((centrality, line))
    facts.sort(key=lambda x: -x[0])
    return pages, list(dict.fromkeys(line for _, line in facts))[:MAX_FACTS]


def summarize(job: tuple[int, list[str], list[str]]) -> str:
    cid, pages, facts = job
    prompt = (f"Community {cid}\n\nPages in this community:\n" + ("\n".join(pages) or "(none)") +
              "\n\nFacts (head -[RELATION]-> tail   [source page] \"evidence\"):\n" + ("\n".join(facts) or "(none)") +
              "\n\nWrite the community report now.")
    return llm.chat(prompt, system=COMMUNITY_SYSTEM, tier="strong", max_tokens=1500).strip()


def build() -> dict:
    from .compile_wiki import _save_index_cost
    g = load()
    G, comms = communities(g)
    jobs = []
    for i, members in enumerate(comms):
        pages, facts = community_facts(g, G, members)
        jobs.append((i, pages, facts))
    llm.reset_usage()
    print(f"  {len(comms)} communities (resolution={RESOLUTION}, >= {MIN_SIZE} nodes); summarizing ...")
    texts = llm.pmap(summarize, jobs)
    u = llm.reset_usage()
    data = [{"id": i, "size": len(m), "pages": [p.split(":")[0] for p in pages], "n_facts": len(facts),
             "summary": text} for (i, pages, facts), m, text in zip(jobs, comms, texts)]
    SUMMARY_FILE.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    stats = {"communities": len(comms), "resolution": RESOLUTION, "min_size": MIN_SIZE,
             "sizes": [len(m) for m in comms], "calls": u.calls, "input_tokens": u.input_tokens,
             "output_tokens": u.output_tokens, "llm_seconds": round(u.seconds, 1),
             "cost_usd": round(u.cost_usd(), 4)}
    _save_index_cost("global", stats)
    _index.cache_clear()
    return stats


# --------------------------------------------------------------------------- 3. answer
@lru_cache(maxsize=1)
def _index() -> tuple[list[dict], BM25]:
    if not SUMMARY_FILE.exists():
        raise SystemExit("out/community_summaries.json missing: run `python -m kb.global_rag --build` first")
    reports = json.loads(SUMMARY_FILE.read_text(encoding="utf-8"))
    return reports, BM25([tokenize(r["summary"]) for r in reports])


def answer(question: str, k: int = TOP_K) -> dict:
    reports, bm = _index()
    top = [reports[i] for i, _ in bm.top(tokenize(question), k)] or reports[:k]
    context = "\n\n".join(f"[community-{r['id']}] {r['summary']}" for r in top)
    known = {p["slug"] for p in load_pages()}
    cited = [s for s in re.findall(r"\[([a-z0-9][a-z0-9-]*)", context) if s in known]
    return {"answer": generate(question, context), "pages": list(dict.fromkeys(cited)),
            "communities": [r["id"] for r in top], "context_tokens": llm.approx_tokens(context)}


# --------------------------------------------------------------------------- eval
def evaluate(all_questions: bool = False) -> list[dict]:
    """Run `global` on the aggregation questions (or all) with the benchmark's run_one + judge,
    and print it next to the six benchmark systems' scores for the same questions."""
    from .benchmark import RESULTS, load_questions, run_one
    qs = [q for q in load_questions() if all_questions or q["type"] == "aggregation"]
    rows = [run_one("global", answer, q) for q in qs]
    bench = {}
    if RESULTS.exists():
        for line in RESULTS.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            bench[(r["system"], r["id"])] = r["score"]
    systems = ["closed_book", "flat", "agentic", "wiki", "graph", "hybrid"]
    print("| id | type | " + " | ".join(systems) + " | global | global recall |")
    print("|---|---|" + "---|" * (len(systems) + 2))
    for r in rows:
        cells = [str(bench.get((s, r["id"]), "-")) for s in systems]
        rec = "-" if r["recall"] is None else f"{r['recall']:.2f}"
        print(f"| {r['id']} | {r['type']} | " + " | ".join(cells) + f" | {r['score']} | {rec} |")
    n = len(rows)
    print(f"\nglobal: accuracy {sum(r['score'] for r in rows) / n:.0%} on {n} questions, "
          f"cost/q {sum(r['cost_usd'] for r in rows) / n:.4f} USD, "
          f"tokens in/q {sum(r['input_tokens'] for r in rows) / n:.0f}")
    out = config.OUT / ("global_eval_all.json" if all_questions else "global_eval.json")
    out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    return rows


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--ask")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--all", action="store_true", help="with --eval: every question, not only aggregation")
    args = ap.parse_args()
    if args.build:
        print(json.dumps(build(), indent=2))
    if args.ask:
        out = answer(args.ask)
        print(out["answer"], "\n\ncommunities:", out["communities"], "\npages:", ", ".join(out["pages"]))
    if args.eval:
        evaluate(args.all)
