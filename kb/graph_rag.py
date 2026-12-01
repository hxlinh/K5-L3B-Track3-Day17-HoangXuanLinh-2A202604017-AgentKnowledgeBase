"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import Counter, deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6
# "graph v2" ablation switches (OFF = the version measured in out/benchmark.md), see
# analysis/part6_graph_v2.py. Both were added AFTER inspecting failures (q03, q18).
SEED_DISTINCT_PAGES = False     # seeds: top-k *distinct* BM25 pages instead of pages of the top-k chunks
PASSAGES_BY_RELEVANCE = False   # passages: rank reached pages by best BM25 chunk first, citations second


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    q = canon(question)
    # candidate labels of Symbol / Entity nodes, longest first ("map mode" before "map")
    labels: dict[str, list[str]] = {}
    for n, d in g.nodes(data=True):
        if not (n.startswith("sym:") or n.startswith("ent:")):
            continue
        lab = canon(d.get("label", ""))
        if not lab or (" " not in lab and len(lab) < 4):        # short single words are noise
            continue
        labels.setdefault(lab, []).append(n)

    used = [False] * len(q)                                     # characters already claimed by a match
    matched: list[str] = []
    for lab in sorted(labels, key=len, reverse=True):
        for m in re.finditer(rf"(?<![a-z0-9]){re.escape(lab)}(?![a-z0-9])", q):   # whole words only
            if any(used[m.start():m.end()]):                    # inside a longer label already matched
                continue
            used[m.start():m.end()] = [True] * (m.end() - m.start())
            matched += labels[lab]
            break

    if SEED_DISTINCT_PAGES:                                     # v2: k distinct pages
        hits = get_retriever().search(question, k_pages * 8)
        pages = list(dict.fromkeys(f"page:{c['slug']}" for c in hits))[:k_pages]
    else:                                                       # v1: pages of the top-k chunks
        pages = [f"page:{c['slug']}" for c in get_retriever().search(question, k_pages)]
    return [n for n in dict.fromkeys(matched + pages) if n in g]


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    seeds_set = {s for s in start if s in g}
    visited: set[str] = set(seeds_set)
    seen_edges: set[tuple] = set()                              # (u, v, key) identifies one edge
    edges: list[tuple] = []
    queue = deque((s, 0) for s in start if s in seeds_set)
    while queue:
        n, depth = queue.popleft()
        if depth >= hops:                                       # reached, but no further steps
            continue
        if n not in seeds_set and g.degree(n) > HUB_DEGREE:     # hub: visited, not expanded
            continue
        for u, v, k, d in list(g.out_edges(n, keys=True, data=True)) + list(g.in_edges(n, keys=True, data=True)):
            if d.get("relation") in SKIP_RELATIONS:
                continue
            if (u, v, k) not in seen_edges:
                seen_edges.add((u, v, k))
                edges.append((u, v, d))
            other = v if u == n else u
            if other not in visited:
                visited.add(other)
                queue.append((other, depth + 1))
    return visited, edges


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    qt = set(tokenize(question))
    keep = [(u, v, d) for u, v, d in edges
            if d.get("layer") == "llm" or d.get("relation") in {"RELATED", "LINKS_TO", "MENTIONS"}]
    keep.sort(key=lambda e: -_edge_score(e[2], qt, g, e[0], e[1]))
    keep = keep[:MAX_FACTS]

    def name(n: str) -> str:                                    # page nodes by slug, so they can be cited
        return n[5:] if n.startswith("page:") else _label(g, n)

    lines, cites = [], Counter()
    for u, v, d in keep:
        cited = [n[5:] for n in (u, v) if n.startswith("page:")]   # page endpoints ...
        src = d.get("source", "")
        if f"page:{src}" in g:                                     # ... and the source page
            cited.append(src)
        cited = list(dict.fromkeys(cited))
        cites.update(cited)
        line = f"{name(u)} -[{d['relation']}]-> {name(v)}   " + " ".join(f"[{s}]" for s in cited)
        if d.get("evidence"):
            line += f' "{d["evidence"]}"'
        lines.append(line)

    # passages: reached pages ranked by citations, then by their best BM25 chunk for the question
    r = get_retriever()
    scores = r.bm25.scores(list(qt))
    best: dict[str, int] = {}
    for i, c in enumerate(r.chunks):
        if c["slug"] not in best or scores[i] > scores[best[c["slug"]]]:
            best[c["slug"]] = i
    reached = [n[5:] for n in nodes if n.startswith("page:") and n[5:] in best]
    if PASSAGES_BY_RELEVANCE:                                   # v2: relevance first
        reached.sort(key=lambda s: (-scores[best[s]], -cites[s], s))
    else:                                                       # v1: citations first
        reached.sort(key=lambda s: (-cites[s], -scores[best[s]], s))
    pages = reached[:MAX_PAGES]
    passages = [f"[{s}] {r.chunks[best[s]]['text']}" for s in pages]

    context = "Graph facts:\n" + ("\n".join(lines) or "(none)") + "\n\nPassages:\n\n" + "\n\n".join(passages)
    return context, pages


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
