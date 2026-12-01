"""Part 6 — Checkpoint 6: GraphRAG trên một câu, so với flat và khi bỏ hub cut-off (CÓ gọi LLM).

    python analysis/part6_graphrag.py q11

In: seeds, kích thước subgraph, các trang trong subgraph / trong context, top-6 của flat,
câu trả lời graph / hybrid / flat, rồi chạy lại với HUB_DEGREE = vô cực (bỏ hub cut-off).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")  # Vietnamese output on Windows terminals

from kb import flat_rag, graph_rag, llm  # noqa: E402


def show(label: str, q: dict) -> None:
    g = graph_rag.graph()
    start = graph_rag.seeds(q["question"], g)
    nodes, edges = graph_rag.expand(g, start, 2)
    ctx, pages = graph_rag.textualize(g, q["question"], nodes, edges)
    sub_pages = sorted(n[5:] for n in nodes if n.startswith("page:"))
    gold = set(q["gold_pages"])
    print(f"\n== {label}: HUB_DEGREE={graph_rag.HUB_DEGREE}")
    print(f"  seeds: {start}")
    print(f"  subgraph: {len(nodes)} nodes, {len(edges)} edges, {len(sub_pages)} pages; "
          f"gold trong subgraph: {sorted(gold & set(sub_pages))}")
    print(f"  context pages (top {graph_rag.MAX_PAGES}): {pages}  -> gold: {sorted(gold & set(pages))}")
    print(f"  context ~{llm.approx_tokens(ctx)} tokens; facts đầu tiên:")
    for line in ctx.split("\n")[1:9]:
        print("    " + line[:170])
    for hybrid in (False, True):
        llm.reset_usage()
        out = graph_rag.answer(q["question"], hybrid=hybrid)
        print(f"  -- {'hybrid' if hybrid else 'graph'} answer: {out['answer'][:400]}")


def main() -> None:
    qid = sys.argv[1] if len(sys.argv) > 1 else "q11"
    q = {x["id"]: x for x in json.loads((ROOT / "data" / "questions.json").read_text(encoding="utf-8"))}[qid]
    print(f"{qid} [{q['type']}] {q['question']}\ngold: {q['gold_pages']}")

    flat = flat_rag.answer(q["question"])
    print(f"\n== flat top-6 pages: {flat['pages']} -> gold: {sorted(set(q['gold_pages']) & set(flat['pages']))}")
    print(f"  flat answer: {flat['answer'][:400]}")

    show("graph (có hub cut-off)", q)
    hub = graph_rag.HUB_DEGREE
    graph_rag.HUB_DEGREE = 10 ** 9                           # bỏ hub cut-off
    show("graph (KHÔNG hub cut-off)", q)
    graph_rag.HUB_DEGREE = hub


if __name__ == "__main__":
    main()
