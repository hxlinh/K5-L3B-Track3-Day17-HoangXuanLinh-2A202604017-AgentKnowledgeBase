"""Part 5 — Checkpoint 5: thống kê knowledge graph (KHÔNG gọi LLM).

    python analysis/part5_stats.py

In: node theo loại, cạnh theo (lớp, quan hệ), tỉ lệ triple bị loại theo lý do (từ
out/triples_rejected.jsonl), vài triple bị loại và một mẫu ngẫu nhiên triple hợp lệ để tự chấm.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")  # Vietnamese output on Windows terminals

from kb.graph_build import load  # noqa: E402

OUT = ROOT / "out"


def main() -> None:
    g = load()
    print(f"Graph: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges\n")

    print("== Node theo loại")
    for t, n in Counter(d.get("type") for _, d in g.nodes(data=True)).most_common():
        print(f"  {str(t):12s} {n}")

    print("\n== Cạnh theo lớp / quan hệ")
    by = Counter((d.get("layer"), d["relation"]) for *_, d in g.edges(data=True))
    for (layer, rel), n in sorted(by.items(), key=lambda x: (x[0][0] or "", -x[1])):
        print(f"  {str(layer):14s} {rel:18s} {n}")
    print("  tổng theo lớp:", dict(Counter(d.get("layer") for *_, d in g.edges(data=True))))

    rows = [json.loads(l) for l in (OUT / "triples_rejected.jsonl").read_text(encoding="utf-8").splitlines()]
    raw = sum(r["raw"] for r in rows)
    reasons = Counter(x["reason"] for r in rows for x in r["rejected"])
    kept = sum(1 for *_, d in g.edges(data=True) if d.get("layer") == "llm")
    print(f"\n== Triple: {raw} model trả về từ {len(rows)} trang, giữ {kept} ({kept / raw:.1%})")
    for reason, n in reasons.most_common():
        print(f"  loại vì {reason:9s} {n:4d}  ({n / raw:.1%})")
    print("  ví dụ bị loại:")
    for r in rows:
        for x in r["rejected"]:
            t = x["triple"]
            if isinstance(t, dict):
                print(f"   [{x['reason']}] {t.get('head')} -[{t.get('relation')}]-> {t.get('tail')}  "
                      f"[{r['source']}] \"{str(t.get('evidence'))[:90]}\"")
    print("\n== Quan hệ LLM hay dùng:",
          dict(Counter(d["relation"] for *_, d in g.edges(data=True) if d.get("layer") == "llm").most_common()))

    llm_edges = [(u, v, d) for u, v, d in g.edges(data=True) if d.get("layer") == "llm"]
    random.seed(17)
    print("\n== 15 triple hợp lệ ngẫu nhiên (tự chấm đúng/sai, tìm 1 triple sai lọt lưới)")
    for u, v, d in random.sample(llm_edges, min(15, len(llm_edges))):
        print(f"  {g.nodes[u].get('label')} -[{d['relation']}]-> {g.nodes[v].get('label')}  "
              f"[{d['source']}] \"{d.get('evidence', '')[:100]}\"")


if __name__ == "__main__":
    main()
