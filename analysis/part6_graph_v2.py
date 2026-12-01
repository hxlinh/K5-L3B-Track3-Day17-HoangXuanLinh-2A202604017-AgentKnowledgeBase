"""Part 6 — ablation "graph v2" (CÓ gọi LLM; KHÔNG sửa out/bench_results.jsonl).

    python analysis/part6_graph_v2.py

Bật hai công tắc trong kb/graph_rag.py (seed theo trang khác nhau, đoạn văn xếp theo độ liên quan),
chạy graph và hybrid trên cả 25 câu bằng benchmark.run_one (cùng generator, cùng judge), rồi so với
v1 trong out/bench_results.jsonl. Kết quả lưu ở out/graph_v2_eval.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")  # Vietnamese output on Windows terminals

from kb import benchmark, graph_rag  # noqa: E402

GROUP = ("multi_hop", "cross_component", "conflict")


def main() -> None:
    v1 = {}
    for line in benchmark.RESULTS.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        v1[(r["system"], r["id"])] = r
    graph_rag.SEED_DISTINCT_PAGES = True
    graph_rag.PASSAGES_BY_RELEVANCE = True
    qs = benchmark.load_questions()
    fns = {"graph": graph_rag.answer, "hybrid": lambda q: graph_rag.answer(q, hybrid=True)}
    rows = {(s, q["id"]): benchmark.run_one(s + "_v2", fns[s], q) for s in fns for q in qs}

    print("| id | type | flat | graph v1 | graph v2 | hybrid v1 | hybrid v2 |")
    print("|---|---|---|---|---|---|---|")
    for q in qs:
        i = q["id"]
        cells = [v1[("flat", i)]["score"], v1[("graph", i)]["score"], rows[("graph", i)]["score"],
                 v1[("hybrid", i)]["score"], rows[("hybrid", i)]["score"]]
        mark = " ←" if cells[1] != cells[2] or cells[3] != cells[4] else ""
        print(f"| {i} | {q['type']} | " + " | ".join(str(c) for c in cells) + f" |{mark}")

    def acc(get, ids):
        return sum(get(i) for i in ids) / len(ids)

    all_ids = [q["id"] for q in qs]
    grp = [q["id"] for q in qs if q["type"] in GROUP]
    print("\n| system | accuracy (25) | recall (23) | nhóm bonus (8) |")
    print("|---|---|---|---|")
    for name, get, rec in [
        ("flat", lambda i: v1[("flat", i)]["score"], lambda i: v1[("flat", i)]["recall"]),
        ("graph v1", lambda i: v1[("graph", i)]["score"], lambda i: v1[("graph", i)]["recall"]),
        ("graph v2", lambda i: rows[("graph", i)]["score"], lambda i: rows[("graph", i)]["recall"]),
        ("hybrid v1", lambda i: v1[("hybrid", i)]["score"], lambda i: v1[("hybrid", i)]["recall"]),
        ("hybrid v2", lambda i: rows[("hybrid", i)]["score"], lambda i: rows[("hybrid", i)]["recall"]),
    ]:
        recs = [rec(i) for i in all_ids if rec(i) is not None]
        print(f"| {name} | {acc(get, all_ids):.0%} | {sum(recs) / len(recs):.0%} | {acc(get, grp):.1%} |")
    (ROOT / "out" / "graph_v2_eval.json").write_text(
        json.dumps(list(rows.values()), indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
