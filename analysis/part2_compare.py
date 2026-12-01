"""Part 2 — Checkpoint 2: fixed vs heading chunks, đo gold-page recall@top-6 (KHÔNG gọi LLM).

    python analysis/part2_compare.py

Với mỗi câu hỏi có gold page: lấy top-6 chunk như flat_rag.answer (k=6), gom slug, xem trang gold
có lọt vào không. Chạy thêm biến thể "query dedup" (mỗi token query chỉ tính 1 lần) để so với
lựa chọn mặc định (token lặp tính nhiều lần).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")  # Vietnamese output on Windows terminals

from kb.retriever import get_retriever, tokenize  # noqa: E402

K = 6


def top_pages(strategy: str, question: str, dedup: bool) -> list[str]:
    r = get_retriever(strategy)
    toks = tokenize(question)
    if dedup:
        toks = list(dict.fromkeys(toks))
    ids = [i for i, _ in r.bm25.top(toks, K)]
    return list(dict.fromkeys(r.chunks[i]["slug"] for i in ids))


def recall(pages: list[str], gold: list[str]) -> float:
    return sum(g in pages for g in gold) / len(gold)


def main() -> None:
    qs = [q for q in json.loads((ROOT / "data" / "questions.json").read_text(encoding="utf-8"))
          if q["gold_pages"]]
    variants = [("fixed", False), ("heading", False), ("fixed", True), ("heading", True)]
    totals = {v: 0.0 for v in variants}

    print(f"{'id':4s} {'type':15s} {'fixed':>6s} {'heading':>8s}   question / gold")
    for q in qs:
        r = {v: recall(top_pages(v[0], q["question"], v[1]), q["gold_pages"]) for v in variants}
        for v in variants:
            totals[v] += r[v]
        mark = "  <-- khác" if r[("fixed", False)] != r[("heading", False)] else ""
        print(f"{q['id']:4s} {q['type']:15s} {r[('fixed', False)]:6.2f} {r[('heading', False)]:8.2f}   "
              f"{q['question'][:70]}{mark}")
        print(f"{'':28s}gold: {', '.join(q['gold_pages'])}")

    n = len(qs)
    print(f"\nTrung bình gold-page recall@top-{K} chunk trên {n} câu có gold:")
    for (s, d), t in totals.items():
        print(f"  {s:8s} {'query dedup' if d else 'token lặp tính nhiều lần':26s} {t / n:.3f}")

    # Ví dụ tokenizer tạo token trùng lặp
    ex = "Can I use setMapMode with map mode?"
    print(f"\nVí dụ tokenize({ex!r}):\n  {tokenize(ex)}")


if __name__ == "__main__":
    main()
