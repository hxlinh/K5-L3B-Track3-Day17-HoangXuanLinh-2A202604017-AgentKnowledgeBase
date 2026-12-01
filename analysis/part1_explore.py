"""Part 1 — Khám phá corpus (script phân tích, nộp kèm để kiểm chứng số liệu).

    python analysis/part1_explore.py

In ra: số trang theo section, trang dài/ngắn nhất, cặp trang gần trùng (Jaccard shingle 5 từ),
symbol API phổ biến nhất, và vài tín hiệu "khó cho chunk retrieval" (câu hỏi cần nhiều trang,
trang nói về PDF export có thể mâu thuẫn).
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")  # Vietnamese output on Windows terminals

from kb.crawl import load_pages  # noqa: E402


def shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    """Tập các cụm n từ liên tiếp (lowercase). Hai trang chung nhiều shingle = nội dung gần trùng."""
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def main() -> None:
    pages = load_pages()
    print(f"Tổng: {len(pages)} trang, {sum(len(p['markdown']) for p in pages):,} ký tự\n")

    # 1) Số trang theo section
    print("== Số trang theo section")
    for sec, n in Counter(p["section"] for p in pages).most_common():
        print(f"  {sec:20s} {n}")

    # 2) Dài nhất / ngắn nhất (theo số ký tự markdown)
    by_len = sorted(pages, key=lambda p: len(p["markdown"]))
    print("\n== 5 trang ngắn nhất")
    for p in by_len[:5]:
        print(f"  {len(p['markdown']):6,d}  {p['slug']}")
    print("== 5 trang dài nhất")
    for p in by_len[-5:][::-1]:
        print(f"  {len(p['markdown']):6,d}  {p['slug']}")

    # 3) Cặp gần trùng: Jaccard trên shingle 5 từ >= 0.5
    sh = {p["slug"]: shingles(p["markdown"]) for p in pages}
    sec = {p["slug"]: p["section"] for p in pages}
    pairs = []
    for a, b in combinations(sh, 2):
        j = jaccard(sh[a], sh[b])
        if j >= 0.5:
            pairs.append((j, a, b))
    pairs.sort(reverse=True)
    cross = [x for x in pairs if sec[x[1]] != sec[x[2]]]
    print(f"\n== Cặp gần trùng (Jaccard >= 0.5): {len(pairs)} cặp, trong đó {len(cross)} cặp KHÁC section")
    for j, a, b in pairs:
        tag = "khác section" if sec[a] != sec[b] else "cùng section"
        print(f"  {j:.2f}  {a}  <->  {b}   ({tag})")

    # 4) Symbol API xuất hiện ở nhiều trang nhất
    sym = Counter(s for p in pages for s in set(p["symbols"]))
    print(f"\n== Top 15 symbol (tổng {len(sym)} symbol khác nhau; số trang chứa symbol)")
    for s, n in sym.most_common(15):
        print(f"  {n:3d}  {s}")
    no_sym = sum(1 for p in pages if not p["symbols"])
    print(f"  ({no_sym} trang không có symbol nào)")

    # 5) Tín hiệu khó: câu hỏi cần nhiều trang gold
    qs = json.loads((ROOT / "data" / "questions.json").read_text(encoding="utf-8"))
    print("\n== Câu hỏi theo loại và số trang gold cần dùng")
    by_type: dict[str, list] = {}
    for q in qs:
        by_type.setdefault(q["type"], []).append(len(q["gold_pages"]))
    for t, ns in by_type.items():
        print(f"  {t:16s} {len(ns):2d} câu, số trang gold: {ns}")

    # 6) Tín hiệu mâu thuẫn: trang nào nói về PDF export + thư viện bên ngoài
    print("\n== Trang nhắc tới 'PDF' cùng từ khoá dependency/library/PDFKit")
    for p in pages:
        md = p["markdown"]
        if "pdf" in md.lower() and re.search(r"pdfkit|third-party|dependenc|librar", md, re.I):
            hits = [ln.strip() for ln in md.splitlines()
                    if "pdf" in ln.lower() and re.search(r"pdfkit|third-party|dependenc|librar", ln, re.I)]
            print(f"  {p['slug']}")
            for h in hits[:3]:
                print(f"      > {h[:140]}")


if __name__ == "__main__":
    main()
