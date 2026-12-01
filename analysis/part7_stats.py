"""Part 7 — Checkpoint 7: bootstrap CI, điểm hoà vốn, nhóm bonus (KHÔNG gọi LLM).

    python analysis/part7_stats.py

Đọc out/bench_results.jsonl (bản ghi cuối cùng cho mỗi (system, id)) và out/index_costs.json.
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")  # Vietnamese output on Windows terminals

OUT = ROOT / "out"
SYSTEMS = ["closed_book", "flat", "agentic", "wiki", "graph", "hybrid"]


def load_rows() -> dict[tuple[str, str], dict]:
    latest = {}
    for line in (OUT / "bench_results.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        latest[(r["system"], r["id"])] = r
    return latest


def bootstrap(a: list[float], b: list[float], n: int = 1000, seed: int = 17) -> tuple[float, float, float]:
    """Paired bootstrap of mean(a) - mean(b): resample question indices with replacement."""
    rng = random.Random(seed)
    k = len(a)
    diffs = []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        diffs.append(sum(a[i] - b[i] for i in idx) / k)
    diffs.sort()
    return sum(x - y for x, y in zip(a, b)) / k, diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]


def main() -> None:
    rows = load_rows()
    ids = sorted({i for _, i in rows})
    score = {s: [rows[(s, i)]["score"] for i in ids] for s in SYSTEMS}

    print("== Bootstrap 95% CI cho hiệu accuracy (1000 lần lấy mẫu lại 25 câu, có hoàn lại)")
    pairs = [(s, "flat") for s in SYSTEMS if s != "flat"] + [("agentic", "wiki"), ("hybrid", "graph")]
    for a, b in pairs:
        d, lo, hi = bootstrap(score[a], score[b])
        sig = "có ý nghĩa" if lo > 0 or hi < 0 else "CHỨA 0 -> chưa đủ bằng chứng"
        print(f"  {a:12s} - {b:8s}: {d:+6.1%}  CI [{lo:+6.1%}, {hi:+6.1%}]  {sig}")

    print("\n== Chi phí / câu, token, lời gọi (trung bình 25 câu, không tính judge)")
    per = {}
    for s in SYSTEMS:
        rs = [rows[(s, i)] for i in ids]
        per[s] = {k: sum(r[k] for r in rs) / len(rs) for k in ("cost_usd", "input_tokens", "output_tokens", "calls")}
        print(f"  {s:12s} cost/q {per[s]['cost_usd']:.5f}  in {per[s]['input_tokens']:7.0f}  "
              f"out {per[s]['output_tokens']:5.0f}  calls {per[s]['calls']:.2f}")
    a, f = per["agentic"], per["flat"]
    print(f"  agentic / flat: calls x{a['calls'] / f['calls']:.2f}, tokens in x{a['input_tokens'] / f['input_tokens']:.2f}, "
          f"cost x{a['cost_usd'] / f['cost_usd']:.2f}")

    print("\n== Điểm hoà vốn: N = chi phí index / (cost/q baseline - cost/q hệ thống)")
    costs = json.loads((OUT / "index_costs.json").read_text(encoding="utf-8"))
    for name, sysname in (("wiki", "wiki"), ("graph", "graph"), ("graph", "hybrid")):
        idx = costs[name]["cost_usd"]
        for base in ("flat", "agentic"):
            saving = per[base]["cost_usd"] - per[sysname]["cost_usd"]
            verdict = f"{idx / saving:,.0f} câu" if saving > 0 else "không bao giờ (mỗi câu ĐẮT hơn baseline)"
            print(f"  {sysname:7s} (index {name} {idx:.3f} USD) vs {base:8s}: tiết kiệm/q {saving:+.5f} -> {verdict}")

    print("\n== Nhóm bonus: multi_hop + cross_component + conflict")
    group = [i for i in ids if rows[("flat", i)]["type"] in ("multi_hop", "cross_component", "conflict")]
    for s in SYSTEMS:
        acc = sum(rows[(s, i)]["score"] for i in group) / len(group)
        print(f"  {s:12s} {acc:6.1%}  (n={len(group)})")
    flat_acc = sum(rows[("flat", i)]["score"] for i in group) / len(group)
    print(f"  cần graph/hybrid >= flat + 15pp = {flat_acc + 0.15:.1%} (tối đa có thể: 100%)")

    print("\n== Recall cao (=1) nhưng điểm < 1")
    for s in SYSTEMS[1:]:
        bad = [f"{i}({rows[(s, i)]['score']})" for i in ids
               if rows[(s, i)]["recall"] == 1 and rows[(s, i)]["score"] < 1]
        print(f"  {s:8s} {', '.join(bad) or '-'}")


if __name__ == "__main__":
    main()
