"""Part 3 — Checkpoint 3: trace agentic vs flat trên vài câu (CÓ gọi LLM, có cache).

    python analysis/part3_trace.py q01 q10 q24

In trace từng bước, lý do dừng, số lời gọi/token của agentic so với flat, và câu trả lời khi
ở 3 chế độ INSUFFICIENT_MODE (các lần sau dùng lại cache judge, chỉ tốn lời gọi generate).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")  # Vietnamese output on Windows terminals

from kb import agentic_rag, flat_rag, llm  # noqa: E402


def run(fn, question):
    llm.reset_usage()
    out = fn(question)
    u = llm.reset_usage()
    return out, u


def main() -> None:
    ids = sys.argv[1:] or ["q01", "q10", "q24"]
    qs = {q["id"]: q for q in json.loads((ROOT / "data" / "questions.json").read_text(encoding="utf-8"))}
    for qid in ids:
        q = qs[qid]
        print("=" * 100)
        print(f"{qid} [{q['type']}] {q['question']}")
        print(f"gold: {q['gold_pages']}")

        flat, uf = run(flat_rag.answer, q["question"])
        print(f"\n-- flat: {uf.calls} calls, {uf.input_tokens} in / {uf.output_tokens} out, "
              f"pages={flat['pages']}")
        print("   " + flat["answer"][:300].replace("\n", " "))

        for mode in ("generate", "hedge", "abstain"):
            agentic_rag.INSUFFICIENT_MODE = mode
            out, ua = run(agentic_rag.answer, q["question"])
            print(f"\n-- agentic (mode={mode}): {ua.calls} calls, {ua.input_tokens} in / "
                  f"{ua.output_tokens} out, steps={out['steps']}, stop={out['stop']}, "
                  f"sufficient={out['sufficient']}")
            if mode == "generate":
                for i, t in enumerate(out["trace"], 1):
                    print(f"   step {i}: sufficient={t['sufficient']} -> {t['action']}({t['arg']}) "
                          f"added={len(t['added'])}  missing: {t['missing'][:90]}")
                print(f"   pages={out['pages']}")
            print("   " + out["answer"][:300].replace("\n", " "))


if __name__ == "__main__":
    main()
