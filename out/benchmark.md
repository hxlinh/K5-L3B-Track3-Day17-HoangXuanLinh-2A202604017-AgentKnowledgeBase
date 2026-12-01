# Benchmark results

25 questions · generator = MODEL_STRONG (`gpt-5.4-mini`) · judge = same model, judge cost excluded

prices (USD per 1M tokens in / out, as recorded per row): strong 0.75 / 4.5 · fast 0.2 / 1.25

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 28% | 0% | 1.65 | 1.0 | 51 / 83 | 0.0004 | 0 |
| flat | 92% | 93% | 1.60 | 1.0 | 1004 / 59 | 0.0010 | 0 |
| agentic | 94% | 92% | 3.43 | 2.4 | 2369 / 125 | 0.0013 | 0 |
| wiki | 84% | 96% | 1.29 | 1.0 | 3405 / 59 | 0.0028 | 0 |
| graph | 86% | 92% | 1.31 | 1.0 | 2645 / 53 | 0.0022 | 0 |
| hybrid | 88% | 100% | 1.34 | 1.0 | 2741 / 60 | 0.0023 | 0 |

## Accuracy by question type

| type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|
| aggregation (n=2) | 0% | 75% | 75% | 75% | 75% | 75% |
| conflict (n=1) | 50% | 0% | 50% | 100% | 0% | 0% |
| cross_component (n=3) | 33% | 100% | 100% | 83% | 100% | 100% |
| multi_hop (n=4) | 38% | 100% | 100% | 100% | 88% | 100% |
| single_hop (n=13) | 23% | 96% | 96% | 77% | 88% | 88% |
| unanswerable (n=2) | 50% | 100% | 100% | 100% | 100% | 100% |

## One-off indexing cost

| index | LLM calls | tokens in / out | LLM time (s) | cost (USD) |
|---|---|---|---|---|
| wiki | 132 | 201446 / 62937 | 543.6 | 0.2707 |
| graph | 110 | 138321 / 67159 | 396.6 | 0.406 |
| global | 22 | 35017 / 17552 | 123.4 | 0.1052 |

## Per-question scores

| id | type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|---|
| q01 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q02 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q03 | single_hop | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 |
| q04 | single_hop | 0.5 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 |
| q05 | single_hop | 0.5 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 |
| q06 | multi_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q07 | aggregation | 0.0 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| q08 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q09 | cross_component | 0.5 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 |
| q10 | cross_component | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q11 | conflict | 0.5 | 0.0 | 0.5 | 1.0 | 0.0 | 0.0 |
| q12 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q13 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q14 | cross_component | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q15 | single_hop | 0.0 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 |
| q16 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q17 | multi_hop | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q18 | multi_hop | 0.5 | 1.0 | 1.0 | 1.0 | 0.5 | 1.0 |
| q19 | single_hop | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| q20 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q21 | aggregation | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q22 | single_hop | 0.5 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 |
| q23 | multi_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q24 | unanswerable | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q25 | unanswerable | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

Prices come from PRICE_* in .env at run time (placeholders unless you set them); indexing cost is priced when the index is built. Latency = max(wall time, recorded LLM time): cache hits replay the original call latency.
