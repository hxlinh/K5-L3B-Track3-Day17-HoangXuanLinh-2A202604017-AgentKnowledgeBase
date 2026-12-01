# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Hoàng Xuân Lĩnh · **MSSV:** 2A202604017 · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=gpt-5.4-mini`, `MODEL_FAST=gpt-5.4-nano` (giá USD per 1M token in/out: strong 0.75/4.50, fast 0.20/1.25)

> Số liệu lấy từ `out/benchmark.md`, `out/index_costs.json` và các script trong `analysis/` (nộp kèm để kiểm chứng; script nào gọi LLM thì dùng cache). Tổng chi phí API của cả lab ước tính dưới 2 USD.

## 0. Đọc repo

1. **Vì sao công bằng:** mọi hệ thống đều gọi chung `llm.chat()` (cùng model, cùng `max_tokens`) và cùng `generate()` với `ANSWER_SYSTEM`, nên chỉ có context là khác nhau. Khi gặp lại trong cache, code vẫn cộng lại token và latency gốc. Bộ đếm `Usage` là `threading.local`; trong `imap()`, mỗi thread con reset bộ đếm rồi `_merge` (có `_lock`) vào **bộ đếm của thread cha**, nên token song song được tính về đúng câu hỏi hoặc đúng bước build.
2. **Metadata:** `url, title, section, prev, next, links, symbols` (cộng `slug`, `markdown`). `next` thành cạnh `NEXT`; `links` thành cạnh `LINKS_TO` và tool `follow_links` (Part 3); `symbols` thành node `sym:` cùng cạnh `MENTIONS`/`MEMBER_OF` (Part 5a).
3. **Loại câu:** 13 single_hop, 4 multi_hop, 3 cross_component, 2 aggregation, 2 unanswerable, 1 conflict. **Dự đoán:** flat thua ở multi_hop, cross_component và aggregation, vì cần thông tin từ nhiều trang. **Thực tế (mục 7): dự đoán sai phần lớn.** Flat đạt 100% ở multi_hop/cross_component, 75% ở aggregation (bằng mọi hệ thống khác), và thua thật ở **conflict (0%)**.

## 1. Khám phá corpus

| timeline-js | timeline-react | examples | features | installing | basics | best-practices | integrations | about | graph-nexus | site |
|---|---|---|---|---|---|---|---|---|---|---|
| 24 | 21 | 13 | 12 | 10 | 8 | 7 | 6 | 5 | 3 | 1 |

- **Quy mô:** 110 trang, khoảng 444K ký tự.
- **Dài / ngắn nhất:** dài nhất `timeline-js-api` (41K ký tự), ngắn nhất `examples-teammessages` (105 ký tự).
- **Gần trùng:** **17 cặp** có Jaccard shingle-5 ≥ 0.5, trong đó 16 cặp là `timeline-js-*` ↔ `timeline-react-*` (tới 0.98).
- **Top symbol:** `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8). Có 266 symbol, 76 trang không có symbol nào.

**Nhận xét:** retrieval theo chunk khó vì ba lý do:
- **Trùng lặp:** cặp JS/React chiếm chỗ trong top-k.
- **Thông tin rải rác:** "PDF cần thư viện?" nằm ở 4 trang thuộc 4 section khác nhau.
- **Mâu thuẫn thật:** `features-pdf-export` ghi *"Dependencies: None"*, còn `about-security` và `third-party-libraries` ghi cần PDFKit.

## 2. Chunking, BM25, flat RAG

| Câu | Gold | `fixed` top-6 | `heading` top-6 |
|---|---|---|---|
| q01 · q23 | webgl · performance/combos/layout | 1/1 · 3/3 | 1/1 · 3/3 |
| q09 · q10 · q18 | 2 trang mỗi câu | 1/2 mỗi câu | 1/2 mỗi câu |
| **q11** | pdf-export, about-security, third-party | **2/3** | **3/3** |
| **Trung bình 23 câu có gold** | | **0.920** | **0.935** |

`heading` chỉ thắng ở q11. Chunk `PDF Export > Dependencies` chỉ có một câu *"None. The PDF writer is built into Nexus"*. **Breadcrumb** thêm các từ "PDF Export Dependencies" vào chunk, nên BM25 khớp được câu hỏi; với `fixed`, câu này bị lẫn trong một cửa sổ 1200 ký tự. **Tokenizer** tách `GraphNexus.webGLSupport` thành `graphnexus, web, gl, support…`, nên câu hỏi bằng lời thường khớp được tên API viết liền. Tác dụng phụ là sinh token trùng (`setMapMode … map mode` cho `map`, `mode` hai lần); bỏ token trùng trong query thì recall không đổi.

## 3. Agentic loop

Judge parse lỗi, `action` lạ hoặc thiếu `arg` thì chuyển thành `answer` (dừng an toàn); chuỗi `"false"` được parse đúng. Vòng lặp có 4 điều kiện dừng: judge chọn answer, hết `max_steps`, **kẹt** (không có `id` mới), và **context > 14000 ký tự** (thêm nữa sẽ đẩy mất kết quả search đầu).

| Câu | Bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| q01 | 1 | `answer` | đủ |
| q23 | 3 | `open_page(basics-layout-basics)` → `search(open circular combo default arrangement)` → `answer` | đủ |
| q24 | 2 | `search(commercial Nexus license cost…)` → **lặp lại đúng câu đó** | kẹt → "does not cover this" |

- **Không có trace `follow_links`:** trong 25 câu, judge (nano) không lần nào chọn tool này. Kể cả câu tự đặt chỉ giải được bằng link (*"trang nào đứng sau Map Mode?"*), judge vẫn search hai lần rồi kẹt. Judge cũng lặp lại search cũ dù prompt đã cấm (q13, q24, q25); điều kiện "kẹt" bắt được cả ba.
- **Khi judge nói "chưa đủ":** tôi so 3 chế độ: `abstain` (từ chối), `generate` (trả lời bình thường), `hedge` (trả lời phần có, nói rõ phần thiếu, không kết luận chắc chắn). Ở **q13**, judge nói chưa đủ dù evidence đã có đáp án: `abstain` mất điểm, còn `generate` và `hedge` đều đúng. Ở q24/q25 cả ba đều từ chối đúng. Tôi chọn **`hedge`**.
- **Chi phí so với flat:** **2.4 lần** số lời gọi, **2.36 lần** token vào, latency 3.43 s so với 1.60 s, chi phí 1.31 lần (judge chạy trên model fast). Accuracy chỉ hơn **+2 điểm %**, và khoảng tin cậy chứa 0.

## 4. Compiled wiki

- **`CONFLICT:` tìm được** (bài `dependencies-security`): *"PDF export requires PDFKit and optionally SVG-to-PDFKit [graph-nexus-about-security] [graph-nexus-integrations-third-party-libraries] vs PDF export has no dependencies because the PDF writer is built into Nexus [graph-nexus-features-pdf-export]"*. **Kiểm tra trên trang gốc:** `features-pdf-export` ghi *"None. The PDF writer is built into Nexus, so there is nothing extra to install"*; `about-security` ghi *"Using PDF chart export requires importing PDFKit"*; `installing-upgrading` ghi `pdfkit.standalone.js` là *"Required for PDF export"*. Đây là mâu thuẫn thật.
- **Chi phí index:** 132 lời gọi (110 fast + 22 strong), 201,446 / 62,937 token, 544 s, **0.27 USD**.
- **Chất lượng:**
  - Lần build đầu **bỏ sót** mâu thuẫn PDF, vì prompt chỉ dặn so nhóm related với member. Sửa thành "so mọi fact giữa các trang" thì bắt được. Bài `export` (170 fact) vẫn ghi "None found", vì prompt quá dài nên model bỏ sót.
  - Trong 27 dòng CONFLICT có nhiều dòng báo nhầm (ví dụ "WebGL mặc định" vs "WebGL mặc định từ 3.5").
  - Hỏi q11 trên wiki 4 lần thì sai 1 lần, dù chunk CONFLICT đứng hạng 1.

## 5. Knowledge graph

| Lớp | Cạnh | Node |
|---|---|---|
| deterministic (1252) | MENTIONS 434, LINKS_TO 347, MEMBER_OF 266, IN_SECTION 110, NEXT 95 | Page 110, Section 11, Symbol 266, Object 12 |
| llm (971) | CONFIGURED_BY 268, REQUIRES 262, PART_OF 172, DEFAULT_IS 129, ALTERNATIVE_TO 50, INCOMPATIBLE_WITH 35, IGNORES 33, REPLACED_BY 22 | Feature 224, Value 150, Option 110, Method 78, Component 57, Library 35, Mode 17, Event 16 |
| derived (2005) | MENTIONED_IN 1207, RELATED 798 | – |

Tổng cộng 1086 node, 4228 cạnh (chạy `--no-llm` thì được 399 / 1408). Chi phí index: 110 lời gọi strong, 138K / 67K token, **0.41 USD**.

- **Triple bị loại:** 2/973. Sai ontology **0.1%** (`Nexus -[SUPPORTED_BY]-> TypeScript`), sai evidence **0.1%** (evidence `"Page: # Deprecation Process"` chép từ header của prompt).
- **3 triple hữu ích:** `EigenCentrality -[INCOMPATIBLE_WITH]-> link direction` (q07); `map mode -[INCOMPATIBLE_WITH]-> createLink()`; `focus -[REPLACED_BY]-> filtering` (q13).
- **Triple sai lọt lưới:** `Chart.load -[REPLACED_BY]-> Chart.merge`, evidence *"call either chart.load(), chart.merge() or chart.expand()"*. Câu gốc chỉ liệt kê lựa chọn, không nói hàm nào thay hàm nào. Triple lọt vì `evidence_ok` chỉ kiểm tra câu trích **có trong trang**, không kiểm tra nó **chứng minh quan hệ**. `Lens -[REPLACED_BY]-> closed groups` thì bị đảo chiều. Vì vậy tỉ lệ loại 0.2% không có nghĩa là 99.8% triple đúng.

## 6. GraphRAG

- **q11:**
  - Seed gồm `ent:pdf export`, `ent:nexus` (thực thể quá chung) và 3 trang BM25.
  - Subgraph: 189 node / 51 trang, chứa **cả 3 trang gold**. Context gồm `features-pdf-export, features-chart-export, graph-nexus, graph-nexus-api, third-party-libraries, about-security`.
  - Top-6 của flat cũng có đủ 3/3 gold. Nhưng flat, graph và hybrid **đều trả lời một phía** ("Yes, PDFKit"); chỉ wiki nêu ra mâu thuẫn.
- **Bỏ hub cut-off:** subgraph tăng lên 373 node / **95 trên 110 trang**. Context và câu trả lời không đổi, vì chỉ giữ 40 fact điểm cao nhất. Cut-off giữ subgraph có trọng tâm; nếu bỏ cả `MAX_FACTS` thì context sẽ toàn nhiễu.
- **Vì sao graph thua flat:**
  - **q03:** mỗi trang chỉ được 1 đoạn văn. Đoạn của `layout-basics` là phần "Introduction", không chứa "organic". Trang mục lục `graph-nexus-api` chiếm mất một chỗ, vì được nhiều fact nhắc tới.
  - **q18:** seed lấy "trang của 3 chunk đầu", mà 2 chunk cùng một trang, nên `about-deprecation-process` không bao giờ vào subgraph.
- **Ablation "graph v2"** (2 công tắc, mặc định tắt): seed lấy 3 trang khác nhau, và xếp đoạn văn theo BM25 trước. Chạy trên cả 25 câu: **graph v2 đạt 94% accuracy, 98% recall** (v1: 86%, 92%), sửa đúng q03 và q18. Hybrid v2 đạt 90% (q07 tụt từ 0.5 xuống 0). v2 được chỉnh *sau khi* xem lỗi trên chính bộ câu này, nên con số là lạc quan; bảng benchmark chính giữ nguyên v1.

## 7. Benchmark

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 28% | 0% | 1.65 | 1.0 | 51 / 83 | 0.0004 | 0 |
| flat | 92% | 93% | 1.60 | 1.0 | 1004 / 59 | 0.0010 | 0 |
| agentic | 94% | 92% | 3.43 | 2.4 | 2369 / 125 | 0.0013 | 0 |
| wiki | 84% | 96% | 1.29 | 1.0 | 3405 / 59 | 0.0028 | 0 |
| graph | 86% | 92% | 1.31 | 1.0 | 2645 / 53 | 0.0022 | 0 |
| hybrid | 88% | 100% | 1.34 | 1.0 | 2741 / 60 | 0.0023 | 0 |

Index một lần: wiki 0.27, graph 0.41, global (bonus) 0.11 USD.

1. **Hệ thống thắng theo loại câu:**
   - **single_hop:** flat/agentic 96%. Wiki thấp nhất (77%); ví dụ **q04**: bài wiki gộp sai thành "lens cho cả combo tròn lẫn chữ nhật".
   - **conflict:** chỉ **wiki** đúng (q11).
   - **multi_hop / cross_component:** flat, agentic và hybrid đều 100%.
   - **aggregation:** mọi hệ thống 75%; **q07 bị 0.5 ở cả 6 hệ thống**.
   - **unanswerable:** mọi hệ thống có retrieval đều 100%.
2. **Recall và accuracy:** recall chỉ giải thích accuracy ở mức thô (closed_book: 0% recall, 28% accuracy). Hybrid có recall 100% nhưng chỉ đạt 88%. Các trường hợp **recall = 1 mà vẫn sai:**
   - q11: flat/graph/hybrid có đủ 3/3 trang gold nhưng chọn một phía;
   - q03: graph/hybrid có trang gold nhưng sai đoạn văn;
   - q04: wiki có trang gold nhưng bài tóm tắt sai.

   Đúng trang chưa đủ: còn cần đúng đoạn văn và cách xử lý đúng.
3. **Hoà vốn:** N = chi phí index ÷ (chi phí/câu của baseline − chi phí/câu của hệ thống). Wiki (0.0028) và graph (0.0022) đều đắt hơn flat (0.0010) và agentic (0.0013) **mỗi câu**, vì context lớn hơn 2.6–3.4 lần. Mẫu số âm, nên **không bao giờ hoà vốn**. Lý do duy nhất để trả chi phí index là chất lượng ở loại câu riêng: wiki cho câu conflict, global cho câu aggregation.
4. **Kiểm tra tay 5 câu: đồng ý 4/5 (80%).**
   - q03 graph 0 / tôi 0; q04 wiki 0 / 0; q19 flat 0.5 / 0.5; q23 agentic 1 / 1.
   - **q11 flat: judge 0, tôi 0.5.** `JUDGE_SYSTEM` ghi "chọn một phía → 0.5", vậy mà cùng một kiểu trả lời, judge cho flat 0, agentic 0.5, graph 0.
   - Ở q19, judge trừ điểm vì "sai tên `GraphNexus`", trong khi chính câu hỏi dùng tên này.
   - **Thiên lệch:** judge cùng model với generator (`gpt-5.4-mini`), nên có nguy cơ tự ưu tiên câu trả lời của chính mình (Panickssery et al. 2024) và ưu tiên câu trả lời dài hoặc nhiều trích dẫn (Zheng et al. 2023). Chênh lệch giữa các hệ thống chỉ 1–2 câu, nên vài lần chấm lệch như q11 đủ đảo thứ hạng.
5. **Bootstrap (theo cặp, 1000 lần):**

   | so sánh | chênh lệch | CI 95% |
   |---|---|---|
   | agentic − flat | +2% | [0, +6] |
   | wiki − flat | −8% | [−20, +6] |
   | graph − flat | −6% | [−16, 0] |
   | hybrid − flat | −4% | [−12, 0] |

   **Mọi khoảng đều chứa 0**; chỉ closed_book − flat (−64%, [−80, −44]) là có ý nghĩa. Với 25 câu, chưa thể nói hệ thống có retrieval nào hơn hệ thống nào.

**Giới hạn:**
- Chỉ 25 câu, conflict n=1.
- Mỗi cấu hình chạy 1 lần, trong khi kết quả không ổn định (wiki q11 sai 1/4 lần).
- Judge cùng model với generator, và chấm không nhất quán.
- Giá token lấy từ trang tổng hợp giá, chưa đối chiếu hoá đơn.
- Graph v2 và prompt của wiki được chỉnh sau khi đã xem lỗi.

## Bonus

- **Global summaries (`kb/global_rag.py`):**
  - **Cách làm:** Louvain (`resolution=1.5`) trên phần **có ngữ nghĩa** của đồ thị. Bỏ IN_SECTION/NEXT/MEMBER_OF, vì nếu giữ thì cộng đồng chỉ trùng với section/object; `RELATED` giữ trọng số. Kết quả: **22 cộng đồng** (8–175 node). Mỗi cộng đồng được tóm tắt thành một bài báo cáo có `[slug]` (ví dụ "Graph Centrality and Self Links"). Khi trả lời, BM25 chọn top-5 bài báo cáo.
  - **Chi phí index:** 22 lời gọi, **0.11 USD**.
  - **Kết quả:** trên câu aggregation, global đạt **100%**, so với 75% của mọi hệ thống khác. Ở **q07**, mọi hệ thống khác chỉ được 0.5 (ví dụ flat bỏ sót betweenness); global trả lời đủ, vì bài báo cáo liệt kê gọn mọi phép đo cùng `directed:true` / `direction:'any'` ở một chỗ.
  - **Đánh đổi:** trên cả 25 câu, global chỉ đạt **80%** (mất chi tiết ở q14, q15, q19). Recall của global bị thổi phồng (trích tới 37 trang), nên không dùng để so sánh.
- **Graph thắng có lý do:** điều kiện là hơn flat ≥ 15 điểm % trên nhóm multi_hop + cross_component + conflict (8 câu). Flat đã đạt **87.5%** trên nhóm này, nên graph phải đạt **≥ 102.5%**: không phiên bản nào đạt được, vì kể cả đúng 8/8 cũng chỉ hơn +12.5 điểm %. Kết quả: graph v1 81.2%, hybrid 87.5%, **graph v2 93.8% (+6.3 điểm %)**, giải thích được bằng q03/q18 (mục 6), nhưng là bản chỉnh sau khi xem lỗi. Tôi nghĩ với kết quả Graph v2 này có thể được nhận điểm bonus.

## 8. Khuyến nghị

> *Với tài liệu SDK thật của công ty, tôi sẽ chọn tuỳ theo hiện trạng tài liệu và cách người dùng hỏi, vì mỗi hệ thống thắng ở một chỗ.*

Mặc định, tôi chọn **flat RAG** (heading chunks + BM25): đạt 92%, rẻ và nhanh nhất (0.001 USD/câu, 1.6 s), và không hệ thống nào hơn nó một cách có ý nghĩa thống kê. **Agentic ở chế độ hedge** dành cho câu khó, nếu chấp nhận gấp đôi độ trễ. Nếu tài liệu **hay mâu thuẫn hoặc lỗi thời**, tôi thêm **wiki**: không phải vì nó rẻ (nó không bao giờ hoà vốn), mà vì nó là hệ thống duy nhất trả lời đúng q11, và `_lint.md` là danh sách mâu thuẫn để đội viết tài liệu sửa ở nguồn. Nếu người dùng **hay hỏi câu tổng hợp**, tôi thêm **global summaries** (q07: 1.0 so với 0.5) cùng một bộ định tuyến. **Knowledge graph** chưa đáng tiền index ở quy mô này; chỉ nên cân nhắc với corpus lớn hơn, nhiều câu đa bước, và một bộ đánh giá lớn hơn 25 câu.
