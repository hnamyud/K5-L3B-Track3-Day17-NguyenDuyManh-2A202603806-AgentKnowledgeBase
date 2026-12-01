# Báo cáo Lab Day 17: Agent Knowledge Base

**Họ tên:** Nguyễn Duy Mạnh · **MSSV:** 2A202603806 · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=cx/gpt-6.1-sol`, `MODEL_FAST=cx/gpt-6-luna`

## 0. Đọc repo (mục 0.1)

1. Trong `kb/llm.py`, mọi hệ thống đều đi qua cùng một hàm `llm.chat()` với cùng client, model (`MODEL_STRONG`, `MODEL_FAST`) và `max_tokens`; chỉ phần ngữ cảnh đưa vào prompt thay đổi. Khi trúng cache (`out/cache/llm_cache.jsonl`), `Usage.seconds` vẫn cộng lại độ trễ của lần gọi đầu nên số đo latency giữ nguyên khi chạy lại. Mỗi thread có bộ đếm `Usage` riêng qua `threading.local()`. Trong `imap()`, worker reset bộ đếm trước khi chạy rồi trong khối `finally` dùng `_lock` gọi `_merge(parent, child)` để cộng dồn token, số lời gọi và latency về bộ đếm của thread cha.
2. Trong `kb/crawl.py`, mỗi tệp ở `data/raw/*.md` chứa các trường metadata `url`, `title`, `section`, `prev`, `next`, `links`, `symbols` (hàm `read_page()` đọc lên sẽ gắn thêm `slug` và `markdown`). `prev` và `next` dùng để tạo cạnh `NEXT` ở lớp deterministic của đồ thị tri thức (Part 5). `links` phục vụ tool `follow_links` trong Agentic RAG (Part 3) và cạnh `LINKS_TO` (Part 5). `symbols` tạo node `sym:`/`obj:` và cạnh `MENTIONS`/`MEMBER_OF` (Part 5), từ đó suy ra cạnh `RELATED` ở lớp derived.
3. File `data/questions.json` gồm 25 câu thuộc 6 loại: `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1). Dự đoán trước khi chạy là `flat` làm tốt nhóm `single_hop`, nhưng dễ hụt ở `multi_hop` và `cross_component` (phải ghép 2 đến 3 trang khác section), `conflict` (`q11`, dễ chỉ lấy một phía mâu thuẫn) và `unanswerable` (`q24`, `q25`).

## 1. Khám phá corpus

| Section | Số trang | Section | Số trang |
|---|---:|---|---:|
| `timeline-js` | 24 | `best-practices` | 7 |
| `timeline-react` | 21 | `integrations` | 6 |
| `examples` | 13 | `about` | 5 |
| `features` | 12 | `graph-nexus` | 3 |
| `installing` | 10 | `site` | 1 |
| `basics` | 8 | Tổng | 110 |

Trang dài nhất là `graph-nexus-timeline-js-api` (41,246 ký tự), kế đến là `graph-nexus-timeline-react-api` (34,757) và `graph-nexus-api` (19,027); trang ngắn nhất là `examples-teammessages` (105 ký tự). Toàn corpus có 16 cặp trang gần trùng khác section (5-shingle Jaccard >= 0.5), đều nằm giữa `timeline-js` và `timeline-react` (cao nhất là `handling-time` 0.98 và `time-zones` 0.97). Các symbol xuất hiện ở nhiều trang nhất gồm `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8), cùng nhóm 6 trang gồm `Chart.options`, `Chart.expand`, `Chart.setProperties`, `Graph.neighbours`, `Chart.merge`.

Retrieval cấp chunk gặp khó trên corpus này vì 16 cặp trang song song `timeline-js` và `timeline-react` gần như giống hệt nhau, dễ chiếm trùng các vị trí top-k và đẩy mất trang cần đọc. Độ dài các trang cũng chênh lệch mạnh (nhóm trang API dài 19k đến 41k ký tự), nên cắt chunk cố định dễ làm đứt ngữ cảnh heading và tên hàm. Thông tin về cùng một chủ đề như xuất PDF, chính sách beta/deprecation hay tương tác giữa map mode với 3D và combos lại nằm rải ở nhiều section khác nhau và có chỗ mâu thuẫn trực tiếp, khiến một lượt tìm top-k khó gom đủ bằng chứng.

## 2. Chunking, BM25, flat RAG

Trên 110 trang, `fixed` tạo 499 chunk (median 1,200 ký tự), còn `heading` tạo 808 chunk (median 386 ký tự). Xét 23 câu có gold page, `fixed` đưa đủ toàn bộ gold page vào top-6 ở 19/23 câu, `heading` đạt 20/23 câu (cả hai đều có ít nhất 1 gold page ở 23/23 câu). Bảy câu đại diện:

| Câu hỏi | Loại | Gold page | `fixed` top-6 | `heading` top-6 |
|---|---|---|---|---|
| `q01` | `single_hop` | `integrations-webgl` | 1/1 | 1/1 |
| `q04` | `single_hop` | `basics-combos`, `basics-layout-basics` | 2/2 | 2/2 |
| `q06` | `multi_hop` | `features-self-links`, `features-graph-centrality` | 2/2 | 2/2 |
| `q10` | `cross_component` | `features-3d-view`, `basics-map-mode` | 1/2 | 1/2 |
| `q11` | `conflict` | `features-pdf-export`, `about-security`, `integrations-third-party-libraries` | 2/3 | 3/3 |
| `q17` | `multi_hop` | `features-aggregate-links`, `about-alpha-beta-features` | 2/2 | 2/2 |
| `q23` | `multi_hop` | `about-performance`, `basics-combos`, `basics-layout-basics` | 3/3 | 3/3 |

Khác biệt rõ nhất nằm ở `q11`: `heading` gom đủ cả 3 trang mâu thuẫn về PDF vì tách gọn mục `PDF Export > Dependencies` thành một chunk ngắn, còn `fixed` bị lẫn nội dung xung quanh nên sót 1 trang. Breadcrumb đặt đầu mỗi chunk (như `PDF Export > Dependencies`) giữ lại tên trang và tiêu đề mục cha cho các đoạn ngắn không lặp từ khóa chủ đề, nên BM25 vẫn khớp được truy vấn. Tokenizer tách `camelCase` và `dotted.names` (như `GraphNexus.webGLSupport` thành `graph`, `nexus`, `web`, `gl`, `support`) giúp câu hỏi ngôn ngữ tự nhiên ("WebGL support") khớp thẳng với tên hàm trong tài liệu API.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| `q01` (`single_hop`) | 1 | `answer()` | Judge đánh giá đủ ngữ cảnh (`sufficient=True`) |
| `q07` (`aggregation`) | 2 | `open_page("graph-nexus-features-graph-centrality")` (thêm 1) -> `answer()` | Mở trọn trang centrality để đủ cả 3 độ đo (`sufficient=True`) |
| `q25` (`unanswerable`) | 4 | `search("Svelte...")` -> `follow_links("graph-nexus")` -> `search("...Svelte framework...")` -> `open_page("...installing-graph-nexus")` | Hết `max_steps=4`, `sufficient=False`, từ chối đúng |
| `q24` (`unanswerable`) | 3 | `search(...)` (thêm 1) -> `search(...)` (thêm 1) -> `search(...)` (thêm 0) | Bị kẹt (`added=0`), `sufficient=False`, từ chối đúng |

Trên toàn bộ 25 câu ở Part 7, `agentic` gọi trung bình 2.3 lời gọi LLM mỗi câu (so với 1.0 của `flat`), tiêu thụ 2,968 token vào và 118 token ra (so với 1,359 / 68 của `flat`). Dù tổng token vào hơn gấp đôi, chi phí mỗi câu của `agentic` lại ở mức 0.0033 USD, thấp hơn nhẹ so với 0.0034 USD của `flat`, vì các bước judge chạy trên `MODEL_FAST` rẻ hơn 20 lần `MODEL_STRONG` và lượt tìm đầu chỉ lấy top-4 chunk thay vì top-6. Độ trễ trung bình tăng từ 8.28s lên 14.52s do phải gọi tuần tự qua nhiều bước.

## 4. Compiled wiki

Wiki biên dịch xong 22 trang chủ đề từ 110 trang gốc, gom 16 trang gần trùng (`timeline-react-*` về `timeline-js-*`) và ghi nhận 19 dòng `CONFLICT` trong `data/wiki/_lint.md`. Dòng mâu thuẫn PDF trong `data/wiki/export.md` (trích nguyên văn):

> `CONFLICT: PDF export has a built-in writer requiring no additional dependency, import, or script tag [graph-nexus-features-pdf-export] vs the legacy UMD upgrade guide requires pdfkit.standalone.cjs for PDF export and svg-to-pdfkit.cjs for SVG-to-PDF export [graph-nexus-installing-upgrading].`

Kiểm tra lại trên các trang gốc xác nhận mâu thuẫn này có thật: `graph-nexus-features-pdf-export.md` (dòng 20) ghi "None. The PDF writer is built into Nexus, so there is nothing extra to install, import or load with a script tag", trong khi `graph-nexus-about-security.md` (dòng 27) và `graph-nexus-integrations-third-party-libraries.md` (dòng 25) đều ghi xuất PDF cần import PDFKit (và tùy chọn SVG-to-PDFKit).

Chi phí index wiki (`out/index_costs.json`): 122 lời gọi (100 enrich mới + 22 compile; 10 trang đầu đã nằm trong cache từ lần smoke test), 239,413 token vào / 50,652 token ra, 1,449.5s thời gian LLM, ước tính 0.4392 USD theo mức giá mặc định trong `.env`.

## 5. Knowledge graph

Đồ thị đầy đủ sau 3 lớp có 823 node và 2,822 cạnh (bản `--no-llm` có 398 node và 1,398 cạnh):

| Loại node / quan hệ | Số lượng | Lớp |
|---|---:|---|
| `Symbol` (266), `Page` (110), `Section` (11), `Object` (11) | 398 | `deterministic` |
| `Option` (110), `Feature` (95), `Value` (84), `Method` (41), `Component` (37), `Library` (35), `Event` (12), `Mode` (11) | 425 | `llm` |
| `MENTIONS` (434), `LINKS_TO` (347), `MEMBER_OF` (256), `IN_SECTION` (110), `NEXT` (95) | 1,242 | `deterministic` |
| `CONFIGURED_BY` (204), `DEFAULT_IS` (80), `REQUIRES` (76), `PART_OF` (65), `IGNORES` (28), `ALTERNATIVE_TO` (19), `INCOMPATIBLE_WITH` (17), `REPLACED_BY` (13) | 502 | `llm` |
| `MENTIONED_IN` (700), `RELATED` (378) | 1,078 | `derived` |

Tỉ lệ triple bị loại trên 110 trang (đo qua `EXTRACT_STATS`): sai ontology 0.0% (0/502), sai evidence 0.0% (0/502); cả 502 triple từ `MODEL_STRONG` đều hợp lệ theo ontology và qua kiểm tra `evidence_ok()`. Chi phí index KG (`out/index_costs.json`): 100 lời gọi mới (10 trang đầu đã cache từ smoke test), 143,178 token vào / 35,989 token ra, 1,337.1s, ước tính 0.6462 USD.

Ba triple hữu ích nhất:
- `PDF export -[REQUIRES]-> PDFKit` (`graph-nexus-about-security`, `"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit..."`): nối thẳng vào chủ đề xuất PDF để lộ mâu thuẫn với trang `pdf-export` ở `q11`.
- `view3d -[INCOMPATIBLE_WITH]-> map mode` (`graph-nexus-features-3d-view`, `"Map mode is always 2D: view3d is ignored while a map is shown."`): trả lời trực tiếp câu giao thoa tính năng `q10`.
- `pageRank -[IGNORES]-> Self Links` và `degrees -[IGNORES]-> Self Links` (`graph-nexus-features-self-links`): giải trực tiếp câu multi-hop `q06`.

Một triple sai lọt qua bộ lọc: `chart.zoom (Method) -[CONFIGURED_BY]-> fit (Value)` (`graph-nexus-installing-using-graph-nexus-with-rollup`, evidence `"chart.zoom('fit');"`). Triple này lọt qua vì `CONFIGURED_BY` có trong ontology và chuỗi `"chart.zoom('fit');"` xuất hiện nguyên văn trên trang, dù `'fit'` chỉ là đối số gọi hàm trong ví dụ minh họa.

## 6. GraphRAG

Với `q11` (mâu thuẫn xuất PDF), `seeds()` chọn 3 thực thể (`ent:pdf export`, `ent:export`, `ent:nexus`) và 3 trang BM25 (`third-party-libraries`, `about-security`, `basics-architecture`). Sau 2-hop `expand()` với `HUB_DEGREE=40`, subgraph có 174 node và 377 cạnh; `textualize()` chọn ra 6 trang gồm đủ cả 3 gold page (`graph-nexus-features-pdf-export`, `graph-nexus-integrations-third-party-libraries`, `graph-nexus-about-security`) cùng `obfuscation-requirements`, `chart-export` và `graph-nexus`. Cả `flat` lẫn `graph` đều đạt 3/3 gold page ở `q11`, nhưng `graph` xếp thêm các fact kèm trích dẫn `evidence` từ nhiều trang ở đầu ngữ cảnh, giúp tăng recall ở câu giao thoa khác (chẳng hạn `q09` tăng từ 0.50 lên 1.00).

Khi bỏ hub cut-off (`HUB_DEGREE = 10^9`), subgraph của `q11` phình từ 174 node / 377 cạnh lên 243 node / 548 cạnh (tăng khoảng 40% node và 45% cạnh) do đi xuyên qua các node bậc cao. Sáu trang cuối cùng vẫn giữ nguyên vì `textualize()` kết hợp `_edge_score` với BM25 để lọc nhiễu, nhưng nếu thiếu bước xếp hạng này thì danh sách `MAX_FACTS` sẽ bị loãng bởi nhiều cạnh ngoài lề.

## 7. Benchmark

Bảng chính từ `out/benchmark.md` (25 câu, generator = `cx/gpt-6.1-sol`, judge cùng model, 0 lỗi):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 38% | 0% | 11.79 | 1.0 | 411 / 130 | 0.0021 | 0 |
| flat | 80% | 93% | 8.28 | 1.0 | 1359 / 68 | 0.0034 | 0 |
| agentic | 96% | 92% | 14.52 | 2.3 | 2968 / 118 | 0.0033 | 0 |
| wiki | 80% | 98% | 7.79 | 1.0 | 2160 / 66 | 0.0050 | 0 |
| graph | 86% | 91% | 6.49 | 1.0 | 2945 / 67 | 0.0066 | 0 |
| hybrid | 88% | 96% | 7.82 | 1.0 | 3050 / 69 | 0.0068 | 0 |

1. Hệ thống thắng theo từng loại câu: `agentic` đứng đầu ở mức 96% và đạt 100% trên `single_hop` (13 câu), `aggregation` (2 câu), `cross_component` (3 câu) và `unanswerable` (2 câu). Ở `q07`, `flat` chỉ đạt 0.5 vì thiếu mô tả của độ đo centrality còn lại, còn `agentic` gọi `open_page("graph-nexus-features-graph-centrality")` để đọc trọn trang và đạt 1.0. Ở `q25`, `flat` bịa lệnh cài Svelte (0.0), trong khi `agentic` kiểm tra thêm bằng `follow_links` và `open_page` rồi từ chối đúng (1.0). Riêng `conflict` (`q11`), `wiki` là hệ thống duy nhất đạt 100% (các hệ thống khác đều 50%) nhờ đã ghi sẵn dòng `CONFLICT:` trong `export.md`. Ở `multi_hop`, cả 5 hệ thống retrieval đều đạt 88% (đều mất 0.5 ở `q18` do thiếu ý chu kỳ phát hành hằng năm từ trang `upgrading`). So với dự đoán ở mục 0.1, `flat` đúng là thua ở `unanswerable` (`q25`) và `conflict` (`q11`), nhưng vẫn đạt 100% ở `cross_component` nhờ `heading` BM25 hoạt động tốt hơn dự kiến.
2. Gold-page recall không quyết định hoàn toàn accuracy. `wiki` có recall cao nhất (98%) nhưng accuracy chỉ 80% vì bước tóm tắt làm rơi chi tiết kỹ thuật: ở `q09`, `wiki` đạt recall 1.0 nhưng trả lời "The documentation does not cover this." (0.0), và ở `q15` cũng 0.0. Với `hybrid` ở `q11`, recall đạt 1.0 nhưng điểm vẫn 0.5 vì generator tự chọn phía PDFKit thay vì chỉ ra hai nguồn mâu thuẫn. Trong khi đó, `agentic` chỉ có recall 92% nhưng đạt accuracy 96% vì dừng truy hồi đúng lúc đã đủ bằng chứng cho câu hỏi.
3. Điểm hòa vốn chi phí token: tính theo công thức `số câu hòa vốn = chi phí index / (cost_flat - cost_system)`. Cả `wiki` (index 0.4392 USD, chênh mỗi câu `0.0034 - 0.0050 = -0.0016` USD) và `graph` (index 0.6462 USD, chênh mỗi câu `0.0034 - 0.0066 = -0.0032` USD) đều tốn nhiều tiền hơn `flat` và `agentic` ở mỗi truy vấn do ngữ cảnh đưa vào `MODEL_STRONG` dài hơn (2,160 và 2,945 token vào so với 1,359 của `flat`). Vì phần tiết kiệm mỗi câu âm, chi phí index của `wiki` và `graph` không bao giờ hòa vốn bằng tiền token; chúng chỉ có giá trị khi bài toán cần lợi ích về độ chính xác như `wiki` bắt mâu thuẫn `q11` hoặc `hybrid` tăng +8% so với `flat` ở độ trễ 7.82s.
4. Kiểm tra tay 5 câu của judge: đồng ý 4/5 (80%). Bốn câu đồng ý gồm `flat`/`q25` (0.0, bịa cách cài Svelte), `wiki`/`q09` (0.0, từ chối sai), `hybrid`/`q11` (0.5, bỏ qua mâu thuẫn) và `agentic`/`q18` (0.5, thiếu chu kỳ 1 năm). Câu bất đồng là `flat`/`q13`: câu trả lời nêu đủ cả `lens`, `expand`, `expandedRowId`, `controls.expand` và 4 giá trị `targetType`, nhưng judge chấm 0.0 với `reason` rỗng do phản hồi JSON parse lỗi và rơi về mặc định 0.0 (làm `flat` mất oan 4% accuracy). Dùng cùng model cho generator và judge có thể tạo thiên lệch tự ưu tiên văn phong của chính mình (self-preference, Panickssery et al. 2024) và ưu tiên câu trả lời dài (verbosity bias, Zheng et al. 2023).
5. Bootstrap 95% CI (1,000 lần lấy mẫu lại có hoàn lại trên 25 câu): `agentic` vượt có ý nghĩa thống kê (khoảng tin cậy không chứa 0) trước `flat` (+16.0%, CI [+4.0%, +30.0%]), `hybrid` (+8.0%, CI [+2.0%, +16.0%]) và `wiki` (+16.0%, CI [+4.0%, +30.0%]). Hai cặp `hybrid - flat` (+8.0%, CI [-6.0%, +24.0%]) và `graph - flat` (+6.0%, CI [-8.0%, +20.0%]) đều chứa 0 nên chưa đủ bằng chứng để kết luận `graph` hay `hybrid` hơn `flat` trên mẫu 25 câu.

Giới hạn: bộ đánh giá chỉ có 25 câu (nhóm `conflict` chỉ có 1 câu), chạy một lần trên một cặp model, judge dùng cùng `MODEL_STRONG` với generator, và cột chi phí USD tính theo giá placeholder mặc định trong `.env` (2/10 USD cho `strong`, 0.10/0.50 USD cho `fast`), có thể khác bảng giá thực của provider.

## 8. Khuyến nghị

> "Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn `agentic` (trên nền `heading` BM25 và tokenizer tách tên API) làm hệ thống trả lời chính, kết hợp chạy `wiki` định kỳ trong CI để rà mâu thuẫn tài liệu."

Trên 25 câu hỏi, `agentic` đạt độ chính xác cao nhất (96%, vượt `flat` +16% và `hybrid` +8% theo bootstrap 95% CI), xử lý tốt cả câu tổng hợp (`q07`) lẫn câu ngoài tài liệu (`q24`, `q25`), không tốn chi phí index trước và giữ giá mỗi câu ở mức 0.0033 USD nhờ model `fast` làm controller. Nếu ứng dụng cần độ trễ thấp hơn 14.5s của vòng lặp agentic, `flat` với `heading` chunking (8.28s, 80%, hoặc 84% nếu trừ lỗi judge ở `q13`) gọn nhẹ và kinh tế hơn `graph`/`hybrid` vốn không hòa vốn được tiền index. Với `wiki`, bước tóm tắt dễ làm rơi chi tiết kỹ thuật (`q09`, `q15`) nên kém phù hợp để trả lời trực tiếp, nhưng lại phát huy tác dụng như một công cụ lint vì là hệ thống duy nhất bắt được mâu thuẫn xuất PDF ở `q11` cùng 18 điểm mâu thuẫn khác.

## Bonus: Global summaries (Louvain, Microsoft GraphRAG)

Triển khai `build_community_summaries()` và `global_answer()` trong `kb/graph_rag.py` (`python -m kb.graph_rag --global "..."`): tách cộng đồng bằng `networkx.community.louvain_communities` trên đồ thị vô hướng không cấu trúc (26 cộng đồng kích thước >= 3, modularity = 0.68), rồi dùng `MODEL_FAST` tóm tắt từng cộng đồng (26 lời gọi, 68,668 token vào / 9,947 token ra, chi phí 0.0118 USD).

Đo trên nhóm `aggregation` (`q07`, `q21`) so với Local `graph`/`hybrid`:

| Câu hỏi | `flat` | `graph` (local) | `hybrid` | `global` (Louvain) |
|---|---:|---:|---:|---:|
| `q07` (centrality & hướng link) | 0.5 | 0.5 | 0.5 | 1.0 |
| `q21` (5 ngôn ngữ WebGL không hỗ trợ) | 1.0 | 1.0 | 1.0 | 0.0 |
| Trung bình `aggregation` | 75% | 75% | 75% | 50% |

Ở `q07`, tóm tắt cộng đồng gom trọn các độ đo centrality nên đẩy điểm từ 0.5 (ở `flat`, `graph`, `hybrid`) lên 1.0. Ở `q21`, dù cộng đồng chứa `graph-nexus-integrations-webgl` được truy hồi đúng (recall = 1.0), danh sách cụ thể các ngôn ngữ không hỗ trợ lại nằm quá ngưỡng cắt trích đoạn và bị nén mất khi tóm tắt nên điểm rơi về 0.0. Giống như `wiki`, Global summaries phát huy hiệu quả ở câu hỏi khái quát nhưng cần ghép thêm truy hồi chi tiết cấp đoạn (kiểu DRIFT search) khi câu hỏi đòi liệt kê danh mục dài.
