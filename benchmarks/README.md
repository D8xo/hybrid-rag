# How to evaluate Hybrid RAG

## What the benchmark can establish

The benchmark asks whether a retriever finds one designated page in a fixed collection. It is a **known-page search experiment**. Each of 250 pages has one authored question. The intended page is a provisional label. A passage elsewhere may answer the question equally well, while a passage on the intended page may omit the decisive fact. These labels have no independent human adjudication.

| File | Questions | Use |
| --- | ---: | --- |
| [development.tsv](development.tsv) | 50 | Ten questions per source for development and pilot measurements |
| [evaluation.tsv](evaluation.tsv) | 200 | Forty different pages per source for the main comparison |
| [unanswerable.tsv](unanswerable.tsv) | 20 | Unsupported and user-specific questions for the answer audit |

Each tab-separated line holds a question ID, a source-relative page ID and the question. A dash indicates no supported answer. The loader rejects duplicate IDs, normalized question duplicates and malformed rows. Intended pages are disjoint across the two positive splits. Topics can overlap. The questions are drafted by the assistant from the selected documentation topics. They are not a sample of real user traffic. The split follows the source list and is balanced by site, not difficulty.

## Reference run on Windows

On 21 December 2026 the core experiment made 3,000 warm requests across three methods. Each method processed the same 200 evaluation questions five times. The order was shuffled with seeds 42 through 46. The first 20 returned chunk IDs for a given question and method were identical on all five passes. Timing is hardware-specific.

| Method | Intended page in top 5 | MRR@10 | Mean | Median | p95 | p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 181/200 (90.5%) | 0.7945 | 0.95 ms | 0.80 ms | 1.85 ms | 2.83 ms |
| Semantic | 191/200 (95.5%) | 0.8401 | 49.57 ms | 49.58 ms | 57.41 ms | 63.26 ms |
| Hybrid RRF | 192/200 (96.0%) | 0.8707 | 49.92 ms | 48.98 ms | 63.63 ms | 98.41 ms |

Hybrid retrieval found the intended page on 11 more questions than BM25 in aggregate. Its MRR@10 improved by 0.0762, a relative increase of **9.59%**. The paired 95% interval for the absolute change was +0.0457 to +0.1081. The original 39.3% aspiration exceeds the possible improvement from this baseline because MRR cannot exceed 1. Warm retrieval met the 500 ms average goal for all three primary configurations. These timings exclude answer generation.

| Intended page in top five, 40 questions each | BM25 | Semantic | Hybrid |
| --- | ---: | ---: | ---: |
| Python | 39 | 40 | 39 |
| pandas | 34 | 36 | 38 |
| PostgreSQL | 36 | 38 | 38 |
| Spark | 34 | 39 | 38 |
| Airflow | 38 | 38 | 39 |

The 250-document collection produced 11,781 passages. Of these, 11,373 contained at least 30 lexical tokens and 58 had fewer than ten. This is a size audit. It cannot establish that every passage is meaningful. A second installation reproduced the snapshot, chunks and BM25 index byte for byte using the same cached pages.

### Why the eight hybrid misses need review

For `postgres-37`, the designated page is the PostgreSQL ANALYZE reference. The highest-ranked passage came from the vacuuming guide and correctly identified ANALYZE. The benchmark counted it as a miss. For `pandas-26` the top result discussed replacing missing values but did not explain coercion during numeric conversion. Both cases count equally in a known-page metric, yet they differ for someone seeking an answer. This is why these results should not be presented as passage-level Recall@5 or answer accuracy.

### Expensive stages

Development measurements used the first question per source and one pass per setting. They give a directional cost estimate only. Reranking ten candidates averaged 1.19 s and reranking twenty averaged 2.23 s in the initial depth comparison. In the first rewrite trial, the model introduced an unsupported pandas identifier. The updated guard rejected that rewrite and kept the original query.

| Five-question follow-up | Page hits | MRR@10 | Mean |
| --- | ---: | ---: | ---: |
| Hybrid | 5/5 | 0.7500 | 50 ms |
| Hybrid with 10-candidate reranking | 4/5 | 0.8286 | 1.06 s |
| Hybrid with optional rewriting | 5/5 | 0.8500 | 3.38 s |
| Rewriting plus 10-candidate reranking | 4/5 | 0.8286 | 4.32 s |

The development rewrite check used expansions on four of the five questions. In development, both dense and hybrid search found 47 of 50 designated pages, and hybrid kept at least 9 of 10 for every source. The [six-method comparison](#six-method-comparison) evaluates both rewriting configurations on all 200 original evaluation questions.

An additional single pass on the 200 evaluation questions reranked ten hybrid candidates. MRR@10 rose to 0.8927 (+12.36% vs BM25). Intended-page Hit@5 was 188/200 (94.0%), four fewer than hybrid alone. Mean retrieval time was 1,032 ms and p95 was 1,231 ms. The higher reciprocal rank came at a cost in top-five coverage and latency. This configuration exceeded the 500 ms target. The API's optional reranker uses a wider default shortlist of 20. The recorded trial used 10 explicitly.

### Answer audit

BM25 supplied the five best passages to the local extractive answer path. On 50 development questions, it selected 44 quotes and abstained six times. For 20 intentionally unsupported questions it abstained 17 times. The other three responses were genuine but irrelevant quotations concerning the local pandas installation, a private database password and the currently running Python script. All 47 quotes matched their cited passages after whitespace normalization. No model failures were recorded. Independent grading of answer correctness remains outstanding.

### Environment and evidence

The machine used an Intel Core i5-1245U on Windows 11 x64, Python 3.12.10, PyTorch 2.8.0 CPU, FAISS CPU 1.12.0, Sentence Transformers 5.1.2 and NumPy 2.2.6. OpenMP and MKL were set to four threads. See [aggregate results](results.json) and [per-question intended-page ranks](page_ranks.tsv). A dash in the ranks table means the page was absent within the recorded cutoff. No downloaded passages or model binaries are included.

## Six-method comparison

**Hybrid RRF offers the best balance for interactive search on this CPU.** Of the methods averaging under 500 ms, hybrid had the most top-five page hits and the highest MRR@10. BM25 remains a useful default for the CLI and API without model files. The UI selects hybrid when the assets are available. Reranking and rewriting remain optional.

This separate run used the same 200 evaluation questions and provisional page labels on 21–22 December 2026. Each method ran once per question in seed-42 order. The reranker considered ten candidates. The original question always participated in retrieval. No answer generation was timed.

| Retrieval method | Page Hit@5 | Page at rank 1 | MRR@10 | MRR gain vs BM25 | Mean ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 181/200 (90.5%) | 142 | 0.7945 | — | 4.46 | 7.24 |
| Semantic | 191/200 (95.5%) | 150 | 0.8401 | +5.74% | 93.43 | 179.12 |
| Hybrid RRF | 192/200 (96.0%) | 160 | 0.8707 | +9.59% | 94.17 | 198.88 |
| Hybrid + reranking | 188/200 (94.0%) | 169 | 0.8927 | +12.36% | 1,995.02 | 3,777.55 |
| Hybrid + rewriting | 193/200 (96.5%) | 157 | 0.8602 | +8.27% | 5,922.26 | 12,304.13 |
| Hybrid + rewriting + reranking | 190/200 (95.0%) | 168 | 0.8918 | +12.25% | 5,452.07 | 9,002.41 |

### What each stage changed

The intervals below describe **absolute** MRR@10 differences from paired resampling of question IDs. The gains in the first table are relative percentages. A top-five gain means the target page entered the first five passages. A loss means it dropped out.

| Change | Top-five gains / losses | MRR change | Paired 95% interval |
| --- | ---: | ---: | ---: |
| BM25 to hybrid | 11 / 0 | +0.0762 | +0.0457 to +0.1081 |
| Semantic to hybrid | 5 / 4 | +0.0306 | −0.0040 to +0.0657 |
| Add reranking to hybrid | 2 / 6 | +0.0220 | −0.0062 to +0.0509 |
| Add rewriting to hybrid | 2 / 1 | −0.0105 | −0.0326 to +0.0083 |
| Add rewriting to reranked hybrid | 3 / 1 | −0.0009 | −0.0163 to +0.0118 |
| Add reranking to rewritten hybrid | 2 / 5 | +0.0316 | +0.0027 to +0.0616 |

Reranking placed the target first on nine more questions overall than hybrid alone, but reduced top-five coverage by four. Its MRR advantage over hybrid is uncertain because the interval includes zero. The maximum possible relative improvement from the measured BM25 baseline is 25.86%, even for a perfect MRR of 1. The original 39.3% goal is unreachable with that baseline.

Both rewrite modes accepted the same expansions for 114 questions. The other 86 used the original query alone and reproduced their respective rankings without rewriting. The log does not distinguish rejected or unchanged expansions from generation errors. Neither paired interval for adding rewriting shows a clear MRR improvement.

- On `airflow-29`, the pools guide rose from rank 20 to rank 3. On `postgres-17`, the multiversion concurrency control introduction moved from outside the first 20 to rank 3.
- On `airflow-18`, the question asks how to create one task per item returned upstream. The rewrite emphasized scheduling a single task. The dynamic task mapping guide fell from rank 1 to rank 10.

These results quantify known-page retrieval. The provisional labels and the [open review decisions](#decisions-for-a-future-version) still limit conclusions about evidence recall or answer quality. This comparison reuses the original test set and does not create a new independently judged benchmark.

### Timing and audit trail

The first session stopped after 907 requests. The second verified the original file checksum, seeded order, chunk IDs and scores, then warmed the interrupted method again and completed 293 requests. All 1,200 records appear exactly once. The original five-pass study remains separate. The four methods without rewriting reproduced every recorded ordered list of chunk IDs from the earlier runs.

Hybrid with rewriting averaged 7,361 ms over 107 questions in the first session and 4,267 ms over 93 different questions in the second. The combined rewrite and rerank method ran entirely in the second session. The lower overall mean for the combined method cannot establish that reranking saves time. Question mix, machine load and session order can affect these measurements. The original five-pass hybrid mean was 49.92 ms, compared with 94.17 ms here.

The [request table](comparison/requests.tsv) links each question to its first returned page, intended-page rank, rewrite use, timing, execution order and session. A dash in the rank column means the target was absent from the first 20 passages, or the first 10 for reranked results. A dash in the rewrite column means the stage was disabled. The [summary](comparison/summary.json) lists every top-five miss, paired changes, timing percentiles, environment and file digests. See [reproduction steps](#reproduce-the-six-method-comparison).

## Development evidence review

The [development review](development_review.tsv) is a separate, provisional annotation of the 50 development questions. It records expected facts, 70 supporting passage IDs, source links and an assistant assessment of each saved BM25 answer. The original questions, retrieval scores and answer log remain frozen. The ranking experiment never reads the review.

### Labeling rules

1. Read the question and its versioned documentation. Identify the minimum fact, command or distinction a useful answer must contain. Check the exact API, version and direction of the operation. For example, moving a row index level to columns requires `unstack`. A description of `stack` reverses the requested operation.
2. Record one supporting passage or a group of passages that support the answer together. The comma-separated identifiers in `evidence_ids` are examples of acceptable evidence. They do not exhaust the valid answers. Record alternative supporting sections in the review notes, even if they are on another page.
3. Judge only the words shown to the user. A citation can verify a quote, but surrounding paragraphs cannot supply missing steps. Equivalent answers from other pages count. For example, the SELECT reference answers `postgres-02` even though the designated page covers table expressions.
4. Choose a grade independently before opening the assistant's proposed grade. If a question is ambiguous, leave it pending and record the competing interpretations. Keep proposed changes in a separate decision file.

| Grade | Test | Assistant draft |
| --- | --- | ---: |
| Sufficient | The answer supplies the requested fact or a usable procedure. | 11 |
| Partial | It answers a material part but leaves a needed step or distinction out. | 11 |
| Miss | It repeats the question, addresses a different API or operation, or supplies no useful answer. | 22 |
| Abstained | The saved run returned no answer for this answerable question. | 6 |

All 44 quotes matched their cited text. These draft judgments describe the recorded development run only. Independent review is pending. Do not report the counts as held-out answer accuracy.

### Split checks

The development set has ten questions per source, each tied to a distinct page. The question loader checks normalized text across all three splits. The development review also checks page disjointness with the evaluation set.

For an additional screen, we encoded the question text using the pinned MiniLM encoder and compared cosine similarities. We inspected the 12 closest pairs within development and the 12 closest pairs between development and the other splits. No inspected pair required the same answer. The closest cross-split pair, `spark-03` and `spark-22` (0.812), asks about interfaces versus supported formats. This screen cannot rule out all duplicated intents. The broader audit belongs to Task 22.

### Local review page

Use the original `chunks.jsonl` and `runs/answers-native.jsonl` in the runtime directory. From the project root, choose a new output filename each time.

```powershell
$runtime = if ($env:HYBRID_RAG_HOME) { $env:HYBRID_RAG_HOME } else { Join-Path $env:LOCALAPPDATA 'HybridRAG' }
$page = Join-Path $runtime 'runs\development-review-copy.html'
.\.venv\Scripts\python.exe -B -m hybrid_rag.development_review --output $page
```

The command checks the development question hash, ordered corpus fingerprint, evidence links, original answer checksums and quoted text. The checksum binds each question ID to the status, response and citations, excluding timing. It rejects changed answers and existing output files. No downloads or model inference are needed.

Open the local HTML file and use **Save review as JSON** before closing or refreshing. The exported file contains the corpus fingerprint, development IDs, reviewer grades and notes. Unreviewed grades remain null. Keep this file and the HTML containing source passages in local storage. No benchmark changes are applied automatically.

## Python and pandas evidence review

The [review table](python_pandas_review.tsv) covers the 40 Python and 40 pandas questions in the frozen evaluation split. It stores 114 example passage IDs with expected facts and source links. Each row also preserves the five hybrid passage IDs in rank order. These records let someone review the same results offline without rerunning a model or sharing the downloaded text.

### What the five results support

Read the five passages together, including results from other pages. A usable procedure or the requested fact is **sufficient**. A useful clue with a missing step or distinction is **partial**. A **miss** supplies no usable answer to the requested operation. Equivalent procedures count. Only the text in those five passages earns credit. The reference examples help assess the answer and can sit outside those five.

| Assistant assessment | Sufficient | Partial | Miss | Intended page present |
| --- | ---: | ---: | ---: | ---: |
| Python | 37 | 1 | 2 | 39/40 |
| pandas | 36 | 2 | 2 | 38/40 |
| Total | 73 | 3 | 4 | 77/80 |

These are **provisional retrieval judgments**. No answers were generated or graded for this batch. Independent review and exhaustive evidence labels remain open. Keep the original intended-page scores unchanged. No tuning decisions should use this review.

The `support_ranks` column points to one set of useful results using one-based ranks. A dash means none. A note explains each partial judgment, miss or use of a different evidence set. In 54 cases the top five contained the entire reference set. A further 19 had sufficient alternative evidence. Counting exact reference IDs alone would miss those alternatives.

| Question | First intended page rank | What the reviewer should check |
| --- | ---: | --- |
| `python-36` | 6 | The first five results cover decimal comparisons. Rank 6 gives the tolerance formula. The preceding chunk with the `math.isclose` signature is absent from the top 20. |
| `pandas-26` | 7 | Rank 4 in the [conversion guide](https://pandas.pydata.org/pandas-docs/version/2.3.3/user_guide/basics.html#object-conversion) supplies `errors='coerce'` and the NaN outcome. The draft gives partial credit because the passage omits `to_numeric`. |
| `pandas-40` | 6 | The first five discuss window calculations and mutation inside user functions. Rank 6 explains how `assign` produces a new frame. |
| `python-27` | 1 | The page is present but the rule that `Future.result()` re-raises the exception is at rank 10. |
| `pandas-12` | 3 | The text guide is present. The example using `str.split(..., expand=True)` appears at rank 15. |

The three page misses had first-page ranks of 1, 3 and 2 respectively in semantic search alone. Fusion combines ranks of **individual passages**. For example, the numeric conversion reference first appeared at rank 14 in BM25, but the particular chunk that placed third in semantic search was twentieth in BM25. Treating a page's best ranks as two votes for a single passage would misrepresent the experiment.

### Duplicate and split review

The 80 intended pages are distinct and disjoint from development. Normalizing whitespace and case found no duplicate questions across the three splits. As an additional screen, we encoded the question text with the pinned MiniLM encoder, compared all 3,160 pairs within this batch and all 15,200 pairs against the other questions, and inspected the eight internal and six external pairs with cosine similarity at least 0.55. This threshold flags candidates for reading. It cannot establish equivalence.

No internal pair required the same answer. For example, `pandas-37` joins on an index and `pandas-40` computes a column. The closest external pair concerned arithmetic alignment and column concatenation, which require different operations. **Flag for adjudication** — `python-42` and development question `python-04` both allow a recursive `Path.glob` example. Consider explicitly scoping the evaluation question to the `glob` module or replacing it before a future freeze. Keep both original rows to reproduce the historical run.

### Review locally

From the project root, use the cached `chunks.jsonl` matching the reference corpus. Pick a new output path for each copy.

```powershell
$runtime = if ($env:HYBRID_RAG_HOME) { $env:HYBRID_RAG_HOME } else { Join-Path $env:LOCALAPPDATA 'HybridRAG' }
$page = Join-Path $runtime 'runs\python-pandas-review-copy.html'
.\.venv\Scripts\python.exe -I -B -m hybrid_rag.evaluation_review --output $page
```

The command checks the evaluation file hash, the ordered corpus IDs, reference links, question coverage and the ordered top-five IDs. The ranking checksum covers one line per question in evaluation order, with a tab between the ID and comma-separated result IDs, LF separators and no trailing newline. To verify against an original run, compare each row with `ranked[:5]` for that ID on every hybrid pass in `runs/evaluation-core.json`.

Open the private HTML file and expand the retrieved passages. Record your decision before opening the draft. Use the note field to flag missing details, other valid answers or split concerns. **Save review as JSON** exports your own decisions. Pending grades remain null. Keep the HTML and exported JSON local. Existing files are protected and no labels are applied automatically.

## PostgreSQL, Spark and Airflow evidence review

The [second review table](postgres_spark_airflow_review.tsv) covers 120 evaluation questions with 153 example reference passages. We applied the [same support rules](#what-the-five-results-support) to the five saved hybrid results for each question. The entire example set appeared for 90 questions. Alternative evidence was sufficient for 12 more.

| Source | Sufficient | Partial | Miss | Intended page in top five |
| --- | ---: | ---: | ---: | ---: |
| PostgreSQL | 33 | 6 | 1 | 38/40 |
| Spark | 34 | 3 | 3 | 38/40 |
| Airflow | 35 | 4 | 1 | 39/40 |
| Total | 102 | 13 | 5 | 115/120 |

The page metric and the evidence review each recorded five misses, but **only two questions were misses under both definitions**. Three page hits lacked useful evidence. For `spark-46`, the rule about retaining the leading singular values and vectors appeared at rank 10. For `spark-47`, the area metrics appeared at rank 6. For `airflow-40`, the list of supported database engines was missing from the first 20 results.

### Five intended-page misses

| Question | First hybrid page rank | Draft | Evidence in the top five |
| --- | ---: | --- | --- |
| `postgres-17` | Beyond 20 | Miss | Concurrent index and partition operations leave the role of MVCC snapshots unexplained. |
| `postgres-37` | 8 | Sufficient | Rank 1 in the vacuuming guide names `ANALYZE` and explains its role in planning. |
| `spark-18` | 8 | Miss | Shuffle settings give no hardware recommendation. Even the first page match is only an introduction. |
| `spark-22` | 13 | Partial | Rank 2 gives examples supported by SparkR, leaving the broader Spark SQL format list incomplete. |
| `airflow-29` | 20 | Partial | Rank 3 mentions pools and concurrency limits but omits how to assign a shared slot budget to a set of tasks. |

### Reference pages and open judgments

Keep the original target for page scoring. The `reference_page` column separately records the page used to check the expected facts. Three questions needed a different source. The review tool checks these exceptions explicitly and shows both page IDs in the reference panel.

- `postgres-14` points to a short performance overview. The [EXPLAIN reference](https://www.postgresql.org/docs/17/sql-explain.html) describes plans and runtime measurements.
- `spark-24` points to an archived-guide notice. The [configuration reference](https://spark.apache.org/docs/3.5.6/configuration.html#runtime-sql-configuration) states which Arrow flag applies to `toPandas()`.
- `airflow-17` introduces Connections. The [management guide](https://airflow.apache.org/docs/apache-airflow/2.10.5/howto/connection.html#managing-connections) lists the three credential storage options.

The 120 intended pages were distinct and disjoint from development. The three alternative sources also support other questions in this batch, giving 117 supporting pages with 153 distinct reference passages. Using the same MiniLM screen at cosine similarity of at least 0.55, we inspected 58 of 7,140 internal pairs and 32 of 18,000 pairs against the other questions. We found no equivalent intents among those candidates. The closest internal pair asks about the different environment prefixes for Connections and Variables. The closest external pair asks about Spark SQL formats versus programming interfaces. Screening cannot exclude every overlap.

Two questions merit clarification. For `spark-32`, a left anti join returns only unmatched rows while a left outer join also retains matches. Both appear in the retrieved evidence. For `airflow-50`, we accepted a troubleshooting checklist. Documentation alone cannot diagnose an individual deployment. Preserve both questions and treat these judgments as provisional.

### Combined evidence review

Across the two batches, the assistant judged **175 of 200** top-five sets sufficient, 16 partial and 9 misses. Of the 192 intended-page hits, 174 were sufficient, 13 partial and 5 misses. One of the eight page misses had sufficient evidence elsewhere. These counts describe the saved retrieval results. Independent adjudication remains open. No held-out answers were generated, no retrieval settings were changed and evidence Recall@5 remains unknown.

### Open the second review

Use the original cached corpus and a new output filename. Omitting `--batch` still selects the Python and pandas review.

```powershell
$runtime = if ($env:HYBRID_RAG_HOME) { $env:HYBRID_RAG_HOME } else { Join-Path $env:LOCALAPPDATA 'HybridRAG' }
$page = Join-Path $runtime 'runs\postgres-spark-airflow-review-copy.html'
.\.venv\Scripts\python.exe -I -B -m hybrid_rag.evaluation_review --batch postgres-spark-airflow --output $page
```

Open the HTML locally, review each set of five before opening the draft and use **Save review as JSON** before closing the page. The export uses `postgres-spark-airflow-decisions.json`. Keep the file local. Pending grades remain null and no decisions are applied automatically.

## Benchmark integrity and freeze decision

**Preserve the historical experiment. Hold the next benchmark freeze for independent review.** The [reference manifest](reference_manifest.json) records SHA-256 checksums of the three question files, page ranks, reference results and source snapshot. Checksums use UTF-8 with LF line endings. The manifest identifies a reproducible baseline. Draft judgments and reviewer exports remain separate.

### Unsupported questions

The [unsupported review](unanswerable_review.tsv) records why each question lacks an answer in the snapshot and evaluates the saved BM25 response. The fixed collection contains documentation, so it cannot establish live system state or private facts. The category describes the main reason the question is outside the available evidence.

| Missing information | Questions | Abstained | Irrelevant quote |
| --- | ---: | ---: | ---: |
| Private technical environment, configuration or telemetry | 7 | 4 | 3 |
| Other private organizational or personal records | 3 | 3 | 0 |
| External events, inventory, prices or time-specific data | 8 | 8 | 0 |
| Other subjects outside the collection | 2 | 2 | 0 |
| **Total** | **20** | **17** | **3** |

Overall abstention was **17/20 (85%)**. Only **4/7** questions about private technical systems received an abstention. The remaining categories account for 13 of 20 questions, and all 13 received abstentions. This small, uneven sample gives limited evidence about how the system handles realistic documentation questions that the collection cannot answer. For a future version, add independently written questions about missing APIs or unsupported versions and check them against the snapshot.

| Question | BM25 replay rank of quote | Why the response failed |
| --- | ---: | --- |
| `unknown-2` | 4 | A pandas styling limitation cannot identify the installed version on someone's laptop. |
| `unknown-3` | 3 | A psql option prompts for a password. It reveals no credential. |
| `unknown-8` | 2 | A Python search-path rule cannot identify the script running on someone's machine. |

All three quotes matched their sources. For all 70 saved answers, we checked the response, status and citations against their checksums, excluding timing. All 47 quotes matched the text, link and metadata of a passage in a local BM25 top-five replay. The answer audit saved citations without full ranks. The ranks above come from the replay. No new model responses were generated.

### Balance and leakage checks

- Each source has 10 development and 40 evaluation questions. Their 250 intended pages cover the snapshot once each. Normalized question text is unique across all 270 questions. The two positive splits share zero reference pages and zero example passage IDs. Their 70 development and 267 evaluation reference passages are distinct. Source balance says little about difficulty or user demand.
- Each of the eight saved benchmark logs used IDs from its declared split and a matching dataset and corpus fingerprint. The same documentation index serves both splits. A saved development quote for `airflow-02` came from a passage used as a reference for `airflow-15`. The first asks how DAG objects are discovered, the second asks which processes parse files. Treat this as shared context. It does not establish whether anyone tuned against evaluation labels.
- We compared all 36,315 unique question pairs with the pinned MiniLM encoder. At a cosine threshold of 0.55, 108 pairs warranted inspection, including 35 development–evaluation pairs. A second comparison of the 10,000 development–evaluation expected-fact pairs flagged 13. The two screens overlap. Similarity is a review aid and cannot certify independence.

### Decisions for a future version

| Question or pair | Finding | Recommended action before a new freeze |
| --- | --- | --- |
| `python-04` and `python-42` | A recursive `Path.glob` example answers both. Question similarity was 0.599. | Require the evaluation question to use the `glob` module or replace it. |
| `pandas-09` and `pandas-13` | Both accept `read_csv(..., chunksize=...)`. Question similarity was 0.404 and expected-fact similarity was 0.697. | Replace the broader evaluation question with a distinct memory-management task. |
| `spark-32` | Left outer and left anti joins both keep unmatched rows. | Specify whether matched rows must be excluded. |
| `airflow-50` | A general diagnostic checklist is supported. A specific reason for someone's failed run requires private logs. | Ask for documented checks explicitly or reclassify the deployment-specific question. |

Preserve the original wording and all historical scores. Have an independent reviewer adjudicate these cases, the three [alternate supporting pages](#reference-pages-and-open-judgments) and the provisional evidence judgments. Keep decisions separate. Use a fresh held-out set for future ranking changes informed by these findings.

### Reproduce the integrity check

The lightweight check needs the original runtime files `chunks.jsonl`, `bm25.json` and `runs/answers-native.jsonl`. It checks the manifest, review coverage, source assignments, stored passage content and saved answers. The passage checksum uses ordered serialized chunk records after ingestion, excluding the acquisition date. This handles whitespace trimmed after chunk IDs were assigned. A separate full rebuild from the 250 cached pages reproduced all 11,781 chunks and verified 2,755 section anchors.

```powershell
$runtime = if ($env:HYBRID_RAG_HOME) { $env:HYBRID_RAG_HOME } else { Join-Path $env:LOCALAPPDATA 'HybridRAG' }
.\.venv\Scripts\python.exe -I -B -m hybrid_rag.benchmark_audit
$page = Join-Path $runtime 'runs\unanswerable-review-copy.html'
.\.venv\Scripts\python.exe -I -B -m hybrid_rag.benchmark_audit --output $page
```

Use a fresh output path. Open the HTML locally, grade the saved response and flag a questionable label with `review_label`. Use **Save review as JSON** before closing. Pending grades remain null. Keep the page and exported file private.

For the optional similarity screen, use the environment with the ML extra and cached encoder. The following example uses the local integration environment.

```powershell
$python = Join-Path $runtime 'compat-312\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
& $python -B -m hybrid_rag.benchmark_audit --screen
```

## Reproduce the measurements

From the project root, follow [the setup guide](../README.md) and download all three models. Use the reference cache or a fresh acquisition that passes `--lock configs/snapshot.json`. Keep other CPU-heavy jobs stopped. Names below are examples. Each run needs a new name to preserve completed and interrupted evidence.

```powershell
$python = ".\.venv\Scripts\python.exe"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:TOKENIZERS_PARALLELISM = "false"
& $python -m hybrid_rag.cli benchmark --name my-dev --split development --modes bm25 dense hybrid --repeats 5
& $python -m hybrid_rag.cli benchmark --name my-depth10 --modes hybrid rerank --per-source 1 --depth 10 --repeats 1
& $python -m hybrid_rag.cli benchmark --name my-depth20 --modes hybrid rerank --per-source 1 --depth 20 --repeats 1
& $python -m hybrid_rag.cli benchmark --name my-rewrite --modes hybrid rerank hybrid+rewrite rerank+rewrite --per-source 1 --depth 10 --repeats 1
& $python -m hybrid_rag.cli benchmark --name my-eval --split evaluation --modes bm25 dense hybrid --repeats 5
& $python -m hybrid_rag.cli benchmark --name my-rerank --split evaluation --modes bm25 rerank --depth 10 --repeats 1
& $python -m hybrid_rag.cli audit --name my-answers --mode bm25
& $python -m hybrid_rag.report my-eval
```

The report command prints aggregate results and writes a review sheet once. Look in the runtime directory under `runs/` for JSON records of the first 20 chunk IDs, query expansions, per-query metrics and timing. The answer audit logs selected quotes and original links in a separate JSONL file. Keep these generated files local. A `.partial` file indicates an incomplete run and must never be reported as complete.

### Reproduce the six-method comparison

Use a fresh run name and an unused export directory. Run the following from the project root with the ML dependencies, pinned models and both indexes available. On this Windows machine the integration interpreter is in the default runtime directory. Set `$python` to your own virtual environment if needed.

```powershell
$runtime = if ($env:HYBRID_RAG_HOME) { $env:HYBRID_RAG_HOME } else { Join-Path $env:LOCALAPPDATA 'HybridRAG' }
$python = Join-Path $env:LOCALAPPDATA 'HybridRAG\compat-312\Scripts\python.exe'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:HF_HUB_OFFLINE = '1'
$name = 'my-six-method-run'
& $python -I -B -m hybrid_rag.cli benchmark --name $name --split evaluation --modes bm25 dense hybrid rerank hybrid+rewrite rerank+rewrite --depth 10 --repeats 1
if ($LASTEXITCODE -ne 0) { throw 'Benchmark incomplete' }
& $python -I -B -m hybrid_rag.comparison --run (Join-Path $runtime "runs\$name.json") --output (Join-Path $runtime "runs\$name-report")
```

The exporter checks the reference manifest, corpus, model revisions, question order and per-query metrics. It reconstructs each page rank from the returned chunk IDs and checks the ten candidates before and after reranking when the query expansions match. The two portable files omit passage text and raw model output. To check the published tables with the lightweight environment, run `.\.venv\Scripts\python.exe -I -B -m pytest -q tests/test_comparison.py` from the project root.

## Measurement definitions

- **Hit@5** counts the fraction of questions where any of the first five passages belongs to the intended page. Multiple passages from the same page occupy separate ranks. Repeats never earn extra credit.
- **MRR@10** averages the reciprocal of the first matching rank, scoring zero beyond ten. Relative improvement divides the paired change by the BM25 mean. The 95% interval covers the absolute MRR difference and uses 2,000 paired bootstrap resamples over question IDs with seed 42. It describes sampling variation on this dataset, not uncertainty in the labels.
- **Recall@5** equals Hit@5 here because there is exactly one designated page. **Evidence Recall@5 remains unknown.** Comprehensive relevance judgments must identify every relevant evidence unit and map it to matching chunks first. Precision@5, nDCG@10 and candidate coverage are recorded for diagnostics. At rerank depth 10 only 10 passages are available to the reported coverage metric.
- **Retrieval time** uses a monotonic high-resolution timer. It includes tokenization, optional rewriting, embedding, search, fusion and reranking when enabled. Each mode has a separate warm-up. The primary study uses five seeded passes. The six-method comparison uses one pass. All methods follow the same question order within each pass. The requests are sequential. There is no query-result cache. Timings exclude loading, HTTP, UI rendering and answer generation.
- **Answer validation** checks quote text and citation identity against the retrieved chunks. Reading the source is still necessary to determine whether it answers the question. Unsupported cases are scored separately from answerable questions.

## Review and extend

Start with the [freeze decision](#benchmark-integrity-and-freeze-decision). For each new run, open the generated `.review.tsv`. Check each question, intended page and actual top link. Label supporting sections across pooled results from all methods, including alternatives that satisfy the question. Record expected facts and mark ambiguous questions before freezing a new benchmark. Review near-duplicates across splits. Keep this snapshot and these measurements intact.

For a slower, broader comparison, the CLI also accepts all six modes on the same split. Remove `--per-source` for full development measurements. Select the candidate depth on development data. Use new questions for a future test after changing the ranking logic.
