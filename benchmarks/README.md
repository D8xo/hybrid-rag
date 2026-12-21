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

The final rewrite check used expansions on four of the five questions. Query rewriting and reranking remain opt-in. Neither rewriting configuration received a full held-out run. Keep the lightweight BM25 default for the CLI and API. The UI selects hybrid search when ML assets are available. In development, both dense and hybrid search found 47 of 50 designated pages, and the latter kept at least 9 of 10 for every source.

An additional single pass on the 200 evaluation questions reranked ten hybrid candidates. MRR@10 rose to 0.8927 (+12.36% vs BM25). Intended-page Hit@5 was 188/200 (94.0%), four fewer than hybrid alone. Mean retrieval time was 1,032 ms and p95 was 1,231 ms. The higher reciprocal rank came at a cost in top-five coverage and latency. This configuration exceeded the 500 ms target. The API's optional reranker uses a wider default shortlist of 20. The recorded trial used 10 explicitly.

### Answer audit

BM25 supplied the five best passages to the local extractive answer path. On 50 development questions, it selected 44 quotes and abstained six times. For 20 intentionally unsupported questions it abstained 17 times. The other three responses were genuine but irrelevant quotations concerning the local pandas installation, a private database password and the currently running Python script. All 47 quotes matched their cited passages after whitespace normalization. No model failures were recorded. Independent grading of answer correctness remains outstanding.

### Environment and evidence

The machine used an Intel Core i5-1245U on Windows 11 x64, Python 3.12.10, PyTorch 2.8.0 CPU, FAISS CPU 1.12.0, Sentence Transformers 5.1.2 and NumPy 2.2.6. OpenMP and MKL were set to four threads. See [aggregate results](results.json) and [per-question intended-page ranks](page_ranks.tsv). A dash in the ranks table means the page was absent within the recorded cutoff. No downloaded passages or model binaries are included.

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

## Measurement definitions

- **Hit@5** counts the fraction of questions where any of the first five passages belongs to the intended page. Multiple passages from the same page occupy separate ranks. Repeats never earn extra credit.
- **MRR@10** averages the reciprocal of the first matching rank, scoring zero beyond ten. Relative improvement divides the paired change by the BM25 mean. The 95% interval covers the absolute MRR difference and uses 2,000 paired bootstrap resamples over question IDs with seed 42. It describes sampling variation on this dataset, not uncertainty in the labels.
- **Recall@5** equals Hit@5 here because there is exactly one designated page. **Evidence Recall@5 remains unknown.** Comprehensive relevance judgments must identify every relevant evidence unit and map it to matching chunks first. Precision@5, nDCG@10 and candidate coverage are recorded for diagnostics. At rerank depth 10 only 10 passages are available to the reported coverage metric.
- **Retrieval time** uses a monotonic high-resolution timer. It includes tokenization, optional rewriting, embedding, search, fusion and reranking when enabled. Each mode has a separate warm-up. Five seeded passes use the same permutation across modes for each pass. The requests are sequential. There is no query-result cache. Timings exclude loading, HTTP, UI rendering and answer generation.
- **Answer validation** checks quote text and citation identity against the retrieved chunks. Reading the source is still necessary to determine whether it answers the question. Unsupported cases are scored separately from answerable questions.

## Review and extend

Open the generated `.review.tsv`. Check each question, intended page and actual top link. Label supporting sections across pooled results from all methods, including alternatives that satisfy the question. Record expected facts and mark ambiguous questions before freezing a new benchmark. Review near-duplicates across splits. Keep this snapshot and these measurements intact.

For a slower, broader comparison, the CLI also accepts all six modes on the same split. Remove `--per-source` for full development measurements. Select the candidate depth on development data. Use new questions for a future test after changing the ranking logic.
