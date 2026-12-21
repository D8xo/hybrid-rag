# Hybrid RAG project status

## Resume here

**Task 01 is ready for owner review.** One of 40 approved roadmap tasks has been implemented and verified locally. Owner acceptance is pending. No other task is in progress or authorized.

- Stop after verifying the Python package, environment, smoke test and setup instructions. No retrieval code, model dependencies or data have been added.
- Read the local project instructions in `AGENTS.md` before working. The owner alone handles version control and publication. Never access Git or GitHub, even for inspection.
- If the owner requests corrections, stay within Task 01 and repeat its checks. Otherwise wait for confirmation that the workspace is ready and explicit authorization for a specific task.
- Update this file after each task with the checks actually run, open issues, decisions and exact stopping point. Explain important tradeoffs. Roadmap changes require owner approval.

### Open decision

**Proposed Task 01A — Isolated ML compatibility check.** This proposal is outside the 40 approved tasks. It depends on Task 01. If approved, use a separate environment to test FAISS CPU, PyTorch and Sentence Transformers together on Windows. Verify native imports, real embeddings and a known nearest neighbor. Record working versions or the exact failure before investing in ingestion.

Task 02 remains next in the approved roadmap. Its scope is document, chunk and search-result models. Review valid round trips and invalid records. Configuration and ingestion belong to later tasks.

## Task 01 verification

On Windows x64 with PowerShell 5.1, Python 3.12.10 and pip 25.0.1, the following checks passed.

- Created a fresh `.venv` with system packages excluded and verified its interpreter and isolation.
- Installed `hybrid-rag` in editable mode with the `test` extra and repeated the install successfully. The package declares no runtime dependencies.
- `pip check` reported no broken requirements.
- Pytest 9.0.3 discovered one smoke test and it passed. The test imports the package and reads its installed version.
- From outside the project, Python in isolated mode resolved the package to `src/hybrid_rag/__init__.py`. The same test passed there.

See the [Windows setup and verification commands](README.md#windows-setup). No known Task 01 blockers remain. Only the local Windows configuration has been verified. Model compatibility, retrieval quality and latency remain unmeasured.

## Engineering decisions

- Use a `src` layout and an editable install. This adds an installation step, but tests can catch missing package installation and source edits take effect immediately.
- Use Flit Core with static metadata for a single Python package. It needs little configuration. Revisit the backend if the project ever needs a custom build.
- Keep pytest in the optional `test` extra. Pin the build backend and test runner directly. Their indirect dependencies can still change.
- Establish a measurable BM25 baseline before testing semantic search, fusion, reranking and rewriting separately. Keep development queries separate from held-out evaluation. Preserve versioned source references and keep downloaded data, model weights, indexes and secrets out of deliverables.

**Aspirational targets** include 250+ documents, 6,500+ meaningful chunks, 200+ held-out queries, 92% Recall@5, 39.3% relative MRR@10 improvement over BM25 and average retrieval below 500 ms. Report measured outcomes even when they fall short.

## Approved task checklist

A check marks local implementation and verification. Owner review is tracked separately above. Parentheses list prerequisite task numbers.

### 1. Project foundation

- [x] 01 — Establish the Python package, isolated environment and Pytest smoke test.
- [ ] 02 (01) — Define document, chunk and search-result models. Test round trips and invalid inputs.
- [ ] 03 (01) — Configure runtime paths. Test overrides, invalid settings and temporary directories.
- [ ] 04 (02) — Implement retrieval metrics. Verify recall, hit rate, MRR, precision and nDCG against hand calculations.

### 2. Document ingestion

- [ ] 05 (02, 03) — Define the source manifest. Validate versions, references and acquisition rules.
- [ ] 06 (05) — Download and cache sources. Check failures, repeated requests and content hashes.
- [ ] 07 (06) — Extract Python documentation. Check headings, paragraphs and code on fixtures and real pages.
- [ ] 08 (07) — Clean and deduplicate text. Verify boilerplate removal and code preservation.
- [ ] 09 (02, 08) — Chunk by structure. Verify stable IDs, metadata, boundaries and oversized sections.
- [ ] 10 (03, 09) — Store processed records and run ingestion. Rebuild and reload the pilot without duplicates.

### 3. BM25 baseline

- [ ] 11 (10) — Tokenize technical text. Test identifiers, SQL, errors and punctuation.
- [ ] 12 (11) — Index and search with BM25. Verify rankings after reload and handle empty or unmatched queries.
- [ ] 13 (04, 12) — Run a pilot benchmark. Reproduce per-query scores and record timings.

### 4. Corpus and benchmark

- [ ] 14 (10) — Add pandas documentation. Check API signatures, examples and source links.
- [ ] 15 (10) — Add PostgreSQL documentation. Check SQL examples, anchors and tables.
- [ ] 16 (10) — Add Spark documentation. Check guides and code examples.
- [ ] 17 (10) — Add Airflow documentation. Check core versions and document provider scope.
- [ ] 18 (14–17) — Rebuild the corpus. Audit counts, duplicates and extraction quality.
- [ ] 19 (13, 18) — Define labeling rules and review 50 development questions, their evidence and split assignments.
- [ ] 20 (19) — Review 80 held-out Python and pandas questions. Validate evidence and remove duplicates.
- [ ] 21 (19) — Apply the same review to 120 PostgreSQL, Spark and Airflow questions.
- [ ] 22 (20, 21) — Review 20 unanswerable cases. Check leakage, balance and evidence before freezing the benchmark.

### 5. Semantic and hybrid retrieval

- [ ] 23 (18) — Validate CPU inference on Windows. Record model revision, finite output dimensions and token limits.
- [ ] 24 (23) — Generate embeddings in batches. Verify chunk mappings and repeatable dimensions.
- [ ] 25 (24) — Build and reload FAISS indexes. Compare results with independent exact similarity calculations.
- [ ] 26 (13, 19, 25) — Compare semantic retrieval and BM25 on the same development queries. Analyze latency and errors.
- [ ] 27 (12, 25) — Implement reciprocal rank fusion. Check manual scores, duplicates, ties and missing candidates.
- [ ] 28 (26, 27) — Integrate hybrid search. Compare all three modes and measure candidate recall.

### 6. Reranking and rewriting

- [ ] 29 (28) — Add optional cross-encoder reranking. Test ordering, failure and disabled mode.
- [ ] 30 (29) — Compare reranking depths on development queries. Measure quality and latency.
- [ ] 31 (28) — Add optional LLM query rewriting. Test identifier preservation, timeouts and fallback.
- [ ] 32 (30, 31) — Evaluate rewriting with and without reranking. Select defaults using development results.

### 7. Grounded answers

- [ ] 33 (32) — Select evidence. Check token budgets, deduplication and source IDs.
- [ ] 34 (31, 33) — Generate cited answers. Test evidence support, invalid citations and provider failure.
- [ ] 35 (34) — Evaluate abstention and grounding on development cases, including misleading document instructions.

### 8. Application and deployment

- [ ] 36 (35) — Serve search, answers and health through FastAPI. Test schemas, validation and unavailable components.
- [ ] 37 (36) — Build the Streamlit interface. Verify search, answers, citations and mode comparison in a browser.
- [ ] 38 (36, 37) — Package with Docker. Check clean startup, runtime storage, API and interface.

### 9. Final evaluation and documentation

- [ ] 39 (22, 32, 35, 38) — Run frozen comparisons. Preserve per-query results, timings, confidence intervals and failures.
- [ ] 40 (39) — Document architecture, setup, results and limitations. Verify a clean local reproduction.
