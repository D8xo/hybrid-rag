# Hybrid RAG project status

## Resume here

**Task 39 is ready for owner review.** All 40 roadmap items and the isolated compatibility task have local implementation and verification. The owner retains all version control and publication. The judgments from Tasks 19–22 need independent review before a new benchmark freeze.

**Stopping point, 22 December 2026.** The [six-method comparison](benchmarks/README.md#six-method-comparison) is complete. All 1,200 requests are accounted for. No benchmark process is running. The historical five-pass results remain separate. Review the [request table](benchmarks/comparison/requests.tsv) and [summary](benchmarks/comparison/summary.json). No further implementation task is scheduled.

**Local evidence.** Under `%LOCALAPPDATA%\HybridRAG\runs`, preserve `evaluation-rewrites10.partial` (907 original requests through `spark-22`), `evaluation-continuation10.jsonl` (293 requests starting at `spark-15`) and `evaluation-resumed10.json` (the verified combined run). The partial file is historical evidence of the interruption. No work remains in that file. Digests and the timing boundary are recorded in the portable summary.

- Read the local project instructions in `AGENTS.md` before working. The owner alone handles version control and publication. Never access Git or GitHub, even for inspection.
- Update this file as work proceeds. Keep machine-generated evidence distinct from human review.

### Final verification

- Task 39 verified the historical manifest, passage digest, index identity, model weights, package versions and seed-42 request order. Each of six methods returned 200 complete records. The 907 original requests and 293 new requests matched the completed report exactly. All 3,200 historical ranked lists for the four methods without rewriting matched the new run.
- Hybrid found 192 intended pages in the top five and achieved 0.8707 MRR@10, 9.59% above BM25. Reranking achieved the highest MRR@10 (0.8927). Rewriting without reranking found the most intended pages (193) and lowered MRR@10 to 0.8602. Both optional stages exceeded 500 ms on average. No ranking code or labels changed.
- Verified a byte-identical repeat export, refusal to overwrite, ten paired intervals and per-question failures. All 91 integration-environment tests passed with one existing Starlette/AnyIO warning. The lightweight environment passed 23 focused comparison, reference and audit tests. See [reproduction steps](benchmarks/README.md#reproduce-the-six-method-comparison).

- Task 38 built separate Linux AMD64 API and UI images with Docker Engine 29.10.2. Both ran as UID 1000 and passed `pip check`. The network required a trusted public CA for the CPU PyTorch download. The [optional Compose override](compose.ca.yaml) provides a build-only secret. Verified the default and override configurations and the absence of the secret in both running services.
- An empty volume produced `ready=false` and HTTP 503 on search. Offline ingestion with the snapshot lock rebuilt 250 cached pages into 11,781 passages and 41,855 BM25 terms. The passage file matched Windows byte for byte. The snapshot JSON matched after normalizing line endings. Both services passed their health checks. Removing and recreating the containers preserved the volume, corpus fingerprint and keyword response.
- All 633,261 BM25 postings matched by term and passage ID. Of these, 25,764 weights across 69 terms differed by at most 3.56 × 10⁻¹⁵. Substituting the Windows `math.log1p` values in memory during a Linux rebuild reproduced the Windows index hash exactly. Six sample searches returned identical top-ten passage IDs in order. This check does not establish identical rankings for every query. No scoring logic changed.
- The keyword-only Streamlit AppTest matched the API's three source links. With the Windows dense index and model files mounted read-only, all four ranking modes worked and the SQLite answer matched the cited passage at Hybrid rank 3. The Streamlit comparison returned the same quote and seven links. Model downloads and dense indexing inside Docker were not repeated. The host artifact and model checksums passed after cleanup. All 86 native tests passed with one existing Starlette/AnyIO warning.

- Task 37 checked the Streamlit app against the live local FastAPI service with 11,781 passages. Streamlit AppTest exercised all four ranking modes, comparisons, two exact quotes, one abstention, no matches and blank input. The 26 link buttons matched the API and resolved to 18 distinct anchors across 12 cached pages with verified file hashes. External pages were not opened.
- Chrome Headless Shell rendered the actual app with prefilled form submissions and live API responses. Inspected keyword search, a side-by-side SQLite comparison, a PostgreSQL answer at 390 pixels wide and an Airflow abstention. The interactive desktop connection was unavailable. Form interaction was tested separately with AppTest. Screenshots are in `runs/ui-check-2wip0tiz/` under the runtime directory.
- Several SQLite passages shared the same URL. The quote came from Hybrid result 03. The UI now matches citations by chunk ID, marks the cited passage and places the answer above both lists. Plain text keeps Python comments and indentation intact. Repeated title prefixes are removed from section captions. All 86 tests passed with the existing Starlette/AnyIO warning.

- Task 22 checked the original three question files, page ranks, results and snapshot against a separate [historical manifest](benchmarks/reference_manifest.json). The 250 cached sources reproduced 11,781 passages with 2,755 section anchors. All 47 quotes in the 70 recorded responses matched the BM25 replay. Of 20 unsupported cases, the system abstained 17 times. All three irrelevant quotes came from the seven cases about private technical environments.
- Each site contributes 10 development and 40 evaluation questions. There is no overlap in intended pages, reference pages or reference passage IDs. One development quote also appeared as evaluation reference material for another question. Screening 36,315 question pairs and 10,000 cross-split expected-fact pairs flagged two potential overlaps for review, `python-04` with `python-42` and `pandas-09` with `pandas-13`. Clarify `spark-32` and `airflow-50` before a new freeze. Keep the historical questions and scores unchanged.
- All 85 tests passed in the integration environment with one existing Starlette/AnyIO warning. All 48 focused review tests passed in the lightweight environment. Checked the local HTML against 20 saved responses and 100 BM25 passages. Verified overwrite protection and simulated JSON export. Browser rendering and an actual file download were not tested.

- Task 21 recorded 153 distinct reference passages across 117 supporting pages. The 120 original target pages are distinct. Three questions use an alternative supporting page because the target omits important details. The original page labels remain unchanged. No equivalent intent was found among 90 candidate pairs inspected after screening 25,140 pairs involving this batch.
- The hybrid top five reached 115 of 120 target pages. Draft support was sufficient for 102 questions, partial for 13 and a miss for 5. Of the five page misses, the vacuuming guide fully answers `postgres-37`, two had partial support and two had none. Both evaluation reviews together cover 200 questions exactly once, with 175 sufficient, 16 partial and 9 misses. These are assistant judgments of retrieved passages. They do not measure answer accuracy or exhaustive evidence recall.
- Verified 611 distinct passages and 377 anchors against 140 cached source pages. Checked all 1,920 method records for the new batch, including the top five in all 600 hybrid records. No retuning, new answer generation or change to the original benchmark.
- After Task 21, all 68 tests passed in the full environment with one Starlette/AnyIO warning. The 31 focused review tests passed in the lightweight environment. Checked all 753 displayed texts and links, separate simulated JSON exports for both evaluation batches and overwrite protection. Visual browser use and actual downloads remain untested.

- Task 20 recorded 114 reference passages for 80 questions. The frozen hybrid top five included the intended page 77 times. The assistant's draft found sufficient evidence for 73 questions, partial evidence for 3 and a miss for 4. Two page hits lacked the decisive passage. The numeric conversion page miss had partial evidence in the user guide. No held-out answers were generated. These judgments cannot establish answer accuracy or exhaustive evidence recall.
- Rebuilt the 421 distinct reference and retrieved passages from 103 cached, hash-checked pages and verified 232 section links. All 1,280 saved method records for the batch matched the page ranks, including 400 hybrid records matching the stored top five. Preserved the questions, corpus, results, ranks and development review. The separate review table records alternatives without changing retrieval or tuning on held-out data.
- No duplicate text or equivalent internal question pair was identified. Screened 18,360 question pairs involving this batch with MiniLM and inspected 14 pairs at cosine similarity of at least 0.55. Flagged possible overlap between `python-42` and development question `python-04` for adjudication before a future freeze. No question was removed.
- After Task 20, all 62 tests passed in the full environment with one Starlette/AnyIO deprecation warning. All 25 focused review tests passed in the lightweight environment. Checked all 514 displayed texts and links, overwrite protection and simulated JSON exports for both review pages. Visual browser operation and actual downloads were not tested.

- Task 19 verified 50 source page hashes, 70 example passages, 52 section anchors and 44 saved quotes in the original top-five BM25 results. The provisional assessment was 11 sufficient, 11 partial, 22 misses and 6 abstentions. These judgments are assistant-authored and do not establish held-out answer accuracy.
- The three question sets, reference scores, rank table, snapshot and saved answer log were unchanged. The split screen found no equivalent intent among the 12 closest development pairs and the 12 closest cross-split pairs involving development. This was a limited check.
- After Task 19, all 46 tests passed in the full environment with one Starlette/AnyIO deprecation warning. The nine focused review tests also passed in the lightweight environment. Verified that an existing HTML review cannot be overwritten. Checked the generated page structure and tested JSON export with simulated form inputs. A visual browser and actual file download were not tested.

### Original application verification

- Full environment with native CPU inference enabled — 37 tests passed. A separate non-editable installation with only test and API extras passed 34, with three optional tests skipped. Both showed one deprecation warning from Starlette's test client using an AnyIO alias. Dependency checks passed.
- Rechecked all 3,000 primary requests for page hits and stable rankings. Independently recomputed Hit@5 and MRR@10 from the exported ranks. A single 200-question follow-up reranked ten candidates, finding the intended page 188 times with MRR@10 of 0.8927 and a 1,032 ms mean. Keep this slower path optional.
- The initial rewrite pilot added an unsupported dotted pandas identifier. A stricter check rejected the invented identifier on replay. Four of five pilot questions used an expansion. The original question always remains in the search.
- The runtime directory holds the original runs, local review sheets, raw pages, generated indexes and downloaded weights. The portable evidence is in [results.json](benchmarks/results.json) and [page_ranks.tsv](benchmarks/page_ranks.tsv). The answer audit is available locally as `runs/answers-native.jsonl`.

### Compatibility checkpoint

**Task 01A passed** in a separate Windows x64 Python 3.12.10 environment. FAISS CPU 1.12.0, torch 2.8.0+cpu and Sentence Transformers 5.1.2 produced three 384-dimensional normalized vectors. The SQL join query ranked the join example first (0.7927 vs 0.0055). Independent NumPy dot products matched FAISS. The isolated environment was then extended for integration tests.

The 250-page snapshot produced 11,781 passages. A clean install outside the project reproduced the JSONL corpus, 41,855-term keyword index and snapshot manifest byte for byte. The exact FAISS search matched independent matrix multiplication. All 11,781 embeddings have 384 dimensions. All benchmark judgments are provisional.

The primary experiment used 200 questions and five warm passes per method. Hybrid search found the intended page within five passages for 192 questions. Average retrieval took 49.92 ms and MRR@10 improved 9.59% relative to BM25. These are page-level results. See [evaluation details and limitations](benchmarks/README.md).

The answer audit produced 44 verified quotations and 6 abstentions on 50 development questions. On 20 unsupported questions, the system abstained 17 times and gave 3 irrelevant quotes. A source match alone does not establish correctness.

### Remaining checks

- Tasks 19–22. Draft reviews cover 50 development responses, 200 held-out retrieval results and 20 [unsupported responses](benchmarks/unanswerable_review.tsv). Independent judgments, adjudication of overlap and ambiguity, and a future freeze remain open. See the [integrity report](benchmarks/README.md#benchmark-integrity-and-freeze-decision). The runtime review files under `runs/` are `development-review.html`, `python-pandas-review.html`, `postgres-spark-airflow-review.html` and `unanswerable-review.html`.
- The benchmark measures known-page retrieval. Independent evidence recall and answer correctness remain unknown. A future evaluation after tuning should use fresh questions and independent judgments.
- The default Windows environment in the project contains the lightweight API and test dependencies. The separate integration environment in the default runtime folder under `compat-312` contains all extras. Both use the same source package. Keep all local environments and runtime data outside deliverables.

## Task 01 verification

On Windows x64 with PowerShell 5.1, Python 3.12.10 and pip 25.0.1, the following checks passed.

- Created a fresh `.venv` with system packages excluded and verified its interpreter and isolation.
- Installed `hybrid-rag` in editable mode with the `test` extra and repeated the install successfully. Task 01 had no runtime dependencies.
- `pip check` reported no broken requirements.
- Pytest 9.0.3 discovered one smoke test and it passed. The test imports the package and reads its installed version.
- From outside the project, Python in isolated mode resolved the package to `src/hybrid_rag/__init__.py`. The same test passed there.

See the [Windows setup and verification commands](README.md#windows-setup). No known Task 01 blockers remain.

## Engineering decisions

- Use a `src` layout and an editable install. This adds an installation step, but tests can catch missing package installation and source edits take effect immediately.
- Use Flit Core with static metadata for a single Python package. It needs little configuration. Revisit the backend if the project ever needs a custom build.
- Keep pytest in the optional `test` extra. Pin direct dependencies. Indirect dependencies can still change.
- Use the searchable [engineering notes](docs/DESIGN.md) for the rationale behind section-aware parsing, BM25 postings, normalized exact search, rank fusion, guarded rewriting and extractive answers.
- Establish a measurable BM25 baseline before testing semantic search, fusion, reranking and rewriting separately. Keep development queries separate from held-out evaluation. Preserve versioned source references and keep downloaded data, model weights, indexes and secrets out of deliverables.

**Aspirational targets** include 250+ documents, 6,500+ meaningful chunks, 200+ held-out queries, 92% Recall@5, 39.3% relative MRR@10 improvement over BM25 and average retrieval below 500 ms. Report measured outcomes even when they fall short.

## Roadmap and checklist

A check marks local implementation and verification. Open items have partial evidence described above. With the owner's delegation, the provisional page benchmark allowed the retrieval experiments to proceed before independent human labeling, and the native Windows run proceeded without Docker. Parentheses retain the original roadmap prerequisites.

### 1. Project foundation

- [x] 01 — Establish the Python package, isolated environment and Pytest smoke test.
- [x] 02 (01) — Define document, chunk and search-result models. Test round trips and invalid inputs.
- [x] 03 (01) — Configure runtime paths. Test overrides, invalid settings and temporary directories.
- [x] 04 (02) — Implement retrieval metrics. Verify recall, hit rate, MRR, precision and nDCG against hand calculations.

### 2. Document ingestion

- [x] 05 (02, 03) — Define the source manifest. Validate versions, references and acquisition rules.
- [x] 06 (05) — Download and cache sources. Check failures, repeated requests and content hashes.
- [x] 07 (06) — Extract Python documentation. Check headings, paragraphs and code on fixtures and real pages.
- [x] 08 (07) — Clean and deduplicate text. Verify boilerplate removal and code preservation.
- [x] 09 (02, 08) — Chunk by structure. Verify stable IDs, metadata, boundaries and oversized sections.
- [x] 10 (03, 09) — Store processed records and run ingestion. Rebuild and reload the pilot without duplicates.

### 3. BM25 baseline

- [x] 11 (10) — Tokenize technical text. Test identifiers, SQL, errors and punctuation.
- [x] 12 (11) — Index and search with BM25. Verify rankings after reload and handle empty or unmatched queries.
- [x] 13 (04, 12) — Run a pilot benchmark. Reproduce per-query scores and record timings.

### 4. Corpus and benchmark

- [x] 14 (10) — Add pandas documentation. Check API signatures, examples and source links.
- [x] 15 (10) — Add PostgreSQL documentation. Check SQL examples, anchors and tables.
- [x] 16 (10) — Add Spark documentation. Check guides and code examples.
- [x] 17 (10) — Add Airflow documentation. Check core versions and document provider scope.
- [x] 18 (14–17) — Rebuild the corpus. Audit counts, duplicates and extraction quality.
- [x] 19 (13, 18) — Define labeling rules and review 50 development questions, their evidence and split assignments. Local draft verified, independent grades pending.
- [x] 20 (19) — Review 80 held-out Python and pandas questions. Evidence verified, no confirmed duplicate to remove. One cross-split overlap flagged for independent review.
- [x] 21 (19) — Review 120 PostgreSQL, Spark and Airflow questions. Verified the reference passages and original rankings. Independent judgments pending.
- [x] 22 (20, 21) — Review 20 unanswerable cases. Check leakage, balance and evidence. Historical benchmark preserved, new freeze deferred for adjudication.

### 5. Semantic and hybrid retrieval

- [x] 23 (18) — Validate CPU inference on Windows. Record model revision, finite output dimensions and token limits.
- [x] 24 (23) — Generate embeddings in batches. Verify chunk mappings and repeatable dimensions.
- [x] 25 (24) — Build and reload FAISS indexes. Compare results with independent exact similarity calculations.
- [x] 26 (13, 19, 25) — Compare semantic retrieval and BM25 on the same development queries. Analyze latency and errors.
- [x] 27 (12, 25) — Implement reciprocal rank fusion. Check manual scores, duplicates, ties and missing candidates.
- [x] 28 (26, 27) — Integrate hybrid search. Compare all three modes and measure candidate recall.

### 6. Reranking and rewriting

- [x] 29 (28) — Add optional cross-encoder reranking. Test ordering, failure and disabled mode.
- [x] 30 (29) — Compare reranking depths on development queries. Measure quality and latency.
- [x] 31 (28) — Add optional LLM query rewriting. Test identifier preservation, timeouts and fallback.
- [x] 32 (30, 31) — Evaluate rewriting with and without reranking. Select defaults using development results.

### 7. Grounded answers

- [x] 33 (32) — Select evidence. Check token budgets, deduplication and source IDs.
- [x] 34 (31, 33) — Generate cited answers. Test evidence support, invalid citations and provider failure.
- [x] 35 (34) — Evaluate abstention and grounding on development cases, including misleading document instructions.

### 8. Application and deployment

- [x] 36 (35) — Serve search, answers and health through FastAPI. Test schemas, validation and unavailable components.
- [x] 37 (36) — Build the Streamlit interface. Verify search, answers, citations and mode comparison in a browser.
- [x] 38 (36, 37) — Package with Docker. Check clean startup, runtime storage, API and interface.

### 9. Final evaluation and documentation

- [x] 39 (22, 32, 35, 38) — Run frozen comparisons. Preserve per-query results, timings, confidence intervals and failures.
- [x] 40 (39) — Document architecture, setup, results and limitations. Verify a clean local reproduction.
