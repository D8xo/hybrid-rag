# Engineering decisions

## How a request reaches a source

1. The CLI fetches the page list in `configs/sources.txt`, scoped to five versioned documentation roots. Redirects are rejected. Each cache record includes the page hash and retrieval date.
2. The parser finds the content container for that source, removes navigation and collects headings, paragraphs, lists, code and table rows. Each passage inherits its page and nearest section anchor.
3. The indexer writes a keyword index and, optionally, a matrix of normalized 384-dimensional embeddings. Both carry the fingerprint of the ordered chunk IDs. Reordering or changing the text invalidates the old indexes.
4. A request chooses a ranking mode. Optional rewriting adds another query. The original always participates. The reranker scores a shortlist against the original question.
5. Search returns passages with scores and source URLs. The optional answer step chooses a source sentence. A citation maps back to a specific passage, including the source version.
6. Streamlit calls FastAPI. The CLI and the API use the same engine. Downloading and indexing are explicit offline preparation steps.

## Why start with keyword search?

A code identifier such as `DataFrame.merge` is often stronger evidence than a vague paraphrase. The tokenizer keeps the original identifier and indexes its components. Both `user_id` and the terms `user` and `id` are searchable. A small English stop list omits common function words. The same rules apply to documents and questions.

The project implements Okapi BM25 directly in `lexical.py` so scores can be inspected without loading scientific libraries. For each term the index stores the inverted list of matching passage rows and precomputed contributions. The defaults are k1 = 1.5 and b = 0.75. The inverse document frequency is log(1 + (N − df + 0.5) / (df + 0.5)). This saves repeated computation at query time. Updating a document requires rebuilding the corpus-level statistics. At this scale the full rebuild is straightforward.

## What do the neural stages buy?

- [MiniLM encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) maps paraphrases into the same vector space. Each passage includes its source and heading. Raw chunks are packed to 180 lexical tokens. The model has its own tokenizer. Overlong inputs use multiple windows and a normalized mean, so an unusually long signature does not silently discard the rest of a passage. Averaging can dilute the most important sentence.
- FAISS `IndexFlatIP` gives exact cosine ordering for normalized vectors. At 11,781 × 384 float32 values the raw matrix is about 17.3 MiB. Loading a plain NumPy array with pickling disabled makes the row mapping inspectable. Index creation is a linear copy at startup. Approximate search would add a second source of error for little benefit here.
- Reciprocal rank fusion takes the best 50 rows from each retrieval method and adds 1 / (60 + rank) for each list containing the row. A row gets one vote per list. This avoids comparing uncalibrated cosine and BM25 scores. It discards information about the size of score gaps.
- The [cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) jointly evaluates a question and each of the best 20 candidates. It can reorder candidates but cannot recover one that neither retriever found. Candidate depth trades latency for coverage. Scores are model outputs, not confidence percentages.
- [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) runs locally on the CPU. Rewrites that add or remove protected technical identifiers, fail to overlap the original terms or exceed the length limit are discarded. A development trial introduced an unsupported dotted pandas method, which motivated checking both directions. The extra inference is optional because it can be much slower than the search itself.

Model revisions and expected weight hashes live in `models.py`. Downloads are limited to the selected data files. Model execution loads local files with remote model code disabled by default.

## What does grounding guarantee?

A fluent response from a small model can add facts or cite the wrong passage. A first experiment also showed that the model could give a useful answer while dropping the citation. The application therefore uses **extractive answer generation**.

The application ranks short sentence candidates by term overlap and passage rank. It sends up to six candidates within 250 whitespace-delimited words to the local model. The only accepted output is a valid sentence number. The application retrieves that sentence, normalizes whitespace and adds the citation itself. There is no tool execution path from the text. Recognizable instruction-like snippets are filtered. Pattern matching cannot detect every adversarial document.

A verified quote establishes provenance. It can still answer a different question. This design is strongest for short factual questions and weak for synthesis, multi-step procedures, ambiguous questions and user-specific state. Under weak lexical overlap or an invalid response the application abstains. A missing model leaves search usable.

## Data scope and change management

The source list selects 50 pages from each site.

| Collection | Reference documentation |
| --- | --- |
| Python 3.12 | [Standard library](https://docs.python.org/3.12/library/) |
| pandas 2.3.3 | [User guide and API](https://pandas.pydata.org/pandas-docs/version/2.3.3/) |
| PostgreSQL 17 | [Manual](https://www.postgresql.org/docs/17/) |
| Apache Spark 3.5.6 | [Guides and SQL reference](https://spark.apache.org/docs/3.5.6/) |
| Apache Airflow 2.10.5 | [Core documentation](https://airflow.apache.org/docs/apache-airflow/2.10.5/) |

Airflow provider packages are outside the collection. Page selection is curated. A single Spark guide can contribute many more passages than a short Airflow page. The 50-page balance does not imply equal token coverage. Exact duplicate pages fail ingestion, and identical sections within a page are deduplicated. Similar content across pages remains useful when versions or anchors differ.

The source list and reference hashes are portable. The downloaded text is local. A version series such as Python 3.12 may receive maintenance updates. A lock mismatch means the retrieved bytes differ. Use the original cache for a historical comparison or treat the new material as a separate experiment.

## Runtime boundaries

The service is designed for a local user. It loads one snapshot and serializes inference to avoid competing model loads on a laptop. Run one API worker and rebuild offline. Browser clients receive text and links, never model weights. Generated artifacts are rebuildable and live outside the project. The HTTP API, UI and optional model dependencies can be tested separately.
