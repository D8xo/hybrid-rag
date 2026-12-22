# Hybrid RAG

Search Python, pandas, PostgreSQL, Apache Spark and Apache Airflow documentation from a local Windows machine. Compare keyword and semantic rankings side by side, or ask a question and inspect the exact passage selected by a local language model.

The application has a Python CLI, a FastAPI service and a Streamlit client. Search works without a language model. No hosted inference key is required.

[Project status](PROJECT_STATUS.md) · [Design decisions](docs/DESIGN.md) · [Evaluation and results](benchmarks/README.md)

## Measured results

On 200 questions over 250 documentation pages and 11,781 indexed passages, hybrid search found the designated page in the top five results for **192 questions**. BM25 found it for 181. Hybrid MRR@10 was 0.8707, a 9.59% relative gain. The primary five-pass study measured 49.92 ms per warm hybrid request on the test CPU.

A separate [six-method comparison](benchmarks/README.md#six-method-comparison) reproduced those rankings. Hybrid averaged 94 ms in that run. Reranking ten candidates raised MRR@10 to 0.8927 but reduced top-five page hits to 188 and took about two seconds per request. Query rewriting added one net hit to hybrid search and averaged 5.92 seconds including retrieval. Both stages remain optional.

Each question has one provisional page label. These results measure page retrieval. Answer correctness and evidence-level recall require separate judgments. In the unsupported-question audit, the answer model abstained on 17 of 20 questions and selected three irrelevant quotes.

## Windows setup

Use PowerShell from the project root with 64-bit Python 3.12. The development machine used Python 3.12.10 and pip 25.0.1. Create an environment once, then call its interpreter directly. In VS Code select `.venv\Scripts\python.exe`.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -e ".[test,api]"
& $python -m pip check
& $python -B -m pytest -q
```

The editable install makes source edits available immediately. Repeat installation when dependencies or package metadata change. Start each new PowerShell terminal by setting `$python` again.

Runtime data defaults to `%LOCALAPPDATA%\HybridRAG` on Windows. Set `HYBRID_RAG_HOME` to an absolute directory to keep a separate experiment. On other platforms the default is `~/.local/share/HybridRAG`. Keep this directory outside the project.

## First search

The first command downloads 250 selected HTML pages from five public documentation sites. It caches each page and records its URL, retrieval date and SHA-256 digest. An interrupted download can resume from the same cache. To require exactly the reference snapshot, add `--lock configs/snapshot.json`.

```powershell
& $python -m hybrid_rag.cli ingest
& $python -m hybrid_rag.cli index
& $python -m hybrid_rag.cli search "How do I bind values to a sqlite3 query safely?" -k 3
```

For an existing cache, use `ingest --offline --lock configs/snapshot.json` to detect drift. To collect a newer snapshot, choose a fresh data directory. Rebuild both indexes after changing a corpus and restart the API. An updated collection requires new measurements.

## Hybrid search and answers

This installation is larger. It includes PyTorch, FAISS, Sentence Transformers and the UI. Download only the model roles you intend to use. The encoder enables semantic search, the reranker scores shortlisted passages, and the generator enables rewriting and cited answers.

```powershell
& $python -m pip install -e ".[test,api,ml,ui]"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
& $python -m hybrid_rag.cli models encoder reranker generator
& $python -m hybrid_rag.cli compat
& $python -m hybrid_rag.cli index --dense
& $python -m hybrid_rag.cli search "How do I combine two tables?" --mode hybrid
& $python -m hybrid_rag.cli ask "How does pandas remove duplicate rows?" --mode rerank
```

The first dense build can take tens of minutes on a laptop CPU. Inference uses local files only. Use `--mode bm25`, `dense`, `hybrid` or `rerank`. Add `--rewrite` to try a second query alongside the original. Rewriting and answer generation are CPU-intensive and optional.

Answers are **extractive**. The model selects a sentence, and the application returns its text with the source URL and chunk ID. A quote can be authentic yet irrelevant. Check its source. The app cannot inspect private deployments, local files or live system state.

## Run the application

Start the API in one terminal. Bind only to loopback for local use. The application has no authentication and is designed for one user.

```powershell
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
.\.venv\Scripts\python.exe -m uvicorn hybrid_rag.api:app --host 127.0.0.1 --port 8000
```

Run the client from a second terminal.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address=127.0.0.1
```

Open [Streamlit](http://127.0.0.1:8501) or inspect [API documentation](http://127.0.0.1:8000/docs). Press Ctrl+C in each terminal to stop it. The UI reads `HYBRID_RAG_API` if you use a different API address.

### Check a cited answer

With the models and both indexes available, try this comparison in Streamlit.

1. Enter `How should I bind values to a sqlite3 query safely?` and select **Hybrid**, **Answer with sources** and **3** results.
2. Leave rewriting off, select **Compare with keyword search** and press **Search**.
3. Match the rank on the answer link to the **Cited** passage in the Hybrid list. Expand **Full passage** if needed to find the exact quote. Several passages can share the same documentation link.

The Keyword column always uses the original question. Compare rank and passage content across columns. Each ranking method uses its own score scale. If the model cannot select a supported quote, the app still shows the retrieved passages.

### Check the API directly

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/health
Invoke-RestMethod -Uri http://127.0.0.1:8000/search -Method Post -ContentType "application/json" -Body '{"query":"What is an Airflow DAG?","mode":"bm25","k":3}'
```

`POST /ask` accepts the same fields plus the optional `rewrite` boolean shared by both routes. The returned status distinguishes `quoted`, `abstained` and `model_unavailable`. Health reports base index readiness and the presence of optional assets. Run `compat` and a real search to verify model behavior.

## Docker

Use Docker Desktop with Linux containers. Run these commands from the project root. The API owns a named volume at `/data`. It starts empty and stays separate from the Windows cache. Streamlit calls the API over the Compose network. Only loopback ports 8000 and 8501 are published.

### Build and initialize

```powershell
docker compose config --quiet
docker compose build api
docker compose build ui
docker compose run --rm api hybrid-rag ingest
docker compose run --rm api hybrid-rag index
```

For keyword search, continue to [Start and verify](#start-and-verify). For hybrid search, reranking and cited answers, first add the models and dense index to the same volume.

```powershell
docker compose run --rm api hybrid-rag models encoder reranker generator
docker compose run --rm api hybrid-rag index --dense
```

### Start and verify

```powershell
docker compose up --detach --wait --wait-timeout 180
docker compose ps
Invoke-RestMethod -Uri http://127.0.0.1:8000/health
Invoke-RestMethod -Uri http://127.0.0.1:8501/_stcore/health
```

The API must load the corpus and keyword index before Streamlit starts. Open [Streamlit](http://127.0.0.1:8501), select **Keyword** and search for `SQL JOIN`. With the optional assets in place, try the [cited comparison](#check-a-cited-answer).

Stop with `docker compose down`. Run the startup commands again to reuse the volume. The API should report the same corpus fingerprint and passage count. Restart the API after changing an index.

### Reuse the Windows page cache

For a fresh volume, replace the online ingestion command with the following two commands. The first mounts only the cached pages read-only and copies them into the volume. The second rejects a mismatch with the reference snapshot. Continue with `docker compose run --rm api hybrid-rag index`.

```powershell
$cache = Join-Path $env:LOCALAPPDATA "HybridRAG\raw"
docker compose run --rm -v "${cache}:/seed:ro" api python -c "import shutil; shutil.copytree('/seed', '/data/raw', copy_function=shutil.copyfile)"
docker compose run --rm api hybrid-rag ingest --offline --lock configs/snapshot.json
```

### Optional certificate for the PyTorch download

If the API build cannot verify the PyTorch certificate on a network with HTTPS inspection, use a trusted public CA certificate supplied by your organization. Keep the PEM file outside the project. Replace the API build command with the following block. BuildKit mounts the certificate for the CPU wheel installation only. It stays out of the image and running services.

```powershell
$env:PIP_CA_FILE = "C:\path\to\trusted-ca.pem"
docker compose -f compose.yaml -f compose.ca.yaml build api
Remove-Item Env:\PIP_CA_FILE
```

## Verification

Tests use small synthetic pages. With the test, API and UI extras installed, run `.\.venv\Scripts\python.exe -B -m pytest -q tests/test_optional.py -k streamlit` to check form submission, comparison requests and citation mapping without downloading models. Once the local models and full indexes are ready, enable the opt-in native comparison.

```powershell
$env:HYBRID_RAG_TEST_ML = "1"
.\.venv\Scripts\python.exe -B -m pytest -q
Remove-Item Env:\HYBRID_RAG_TEST_ML
```

See [the evaluation guide](benchmarks/README.md) for the benchmark protocol and limitations. The MIT license covers this project’s code. The reference documents and model weights remain with their respective publishers and are fetched separately.
