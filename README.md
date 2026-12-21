# hybrid-rag
A hybrid retrieval-augmented generation system combining FAISS vector search, BM25 keyword retrieval, query rewriting, and cross-encoder reranking for accurate question answering over technical documentation.

## Development status

The Python package and test setup are ready for local development. Retrieval and question answering are planned. See [Project status](PROJECT_STATUS.md) for progress and the next decision.

## Windows setup

Use PowerShell in the project root with 64-bit Python 3.12 and the Windows Python launcher. The setup was tested with Python 3.12.10 and pip 25.0.1.

Create the virtual environment once. Installing the package in editable mode makes changes under `src/` available immediately. The `test` extra installs pytest. The first install needs access to the Python package index.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
```

The commands call the environment's interpreter directly, so activation is optional. In VS Code, select `.venv\Scripts\python.exe` as the Python interpreter.

## Verify the installation

Run these checks from the project root after setup and whenever you want to verify the environment.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -I -B -c "import hybrid_rag; print(hybrid_rag.__file__)"
.\.venv\Scripts\python.exe -B -m pytest -q
```

Expect no broken requirements, a path ending in `src\hybrid_rag\__init__.py`, and a passing test suite. If you change package metadata or test dependencies in `pyproject.toml`, repeat the editable install.
