FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HYBRID_RAG_HOME=/data HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
WORKDIR /srv
RUN useradd -m runner && mkdir /data && chown runner /data
COPY pyproject.toml README.md LICENSE ./
COPY src/ src/

FROM base AS ui
RUN python -m pip install --no-cache-dir ".[ui]"
COPY .streamlit/ .streamlit/
COPY app/ app/
USER runner
CMD ["python", "-m", "streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0"]

FROM base AS api
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir "torch==2.8.0+cpu" --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir ".[api,ml]"
COPY configs/ configs/
COPY benchmarks/ benchmarks/
USER runner
CMD ["python", "-m", "uvicorn", "hybrid_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
