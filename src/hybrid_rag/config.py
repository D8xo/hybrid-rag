"""Settings shared by the command line and API."""

import os
from pathlib import Path


def data_dir() -> Path:
    base = Path(os.getenv("LOCALAPPDATA") or Path.home() / ".local" / "share")
    value = os.getenv("HYBRID_RAG_HOME")
    path = Path(value).expanduser() if value is not None else base / "HybridRAG"
    if not path.is_absolute() or (path.exists() and not path.is_dir()):
        raise ValueError("HYBRID_RAG_HOME must be an absolute directory path")
    return path


SOURCES = {
    "python": ("3.12", "https://docs.python.org/3.12/library/"),
    "pandas": ("2.3.3", "https://pandas.pydata.org/pandas-docs/version/2.3.3/"),
    "postgres": ("17", "https://www.postgresql.org/docs/17/"),
    "spark": ("3.5.6", "https://spark.apache.org/docs/3.5.6/"),
    "airflow": ("2.10.5", "https://airflow.apache.org/docs/apache-airflow/2.10.5/"),
}
