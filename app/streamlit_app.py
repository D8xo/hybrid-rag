"""A stateless search client. Models and indexes live in the API process."""

from html import escape
import os
from time import perf_counter

import httpx
import streamlit as st

API = os.environ.get("HYBRID_RAG_API", "http://127.0.0.1:8000").rstrip("/")
SOURCES = {"python": "Python", "pandas": "pandas", "postgres": "PostgreSQL",
           "airflow": "Apache Airflow", "spark": "Apache Spark"}
MODES = {"Keyword": "bm25", "Semantic": "dense", "Hybrid": "hybrid",
         "Hybrid + reranking": "rerank"}

st.set_page_config(page_title="Hybrid RAG · Documentation search", page_icon="📚", layout="wide")
st.markdown("""
<style>
.block-container {max-width:1080px; padding-top:3.4rem; padding-bottom:4rem}
.eyebrow {font:600 .78rem monospace;letter-spacing:.11em;color:#16847c}
.sources {font-size:.9rem; opacity:.78; margin:-.4rem 0 1.4rem}
.source {font:600 .78rem monospace; color:#167f78;letter-spacing:.025em}
.match {font:500 .8rem monospace;float:right;opacity:.7}
h1 {letter-spacing:-.05em}
.preview {margin:.4rem 0;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.6}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="eyebrow">HYBRID RAG &nbsp; / &nbsp; DOCUMENTATION SEARCH</div>',
            unsafe_allow_html=True)
st.title("Search technical documentation")
st.markdown('<div class="sources">' + " &nbsp; · &nbsp; ".join(SOURCES.values()) + "</div>",
            unsafe_allow_html=True)

try:
    status = httpx.get(f"{API}/health", timeout=5, trust_env=False).raise_for_status().json()
except httpx.HTTPError:
    st.error("Can't reach the local API. Start the API and refresh this page.")
    st.stop()
if not status["ready"]:
    st.warning("Build the corpus and BM25 index, then restart the API.")
    st.stop()

weights = {name: present and status["ml_installed"]
           for name, present in status["weight_files"].items()}
available = list(MODES)[:1]
if status["dense_file"] and weights["encoder"]:
    available += ["Semantic", "Hybrid"]
    if weights["reranker"]:
        available.append("Hybrid + reranking")

with st.form("lookup"):
    query = st.text_input("Question or search terms", max_chars=500,
                          placeholder="How can I bind values safely in a sqlite3 query?")
    a, b, c = st.columns([4, 3, 2])
    mode = a.selectbox("Ranking", available, index=available.index("Hybrid") if "Hybrid" in available else 0)
    task = b.selectbox("Show", ["Search results", "Answer with sources"] if weights["generator"]
                       else ["Search results"])
    k = c.selectbox("Results", [3, 5, 10], index=1)
    rewrite = st.checkbox("Try a local query rewrite", disabled=not weights["generator"])
    compared = st.checkbox("Compare with keyword search", disabled=len(available) == 1)
    go = st.form_submit_button("Search", type="primary", use_container_width=True)

st.caption(f"{status['chunks']:,} indexed passages · Local search · "
           "Scores are only comparable within a ranking method.")


def show(label, answer, elapsed):
    st.subheader(label)
    st.caption(f"{len(answer['results'])} results · {elapsed:.2f} s including API time")
    if answer["expansion"]:
        st.caption(f"Also searched for {answer['expansion']}")
    if answer.get("status") == "quoted":
        with st.container(border=True):
            st.markdown("**Suggested answer · exact source excerpt**")
            st.text(answer["answer"])
            st.caption("Check the source for relevance. These docs cannot inspect your system or private data.")
            for cite in answer["citations"]:
                st.link_button(cite["title"], cite["url"])
    elif answer.get("status") == "model_unavailable":
        st.warning("The answer model is unavailable. You can still inspect the sources.")
    elif answer.get("status") == "abstained":
        st.info("No supported quote was found. Check the passages below or refine the question.")
    if not answer["results"]:
        st.info("No matching terms. Try another phrase or a different ranking method.")
    for rank, row in enumerate(answer["results"], 1):
        with st.container(border=True):
            source = SOURCES.get(row["source"], row["source"])
            st.markdown(f'<span class="source">{rank:02d} · {escape(source)} '
                        f'{escape(row["version"])}</span>'
                        f'<span class="match">{row["score"]:.4f}</span>', unsafe_allow_html=True)
            st.subheader(row["title"], anchor=False)
            if row["section"] != row["title"]:
                st.caption(row["section"])
            body = row["text"]
            preview = body[:480] + ("…" if len(body) > 480 else "")
            st.markdown(f'<div class="preview">{escape(preview)}</div>', unsafe_allow_html=True)
            if len(body) > 480:
                with st.expander("Full passage"):
                    st.text(body)
            st.link_button("Open documentation ↗", row["url"])


if go and not query.strip():
    st.warning("Enter a question or search terms.")
elif go:
    labels = [mode, "Keyword"] if compared and mode != "Keyword" else [mode]
    columns = st.columns(len(labels))
    for label, col in zip(labels, columns):
        with col:
            endpoint = "ask" if task == "Answer with sources" and label == mode else "search"
            payload = {"mode": MODES[label], "query": query, "k": k,
                       "rewrite": rewrite and label == mode}
            try:
                with st.spinner(f"Searching with {label.lower()}…"):
                    start = perf_counter()
                    response = httpx.post(f"{API}/{endpoint}", json=payload, timeout=180, trust_env=False)
                    response.raise_for_status()
                show(label, response.json(), perf_counter() - start)
            except httpx.HTTPError:
                st.error("Search unavailable. Check the selected model and index or try keyword search.")
