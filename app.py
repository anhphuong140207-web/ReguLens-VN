from pathlib import Path
import json

import streamlit as st
from dotenv import load_dotenv

from src.analysis import expand_context, generate_review
from src.prepare import load_corpus
from src.retrieval import Retriever

load_dotenv()
ROOT = Path(__file__).parent

st.set_page_config(page_title="ReguLens VN", page_icon="⚖️", layout="wide")
st.title("ReguLens VN")
st.caption("Evidence-grounded review demo · corpus version: demo_v0")
st.warning("Đây là công cụ nghiên cứu, không phải tư vấn pháp lý. Corpus starter là dữ liệu mô phỏng.")

@st.cache_resource
def resources():
    chunks = load_corpus(ROOT / "data" / "corpus")
    return chunks, Retriever(chunks, dense_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

chunks, retriever = resources()
with st.sidebar:
    method = st.selectbox("Phương pháp truy xuất", ["bm25", "dense", "hybrid"])
    top_k = st.slider("Top-K", 1, 10, 5)
    include_parent = st.checkbox("Mở parent context", True)
    known_facts_raw = st.text_area("Known facts (JSON tùy chọn)", '{"job_category": null}')

uploaded = st.file_uploader("Tải TXT UTF-8 (tùy chọn)", type=["txt"])
default_text = "Thời gian thử việc cần được xác định theo loại công việc và thỏa thuận."
selected_text = st.text_area("Đoạn chính sách đã chọn", uploaded.getvalue().decode("utf-8") if uploaded else default_text, height=160)

if st.button("Truy xuất và rà soát", type="primary"):
    try:
        known_facts = json.loads(known_facts_raw or "{}")
    except json.JSONDecodeError:
        st.error("Known facts phải là JSON hợp lệ.")
        st.stop()
    if not selected_text.strip():
        st.error("Hãy nhập một đoạn chính sách.")
        st.stop()
    result = getattr(retriever, method)(selected_text, top_k)
    evidence = expand_context(result.results, chunks, include_parent)
    st.subheader("Evidence")
    st.write(f"{method} · {result.latency_ms:.1f} ms · {len(evidence)} chunks")
    for item in evidence:
        with st.expander(f"{item['chunk_id']} · {item['title']} · score={item['score']:.4f}"):
            st.write(item["text"])
            st.caption(f"Nguồn: {item['source'].get('nguồn', item['source'].get('source', 'unknown'))} · trạng thái: {item['source'].get('trạng_thái', item['source'].get('status', 'unknown'))}")
    st.subheader("Review")
    st.json(generate_review(selected_text, known_facts, evidence))

