import hashlib
import importlib
import inspect
import json
import os
import re
import sys
from html import escape
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from dotenv import load_dotenv

from src import analysis as _analysis

# Streamlit can keep an older module object during hot reload. Ensure the
# request handler exposes the idempotency-aware API before the page calls it.
if "idempotency_key" not in inspect.signature(_analysis.generate_review).parameters:
    _analysis = importlib.reload(_analysis)

expand_context = _analysis.expand_context
generate_review = _analysis.generate_review
retrieval_only_review = _analysis.retrieval_only_review
from src import ingest as _ingest
from src.config import default_top_k, dense_batch_size, dense_device, dense_model_name, file_fingerprint

# Streamlit can retain an older module object during hot reload. Resolve the
# backend module once and refresh it only when the current app API is missing.
_INGEST_API = (
    "append_approved_record",
    "can_approve",
    "chunk_text",
    "evaluate_chunk",
    "load_review_record",
    "make_candidate_record",
    "remove_pending_record",
    "save_review_record",
    "validate_and_rebuild",
)
if any(not hasattr(_ingest, name) for name in _INGEST_API):
    _ingest = importlib.reload(_ingest)

append_approved_record = _ingest.append_approved_record
can_approve = _ingest.can_approve
chunk_text = _ingest.chunk_text
evaluate_chunk = _ingest.evaluate_chunk
load_review_record = _ingest.load_review_record
make_candidate_record = _ingest.make_candidate_record
remove_pending_record = _ingest.remove_pending_record
save_review_record = _ingest.save_review_record
validate_and_rebuild = _ingest.validate_and_rebuild
from src.adaptive_rag import RESEARCH_CORPUS_PATH, AdaptiveLegalEngine
from src.document_parser import article_units_for_analysis
from src.integrity import validate_active_index
from src.legal_corpus import filter_results_for_query, load_legal_corpus
from src.observability import log_stage, new_trace_context
from src.prepare import load_corpus
from src.providers.llm_router import MultiProviderLLMRouter
from src.review_contract import map_claims_to_evidence, normalize_report_markdown, validate_report

try:
    from src.legal_corpus import is_legal_scope_query
except ImportError:
    # Compatibility fallback for a stale Streamlit module cache.
    def is_legal_scope_query(query: str) -> bool:
        phrases = (
            "thử việc",
            "hợp đồng lao động",
            "làm thêm",
            "thời giờ",
            "giờ làm việc",
            "nghỉ hằng năm",
            "nghỉ phép",
            "ngày nghỉ",
            "tiền lương",
            "lao động",
        )
        normalized = " ".join(query.lower().split())
        return any(phrase in normalized for phrase in phrases)


from src.retrieval import RetrievalResult, Retriever

load_dotenv(ROOT / ".env.kaggle", override=False)
load_dotenv(ROOT / ".env", override=True)
os.environ.setdefault("REGULENS_PRE_EVAL_FAST", "true")
DENSE_MODEL = dense_model_name()
DENSE_DEVICE = dense_device()
DENSE_BATCH_SIZE = dense_batch_size()

st.set_page_config(page_title="ReguLens VN", page_icon="⚖️", layout="wide", initial_sidebar_state="expanded")
st.markdown(
    """
    <style>
    :root { color-scheme: light; }
    [data-testid="stAppViewContainer"] { background: linear-gradient(135deg, #f8fbff 0%, #eef4ff 48%, #f8fafc 100%); }
    [data-testid="stHeader"] { background: rgba(248, 251, 255, 0.78); }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #102a43 0%, #163b5c 100%); }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] .stMarkdown { color: #f5f9ff !important; }
    [data-testid="stSidebar"] .stCaption { color: #c7d8ea !important; }
    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] textarea,
    [data-testid="stSidebar"] [data-baseweb="select"] *,
    [data-testid="stSidebar"] [data-baseweb="input"] * { color: #102a43 !important; }
    [data-testid="stSidebar"] [data-baseweb="select"] > div,
    [data-testid="stSidebar"] [data-baseweb="input"] > div,
    [data-testid="stSidebar"] textarea { background: #f8fbff !important; }
    [data-testid="stSidebar"] input::placeholder,
    [data-testid="stSidebar"] textarea::placeholder { color: #627d98 !important; opacity: 1; }
    [data-testid="stAppViewContainer"] .main h1,
    [data-testid="stAppViewContainer"] .main h2,
    [data-testid="stAppViewContainer"] .main h3,
    [data-testid="stAppViewContainer"] .main h4,
    [data-testid="stAppViewContainer"] .main p,
    [data-testid="stAppViewContainer"] .main label,
    [data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] { color: #102a43 !important; }
    [data-testid="stAppViewContainer"] .main [data-testid="stAlert"] p,
    [data-testid="stAppViewContainer"] .main [data-testid="stAlert"] span { color: #102a43 !important; }
    /* Streamlit status boxes can inherit the page background color. */
    [data-testid="stStatusWidget"],
    [data-testid="stStatusWidget"] > div,
    [data-testid="stStatusWidget"] summary { background: #ffffff !important; color: #102a43 !important; }
    [data-testid="stStatusWidget"] [data-testid="stMarkdownContainer"],
    [data-testid="stStatusWidget"] p,
    [data-testid="stStatusWidget"] span,
    [data-testid="stStatusWidget"] summary * { color: #102a43 !important; }
    [data-testid="stStatusWidget"] svg { color: #2f80ed !important; fill: currentColor; }
    /* Evidence text is rendered as a preformatted block by st.text. */
    [data-testid="stText"],
    [data-testid="stText"] pre,
    [data-testid="stText"] code,
    [data-testid="stExpander"] [data-testid="stText"] { background: #f7f9fc !important; color: #102a43 !important; }
    [data-testid="stText"] *,
    [data-testid="stText"] pre *,
    [data-testid="stText"] code *,
    [data-testid="stCodeBlock"],
    [data-testid="stCodeBlock"] *,
    pre, pre code { background: #f7f9fc !important; color: #102a43 !important; }
    [data-testid="stText"] { border: 1px solid #d9e2ec; border-radius: 0.65rem; padding: 0.75rem 0.9rem; }
    [data-testid="stText"] pre { white-space: pre-wrap !important; font-family: inherit !important; line-height: 1.6 !important; }
    /* Keep the generated five-section assessment readable inside expanders. */
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] {
        background: #ffffff !important;
        color: #102a43 !important;
        border-radius: 0.55rem;
    }
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] h1,
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] h2,
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] h3,
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] h4,
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] li,
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] strong { color: #102a43 !important; }
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] hr { border-color: #d9e2ec !important; }
    [data-testid="stTextArea"] textarea,
    [data-testid="stTextInput"] input,
    [data-baseweb="textarea"] textarea,
    [data-baseweb="input"] input { background: #ffffff !important; color: #102a43 !important; caret-color: #102a43 !important; }
    [data-testid="stTextArea"] textarea::placeholder,
    [data-testid="stTextInput"] input::placeholder,
    [data-baseweb="textarea"] textarea::placeholder,
    [data-baseweb="input"] input::placeholder { color: #627d98 !important; opacity: 1 !important; }
    [data-testid="stTextArea"] textarea:focus,
    [data-testid="stTextInput"] input:focus,
    [data-baseweb="textarea"] textarea:focus,
    [data-baseweb="input"] input:focus { border-color: #2f80ed !important; box-shadow: 0 0 0 1px #2f80ed !important; }
    [data-baseweb="select"] > div { background: #ffffff !important; color: #102a43 !important; }
    /* Keep one consistent light theme: dark text on light surfaces. */
    :root { color-scheme: light; }
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] { background: transparent !important; }
    [data-testid="stAppViewContainer"] .main h1,
    [data-testid="stAppViewContainer"] .main h2,
    [data-testid="stAppViewContainer"] .main h3,
    [data-testid="stAppViewContainer"] .main h4,
    [data-testid="stAppViewContainer"] .main p,
    [data-testid="stAppViewContainer"] .main label,
    [data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] { color: #102a43 !important; }
    [data-testid="stAppViewContainer"] .main [data-testid="stAlert"] p,
    [data-testid="stAppViewContainer"] .main [data-testid="stAlert"] span { color: #243b53 !important; }
    [data-testid="stMetric"],
    div[data-testid="stExpander"],
    div[data-testid="stVerticalBlockBorderWrapper"] { background: rgba(255, 255, 255, 0.86) !important; border-color: #d9e2ec !important; box-shadow: 0 8px 24px rgba(16, 42, 67, 0.07) !important; }
    [data-testid="stMetricLabel"] { color: #52606d !important; }
    [data-testid="stMetricValue"] { color: #102a43 !important; }
    [data-testid="stTextArea"] textarea,
    [data-testid="stTextInput"] input,
    [data-baseweb="textarea"] textarea,
    [data-baseweb="input"] input,
    [data-baseweb="select"] > div { background: #ffffff !important; color: #102a43 !important; border-color: #bcccdc !important; }
    [data-testid="stTextArea"] textarea::placeholder,
    [data-testid="stTextInput"] input::placeholder,
    [data-baseweb="textarea"] textarea::placeholder,
    [data-baseweb="input"] input::placeholder { color: #627d98 !important; }
    .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
    div[data-testid="stVerticalBlockBorderWrapper"] { border-color: #d9e2ec; box-shadow: 0 8px 24px rgba(16, 42, 67, 0.07); }
    [data-testid="stMetric"] { background: rgba(255, 255, 255, 0.82); border: 1px solid rgba(148, 163, 184, 0.22); border-radius: 0.75rem; padding: 0.85rem 1rem; }
    [data-testid="stMetricLabel"] { color: #52606d; }
    [data-testid="stMetricValue"] { color: #102a43; font-size: 1.45rem; }
    div[data-testid="stExpander"] { background: rgba(255, 255, 255, 0.72); border-radius: 0.75rem; }
    .stButton > button[kind="primary"] { min-height: 2.8rem; border-radius: 0.65rem; font-weight: 700; }
    .stTextArea textarea { border-radius: 0.65rem; line-height: 1.55; }
    .section-kicker { color: #486581; font-size: 0.82rem; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("ReguLens VN")
st.caption("Evidence-grounded review · corpus version: corpus_2026-10-06_core_v1")
st.warning(
    "Đây là công cụ nghiên cứu, không phải tư vấn pháp lý. Chỉ sử dụng kết quả kèm nguồn và trạng thái kiểm duyệt."
)


@st.cache_resource
def resources(enable_dense: bool, corpus_fingerprint: str):
    try:
        validate_active_index(ROOT)
        legal_chunks = load_legal_corpus(ROOT / "data" / "legal_corpus.jsonl")
        if not legal_chunks:
            raise RuntimeError("Production corpus contains no eligible approved records.")
        retriever = Retriever(
            legal_chunks,
            dense_model=DENSE_MODEL if enable_dense else None,
            dense_device=DENSE_DEVICE,
            dense_batch_size=DENSE_BATCH_SIZE,
        )
        return legal_chunks, retriever, True, None
    except Exception as exc:
        # Show the app in demo mode when legal integrity gates block production.
        # Demo evidence must remain visibly separate from legal answers.
        demo_chunks = load_corpus(ROOT / "data" / "corpus")
        retriever = Retriever(
            demo_chunks,
            dense_model=DENSE_MODEL if enable_dense else None,
            dense_device=DENSE_DEVICE,
            dense_batch_size=DENSE_BATCH_SIZE,
        )
        return demo_chunks, retriever, False, f"{type(exc).__name__}: {exc}"


@st.cache_resource
def adaptive_research_engine():
    return AdaptiveLegalEngine(use_dense=True)


with st.sidebar:
    st.markdown("### Điều khiển phiên làm việc")
    method = st.selectbox("Phương pháp truy xuất", ["adaptive", "hybrid", "bm25", "dense"])
    top_k = st.slider("Top-K", 1, 10, min(10, default_top_k()))
    include_parent = st.checkbox("Mở parent context", True)
    enable_generation = st.checkbox(
        "Bật LLM generation (phân tích đúng/sai)", bool(os.getenv("KAGGLE_MODEL") or os.getenv("GROQ_API_KEY"))
    )
    use_research_corpus = st.checkbox(
        "Dùng Research Benchmark Corpus (250 điều luật, non-production)",
        value=os.getenv("REGULENS_USE_RESEARCH_CORPUS", "true").strip().lower() in {"1", "true", "yes"}
        and RESEARCH_CORPUS_PATH.exists(),
    )
    known_facts_raw = st.text_area("Known facts (JSON tùy chọn)", '{"job_category": null}')
    st.caption(f"Dense device: {DENSE_DEVICE} · batch: {DENSE_BATCH_SIZE}")

LEGAL_CORPUS_PATH = ROOT / "data" / "legal_corpus.jsonl"
_corpus_files = [LEGAL_CORPUS_PATH]
_corpus_fingerprint = "|".join(file_fingerprint(path) for path in sorted(_corpus_files) if path.exists())
chunks, retriever, using_legal_corpus, corpus_gate_error = resources(method in {"dense", "hybrid"}, _corpus_fingerprint)
include_survey_drafts = False
metric_a, metric_b, metric_c, metric_d = st.columns(4)
with metric_a:
    st.metric("Chunks đang index", len(chunks))
with metric_b:
    st.metric("Top-K", top_k)
with metric_c:
    st.metric("Retriever", method.upper())
with metric_d:
    st.metric(
        "LLM",
        "Kaggle"
        if os.getenv("LLM_PROVIDER", "kaggle").lower() == "kaggle"
        else os.getenv("LLM_PROVIDER", "off").upper(),
    )
st.divider()
if os.getenv("REGULENS_INCLUDE_SURVEY_DRAFTS", "false").strip().lower() in {"1", "true", "yes"}:
    st.error("Survey/OCR drafts are isolated from production retrieval and cannot be enabled in the answer path.")
if using_legal_corpus and not include_survey_drafts:
    st.success("Đang dùng corpus pháp lý đã approved.")
else:
    st.warning("Chưa có chunk pháp lý approved; hệ thống đang dùng corpus DEMO.")
    st.error("Legal corpus/index bị chặn; nội dung DEMO không phải căn cứ pháp lý.")
    if corpus_gate_error:
        with st.expander("Chi tiết lỗi corpus/index"):
            st.code(corpus_gate_error)
st.subheader("Nhập liệu và kiểm duyệt corpus")
st.caption("Tài liệu mới chỉ trở thành evidence sau khi người dùng bấm Approve.")
if "upload_reviews" not in st.session_state:
    st.session_state.upload_reviews = []
if "upload_evaluation_running" not in st.session_state:
    st.session_state.upload_evaluation_running = False
if "review_feedback" in st.session_state:
    feedback_type, feedback_message = st.session_state.pop("review_feedback")
    getattr(st, feedback_type)(feedback_message)
approval_permission = can_approve()
if not approval_permission:
    st.info("Approve đang bị khóa: tài khoản/deployment này chưa được cấp quyền phê duyệt.")


def format_file_size(size: int) -> str:
    """Return a compact, readable size while keeping the original byte count."""
    if size < 1024:
        return f"{size} B"
    if size < 1024**2:
        return f"{size / 1024:.1f} KB"
    return f"{size / 1024**2:.1f} MB"


# This formatter is display-only. It returns slices of the original text, so
# the text sent to evaluation and persisted records remains untouched.
UPLOAD_STRUCTURE_RE = re.compile(
    r"(?<!\S)(?=(?:Điều|Khoản)\s+\d+\s*[.:)]|Điểm\s+[A-Za-zĐđ]\s*[.)])",
    re.IGNORECASE,
)


def upload_display_blocks(text: str) -> list[str]:
    """Split structured text for display without rewriting its contents."""
    if not UPLOAD_STRUCTURE_RE.search(text):
        return [text]
    return [block for block in UPLOAD_STRUCTURE_RE.split(text) if block]


def render_upload_text(text: str) -> None:
    """Render upload text with readable spacing while preserving every character."""
    for block in upload_display_blocks(text):
        st.markdown(
            f'<div class="upload-text-block"><pre>{escape(block)}</pre></div>',
            unsafe_allow_html=True,
        )


def render_chunk_metadata(record: dict) -> None:
    """Render backend-provided metadata without deriving missing values."""
    metadata_fields = (
        ("document_id", "document_id"),
        ("chunk_id", "chunk_id"),
        ("document_version", "document_version"),
        ("source_type", "source_type"),
        ("approval_status", "approval_status"),
    )
    upload_time = next(
        (record[key] for key in ("uploaded_at", "upload_time") if record.get(key) is not None),
        None,
    )
    fields = [(label, record.get(key)) for label, key in metadata_fields]
    fields.append(("thời điểm upload", upload_time))

    columns = st.columns(2)
    for index, (label, value) in enumerate(fields):
        if value is None or value == "":
            display_value = "Chưa có dữ liệu"
            full_value = display_value
        else:
            full_value = str(value)
            display_value = full_value if len(full_value) <= 120 else full_value[:117] + "..."
        with columns[index % 2]:
            st.markdown(
                f'<div class="chunk-metadata-item" title="{escape(full_value)}">'
                f'<span class="chunk-metadata-label">{escape(label)}</span>'
                f'<span class="chunk-metadata-value">{escape(display_value)}</span>'
                "</div>",
                unsafe_allow_html=True,
            )


REVIEW_STATUS_LABELS = {
    "pending": "Pending",
    "approved": "Approved",
    "rejected": "Rejected",
    "needs_review": "Needs review",
}


def render_review_status_badge(record: dict) -> None:
    """Render the persisted review status without inventing a fallback status."""
    status = record.get("approval_status")
    label = REVIEW_STATUS_LABELS.get(status, "Chưa có trạng thái") if isinstance(status, str) else "Chưa có trạng thái"
    css_status = status if isinstance(status, str) and status in REVIEW_STATUS_LABELS else "unknown"
    st.markdown(
        f'<span class="review-status-badge review-status-{css_status}">{escape(label)}</span>',
        unsafe_allow_html=True,
    )


def render_chunk_view(record: dict) -> None:
    """Render one chunk with a local preview/full-content toggle."""
    raw_text = record["raw_text"]
    state_key = f"upload_chunk_expanded_{record['chunk_id']}"
    if state_key not in st.session_state:
        st.session_state[state_key] = False

    is_expanded = st.session_state[state_key]
    render_chunk_metadata(record)
    if st.button(
        "Thu gọn" if is_expanded else "Xem toàn bộ",
        key=f"toggle_{record['chunk_id']}",
        use_container_width=False,
    ):
        st.session_state[state_key] = not is_expanded
        st.rerun()

    if is_expanded:
        render_upload_text(raw_text)
    else:
        preview_limit = 1200
        preview_text = raw_text[:preview_limit]
        if len(raw_text) > preview_limit:
            preview_text += "…"
        render_upload_text(preview_text)


if "upload_widget_version" not in st.session_state:
    st.session_state.upload_widget_version = 0
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

st.markdown(
    """
    <style>
    .upload-file-name {
        overflow-wrap: anywhere;
        word-break: break-word;
        line-height: 1.35;
    }
    .upload-file-size {
        color: #667085;
        font-size: 0.85rem;
    }
    .upload-text-block {
        margin: 0 0 0.9rem;
        padding: 0.75rem 0.9rem;
        border-left: 3px solid #d0d5dd;
        border-radius: 0.25rem;
        background: rgba(248, 250, 252, 0.7);
    }
    .upload-text-block pre {
        margin: 0;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
        font-family: inherit;
        line-height: 1.55;
    }
    .chunk-metadata-item {
        min-width: 0;
        margin: 0 0 0.45rem;
        padding: 0.45rem 0.6rem;
        border: 1px solid #eaecf0;
        border-radius: 0.35rem;
        overflow: hidden;
    }
    .chunk-metadata-label,
    .chunk-metadata-value {
        display: block;
        overflow-wrap: anywhere;
        word-break: break-word;
    }
    .chunk-metadata-label {
        color: #667085;
        font-size: 0.75rem;
        text-transform: none;
    }
    .chunk-metadata-value {
        color: #101828;
        font-size: 0.85rem;
    }
    .review-status-badge {
        display: inline-block;
        margin: 0 0 0.55rem;
        padding: 0.2rem 0.55rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .review-status-pending { background: #fff4cc; color: #8a5a00; }
    .review-status-approved { background: #dcfae6; color: #067647; }
    .review-status-rejected { background: #fee4e2; color: #b42318; }
    .review-status-needs_review { background: #e0eaff; color: #175cd3; }
    .review-status-unknown { background: #f2f4f7; color: #475467; }
    .review-result-status {
        display: inline-block;
        margin: 0.25rem 0 0.75rem;
        padding: 0.45rem 0.8rem;
        border-radius: 999px;
        background: #e0eaff;
        color: #175cd3;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
uploaded_batch = st.file_uploader(
    "Thêm file TXT UTF-8 (có thể chọn nhiều file)",
    type=["txt"],
    accept_multiple_files=True,
    key=f"txt_upload_{st.session_state.upload_widget_version}",
)

# Keep a local list so a file can be removed independently of the browser's
# file-input widget, which otherwise keeps returning the selected files.
for uploaded in uploaded_batch:
    file_bytes = uploaded.getvalue()
    file_id = hashlib.sha256(file_bytes).hexdigest()
    if not any(item["id"] == file_id for item in st.session_state.uploaded_files):
        st.session_state.uploaded_files.append(
            {"id": file_id, "name": uploaded.name, "size": len(file_bytes), "data": file_bytes}
        )

if st.session_state.uploaded_files:
    st.caption(f"Đã thêm {len(st.session_state.uploaded_files)} file")
    for file_index, file_info in enumerate(st.session_state.uploaded_files):
        with st.container(border=True):
            file_col, size_col, remove_col = st.columns([6, 2, 1], vertical_alignment="center")
            with file_col:
                safe_name = escape(file_info["name"])
                st.markdown(
                    f'<div class="upload-file-name" title="{safe_name}">📄 {safe_name}</div>',
                    unsafe_allow_html=True,
                )
            with size_col:
                st.markdown(
                    f'<div class="upload-file-size">{format_file_size(file_info["size"])}</div>',
                    unsafe_allow_html=True,
                )
            with remove_col:
                if st.button("Xóa", key=f"remove_upload_{file_info['id']}", use_container_width=True):
                    st.session_state.uploaded_files.pop(file_index)
                    st.session_state.upload_reviews = []
                    st.session_state.upload_widget_version += 1
                    st.rerun()

primary_upload = st.session_state.uploaded_files[0] if st.session_state.uploaded_files else None
upload_text = ""
if primary_upload is not None:
    try:
        upload_text = primary_upload["data"].decode("utf-8")
    except UnicodeDecodeError:
        st.error(f'File "{primary_upload["name"]}" phải là UTF-8.')

if upload_text and st.button(
    "Đánh giá tài liệu bằng LLM",
    key="pre_evaluate_upload",
    disabled=st.session_state.upload_evaluation_running,
):
    st.session_state.upload_evaluation_running = True
    st.session_state.upload_reviews = []
    trace_id, request_id = new_trace_context()
    log_stage(
        "frontend_action",
        trace_id=trace_id,
        request_id=request_id,
        action="pre_evaluate_upload",
        file_chars=len(upload_text),
    )
    document_id = Path(primary_upload["name"]).stem.replace(" ", "_") if primary_upload else "uploaded_document"
    evaluated_records = []
    new_records_to_persist = []
    evaluation_status = None
    try:
        with st.status("Đang phân tích tài liệu bằng LLM...", expanded=True) as evaluation_status:
            chunks_to_evaluate = article_units_for_analysis(upload_text)
            if not chunks_to_evaluate:
                raise ValueError("Tài liệu không có nội dung để phân tích.")
            evaluation_status.write(f"Đang xử lý {len(chunks_to_evaluate)} chunk...")
            for number, text in enumerate(chunks_to_evaluate, 1):
                evaluation, provider, errors = evaluate_chunk(
                    text,
                    trace_id=trace_id,
                    request_id=request_id,
                )
                if errors and provider != "mock":
                    details = " | ".join(str(error) for error in errors)
                    raise RuntimeError(f"Chunk {number}: API/LLM không hoàn tất: {details}")
                if not isinstance(evaluation, dict) or not evaluation:
                    raise ValueError(f"Chunk {number}: phản hồi LLM không hợp lệ hoặc rỗng.")
                record = make_candidate_record(text, evaluation, document_id, number)
                persisted_record = load_review_record(record["chunk_id"])
                if persisted_record is None:
                    new_records_to_persist.append(record)
                else:
                    persisted_status = persisted_record.get("approval_status")
                    if persisted_status not in REVIEW_STATUS_LABELS:
                        persisted_status = persisted_record.get("review_state")
                    if persisted_status in REVIEW_STATUS_LABELS:
                        record["approval_status"] = persisted_status
                        record["review_state"] = persisted_status
                record["pre_evaluation_provider"] = provider
                # Keep the conservative fallback result when Gemini is
                # temporarily unavailable; the chunk remains human-reviewable.
                record["pre_evaluation_errors"] = list(errors)
                if errors and provider == "mock":
                    record["approval_status"] = "needs_review"
                    record["review_state"] = "needs_review"
                evaluated_records.append(record)
            for record in new_records_to_persist:
                status = record.get("approval_status", "pending")
                evaluated_records[evaluated_records.index(record)] = save_review_record(record, status)
            st.session_state.upload_reviews = evaluated_records
            evaluation_status.update(label="Phân tích hoàn tất", state="complete")
    except Exception as exc:
        if evaluation_status is not None:
            evaluation_status.update(label="Phân tích thất bại", state="error")
        st.session_state.upload_reviews = []
        st.error(f"Đánh giá tài liệu thất bại ({type(exc).__name__}). File vẫn được giữ lại để thử lại: {exc}")
    finally:
        st.session_state.upload_evaluation_running = False

    for index, record in enumerate(st.session_state.upload_reviews):
        evaluation = record.get("pre_evaluation", {})
        status_label = REVIEW_STATUS_LABELS.get(record.get("approval_status"), "Chưa có trạng thái")
        with st.expander(
            f"{record['chunk_id']} · {evaluation.get('classification', 'unknown')} · {status_label}", expanded=True
        ):
            render_review_status_badge(record)
            render_chunk_view(record)
            st.json(evaluation)
            if record.get("pre_evaluation_errors"):
                st.warning(
                    "Chưa thể kết luận đúng/sai vì Gemini không khả dụng. "
                    "Chunk này chỉ được giữ lại để thử lại hoặc human review."
                )
                with st.expander("Chi tiết lỗi Gemini", expanded=False):
                    st.code("\n".join(record["pre_evaluation_errors"]), language="text")
            action_key = f"review_action_in_progress_{record['chunk_id']}"
            action_in_progress = st.session_state.get(action_key, False)
            rejection_reason = st.text_area(
                "Lý do Reject (bắt buộc khi Reject)",
                key=f"rejection_reason_{record['chunk_id']}",
                disabled=action_in_progress,
                height=80,
            )
            confirm_approve = st.checkbox(
                "Tôi xác nhận tài liệu này đã được kiểm duyệt và có thể phê duyệt.",
                key=f"confirm_approve_{record['chunk_id']}",
                disabled=action_in_progress or not approval_permission,
            )
            reject, request_review, candidate, approve = st.columns(4)
            buttons_disabled = action_in_progress
            if reject.button("Reject", key=f"reject_{record['chunk_id']}", disabled=buttons_disabled):
                if not rejection_reason.strip():
                    st.error("Vui lòng nhập lý do Reject.")
                else:
                    st.session_state[action_key] = True
                    try:
                        updated = save_review_record(record, "rejected", rejection_reason)
                        st.session_state.upload_reviews[index] = updated
                        st.session_state.upload_reviews.pop(index)
                        st.session_state["review_feedback"] = ("success", "Đã Reject và lưu lý do vào backend.")
                        st.rerun()
                    except Exception as exc:
                        st.session_state[action_key] = False
                        st.error(f"Reject thất bại: {type(exc).__name__}: {exc}")
            if request_review.button(
                "Request Review", key=f"request_review_{record['chunk_id']}", disabled=buttons_disabled
            ):
                st.session_state[action_key] = True
                try:
                    updated = save_review_record(record, "needs_review")
                    st.session_state.upload_reviews[index] = updated
                    st.session_state["review_feedback"] = ("success", "Đã chuyển tài liệu sang needs_review.")
                    st.rerun()
                except Exception as exc:
                    st.session_state[action_key] = False
                    st.error(f"Request Review thất bại: {type(exc).__name__}: {exc}")
            if candidate.button("Pending", key=f"candidate_{record['chunk_id']}", disabled=buttons_disabled):
                st.session_state[action_key] = True
                try:
                    updated = save_review_record(record, "pending")
                    st.session_state.upload_reviews[index] = updated
                    st.session_state["review_feedback"] = ("success", "Đã lưu trạng thái pending vào backend.")
                    st.rerun()
                except Exception as exc:
                    st.session_state[action_key] = False
                    st.error(f"Lưu pending thất bại: {type(exc).__name__}: {exc}")
            if approve.button(
                "Approve",
                key=f"approve_{record['chunk_id']}",
                disabled=buttons_disabled or not approval_permission or not confirm_approve,
            ):
                st.session_state[action_key] = True
                try:
                    approved_record = append_approved_record(record)
                    cleanup_error = None
                    try:
                        remove_pending_record(record["chunk_id"])
                    except Exception as exc:
                        cleanup_error = f" Không thể dọn bản ghi pending: {type(exc).__name__}: {exc}"
                    st.session_state.upload_reviews.pop(index)
                    try:
                        validation_log, rebuild_log = validate_and_rebuild()
                        feedback = "Đã Approve, validate và rebuild BM25/Dense index." + (cleanup_error or "")
                    except Exception as exc:
                        feedback = (
                            f"Đã Approve; backend đã cập nhật nhưng rebuild thất bại: {type(exc).__name__}: {exc}."
                            + (cleanup_error or "")
                        )
                    st.session_state["review_feedback"] = ("success", feedback)
                    st.rerun()
                except Exception as exc:
                    st.session_state[action_key] = False
                    st.error(f"Approve thất bại: {type(exc).__name__}: {exc}")

REVIEW_PROPOSITION_RE = re.compile(r"(?<!\S)(?=Điều\s+\d+\s*[.:)])", re.IGNORECASE)


def split_review_propositions(text: str) -> list[str]:
    """Split display-only propositions without changing the original text."""
    return article_units_for_analysis(text)


LLM_H2_RE = re.compile(r"^## ", flags=re.MULTILINE)


def validate_llm_report(assessment: object) -> tuple[bool, dict[str, object]]:
    """Accept only a non-empty LLM report with exactly five H2 headings."""
    if not isinstance(assessment, str) or not assessment.strip():
        return False, {
            "status": "invalid_report",
            "errors": ["assessment does not contain the required five Markdown sections"],
        }
    if len(LLM_H2_RE.findall(assessment)) != 5:
        return False, {
            "status": "invalid_report",
            "errors": ["assessment does not contain the required five Markdown sections"],
        }
    return True, {}


def report_section(markdown: str, section_number: int) -> str:
    if not isinstance(markdown, str):
        return ""
    matches = list(re.finditer(r"^##\s+\d+\.", markdown, flags=re.MULTILINE))
    for index, match in enumerate(matches):
        if match.group(0).startswith(f"## {section_number}."):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
            return markdown[match.end() : end].strip()
    return ""


def review_status_label(review: dict, evidence: list[dict]) -> str:
    if not evidence or review.get("status") == "insufficient_evidence":
        return "Không có bằng chứng phù hợp"
    if review.get("analysis_status") != "success":
        if review.get("analysis_status") == "not_run":
            return "Đã truy xuất, chưa phân tích bằng LLM"
        if review.get("analysis_status") == "partial":
            return "Đã truy xuất, phân tích LLM chưa hoàn tất"
        return "Đã truy xuất, phân tích LLM thất bại"
    analysis = review.get("llm_analysis") or review
    conclusion = report_section(analysis.get("assessment", ""), 1)
    first_line = next((line.strip(" *") for line in conclusion.splitlines() if line.strip()), "")
    return first_line or str(review.get("status") or "Chưa có trạng thái")


def render_review_result(
    review: dict,
    selected_text: str,
    evidence: list[dict],
    method: str,
    latency_ms: float,
    *,
    trace_id: str = "unknown",
    request_id: str = "unknown",
) -> None:
    """Render the persisted review result; expanders never mutate the result."""
    render_started = perf_counter()
    log_stage(
        "frontend_render",
        trace_id=trace_id,
        request_id=request_id,
        status=review.get("status"),
        evidence_count=len(evidence),
        proposition_count=len(review.get("propositions") or []),
        proposition_comment_count=sum(
            bool(item.get("comment")) for item in (review.get("propositions") or []) if isinstance(item, dict)
        ),
    )
    status = review_status_label(review, evidence)
    st.subheader("Kết quả đánh giá tài liệu")
    st.markdown(
        f'<div class="review-result-status" title="{escape(status)}">{escape(status)}</div>',
        unsafe_allow_html=True,
    )
    provider = review.get("provider")
    model = review.get("model")
    provider_text = f" · {provider}/{model}" if provider or model else ""
    st.caption(f"{method} · {latency_ms:.1f} ms · {len(evidence)} chunks{provider_text}")

    analysis = review.get("llm_analysis") if review.get("analysis_status") == "success" else None
    if analysis is None:
        if review.get("analysis_status") in {"failed", "partial"}:
            st.error("Đã truy xuất evidence nhưng LLM chưa tạo được đánh giá hợp lệ.")
            raw_error = review.get("error")
            error_info: dict = raw_error if isinstance(raw_error, dict) else {}
            error_code = error_info.get("error_code")
            retry_after = error_info.get("retry_after_seconds")
            error_provider = error_info.get("provider") or review.get("provider") or "LLM"
            code_messages = {
                "KAGGLE_PROVIDER_ERROR": "Kaggle khong the hoan tat inference. Hay kiem tra model/auth hoac thu lai.",
                "KAGGLE_SCHEMA_INVALID": "Kaggle tra ve JSON khong dung schema phan tich.",
                "GROQ_PROVIDER_ERROR": "Groq khong the hoan tat inference. Hay kiem tra API key/model hoac thu lai.",
                "QUOTA_EXHAUSTED": "Gemini đã hết quota theo ngày của project/model. Retrieval vẫn hoạt động; hãy thử lại sau khi quota được cấp lại.",
                "RATE_LIMITED": "Gemini đang giới hạn tần suất tạm thời. Hãy thử lại sau ít giây.",
                "TIMEOUT": "Gemini phản hồi quá thời gian cho phép. Hãy thử lại với tài liệu/evidence ngắn hơn.",
                "TRANSIENT_PROVIDER_ERROR": "Gemini đang tạm thời không khả dụng. Hãy thử lại sau.",
                "PROVIDER_ERROR": "Gemini trả về lỗi nhà cung cấp. Hãy kiểm tra cấu hình model/API và thử lại.",
            }
            user_message = (code_messages.get(error_code) if isinstance(error_code, str) else None) or error_info.get(
                "user_message"
            )
            if user_message:
                suffix = f" Thời gian dự kiến: {retry_after} giây." if retry_after else ""
                st.caption(f"[{error_provider}] {user_message}{suffix}")
            if error_info:
                with st.expander("Chi tiết lỗi kỹ thuật", expanded=False):
                    st.json(
                        {
                            "error_code": error_info.get("error_code"),
                            "provider": error_info.get("provider"),
                            "model": error_info.get("model"),
                            "message": error_info.get("user_message"),
                        }
                    )
            elif review.get("missing_context"):
                st.caption("Gemini không thể hoàn tất yêu cầu. Bạn có thể thử lại.")
        else:
            st.info("Đã truy xuất, chưa phân tích bằng LLM")
        with st.expander("Evidence đã truy xuất", expanded=True):
            if not evidence:
                st.info("Không có bằng chứng phù hợp")
            for item in evidence:
                st.markdown(f"**Evidence ID:** `{item.get('chunk_id', 'Không rõ chunk')}`")
                st.text(item.get("text", ""))
        log_stage(
            "frontend_render_complete",
            trace_id=trace_id,
            request_id=request_id,
            latency_ms=round((perf_counter() - render_started) * 1000, 2),
            status=review.get("status"),
        )
        return

    propositions = analysis.get("propositions")
    if not isinstance(propositions, list) or not propositions:
        # A legacy response without structured propositions is rendered as one
        # explicit claim. Never split details and zip them by array index.
        claim_id = "claim_" + hashlib.sha256(selected_text.strip().encode("utf-8")).hexdigest()[:16]
        propositions = [
            {
                "claim_id": claim_id,
                "title": "Toàn bộ mệnh đề đang đánh giá",
                "claim": selected_text,
                "text": selected_text,
                "status": status,
                "comment": report_section(analysis.get("assessment", ""), 2),
                "evidence_ids": [],
            }
        ]

    citation_by_id = {
        citation.get("chunk_id"): citation
        for citation in analysis.get("citations", [])
        if isinstance(citation, dict) and citation.get("chunk_id")
    }
    claim_evidence_map, mapping_errors = map_claims_to_evidence(propositions, evidence)
    if mapping_errors:
        log_stage(
            "frontend_claim_evidence_mapping_error",
            trace_id=trace_id,
            request_id=request_id,
            error_count=len(mapping_errors),
            errors=mapping_errors,
        )
    for index, proposition in enumerate(propositions, 1):
        claim_id = proposition.get("claim_id")
        proposition_text = (
            proposition.get("text") or proposition.get("content") or proposition.get("claim") or selected_text
        )
        proposition_status = proposition.get("status") or proposition.get("compliance_status") or status
        article_match = re.search(r"\bĐiều\s+(\d+)\b", proposition_text, flags=re.IGNORECASE)
        article_label = f"Điều {article_match.group(1)}" if article_match else f"Mệnh đề {index}"
        summary = " ".join(proposition_text.split())
        if len(summary) > 180:
            summary = summary[:177].rsplit(" ", 1)[0] + "…"
        comment = (
            proposition.get("detailed_analysis")
            or proposition.get("comment")
            or proposition.get("analysis")
            or proposition.get("reasoning")
            or proposition.get("explanation")
            or proposition.get("details")
        )
        related = claim_evidence_map.get(str(claim_id), []) if claim_id else []
        with st.container(border=True):
            header, state = st.columns([7, 2], vertical_alignment="center")
            with header:
                st.markdown(f"### {article_label}")
                st.caption(summary)
            with state:
                st.markdown(
                    f'<span class="review-status-badge review-status-unknown">{escape(str(proposition_status))}</span>',
                    unsafe_allow_html=True,
                )
            with st.expander("Xem chi tiết", expanded=False):
                if proposition_text:
                    st.markdown("**Nguyên văn**")
                    st.text(proposition_text)
                if isinstance(comment, str) and comment.strip():
                    st.markdown("**Phân tích chi tiết**")
                    st.markdown(comment, unsafe_allow_html=False)
                if related:
                    with st.expander("Căn cứ pháp luật", expanded=False):
                        for item in related:
                            evidence_id = item.get("chunk_id") or "Không rõ chunk"
                            source = item.get("source") or {}
                            source_url = (
                                source.get("source_url")
                                or source.get("url")
                                or citation_by_id.get(evidence_id, {}).get("url")
                            )
                            st.markdown(f"**Evidence ID:** `{evidence_id}`")
                            if source_url:
                                st.caption(f"URL: {source_url}")
                            st.text(item.get("text", ""))
                risks = proposition.get("risks") or []
                recommendations = proposition.get("recommendations") or []
                if risks:
                    st.markdown("**Rủi ro**")
                    st.write(risks)
                if recommendations:
                    st.markdown("**Đề xuất**")
                    st.write(recommendations)

    if not evidence:
        st.info("Không có bằng chứng phù hợp")
    with st.expander("Toàn bộ phân tích và chi tiết kỹ thuật", expanded=False):
        if isinstance(analysis.get("assessment"), str) and analysis["assessment"]:
            st.markdown(analysis["assessment"], unsafe_allow_html=False)
        st.json({key: value for key, value in analysis.items() if key != "assessment"})
    log_stage(
        "frontend_render_complete",
        trace_id=trace_id,
        request_id=request_id,
        latency_ms=round((perf_counter() - render_started) * 1000, 2),
        status=review.get("status"),
    )


def render_adaptive_result(adaptive_res: dict) -> None:
    """Render all 7 required compliance sections for Adaptive FAST / BALANCED / DEEP runs."""
    st.subheader("Kết quả đánh giá tài liệu (Adaptive RAG)")
    label = adaptive_res.get("compliance_label", "Chưa xác định")
    route = adaptive_res.get("actual_route", "unknown")
    lat = adaptive_res.get("latency_ms", {})
    prov = adaptive_res.get("provider", "none")
    model = adaptive_res.get("model", "none")

    st.markdown(
        f'<div class="review-result-status" title="{escape(str(label))}">{escape(str(label))}</div>',
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Actual Route", str(route))
    c2.metric("Retrieval (ms)", f"{lat.get('retrieval', 0.0):.1f}")
    c3.metric("Generation (ms)", f"{lat.get('generation', 0.0):.1f}")
    c4.metric("E2E (ms)", f"{lat.get('e2e', 0.0):.1f}")
    st.caption(
        f"Provider/Model: {prov} / {model} · Sub-queries: {adaptive_res.get('decomposed_count', 1)} · "
        f"Citations: {len(adaptive_res.get('citations') or [])} · Hallucinated stripped: {len(adaptive_res.get('hallucinated_citations') or [])}"
    )
    st.markdown(f"**1. Kết luận tuân thủ:** {adaptive_res.get('summary_conclusion', '')}")

    for sub in adaptive_res.get("sub_results") or []:
        q_idx = sub.get("query_index", 1)
        sub_label = sub.get("compliance_label", "")
        sub_route = sub.get("actual_route", route)
        with st.container(border=True):
            st.markdown(f"### Yêu cầu {q_idx} — `{sub_label}` · Route: `{sub_route}`")
            st.text(sub.get("input_text", ""))
            st.markdown(f"**Kết luận:** {sub.get('summary_conclusion', '')}")
            if sub_label == "Out of scope":
                st.info(
                    f"Lý do từ chối sớm (Early Abstention): `{sub.get('scope_reason', '')}` — không truy xuất, không gọi LLM."
                )
                continue
            clauses = sub.get("clause_analyses") or []
            if clauses:
                st.markdown("**2. Phân tích chi tiết từng điều khoản:**")
                for cl in clauses:
                    st.markdown(
                        f"- **{cl.get('clause_ref', '')} (`{cl.get('status', '')}`):** {cl.get('analysis', '')}"
                    )
            cits = sub.get("citations") or []
            if cits:
                st.markdown("**3. Căn cứ pháp lý chính xác:**")
                for cit in cits:
                    url_part = f" · [Nguồn]({cit['source_url']})" if cit.get("source_url") else ""
                    st.markdown(
                        f"- `{cit.get('evidence_id', '')}` — **{cit.get('document', '')}**, {cit.get('article', '')} {cit.get('clause', '')}{url_part}\n  > {cit.get('quote', '')}"
                    )
            if sub.get("risks"):
                st.markdown("**4. Rủi ro và hậu quả pháp lý:**")
                for rk in sub["risks"]:
                    st.markdown(f"- {rk}")
            if sub.get("missing_or_ungrounded_points"):
                st.markdown("**5. Điểm không có cơ sở pháp lý / thiếu chứng cứ:**")
                for mp in sub["missing_or_ungrounded_points"]:
                    st.markdown(f"- {mp}")
            if sub.get("recommendations"):
                st.markdown("**6. Hành động đề xuất:**")
                for rec in sub["recommendations"]:
                    st.markdown(f"- {rec}")
            with st.expander(
                f"7. Retrieval Evidence & Scores ({len(sub.get('evidence') or [])} chunks)", expanded=False
            ):
                for ev in sub.get("evidence") or []:
                    st.markdown(f"**`{ev.get('chunk_id')}`** · `{ev.get('locator')}` · score=`{ev.get('score')}`")
                    st.text(ev.get("text", "")[:600])


default_text = "Thời gian thử việc cần được xác định theo loại công việc và thỏa thuận."
selected_text = st.text_area("Đoạn chính sách đã chọn", upload_text if primary_upload else default_text, height=160)

st.session_state.setdefault("llm_request_running", False)
if st.button(
    "Đang phân tích..." if st.session_state.get("llm_request_running") else "Truy xuất và rà soát",
    type="primary",
    disabled=st.session_state.get("llm_request_running", False),
):
    st.session_state.llm_request_running = True
    st.session_state.pop("review_result", None)
    trace_id, request_id = new_trace_context()
    log_stage(
        "frontend_action",
        trace_id=trace_id,
        request_id=request_id,
        action="retrieve_and_review",
        selected_chars=len(selected_text),
        method=method,
    )
    try:
        known_facts = json.loads(known_facts_raw or "{}")
    except json.JSONDecodeError:
        st.error("Known facts phải là JSON hợp lệ.")
        st.stop()
    if not selected_text.strip():
        st.error("Hãy nhập một đoạn chính sách.")
        st.stop()
    if method == "adaptive" and (using_legal_corpus or use_research_corpus):
        eng = adaptive_research_engine()
        router = MultiProviderLLMRouter(
            groq_model=os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"),
            timeout_seconds=30.0,
        )
        with st.status(
            "Đang chạy Adaptive RAG (Scope Gate -> Decomposition -> Retrieval -> LLM)...", expanded=False
        ) as adaptive_status:
            adaptive_out = eng.evaluate_document(
                selected_text,
                llm_router=router,
                top_k=top_k,
                retrieval_mode="adaptive",
            )
            router.close()
            adaptive_status.update(
                label=f"Hoàn tất ({adaptive_out['actual_route']} -> {adaptive_out['compliance_label']})",
                state="complete",
            )
        st.session_state.adaptive_result = adaptive_out
        st.session_state.llm_request_running = False
    else:
        st.session_state.pop("adaptive_result", None)
        if not is_legal_scope_query(selected_text) and using_legal_corpus:
            result = RetrievalResult(method, [], 0.0)
        else:
            if using_legal_corpus and len(selected_text) > 400:
                blocks = [
                    block.strip()
                    for block in re.split(r"(?=Điều\s+\d+\b)", selected_text, flags=re.IGNORECASE)
                    if block.strip()
                ]
                blocks = list(dict.fromkeys(blocks))
                blocks = blocks[:12] or [selected_text]
                merged = {}
                total_latency = 0.0
                for block in blocks:
                    part = getattr(retriever, method)(block, top_k)
                    total_latency += part.latency_ms
                    for item in filter_results_for_query(block, part.results):
                        previous = merged.get(item["chunk_id"])
                        if previous is None or item["score"] > previous["score"]:
                            merged[item["chunk_id"]] = item
                result = RetrievalResult(method, list(merged.values()), total_latency)
            else:
                result = getattr(retriever, method)(selected_text, top_k)
                if using_legal_corpus:
                    result.results = filter_results_for_query(selected_text, result.results)
        evidence = expand_context(result.results, chunks, include_parent)
        log_stage(
            "retrieval_evidence_bundle",
            trace_id=trace_id,
            request_id=request_id,
            method=method,
            retrieved_count=len(result.results),
            evidence_count=len(evidence),
            retrieval_latency_ms=round(result.latency_ms, 2),
            evidence_ids=[item.get("chunk_id") for item in evidence],
        )
        review_document_id = Path(primary_upload["name"]).stem if primary_upload else "ad_hoc_query"
        idempotency_key = hashlib.sha256(
            json.dumps(
                {
                    "document_id": review_document_id,
                    "selected_text": selected_text,
                    "evidence_ids": sorted(item.get("chunk_id", "") for item in evidence),
                    "model": os.getenv("GEMINI_MODEL", "gemini-flash-latest"),
                },
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        if enable_generation:
            with st.status("Đang sinh nhận xét bằng LLM...", expanded=False) as generation_status:
                review = generate_review(
                    selected_text,
                    known_facts,
                    evidence,
                    document_id=review_document_id,
                    trace_id=trace_id,
                    request_id=request_id,
                    idempotency_key=idempotency_key,
                )
                generation_status.update(
                    label="Đã nhận phản hồi LLM"
                    if review.get("analysis_status") == "success"
                    else "LLM không hoàn tất",
                    state="complete" if review.get("analysis_status") == "success" else "error",
                )
        else:
            review = retrieval_only_review(evidence)
        log_stage(
            "api_response",
            trace_id=trace_id,
            request_id=request_id,
            status=review.get("status"),
            error_code=(review.get("error") or {}).get("error_code") if isinstance(review.get("error"), dict) else None,
            has_assessment=isinstance(review.get("assessment"), str) and bool(review.get("assessment")),
            proposition_count=len(review.get("propositions") or []),
            citation_count=len(review.get("citations") or []),
        )
        if enable_generation and review.get("analysis_status") == "success" and review.get("provider") != "kaggle":
            review["assessment"] = normalize_report_markdown(review.get("assessment", ""))
            report_errors = validate_report(
                review["assessment"],
                evidence,
                proposition_results=review.get("propositions"),
                mode="production",
            )
            if report_errors:
                review["analysis_status"] = "failed"
                review["llm_analysis"] = None
                review["missing_context"] = report_errors
        st.session_state.review_result = {
            "review": review,
            "selected_text": selected_text,
            "evidence": evidence,
            "raw_top_k": list(result.results),
            "method": method,
            "latency_ms": result.latency_ms,
            "trace_id": trace_id,
            "request_id": request_id,
        }
        st.session_state.llm_request_running = False

if "adaptive_result" in st.session_state:
    render_adaptive_result(st.session_state.adaptive_result)
elif "review_result" in st.session_state:
    saved_review = st.session_state.review_result
    render_review_result(
        saved_review["review"],
        saved_review["selected_text"],
        saved_review["evidence"],
        saved_review["method"],
        saved_review["latency_ms"],
        trace_id=saved_review.get("trace_id", "unknown"),
        request_id=saved_review.get("request_id", "unknown"),
    )
