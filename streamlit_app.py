"""
Streamlit front-end for non-technical users: upload a PDF, ask questions in
plain English, get a direct answer with its source — no scrolling, no
guessing. An optional agent mode lets the assistant also reach for a web
search or a calculator on follow-ups that go beyond the document.

Run with:
    streamlit run streamlit_app.py
"""
import tempfile
from pathlib import Path

import streamlit as st

from app.agent import run_agent
from app.ingestion import build_index
from app.rag import answer_question

st.set_page_config(page_title="PDF Q&A", page_icon="📄", layout="centered")
st.title("📄 PDF Q&A")
st.caption("Upload a PDF, ask a question in plain English, get a direct answer with its source.")

if "doc_id" not in st.session_state:
    st.session_state.doc_id = None
if "filename" not in st.session_state:
    st.session_state.filename = None
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Document")
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded is not None and uploaded.name != st.session_state.filename:
        with st.spinner("Reading and indexing the PDF..."):
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = tmp.name
            try:
                st.session_state.doc_id = build_index(tmp_path)
                st.session_state.filename = uploaded.name
                st.session_state.history = []
            except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
                st.error(f"Could not index this PDF: {exc}")
            finally:
                Path(tmp_path).unlink(missing_ok=True)

    if st.session_state.doc_id:
        st.success(f"Indexed: {st.session_state.filename}")

    agent_mode = st.toggle(
        "Agent mode (allow web search / calculator)",
        value=False,
        help=(
            "Lets the assistant reach for a web search or do a calculation "
            "for follow-ups that go beyond the document."
        ),
    )

if not st.session_state.doc_id:
    st.info("Upload a PDF from the sidebar to get started.")
    st.stop()

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])

question = st.chat_input("Ask a question about this document...")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                if agent_mode:
                    answer = run_agent(st.session_state.doc_id, question)
                else:
                    result = answer_question(st.session_state.doc_id, question)
                    answer = result["answer"]
                    if result["sources"]:
                        cites = "\n".join(
                            f"- p.{s['page']}: “{s['snippet'].strip()}...”"
                            for s in result["sources"]
                        )
                        answer += f"\n\n**Sources:**\n{cites}"
            except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
                answer = f"Something went wrong: {exc}"
        st.markdown(answer)

    st.session_state.history.append({"role": "assistant", "content": answer})
