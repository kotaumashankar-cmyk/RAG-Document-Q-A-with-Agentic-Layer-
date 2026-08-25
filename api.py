"""
FastAPI service exposing the RAG + agent system as HTTP endpoints, so it can
plug into any existing workflow (a chatbot, an internal tool, another
service) rather than only being usable through the Streamlit UI.

Run with:
    uvicorn app.api:app --reload
"""
import shutil
import tempfile
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.agent import run_agent
from app.ingestion import build_index
from app.rag import answer_question

app = FastAPI(
    title="PDF RAG + Agent API",
    description="Upload a PDF, ask questions in plain English, get direct answers with sources.",
    version="1.0.0",
)


class AskRequest(BaseModel):
    doc_id: str
    question: str
    use_agent: bool = False


class AskResponse(BaseModel):
    answer: str
    sources: Optional[List[dict]] = None


class UploadResponse(BaseModel):
    doc_id: str
    filename: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """Upload a PDF and index it. Returns a doc_id to use with /ask."""
    if file.content_type != "application/pdf":
        raise HTTPException(400, "Only PDF files are supported.")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        doc_id = build_index(tmp_path)
    except Exception as exc:  # noqa: BLE001 - surfaced to the caller as a 500
        raise HTTPException(500, f"Failed to index PDF: {exc}") from exc
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return UploadResponse(doc_id=doc_id, filename=file.filename)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """
    Ask a question about a previously uploaded document (by doc_id).
    Set use_agent=true to allow the assistant to also reach for web search
    or a calculator for follow-ups that go beyond the document.
    """
    try:
        if req.use_agent:
            answer = run_agent(req.doc_id, req.question)
            return AskResponse(answer=answer, sources=None)
        result = answer_question(req.doc_id, req.question)
        return AskResponse(answer=result["answer"], sources=result["sources"])
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - surfaced to the caller as a 500
        raise HTTPException(500, str(exc)) from exc
