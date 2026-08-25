"""
PDF ingestion: load a PDF, split it into overlapping chunks, embed those
chunks, and persist a FAISS vector index for the document so it can be
queried repeatedly without re-embedding.

Indexes are keyed by a content hash of the PDF (`doc_id`), so re-uploading
the same file reuses its existing index instead of rebuilding it.
"""
import hashlib
from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, STORAGE_DIR


def doc_id_for_file(file_path: str) -> str:
    """Stable id for a PDF based on its contents."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()[:16]


def index_path(doc_id: str) -> Path:
    return STORAGE_DIR / doc_id


def load_and_split(file_path: str) -> List[Document]:
    """Load a PDF and split it into overlapping, embedding-sized chunks."""
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(pages)


def build_index(file_path: str, doc_id: Optional[str] = None) -> str:
    """Build (or reuse) a FAISS index for the given PDF. Returns the doc_id."""
    doc_id = doc_id or doc_id_for_file(file_path)
    target = index_path(doc_id)

    if target.exists():
        return doc_id

    chunks = load_and_split(file_path)
    if not chunks:
        raise ValueError("No extractable text found in this PDF.")

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    target.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(target))
    return doc_id


def load_index(doc_id: str) -> FAISS:
    target = index_path(doc_id)
    if not target.exists():
        raise FileNotFoundError(
            f"No index found for doc_id={doc_id!r}. Upload the PDF first."
        )
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    # Safe here: we only ever load indexes this same app wrote to STORAGE_DIR.
    return FAISS.load_local(str(target), embeddings, allow_dangerous_deserialization=True)
