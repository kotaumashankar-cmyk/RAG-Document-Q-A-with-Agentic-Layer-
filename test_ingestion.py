"""
Unit tests that don't require an OpenAI API key or network access — they
cover the content-hashing logic used to key each document's FAISS index.
Full ingestion / RAG / agent behavior needs a real OPENAI_API_KEY and is
best exercised manually or in an integration test with a mocked LLM.
"""
from pathlib import Path

from app.ingestion import doc_id_for_file


def test_doc_id_is_stable_for_same_content(tmp_path: Path):
    f = tmp_path / "a.pdf"
    f.write_bytes(b"%PDF-1.4 fake content for hashing")

    assert doc_id_for_file(str(f)) == doc_id_for_file(str(f))
    assert len(doc_id_for_file(str(f))) == 16


def test_doc_id_differs_for_different_content(tmp_path: Path):
    f1 = tmp_path / "a.pdf"
    f2 = tmp_path / "b.pdf"
    f1.write_bytes(b"content one")
    f2.write_bytes(b"content two")

    assert doc_id_for_file(str(f1)) != doc_id_for_file(str(f2))
