"""
Retrieval-augmented QA: given a question, retrieve the most relevant chunks
from the document's FAISS index and ask the LLM to answer using only that
context, returning the answer together with the source chunks it relied on
(so the user gets a direct answer with its source, not just prose to skim).
"""
from typing import List, TypedDict

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from app.config import CHAT_MODEL
from app.ingestion import load_index

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a precise assistant answering questions about a PDF document. "
            "Answer using ONLY the provided context. If the answer is not contained "
            "in the context, say you don't know rather than guessing. Be concise.",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


class RAGResult(TypedDict):
    answer: str
    sources: List[dict]


def _format_docs(docs: List[Document]) -> str:
    return "\n\n".join(f"[chunk {i}] {d.page_content}" for i, d in enumerate(docs))


def _source_payload(docs: List[Document]) -> List[dict]:
    return [
        {"page": d.metadata.get("page", "unknown"), "snippet": d.page_content[:300]}
        for d in docs
    ]


def answer_question(doc_id: str, question: str, k: int = 4) -> RAGResult:
    """Answer `question` using the top-k most relevant chunks of `doc_id`."""
    vectorstore = load_index(doc_id)
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    docs = retriever.invoke(question)

    llm = ChatOpenAI(model=CHAT_MODEL, temperature=0)
    chain = QA_PROMPT | llm | StrOutputParser()
    answer = chain.invoke({"context": _format_docs(docs), "question": question})

    return {"answer": answer, "sources": _source_payload(docs)}
