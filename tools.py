"""
Tools available to the agentic layer: PDF question answering (RAG), web
search, and a calculator — so the assistant can handle follow-up requests
that go beyond the document itself (a quick web lookup, a calculation)
without the user switching tools.
"""
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool

from app.rag import answer_question

_search = DuckDuckGoSearchRun()


def make_pdf_qa_tool(doc_id: str):
    """Build a pdf_qa tool bound to a specific document's index."""

    @tool("pdf_qa")
    def pdf_qa(question: str) -> str:
        """Answer a question using only the content of the uploaded PDF document."""
        result = answer_question(doc_id, question)
        sources = "; ".join(f"p.{s['page']}" for s in result["sources"])
        return f"{result['answer']}\n\n(Sources: {sources})"

    return pdf_qa


@tool("web_search")
def web_search(query: str) -> str:
    """Search the public web for current information not found in the PDF."""
    return _search.run(query)


@tool("calculator")
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression, e.g. '12 * (4 + 3) / 2'."""
    allowed = set("0123456789+-*/(). %")
    if not set(expression) <= allowed:
        return "Error: only basic arithmetic characters are allowed."
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))  # noqa: S307 - sandboxed
    except Exception as exc:  # noqa: BLE001 - surfaced back to the agent, not raised
        return f"Error evaluating expression: {exc}"


def build_tools(doc_id: str):
    return [make_pdf_qa_tool(doc_id), web_search, calculator]
