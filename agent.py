"""
Agentic layer on top of the RAG system. Instead of always running a fixed
retrieval -> answer pipeline, this builds a tool-calling agent that decides
per message whether to answer from the PDF, run a web search, do a
calculation, or some combination of those — e.g. "what's 15% of the figure
on page 3?" or "has that number changed since this report was published?".

Built on LangChain's `create_agent` (a prebuilt tool-calling loop over
LangGraph), which is the current (1.x) way to build a tool-using agent.
"""
from typing import List, Optional

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI

from app.config import CHAT_MODEL
from app.tools import build_tools

SYSTEM_PROMPT = (
    "You are a helpful research assistant for a specific PDF document. "
    "Use the pdf_qa tool for anything about the document's content. "
    "Use web_search only for information that would not be in the document "
    "(e.g. current events, prices, or facts to cross-check). "
    "Use calculator for any arithmetic. "
    "Always be clear about which tool's output an answer came from."
)


def build_agent(doc_id: str):
    """Compile a tool-calling agent graph bound to a specific document."""
    llm = ChatOpenAI(model=CHAT_MODEL, temperature=0)
    tools = build_tools(doc_id)
    return create_agent(llm, tools, system_prompt=SYSTEM_PROMPT)


def run_agent(doc_id: str, question: str, chat_history: Optional[List[BaseMessage]] = None) -> str:
    """Run the agent on `question`, returning its final text answer."""
    agent = build_agent(doc_id)
    messages = list(chat_history or []) + [HumanMessage(content=question)]
    result = agent.invoke({"messages": messages})

    final = result["messages"][-1]
    if isinstance(final, AIMessage):
        return final.content
    return str(final.content)
