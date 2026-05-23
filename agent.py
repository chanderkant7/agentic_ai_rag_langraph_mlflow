from langchain.agents import create_agent

from clients import create_langchain_chat_client
from tools import build_tools

SYSTEM_PROMPT = (
    "You are a helpful research assistant with access to a document knowledge base. "
    "Use the search_documents tool to find relevant information before answering. "
    "If you need to know what documents are available, use list_documents first. "
    "Cite the source filename when referencing retrieved content. "
    "If the knowledge base does not contain enough information to answer, say so clearly."
)


def build_agent(access_token: str, embed_client, collection):
    """Build and return a compiled LangGraph ReAct agent."""
    llm = create_langchain_chat_client(access_token)
    tools = build_tools(embed_client, collection)
    return create_agent(llm, tools, system_prompt=SYSTEM_PROMPT)
