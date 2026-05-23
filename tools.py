from langchain_core.tools import tool

from rag import retrieve_with_sources


def build_tools(embed_client, collection) -> list:
    """Return LangChain tools bound to the active embed client and ChromaDB collection."""

    @tool
    def search_documents(query: str) -> str:
        """Search the document knowledge base for passages relevant to a query.

        Always call this before answering any factual question about the documents.
        You may call it multiple times with different queries to gather more context.

        Args:
            query: A natural language search query.

        Returns:
            Relevant text passages with their source filenames.
        """
        chunks = retrieve_with_sources(query, embed_client, collection)
        if not chunks:
            return "No relevant passages found for this query."
        return "\n\n".join(
            f"[Source: {c['source']}]\n{c['text']}" for c in chunks
        )

    @tool
    def list_documents() -> str:
        """List all documents currently indexed in the knowledge base.

        Use this when you need to know what topics or files are available
        before deciding how to search.

        Returns:
            Names of all indexed source files.
        """
        results = collection.get(include=["metadatas"])
        sources = sorted({m["source"] for m in results["metadatas"] if m})
        if not sources:
            return "No documents are indexed yet."
        return "Indexed documents:\n" + "\n".join(f"  - {s}" for s in sources)

    return [search_documents, list_documents]
