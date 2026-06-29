"""
Search Tool — wraps the hybrid retrieval system as an agent tool.
The agent calls this to gather evidence from the knowledge base.
"""
import sys
sys.path.append(".")

from src.retrieve import retrieve, format_context


# Tool metadata — this is how the agent knows what the tool does
TOOL_NAME = "search"
TOOL_DESCRIPTION = "Search the BMW knowledge base for evidence. Input: a search query string. Returns: relevant text chunks with sources."


def search_tool(query, top_k=8, rerank_top=4):
    """
    The agent's primary evidence-gathering tool.
    Runs hybrid search (BM25 + vector + RRF + reranker) and returns
    both formatted context and the raw chunks (for sources/validation).

    Args:
        query: the search query (the AGENT generates this, not the user)
        top_k: how many candidates to retrieve
        rerank_top: how many to keep after reranking

    Returns:
        dict with 'context' (formatted text) and 'chunks' (raw, for sources)
    """
    chunks = retrieve(query, top_k=top_k, rerank_top=rerank_top)
    context = format_context(chunks)

    return {
        "tool": TOOL_NAME,
        "query": query,
        "context": context,
        "chunks": chunks,
        "num_results": len(chunks)
    }