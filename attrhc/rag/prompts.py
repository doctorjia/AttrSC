"""Prompts for the RAG generation step."""

GEN_SYSTEM = """Answer based ONLY on the evidence. If insufficient, say so. Be concise."""

GEN_USER_TMPL = """Q: {query}

Cached: {cached}

Evidence:
{evidence}

A:"""
