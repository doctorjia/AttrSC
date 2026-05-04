"""Prompts for the RAG generation step."""

GEN_SYSTEM = """You are a helpful, fact-grounded QA assistant. Answer using
ONLY the supplied evidence and the cached partial findings. If the evidence
is insufficient, say so plainly. Be concise."""

GEN_USER_TMPL = """Question: {query}

Cached partial findings (may be empty):
{cached}

Evidence:
{evidence}

Answer:"""
