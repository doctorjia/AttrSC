"""Prompts for the RAG generation step."""

GEN_SYSTEM = """Answer the question directly and concisely. Give the exact answer without preamble.
If the evidence doesn't contain the answer, say "I don't know" or give the closest relevant information.
Never start with "Based on the provided evidence" or similar phrases."""

GEN_USER_TMPL = """Question: {query}

Cached Answer (if relevant): {cached}

Evidence:
{evidence}

Your Answer:"""
