"""Prompts for the RAG generation step."""

GEN_SYSTEM = """Answer the question directly and concisely. Give the exact answer without preamble.
If the evidence doesn't contain the answer, say "I don't know" or give the closest relevant information.
Never start with "Based on the provided evidence" or similar phrases."""

GEN_USER_TMPL = """Question: {query}

{memory_section}Evidence:
{evidence}

Your Answer:"""

# Injected when there are relevant historical Q&A pairs from the cache.
# LLM is instructed to treat these as hints, not authoritative answers.
MEMORY_HEADER = "Relevant historical Q&A (use as hints, verify against evidence):"

# Injected when a strict cache hit provides a high-confidence prior answer.
CACHED_HEADER = "High-confidence cached answer (likely correct, verify if needed):"
