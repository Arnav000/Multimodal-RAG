"""The RAG behaviour shared by the app (main.py, ingest.py) and the eval (eval/).

Keeping chunking, model names and the answer prompt in one place means the eval
baseline measures exactly what the app does. Nothing here creates an API client,
so it imports cleanly without a key.
"""

EMBED_MODEL = "gemini-embedding-001"
# gemini-2.5-flash was retired for new API keys (404) in 2026.
GENERATION_MODEL = "gemini-3.5-flash-lite"  # free tier: 500 requests/day (gemini-3.6-flash allows 20)
TOP_K = 5
REFUSAL_TEXT = "I don't know based on the provided documents."
DEFAULT_DATABASE_URL = "postgresql://rag_user:rag_password@localhost:5432/rag_db"  # docker-compose.yml


def get_db_connection():
    """Postgres connection from DATABASE_URL (.env), else the docker-compose defaults."""
    import os

    import psycopg2  # imported here so the eval can import rag without a database

    return psycopg2.connect(os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL))


def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def build_context(sources):
    """sources: (filename, text) pairs in rank order, best first."""
    context_texts = [
        f"Source {i} ({filename}):\n{text}\n" for i, (filename, text) in enumerate(sources, 1)
    ]
    return "\n---\n".join(context_texts)


def build_prompt(context, query):
    return f"""
You are a helpful assistant answering a user's question based strictly on the provided context retrieved from a database.
Do not make up facts. If the answer is not in the context, say "{REFUSAL_TEXT}"

CONTEXT:
{context}

USER QUESTION:
{query}
"""
