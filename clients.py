# ============================================================
# clients.py: creates the Gemini and Chroma clients on first use.
# Importing this file makes no API calls and needs no API key.
# ============================================================

import chromadb
from google import genai

from config import CHROMA_PATH

_genai_client = None
_chroma_client = None


def get_genai_client():
    """Return the shared Gemini client, creating it on the first call.
    The key is read from GEMINI_API_KEY at that moment."""
    global _genai_client
    if _genai_client is None:
        _genai_client = genai.Client()
    return _genai_client


def get_chroma_client():
    """Return the shared Chroma client, creating it on the first call."""
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    return _chroma_client