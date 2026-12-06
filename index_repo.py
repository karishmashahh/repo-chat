# ============================================================
# index_repo.py: chunk a repo, embed the chunks, store them in Chroma
# ============================================================

import sys
import time

from chunk_code import chunk_document, embed_text
from clients import get_chroma_client
from config import MAX_CHUNKS
from helpers import safe_name, with_retry
from load_repo import load_files
from my_rag import embed_texts

# Chunks embedded per API call. Kept small because of free-tier rate limits.
BATCH = 20


def index_repo(repo_path, collection_name, max_chunks=MAX_CHUNKS, progress=None):
    """Index the repo in repo_path and return its Chroma collection.

    progress, if given, is called as progress(done, total) after each batch.
    Raises ValueError for repos over max_chunks, before any embedding calls."""
    docs = load_files(repo_path)
    chunks = []
    for doc in docs:
        chunks.extend(chunk_document(doc))

    # Refuse big repos before spending any embedding quota
    if len(chunks) > max_chunks:
        raise ValueError(f"Repo has {len(chunks)} chunks; the limit is {max_chunks}")
    if not chunks:
        raise ValueError("No indexable files found")

    # A unique id per chunk, like "micrograd/engine.py:54-70"
    ids = [f"{c['path']}:{c['start_line']}-{c['end_line']}" for c in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate chunk ids")

    collection = get_chroma_client().get_or_create_collection(
        name=safe_name(collection_name))

    # Index only when the stored count differs. A run that failed halfway
    # leaves fewer items, so the next run finishes the job. upsert replaces
    # items with the same id, so repeating work is safe.
    if collection.count() != len(chunks):
        for i in range(0, len(chunks), BATCH):
            batch = chunks[i : i + BATCH]

            # Embed the header-plus-code string of each chunk
            vectors = with_retry(embed_texts, [embed_text(c) for c in batch])

            collection.upsert(
                ids=ids[i : i + BATCH],
                documents=[c["text"] for c in batch],    # plain code, shown in answers
                embeddings=vectors.tolist(),
                metadatas=[{"path": c["path"], "name": c["name"], "kind": c["kind"],
                            "start_line": c["start_line"], "end_line": c["end_line"]}
                           for c in batch],
            )
            if progress:
                progress(min(i + BATCH, len(chunks)), len(chunks))
            time.sleep(1)    # pause between batches to stay under rate limits
    return collection


if __name__ == "__main__":
    # Usage: python index_repo.py ./repos/micrograd micrograd
    path = sys.argv[1] if len(sys.argv) > 1 else "./repos/micrograd"
    name = sys.argv[2] if len(sys.argv) > 2 else "micrograd"
    col = index_repo(path, name,
                     progress=lambda done, total: print(f"indexed {done}/{total}"))
    print("stored:", col.count())