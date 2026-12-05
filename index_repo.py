# ============================================================
# index_repo.py: chunk a cloned repo, embed the chunks, and store
# them in Chroma so the chatbot can search them later
# ============================================================

import chromadb

# chunk_document splits a file into chunks. embed_text builds the string
# that gets embedded for one chunk (a "File: / Name:" header plus the code).
from chunk_code import chunk_document, embed_text
from helpers import CONFIG, with_retry

# load_files returns the repo's files as {"path", "text", "lines"} dictionaries
from load_repo import load_files

# embed_texts turns a list of strings into a NumPy array of vectors
from my_rag import embed_texts

# Number of chunks embedded per API call. One huge call can be rejected,
# so the work is split into batches.
BATCH = 50

# PersistentClient saves the database in ./chroma_db, so it survives restarts
client = chromadb.PersistentClient(path="./chroma_db")

# One collection per repo, so chunks from different repos don't mix
collection = client.get_or_create_collection(name=CONFIG['COLLECTION_NAME'])
print(collection.count())
# Chunking makes no API calls, so it runs on every start
docs=load_files(CONFIG['REPO_PATH'])
# extend adds the chunks one by one. append would add each file's whole
# list as a single item, giving a list of lists.
chunks=[]
for doc in docs:
    chunks.extend(chunk_document(doc))

# Embed and store only if the stored count differs from the chunk count.
# After a complete run the counts match and this is skipped, so no
# embedding calls are made. After a run that crashed halfway, fewer chunks
# are stored, so the next run does the work again. That is safe because
# upsert replaces items that already exist.
if collection.count() != len(chunks):
    # Step through the chunks BATCH at a time: 0, 50, 100, ...
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i : i + BATCH]

        # One vector per chunk. Each chunk is turned into its
        # header-plus-code string first, and the header helps questions
        # match by file and function name.
        vectors = with_retry(embed_texts, [embed_text(c) for c in batch])

        # upsert inserts new items and replaces items with the same id
        collection.upsert(
            # A unique id per chunk, like "micrograd/engine.py:25-40"
            ids=[f"{c['path']}:{c['start_line']}-{c['end_line']}" for c in batch],

            # The plain code, stored so search results can return it.
            # The vectors above came from the header-plus-code string,
            # but the stored text is the code alone.
            documents=[c["text"] for c in batch],

            # Chroma expects plain Python lists, not a NumPy array
            embeddings=vectors.tolist(),

            # Facts stored next to each chunk, used later to build
            # citations like path:start_line-end_line
            metadatas=[{"path": c["path"], "name": c["name"], "kind": c["kind"],
                        "start_line": c["start_line"], "end_line": c["end_line"]}
                    for c in batch],
        )
        # Progress, for example "indexed 100/230"
        print(f"indexed {min(i + BATCH, len(chunks))}/{len(chunks)}")