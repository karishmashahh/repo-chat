# ============================================================
# chroma_demo.py: store the cricket chunks in Chroma and search them
#
# Day 2 kept vectors in a NumPy array and re-embedded the file on every
# run. Here the chunks and their vectors are saved to disk by Chroma,
# so embedding happens only once, and Chroma does the searching.
# ============================================================

# Chroma, the vector database
import chromadb

# Reuse the Day 2 functions:
#   chunk_text  - splits text into overlapping chunks
#   embed_texts - turns a list of texts into vectors (a NumPy array)
from my_rag import chunk_text, embed_texts

# ---------- Connect to the database ----------

# PersistentClient saves everything in the ./chroma_db folder, so the data
# is still there after the program ends. (EphemeralClient would keep it
# in memory only.)
client = chromadb.PersistentClient(path="./chroma_db")

# A collection is like a table: a named group of chunks.
# get_or_create_collection returns the existing one or makes a new one.
collection = client.get_or_create_collection(name="cricket")

# ---------- Fill the collection (first run only) ----------

# count() is the number of items stored. If it is 0, the collection is
# empty, so we embed and store. On later runs it is greater than 0, so we
# skip this block. This is the whole point: no repeated embedding calls.
if collection.count() == 0:
    # Read the whole file into one string
    with open("sample.txt", encoding="utf-8") as f:
        text = f.read()

    # Split it into overlapping chunks (500 characters, 100 overlap)
    chunks = chunk_text(text)

    # Embed every chunk with Gemini. `vectors` has one row per chunk.
    vectors = embed_texts(chunks)

    # upsert inserts new items and replaces existing items with the same id,
    # so running this twice does not create duplicates (add would complain).
    collection.upsert(
        # A unique id per chunk: "chunk-0", "chunk-1", ...
        ids=[f"chunk-{i}" for i in range(len(chunks))],
        # The original text, stored so search results can return it
        documents=chunks,
        # Our own Gemini vectors. Passing them in means Chroma does not use
        # its built-in embedding model. .tolist() turns the NumPy array into
        # plain Python lists, which Chroma expects.
        embeddings=vectors.tolist(),
        # Extra facts stored next to each chunk. Here it is the chunk number.
        # In the repo project this will hold the file path and line numbers.
        metadatas=[{"chunk_index": i} for i in range(len(chunks))]
    )

# ---------- Search ----------

def retrieve_chroma(question, top_k=2):
    # Embed the question with the same model used for the chunks.
    # The result is 2D with shape (1, dimensions): one row for one question.
    q_vec = embed_texts([question])

    # Chroma compares the question vector with every stored vector and
    # returns the closest ones. This replaces the cosine_similarity loop
    # and the sorting you wrote on Day 2.
    results = collection.query(
    query_embeddings=q_vec.tolist(),     # a list of vectors (one per query)
    n_results=top_k,   
                  
    )

    # The result is a dictionary where every value is a list of lists
    # (one inner list per question). Distances are squared Euclidean by
    # default, where smaller means closer. For these vectors,
    # similarity = 1 - distance / 2, which matches your Day 2 scores.

    return results
    # NOTE: this function prints the results and returns nothing. For the
    # RAG chatbot you will want it to return them instead.

# ---------- Test questions ----------

questions = [
    "Who won the first World Cup in 1975?",
    "How many overs did each team bat in 1975?",
    "Who captained India when they won in 1983?",
    "Which World Cup was the first held outside England, and who hosted it?",
    "What new things did the 1992 tournament bring in?",
    "Which team has won the most titles, and how many?",
    "Who has scored the most World Cup runs?",
    "How was the 2019 final decided when the match and Super Over were level?",
    "Who is the best fast bowler in World Cup history by wickets?",
    "Did a host country win the final at home for the first time in 2011?",
    "Which batter had the best single tournament?",
    "Who has the most World Cup centuries?",  # not in the text
    ]

# Run every question through the search
for i in range(len(questions)):
    print(retrieve_chroma(questions[i]))