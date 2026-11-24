# numpy does the math on vectors
import numpy as np

# Google's Gemini library and its settings/data types
from google import genai
from google.genai import types

# ---------- Setup ----------

# Client reads your key from the GEMINI_API_KEY environment variable
client = genai.Client()

# Embedding model. If you get a 404, check the docs for a current name.
MODEL = "gemini-embedding-001"

# Chunking settings
chunkSize = 500
chunkOverlap = 100


# ---------- Chunking ----------

def chunk_text(text, size=chunkSize, overlap=chunkOverlap):
    """Split text into chunks of about `size` characters.
    Each chunk repeats the last `overlap` characters of the previous one,
    so a sentence cut at a boundary still appears whole in one chunk."""
    stringList = []
    start = 0
    while start < len(text):
        # Slice out one chunk (the last one may be shorter than size)
        stringList.append(text[start:start + size])
        # Move forward by size minus overlap, which creates the overlap
        start = start + size - overlap
    return stringList


# ---------- Embedding ----------

def embed_texts(texts):
    """Turn a list of texts into a 2D NumPy array, one row per text."""
    result = client.models.embed_content(
        model=MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY"),
    )
    # Each embedding holds its numbers in .values
    return np.array([e.values for e in result.embeddings])


# ---------- Similarity ----------

def cosine_similarity(a, b):
    """Closer to 1 means more similar in meaning."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# ---------- Retrieval ----------
def retrieve(question, chunks, vectors, top_k=3):
    """Return the top_k chunks most similar to the question,
    as a list of (score, chunk_index, chunk_text), best first."""
    # Embed the question with the SAME model and task type as the chunks
    q_vec = embed_texts([question])[0]

    # Score the question against every chunk
    scores = [cosine_similarity(q_vec, v) for v in vectors]

    # argsort sorts low to high, so [::-1] reverses it to high to low.
    # Using indexes (instead of sorting zip pairs) also tells us which
    # chunk number each result is.
    best = np.argsort(scores)[::-1][:top_k]
    return [(scores[i], i, chunks[i]) for i in best]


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

# ---------- Runs only when this file is executed directly ----------

if __name__ == "__main__":
    # Read the sample file
    with open("sample.txt", encoding="utf-8") as f:
        text = f.read()

    # Chunk it, then embed every chunk once
    chunks = chunk_text(text)
    vectors = embed_texts(chunks)
    print("Shape:", vectors.shape)  # (number of chunks, number of dimensions)

    # Run every question and print the top 3 chunks with scores
    for question in questions:
        print(question)
        for score, idx, chunk in retrieve(question, chunks, vectors):
            print(f"{score:.3f}  |  chunk #{idx}  |  {chunk}")
        print("\n\n\n\n")