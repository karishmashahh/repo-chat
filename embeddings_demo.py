# numpy does the math on vectors
import numpy as np

from google import genai
from google.genai import types

# Client reads GEMINI_API_KEY from the environment
client = genai.Client()

# Text-only embedding model. If you get a 404, check the docs for a current name.
MODEL = "gemini-embedding-001"

# 10 sentences: some pairs are similar in meaning, some are unrelated
sentences = [
    "How do I reset my password?",
    "I forgot my login and need to change it.",
    "What is the capital of France?",
    "Paris is the largest city in France.",
    "The cat sat on the mat.",
    "A kitten is sleeping on the rug.",
    "Python is a popular programming language.",
    "I enjoy writing code in Python.",
    "The stock market fell sharply today.",
    "Share prices dropped on Friday.",
]

# One API call embeds all the sentences at once (saves your free-tier requests)
result = client.models.embed_content(
    model=MODEL,
    contents=sentences,
    config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY"),
)

# Each embedding has a .values list of numbers. Stack them into a 2D array:
# one row per sentence.
vectors = np.array([e.values for e in result.embeddings])
print("Shape:", vectors.shape)  # (10, number_of_dimensions)


def cosine_similarity(a, b):
    # dot product divided by the product of the vector lengths(magnitude)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# Compare every pair and print the similarity score
for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        score = cosine_similarity(vectors[i], vectors[j])
        print(f"{score:.3f}  |  {sentences[i]}  <->  {sentences[j]}")


# Pretend the 10 sentences are your "documents" and search them.
query = "my account is locked and I can't sign in"

# Embed the query with the same model and task type
q_result = client.models.embed_content(
    model=MODEL,
    contents=[query],
    config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY"),
)
q_vec = np.array(q_result.embeddings[0].values)

# Score every sentence against the query
scores = [cosine_similarity(q_vec, v) for v in vectors]

# Sort from most to least similar and print the top 3
ranked = sorted(zip(scores, sentences), reverse=True)
print("\nQuery:", query)
for score, text in ranked[:3]:
    print(f"{score:.3f}  |  {text}")