# ============================================================
# repo_chat.py: retrieve code chunks and answer questions about a repo
# Importing this file makes no API calls and needs no API key.
# ============================================================

import sys

from google.genai import types

from clients import get_chroma_client, get_genai_client
from config import GEN_MODEL, MAX_OUTPUT_TOKENS, REFUSAL, TOP_K
from helpers import safe_name, with_retry
from my_rag import embed_texts

SYSTEM = f"""You answer questions about a code repository using only the code under CONTEXT.
Each chunk in CONTEXT is labeled with a number, a location (path:start-end) and a name.
Write each citation as `path:start-end` in backticks, copied exactly from a label, with nothing else inside the backticks.
Never invent file names or line numbers. Use only locations that appear in CONTEXT.
Do not use outside knowledge, even if you know the answer.
Answer in at most 6 sentences. Do not quote long blocks of code.
If the answer is not in CONTEXT, reply with exactly: {REFUSAL}"""


def open_collection(name):
    """Open the Chroma collection of an indexed repo."""
    return get_chroma_client().get_collection(name=safe_name(name))


def retrieve_repo(collection, question, top_k=TOP_K):
    """Return the top_k closest chunks as a list of dictionaries."""
    # Embed the question: a 2D array with one row
    q_vec = with_retry(embed_texts, [question])

    results = collection.query(query_embeddings=q_vec.tolist(), n_results=top_k)

    # Every value in results is a list of lists, one inner list per question.
    # [0] picks the results for our single question.
    found = []
    for text, meta, dist in zip(results["documents"][0],
                                results["metadatas"][0],
                                results["distances"][0]):
        found.append({
            "text": text,
            "path": meta["path"],
            "name": meta["name"],
            "start_line": meta["start_line"],
            "end_line": meta["end_line"],
            "distance": dist,
        })
    return found


def build_prompt(question, results):
    """Combine the retrieved chunks and the question into one prompt string."""
    prompt = "CONTEXT:\n"
    for i, r in enumerate(results, start=1):
        prompt += f"[{i}] {r['path']}:{r['start_line']}-{r['end_line']} ({r['name']})\n"
        prompt += f"{r['text']}\n\n"
    prompt += f"QUESTION:\n{question}"
    return prompt


def answer(collection, question):
    """Return (reply, sources): the model's answer and the chunks it was given."""
    sources = retrieve_repo(collection, question)
    prompt = build_prompt(question, sources)

    # with_retry gets the function itself (no parentheses), and the
    # arguments pass through as keyword arguments
    response = with_retry(
        get_genai_client().models.generate_content,
        model=GEN_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM,
            max_output_tokens=MAX_OUTPUT_TOKENS,
        ),
    )

    # The reply can be empty, for example if it was blocked or cut off
    reply = response.text or "The model returned an empty reply. Please try again."
    return reply, sources


if __name__ == "__main__":
    # Usage: python repo_chat.py micrograd
    collection = open_collection(sys.argv[1] if len(sys.argv) > 1 else "micrograd")
    while True:
        user_input = input("You: ")
        if user_input.strip().lower() == "quit":
            break
        reply, sources = answer(collection, user_input)
        print("Bot:", reply)
        for r in sources:
            sim = 1 - r["distance"] / 2
            print(f"   used {r['path']}:{r['start_line']}-{r['end_line']}  {r['name']}  sim={sim:.3f}")