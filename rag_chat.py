# ============================================================
# rag_chat.py: chat with a text file using RAG
#
# The flow for every question:
#   question -> retrieve top 3 chunks -> build prompt -> LLM -> answer
#
# Retrieval (finding the right chunks) and generation (writing the
# answer) are separate steps. Retrieval uses the embedding model.
# Generation uses a chat model.
# ============================================================

# Reuse the Day 2 functions from my_rag.py:
#   chunk_text  - splits text into overlapping chunks
#   embed_texts - turns a list of texts into vectors (one row per text)
#   retrieve    - finds the chunks most similar to a question
from my_rag import chunk_text, embed_texts, retrieve

# Google's Gemini library, plus the types used for settings
from google import genai
from google.genai import types

# The client sends requests to Gemini. It reads your API key from the
# GEMINI_API_KEY environment variable, so the key is never in this file.
client = genai.Client()

# The model that WRITES the answers. This is different from the
# embedding model in my_rag.py, which only turns text into vectors.
MODEL = "gemini-4-hydrogen"


# ---------- Build the index once at startup ----------
# This part runs one time, before any questions. Embedding costs API
# requests and time, so we do it once and reuse the vectors for every
# question instead of re-embedding each time.

# Read the whole file into one string
with open("sample.txt", encoding="utf-8") as f:
    text = f.read()

# Split it into overlapping chunks (default 500 characters, 100 overlap).
# Chunks are small enough to hold one idea, and the overlap stops an
# answer being cut in half at a boundary.
chunks = chunk_text(text)

# Embed every chunk. `vectors` has one row per chunk, so row i is the
# meaning-vector of chunks[i].
vectors = embed_texts(chunks)
print("Shape:", vectors.shape)  # (number of chunks, number of dimensions)


# ---------- Building the prompt ----------

def build_prompt(question, retrieved):
    """Combine the retrieved chunks and the question into one string.

    `retrieved` is a list of (score, chunk_index, chunk_text) tuples,
    best match first. Only the text is needed for the prompt.
    """
    # Start with a marker that tells the model the material begins here
    prompt = "CONTEXT:\n"

    # enumerate(..., start=1) gives a counter (1, 2, 3) with each item.
    # Each tuple is unpacked into three names. Score and idx are not
    # needed here, only the chunk text.
    for number, (score, idx, chunk) in enumerate(retrieved, start=1):
        # Label each chunk so the model can say where its answer came from
        prompt += f"[Chunk {number}] \n {chunk}\n\n"

    # The question goes last, clearly separated from the context.
    # The markers CONTEXT: and QUESTION: act as delimiters, so the model
    # does not confuse the document text with the task.
    prompt += f"QUESTION:\n {question}"

    return prompt


# ---------- System prompt ----------
# The system prompt sets the model's rules for every reply. This is the
# main defence against hallucination in RAG:
#   1. Answer only from the retrieved text, not from memory.
#   2. Use one fixed refusal phrase when the answer is missing, so you
#      can spot refusals when checking your test results.
#   3. Cite the chunk number, so answers can be checked.
SYSTEM = """You answer questions using only the text under CONTEXT.
The user message has a CONTEXT section with numbered chunks, then a QUESTION.
Do not use outside knowledge, even if you know the answer.
If the answer is not in the CONTEXT, reply with exactly: I couldn't find this in the provided text.
Otherwise, give the answer and say which chunk it came from, like (Chunk 2)."""


# ---------- The full RAG step ----------

def answer(question, chunks, vectors):
    """Answer one question from the file.

    Returns the reply text and the retrieved chunks, so the caller can
    show which chunks were used.
    """
    # 1. Retrieval: embed the question, score it against every chunk
    #    vector, and keep the top 3
    retrieved = retrieve(question, chunks, vectors)

    # 2. Augmentation: put those chunks and the question into one prompt
    prompt = build_prompt(question, retrieved)

    # 3. Generation: ask the model to answer. This call is single-turn:
    #    it sends only this prompt, with no earlier conversation. LLM
    #    APIs are stateless, so the model sees only what is in this request.
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM,   # the rules from above
            max_output_tokens=500,       # upper limit on the reply length
        ),
    )
    reply = response.text

    # Return the chunks too. When an answer is wrong, seeing what was
    # retrieved tells you whether retrieval or the model was at fault.
    return reply, retrieved


# ---------- Question loop ----------

while True:
    # Read what the user types
    user_input = input("You: ")

    # .strip() removes extra spaces and .lower() ignores capital letters,
    # so "Quit", " quit " and "QUIT" all work
    if user_input.strip().lower() == "quit":
        break  # leave the loop and end the program

    # Run the full RAG step: it returns the reply and the chunks used
    reply, retrieved = answer(user_input, chunks, vectors)

    # Show the model's answer
    print("Bot:", reply)

    # Show which chunks were used and how similar each was to the
    # question. Use this to debug: if the right text is not in these
    # chunks, retrieval failed. If it is, the model or the prompt did.
    for score, idx, chunk in retrieved:
        print(f"   used chunk #{idx} (score {score:.3f})")