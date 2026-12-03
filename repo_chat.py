import chromadb
from my_rag import embed_texts
from helpers import with_retry
from google import genai
from google.genai import types

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="micrograd")

client = genai.Client()

MODEL = "gemini-3.5-flash-lite"

def retrieve_repo(collection, question, top_k=5):
    # 1. embed the question (shape (1, dimensions)), with retry
    q_vec = with_retry(embed_texts,[question])

    # 2. ask Chroma for the closest chunks
    results = collection.query(query_embeddings=q_vec.tolist(), n_results=top_k)

    # 3. each value in results is a list of lists, so take [0] for our one question,
    #    then zip the three lists together so each chunk's pieces stay together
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
    prompt="CONTEXT:\n"
    for i, result in enumerate(results, start=1):
        prompt+=f"[{i}] {result['path']}:{result['start_line']}-{result['end_line']} ({result['name']})\n"
        prompt+=f"{result['text']}\n\n"
    
    prompt+=f"QUESTION:\n{question}"
    return prompt

REFUSAL = "I couldn't find this in the provided code."

SYSTEM=f"""Answer only from the text under CONTEXT.
    Cite every claim as path:start-end, copied exactly from the labels.
    Never invent file names or line numbers. 
    Use only locations that appear in the context.If the answer isn't in the context, reply with this exact {REFUSAL} phrase.
    Write each citation as `path:start-end` in backticks, with nothing else inside the backticks. Cite each location once per sentence at most."""

def answer(collection, question):
    """Answer one question from the file.

    Returns the reply text and the retrieved chunks, so the caller can
    show which chunks were used.
    """
    
    retrieved = retrieve_repo(collection,question)

    prompt = build_prompt(question, retrieved)

    response = with_retry(
        client.models.generate_content,     # the function, with no parentheses
        model=MODEL,                        # keyword arguments pass straight through
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM,
            max_output_tokens=500,
        ),
    )
    reply = response.text

    return reply, retrieved


while True:
    user_input = input("You: ")

    if user_input.strip().lower() == "quit":
        break  

    reply, retrieved = answer(collection, user_input)

    print("Bot:", reply)

    # for score, idx, chunk in retrieved:
    #     print(f"   used chunk #{idx} (score {score:.3f})")

# if __name__ == "__main__":
#     q = "where is backward propagation implemented?"
#     print(build_prompt(q, retrieve_repo(collection, q)))