import requests
import numpy as np


OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"



def embed(texts):
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": texts})
    return np.array(r.json()["embeddings"])


def ask_llm(prompt):
    r = requests.post(f"{OLLAMA}/api/chat", json={
        "model": CHAT_MODEL, "stream": False,
        "messages": [{"role": "user", "content": prompt}]
    })
    return r.json()["message"]["content"]


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def retrieve(question, chunks, chunk_vectors, k=3):
    q = embed([question])[0]
    scores = []
    for vector in chunk_vectors:
        scores.append(cosine_similarity(vector, q))

    top = np.argsort(scores)[::-1][:k]
    return [(chunks[i], scores[i]) for i in top]