import requests
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"


def default_groups():
    return ["all"]


@dataclass
class Chunk:
    id: str
    source: str
    text: str
    allowed_groups: list[str] = field(default_factory=default_groups)


def embed(texts):
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": texts})
    return np.array(r.json()["embeddings"])


def ask_llm(prompt):
    r = requests.post(f"{OLLAMA}/api/chat", json={
        "model": CHAT_MODEL, "stream": False,
        "messages": [{"role": "user", "content": prompt}]
    })
    return r.json()["message"]["content"]


chunks = []
for file in Path("docs").glob("*.md"):
    text = file.read_text(encoding="utf-8")
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    for i, paragraph in enumerate(paragraphs):
        chunk = Chunk(
            id=f"{file.name}#{i}",
            source=file.name,
            text=paragraph,
        )
        chunks.append(chunk)

chunk_vectors = embed([c.text for c in chunks])


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def retrieve(question, k=3):
    q = embed([question])[0]
    scores = []
    for vector in chunk_vectors:
        scores.append(cosine_similarity(vector, q))

    top = np.argsort(scores)[::-1][:k]
    return [(chunks[i], scores[i]) for i in top]


while True:
    question = input("Ask: ")
    context = "\n\n".join([chunk.text for chunk, score in retrieve(question)])
    prompt = f"""Answer the question using ONLY the context below.
If the answer isn't in the context, say "I Don't know".

Context:
{context}

Question: {question}"""
    print("\n" + ask_llm(prompt) + "\n")
