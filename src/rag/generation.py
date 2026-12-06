import requests
from rag.config import OLLAMA, CHAT_MODEL


def ask_llm(prompt):
    r = requests.post(f"{OLLAMA}/api/chat", json={
        "model": CHAT_MODEL, "stream": False,
        "messages": [{"role": "user", "content": prompt}]
    })
    return r.json()["message"]["content"]


def build_prompt(question, retrieved):
    context = "\n\n".join(chunk.text for chunk, score in retrieved)
    return f"""Answer the question using ONLY the context below.
If the answer isn't in the context, say "I Don't know".

Context:
{context}

Question: {question}"""
