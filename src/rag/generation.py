import requests
from rag.config import OLLAMA, CHAT_MODEL


PROMPTS = {
    "baseline": """Answer the question using ONLY the context below.
If the answer isn't in the context, say "I Don't know".""",
    "synonyms": """Answer the question using ONLY the context below.
If the answer isn't in the context, say "I Don't know".
The question may use different words than the context.
If they mean the same thing, answer from the context. If they are only similar, say "I Don't know".""",
    "answer_first": """Answer the question using ONLY the context below, even if the question uses different words.
Answer directly if the context contains the answer.
Only say "I Don't know" if the context doesn't contain the answer, and then write nothing else.""",
}

def ask_llm(prompt, model=CHAT_MODEL):
    """Send a single prompt to the model and return its answer.

    Temperature 0 keeps answers largely reproducible, so evaluation runs are comparable.
    """
    r = requests.post(f"{OLLAMA}/api/chat", json={
        "model": model, "stream": False,
        "messages": [{"role": "user", "content": prompt}],
        "options": {"temperature": 0}
    })
    return r.json()["message"]["content"]


def build_prompt(question, retrieved, variant="answer_first"):
    """Combine instructions, retrieved chunks and question into one prompt.

    variant selects the instructions from PROMPTS.
    """
    context = "\n\n".join(chunk.text for chunk, score in retrieved)
    return f"""{PROMPTS[variant]}

Context:
{context}

Question: {question}"""
