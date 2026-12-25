from rag.chunking import paragraph_chunks
from rag.embedding import embed
from rag.retrieval import retrieve
from rag.generation import ask_llm, build_prompt


def main():
    """Answer questions in a loop until interrupted with Ctrl+C.

    Each question is handled on its own, there is no conversation memory.
    """
    chunks = paragraph_chunks()
    chunk_vectors = embed([c.text for c in chunks])

    while True:
        question = input("Ask: ")
        prompt = build_prompt(question, retrieve(question, chunks, chunk_vectors))
        print("\n" + ask_llm(prompt) + "\n")