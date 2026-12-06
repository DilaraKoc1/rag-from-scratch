from rag.chunking import paragraph_chunks
from rag.embedding import embed
from rag.retrieval import retrieve
from rag.generation import ask_llm


def main():
    chunks = paragraph_chunks()
    chunk_vectors = embed([c.text for c in chunks])

    while True:
        question = input("Ask: ")
        context = "\n\n".join([chunk.text for chunk, score in retrieve(question, chunks, chunk_vectors)])
        prompt = f"""Answer the question using ONLY the context below.
If the answer isn't in the context, say "I Don't know".

Context:
{context}

Question: {question}"""
        print("\n" + ask_llm(prompt) + "\n")