import numpy as np
from rag.embedding import embed


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def retrieve(question, chunks, chunk_vectors, k=3):
    q = embed([question])[0]
    scores = []
    for vector in chunk_vectors:
        scores.append(cosine_similarity(vector, q))

    top = np.argsort(scores)[::-1][:k]
    return [(chunks[i], scores[i]) for i in top]
