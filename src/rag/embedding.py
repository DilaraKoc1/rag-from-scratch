import requests
import numpy as np
from rag.config import OLLAMA, EMBED_MODEL


def embed(texts):
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": texts})
    return np.array(r.json()["embeddings"])
