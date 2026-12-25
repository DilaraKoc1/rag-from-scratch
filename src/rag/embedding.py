import requests
import numpy as np
from rag.config import OLLAMA, EMBED_MODEL


def embed(texts):
    """Embed a list of texts with EMBED_MODEL. Returns an array with one row per text."""
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": texts})
    return np.array(r.json()["embeddings"])
