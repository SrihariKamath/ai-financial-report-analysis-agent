"""Embedding model loading and vector generation."""

import numpy as np
from sentence_transformers import SentenceTransformer


def load_embedding_model(model_name: str):
    """Load a SentenceTransformers embedding model by name."""
    return SentenceTransformer(model_name)


def generate_embeddings(texts: list[str], model) -> np.ndarray:
    """Generate normalized NumPy embeddings for a list of texts."""
    if not texts:
        return np.empty((0, 0))
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    return np.asarray(embeddings, dtype=np.float32)
