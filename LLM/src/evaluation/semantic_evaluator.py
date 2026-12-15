
from functools import lru_cache

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


@lru_cache(maxsize=1)
def load_embedding_model():
    """Load the embedding model once and reuse it."""

    return SentenceTransformer("all-MiniLM-L6-v2")


def calculate_semantic_similarity(
    prediction: str,
    reference: str,
) -> float:
    """Calculate cosine similarity between two texts."""

    if not prediction or not prediction.strip():
        raise ValueError("Prediction cannot be empty.")

    if not reference or not reference.strip():
        raise ValueError("Reference cannot be empty.")

    model = load_embedding_model()

    embeddings = model.encode(
        [prediction, reference],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    similarity = cosine_similarity(
        embeddings[0].reshape(1, -1),
        embeddings[1].reshape(1, -1),
    )[0][0]

    return round(float(similarity), 4)
