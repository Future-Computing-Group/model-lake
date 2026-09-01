import threading

from sentence_transformers import (
    SentenceTransformer,
    util,
)


# ============================================================
# MODEL
# ============================================================

SIMILARITY_MODEL_ID = (
    "sentence-transformers/"
    "all-MiniLM-L6-v2"
)


_similarity_model = None

_model_lock = (
    threading.Lock()
)


# ============================================================
# LOAD MODEL
# ============================================================

def get_similarity_model():
    """
    Lazily load the semantic similarity model once.
    """

    global _similarity_model


    if _similarity_model is not None:

        return _similarity_model


    with _model_lock:

        if _similarity_model is None:

            print(
                "Loading semantic similarity model:"
            )

            print(
                SIMILARITY_MODEL_ID
            )


            _similarity_model = (
                SentenceTransformer(
                    SIMILARITY_MODEL_ID
                )
            )


    return _similarity_model


# ============================================================
# SEMANTIC SIMILARITY
# ============================================================

def calculate_semantic_similarity(
    reference_text,
    candidate_text,
):
    """
    Calculate cosine similarity between two generated
    text responses.

    Returns a score approximately between 0 and 1.
    """

    reference_text = (
        str(
            reference_text
            or ""
        )
        .strip()
    )


    candidate_text = (
        str(
            candidate_text
            or ""
        )
        .strip()
    )


    if (
        not reference_text
        or not candidate_text
    ):

        return 0.0


    model = (
        get_similarity_model()
    )


    embeddings = (
        model.encode(

            [
                reference_text,
                candidate_text,
            ],

            convert_to_tensor=True,

            normalize_embeddings=True,
        )
    )


    similarity = (
        util.cos_sim(

            embeddings[0],

            embeddings[1],
        )
        .item()
    )


    # Cosine similarity can technically be negative.
    # For dashboard interpretation we clamp it to 0..1.

    similarity = max(
        0.0,
        min(
            1.0,
            float(
                similarity
            ),
        ),
    )


    return similarity