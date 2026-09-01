# ============================================================
# PROMPT BANK
# ============================================================

PROMPTS = [

    {
        "id": "prompt_001",
        "category": "general",
        "text": "What is machine learning?",
    },

    {
        "id": "prompt_002",
        "category": "machine-learning",
        "text": "What is overfitting?",
    },

    {
        "id": "prompt_003",
        "category": "cloud",
        "text": "What is cloud computing?",
    },

    {
        "id": "prompt_004",
        "category": "machine-learning",
        "text": "Explain anomaly detection.",
    },

    {
        "id": "prompt_005",
        "category": "machine-learning",
        "text": "What is transfer learning?",
    },

    {
        "id": "prompt_006",
        "category": "ai",
        "text": "What is a neural network?",
    },

    {
        "id": "prompt_007",
        "category": "model-optimization",
        "text": "Why is model compression useful?",
    },

    {
        "id": "prompt_008",
        "category": "software",
        "text": "What is the purpose of an API?",
    },

    {
        "id": "prompt_009",
        "category": "data",
        "text": "What is a database?",
    },

    {
        "id": "prompt_010",
        "category": "ai",
        "text": "What is deep learning?",
    },
]


# ============================================================
# GET PROMPT
# ============================================================

def get_prompt(
    index: int,
):
    """
    Return a prompt using circular indexing.

    Example:
        index 0  -> first prompt
        index 10 -> first prompt again
    """

    if not PROMPTS:

        raise RuntimeError(
            "Prompt bank is empty."
        )


    prompt_index = (
        index
        % len(
            PROMPTS
        )
    )


    return PROMPTS[
        prompt_index
    ]