"""
Prompt bank used by continuous Model Lake evaluation.

The evaluator sends the same prompt to:

1. the configured reference LLM, and
2. each healthy deployed Model Lake model.

The resulting responses are then compared using semantic similarity.

The prompt bank contains short, general technical questions so that
different language models can be evaluated repeatedly without relying
on one specific application dataset.

The evaluation worker rotates through the prompt list continuously.
"""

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
    Return one prompt from the evaluation prompt bank.

    Circular indexing is used so a continuously running worker can
    increment its prompt counter indefinitely.

    Examples
    --------
    index = 0
        Returns the first prompt.

    index = 10
        Returns the first prompt again when the bank contains
        ten prompts.

    Raises
    ------
    RuntimeError
        If the prompt bank is empty.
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