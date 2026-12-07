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

    # --------------------------------------------------------
    # Extended bank (prompt_011 to prompt_060), added for the
    # runtime-signal experiment. With ten questions, a model mean
    # depended strongly on which questions happened to be asked,
    # and differences between models could not be separated from
    # differences between questions. Sixty short questions from the
    # same topics give each model a broader and more stable basis.
    # The first ten prompts are unchanged, so earlier evaluation
    # records keep their meaning.
    # --------------------------------------------------------

    {
        "id": "prompt_011",
        "category": "machine-learning",
        "text": "What is supervised learning?",
    },

    {
        "id": "prompt_012",
        "category": "machine-learning",
        "text": "What is unsupervised learning?",
    },

    {
        "id": "prompt_013",
        "category": "machine-learning",
        "text": "What is reinforcement learning?",
    },

    {
        "id": "prompt_014",
        "category": "machine-learning",
        "text": "What is a training dataset?",
    },

    {
        "id": "prompt_015",
        "category": "machine-learning",
        "text": "Why is a validation set used?",
    },

    {
        "id": "prompt_016",
        "category": "machine-learning",
        "text": "What is underfitting?",
    },

    {
        "id": "prompt_017",
        "category": "machine-learning",
        "text": "What is regularization in machine learning?",
    },

    {
        "id": "prompt_018",
        "category": "machine-learning",
        "text": "What is gradient descent?",
    },

    {
        "id": "prompt_019",
        "category": "machine-learning",
        "text": "What is a loss function?",
    },

    {
        "id": "prompt_020",
        "category": "machine-learning",
        "text": "What is cross-validation?",
    },

    {
        "id": "prompt_021",
        "category": "machine-learning",
        "text": "What is feature engineering?",
    },

    {
        "id": "prompt_022",
        "category": "machine-learning",
        "text": "What is a decision tree?",
    },

    {
        "id": "prompt_023",
        "category": "machine-learning",
        "text": "What is clustering?",
    },

    {
        "id": "prompt_024",
        "category": "machine-learning",
        "text": "What is a confusion matrix?",
    },

    {
        "id": "prompt_025",
        "category": "machine-learning",
        "text": "What is the difference between precision and recall?",
    },

    {
        "id": "prompt_026",
        "category": "ai",
        "text": "What is a large language model?",
    },

    {
        "id": "prompt_027",
        "category": "ai",
        "text": "What is a transformer model?",
    },

    {
        "id": "prompt_028",
        "category": "ai",
        "text": "What is the attention mechanism in neural networks?",
    },

    {
        "id": "prompt_029",
        "category": "ai",
        "text": "What is tokenization in natural language processing?",
    },

    {
        "id": "prompt_030",
        "category": "ai",
        "text": "What is fine-tuning of a pretrained model?",
    },

    {
        "id": "prompt_031",
        "category": "ai",
        "text": "What is prompt engineering?",
    },

    {
        "id": "prompt_032",
        "category": "ai",
        "text": "What is a hallucination in a language model?",
    },

    {
        "id": "prompt_033",
        "category": "ai",
        "text": "What is an embedding?",
    },

    {
        "id": "prompt_034",
        "category": "ai",
        "text": "What is computer vision?",
    },

    {
        "id": "prompt_035",
        "category": "ai",
        "text": "What is natural language processing?",
    },

    {
        "id": "prompt_036",
        "category": "model-optimization",
        "text": "What is knowledge distillation?",
    },

    {
        "id": "prompt_037",
        "category": "model-optimization",
        "text": "What is model quantization?",
    },

    {
        "id": "prompt_038",
        "category": "model-optimization",
        "text": "What is model pruning?",
    },

    {
        "id": "prompt_039",
        "category": "model-optimization",
        "text": "Why are smaller models useful on edge devices?",
    },

    {
        "id": "prompt_040",
        "category": "model-optimization",
        "text": "What is inference latency?",
    },

    {
        "id": "prompt_041",
        "category": "cloud",
        "text": "What is edge computing?",
    },

    {
        "id": "prompt_042",
        "category": "cloud",
        "text": "What is a virtual machine?",
    },

    {
        "id": "prompt_043",
        "category": "cloud",
        "text": "What is a container?",
    },

    {
        "id": "prompt_044",
        "category": "cloud",
        "text": "What is Kubernetes used for?",
    },

    {
        "id": "prompt_045",
        "category": "cloud",
        "text": "What is object storage?",
    },

    {
        "id": "prompt_046",
        "category": "cloud",
        "text": "What is load balancing?",
    },

    {
        "id": "prompt_047",
        "category": "cloud",
        "text": "What is serverless computing?",
    },

    {
        "id": "prompt_048",
        "category": "data",
        "text": "What is a data lake?",
    },

    {
        "id": "prompt_049",
        "category": "data",
        "text": "What is the difference between SQL and NoSQL databases?",
    },

    {
        "id": "prompt_050",
        "category": "data",
        "text": "What is data preprocessing?",
    },

    {
        "id": "prompt_051",
        "category": "data",
        "text": "What is metadata?",
    },

    {
        "id": "prompt_052",
        "category": "data",
        "text": "What is data provenance?",
    },

    {
        "id": "prompt_053",
        "category": "software",
        "text": "What is version control?",
    },

    {
        "id": "prompt_054",
        "category": "software",
        "text": "What is continuous integration?",
    },

    {
        "id": "prompt_055",
        "category": "software",
        "text": "What is a microservice architecture?",
    },

    {
        "id": "prompt_056",
        "category": "software",
        "text": "What is unit testing?",
    },

    {
        "id": "prompt_057",
        "category": "software",
        "text": "What is MLOps?",
    },

    {
        "id": "prompt_058",
        "category": "security",
        "text": "What is encryption?",
    },

    {
        "id": "prompt_059",
        "category": "security",
        "text": "What is two-factor authentication?",
    },

    {
        "id": "prompt_060",
        "category": "networking",
        "text": "What is the difference between TCP and UDP?",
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

    index = len(PROMPTS)
        Returns the first prompt again.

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