from datasets import (
    Dataset,
)

from transformers import (
    AutoTokenizer,
)


# ============================================================
# TRAINING FORMAT
# ============================================================

INSTRUCTION_PREFIX = (
    "### Instruction:\n"
)

RESPONSE_PREFIX = (
    "\n\n### Response:\n"
)


# ============================================================
# TOKENIZATION HELPER
# ============================================================

def _encode_without_special_tokens(
    tokenizer,
    text,
):

    return tokenizer.encode(
        text,
        add_special_tokens=False,
    )


# ============================================================
# BUILD ONE TRAINING EXAMPLE
# ============================================================

def _build_one_training_example(
    tokenizer,
    instruction,
    response,
    max_prompt_tokens,
    max_train_length,
):
    """
    Build one fixed-length response-only causal-LM
    training example.

    Prompt tokens receive label -100.

    Only teacher-response tokens contribute to loss.
    """

    prefix_ids = (
        _encode_without_special_tokens(
            tokenizer,
            INSTRUCTION_PREFIX,
        )
    )

    suffix_ids = (
        _encode_without_special_tokens(
            tokenizer,
            RESPONSE_PREFIX,
        )
    )

    instruction_ids = (
        _encode_without_special_tokens(
            tokenizer,
            instruction,
        )
    )


    # --------------------------------------------------------
    # TRUNCATE INSTRUCTION
    # --------------------------------------------------------

    max_instruction_tokens = max(
        1,

        max_prompt_tokens
        - len(prefix_ids)
        - len(suffix_ids),
    )


    instruction_ids = (
        instruction_ids[
            :max_instruction_tokens
        ]
    )


    prompt_ids = (
        prefix_ids
        + instruction_ids
        + suffix_ids
    )


    # --------------------------------------------------------
    # RESPONSE
    # --------------------------------------------------------

    response_text = (
        response.strip()
    )


    response_ids = (
        _encode_without_special_tokens(
            tokenizer,
            response_text,
        )
    )


    if (
        tokenizer.eos_token_id
        is not None
    ):

        response_ids.append(
            tokenizer.eos_token_id
        )


    # --------------------------------------------------------
    # AVAILABLE RESPONSE CAPACITY
    # --------------------------------------------------------

    max_response_tokens = (
        max_train_length
        - len(prompt_ids)
    )


    if (
        tokenizer.bos_token_id
        is not None
    ):

        max_response_tokens -= 1


    if max_response_tokens <= 0:
        return None


    response_ids = (
        response_ids[
            :max_response_tokens
        ]
    )


    if not response_ids:
        return None


    # --------------------------------------------------------
    # INPUT + LABELS
    # --------------------------------------------------------

    input_ids = []
    labels = []


    if (
        tokenizer.bos_token_id
        is not None
    ):

        input_ids.append(
            tokenizer.bos_token_id
        )

        labels.append(
            -100
        )


    input_ids.extend(
        prompt_ids
    )

    labels.extend(
        [-100]
        * len(prompt_ids)
    )


    input_ids.extend(
        response_ids
    )

    labels.extend(
        response_ids
    )


    attention_mask = (
        [1]
        * len(input_ids)
    )


    # --------------------------------------------------------
    # PADDING
    # --------------------------------------------------------

    pad_length = (
        max_train_length
        - len(input_ids)
    )


    if pad_length < 0:

        input_ids = (
            input_ids[
                :max_train_length
            ]
        )

        labels = (
            labels[
                :max_train_length
            ]
        )

        attention_mask = (
            attention_mask[
                :max_train_length
            ]
        )

    else:

        input_ids.extend(
            [
                tokenizer.pad_token_id
            ]
            * pad_length
        )

        labels.extend(
            [-100]
            * pad_length
        )

        attention_mask.extend(
            [0]
            * pad_length
        )


    # --------------------------------------------------------
    # ENSURE TRAINING TARGET EXISTS
    # --------------------------------------------------------

    if all(
        label == -100
        for label
        in labels
    ):
        return None


    return {
        "input_ids":
            input_ids,

        "attention_mask":
            attention_mask,

        "labels":
            labels,
    }


# ============================================================
# BUILD DATASET
# ============================================================

def build_training_dataset(
    synthetic_data,
    student_model_id,
    max_prompt_tokens=128,
    max_train_length=256,
):
    """
    Convert teacher-generated responses into a
    response-only student training dataset.
    """

    print(
        "\n"
        + "=" * 60
    )

    print(
        "STEP 2 - DATASET PREPARATION"
    )

    print(
        "=" * 60
    )


    print(
        f"Loading student tokenizer: "
        f"{student_model_id}"
    )


    tokenizer = (
        AutoTokenizer
        .from_pretrained(
            student_model_id
        )
    )


    # --------------------------------------------------------
    # PAD TOKEN
    # --------------------------------------------------------

    if (
        tokenizer.pad_token
        is None
    ):

        if (
            tokenizer.eos_token
            is None
        ):

            raise RuntimeError(
                "Selected tokenizer has neither "
                "a pad token nor an EOS token."
            )


        tokenizer.pad_token = (
            tokenizer.eos_token
        )


    tokenizer.padding_side = (
        "right"
    )


    # --------------------------------------------------------
    # TOKENIZE RECORDS
    # --------------------------------------------------------

    tokenized_records = []


    for item in synthetic_data:

        example = (
            _build_one_training_example(

                tokenizer=tokenizer,

                instruction=item[
                    "instruction"
                ],

                response=item[
                    "output"
                ],

                max_prompt_tokens=(
                    max_prompt_tokens
                ),

                max_train_length=(
                    max_train_length
                ),
            )
        )


        if example is not None:

            tokenized_records.append(
                example
            )


    if not tokenized_records:

        raise RuntimeError(
            "No valid tokenized training "
            "examples were produced."
        )


    dataset = (
        Dataset.from_list(
            tokenized_records
        )
    )


    print(
        f"Prepared {len(dataset)} "
        f"response-only training examples."
    )

    print(
        f"Training sequence length: "
        f"{max_train_length} tokens."
    )

    print(
        "Instruction tokens are masked "
        "with label -100."
    )

    print(
        "Loss is computed only on the "
        "teacher response."
    )


    return (
        dataset,
        tokenizer,
    )