"""
Training-dataset construction for sequence-level model distillation.

The teacher-generation stage produces instruction/response pairs.
This module converts those pairs into fixed-length token sequences
that can be used to fine-tune the selected causal-language-model
student.

Training format:

    ### Instruction:
    <instruction>

    ### Response:
    <teacher response>

The student receives both the instruction and the teacher response as
input. However, the loss is calculated only on the teacher-response
tokens.

Prompt tokens, padding tokens, and the optional BOS token therefore
receive the label value `-100`, which Hugging Face/PyTorch ignores
when calculating the language-model loss.

Conceptually:

    [instruction tokens] [teacher response tokens]
          ignored              trained
          -100                 token IDs

This implements response-only sequence-level synthetic-response
distillation.
"""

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
    """
    Tokenize text without automatically inserting BOS/EOS tokens.

    Special tokens are handled explicitly while constructing the
    final training sequence so that prompt and response boundaries
    remain predictable.
    """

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
    Build one fixed-length response-only causal-LM example.

    The final sequence contains:

        optional BOS
        + instruction prefix
        + instruction
        + response prefix
        + teacher response
        + optional EOS
        + padding

    Label behavior
    --------------
    Instruction/prompt tokens:
        -100, therefore ignored by the loss function.

    Teacher-response tokens:
        Their own token IDs, therefore used as prediction targets.

    Padding:
        -100, therefore ignored.

    Returns
    -------
    dict | None
        Tokenized `input_ids`, `attention_mask`, and `labels`.

        None is returned when the configured sequence length leaves
        no space for a valid teacher response.
    """

    # --------------------------------------------------------
    # Tokenize structural prompt components separately.
    # --------------------------------------------------------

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


    # ========================================================
    # TRUNCATE INSTRUCTION
    # ========================================================
    #
    # Reserve space inside the prompt budget for both formatting
    # prefixes before deciding how much of the original instruction
    # can be retained.
    # ========================================================

    max_instruction_tokens = max(
        1,

        max_prompt_tokens
        - len(
            prefix_ids
        )
        - len(
            suffix_ids
        ),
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


    # ========================================================
    # TOKENIZE TEACHER RESPONSE
    # ========================================================

    response_text = (
        response.strip()
    )


    response_ids = (
        _encode_without_special_tokens(
            tokenizer,
            response_text,
        )
    )


    # Explicitly terminate the teacher response when the tokenizer
    # defines an EOS token.

    if (
        tokenizer.eos_token_id
        is not None
    ):

        response_ids.append(
            tokenizer.eos_token_id
        )


    # ========================================================
    # CALCULATE RESPONSE CAPACITY
    # ========================================================
    #
    # The overall sequence must remain within max_train_length.
    # A BOS token, when present, also consumes one position.
    # ========================================================

    max_response_tokens = (
        max_train_length
        - len(
            prompt_ids
        )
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


    # ========================================================
    # BUILD MODEL INPUT AND TRAINING LABELS
    # ========================================================

    input_ids = []

    labels = []


    # The optional BOS token is part of the model input but is not
    # used as a supervised target.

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


    # Prompt tokens condition the student model but do not
    # contribute to the loss.

    input_ids.extend(
        prompt_ids
    )


    labels.extend(
        [-100]
        * len(
            prompt_ids
        )
    )


    # Teacher response tokens are both input tokens and supervised
    # prediction targets.

    input_ids.extend(
        response_ids
    )


    labels.extend(
        response_ids
    )


    attention_mask = (
        [1]
        * len(
            input_ids
        )
    )


    # ========================================================
    # PAD TO FIXED TRAINING LENGTH
    # ========================================================

    pad_length = (
        max_train_length
        - len(
            input_ids
        )
    )


    if pad_length < 0:

        # Defensive truncation. The earlier token budgeting should
        # normally keep the sequence within the configured length.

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


        # Padding must not contribute to language-model loss.

        labels.extend(
            [-100]
            * pad_length
        )


        attention_mask.extend(
            [0]
            * pad_length
        )


    # ========================================================
    # ENSURE A SUPERVISED TARGET EXISTS
    # ========================================================
    #
    # An example containing only -100 labels would contribute no
    # training signal and is therefore discarded.
    # ========================================================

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
# BUILD TRAINING DATASET
# ============================================================

def build_training_dataset(
    synthetic_data,
    student_model_id,
    max_prompt_tokens=128,
    max_train_length=256,
    student_revision=None,
):
    """
    Convert teacher-generated instruction/response pairs into a
    tokenized Hugging Face Dataset for student training.

    Parameters
    ----------
    synthetic_data:
        Iterable containing records with `instruction` and `output`
        fields generated by the teacher model.

    student_model_id:
        Hugging Face identifier of the selected student model. Its
        tokenizer is used so training data matches the student's
        vocabulary and tokenization scheme.

    max_prompt_tokens:
        Maximum token budget allocated to the formatted instruction.

    max_train_length:
        Fixed total sequence length used during training.

    student_revision:
        Commit SHA of the student repository. The tokenizer is loaded
        at this revision so that it matches the student weights loaded
        later by the distiller. None loads the current version.

    Returns
    -------
    tuple
        `(dataset, tokenizer)` containing the tokenized Hugging Face
        dataset and configured student tokenizer.

    Raises
    ------
    RuntimeError
        If the tokenizer has neither a padding nor EOS token, or if
        no valid training examples can be produced.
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
        f"{student_model_id} "
        f"(revision: {student_revision or 'current'})"
    )


    tokenizer = (
        AutoTokenizer
        .from_pretrained(
            student_model_id,
            revision=student_revision,
        )
    )


    # ========================================================
    # PAD TOKEN CONFIGURATION
    # ========================================================
    #
    # Some causal-LM tokenizers do not provide a dedicated padding
    # token. In that case the EOS token is safely reused for fixed-
    # length batch padding.
    # ========================================================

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


    # ========================================================
    # TOKENIZE SYNTHETIC EXAMPLES
    # ========================================================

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