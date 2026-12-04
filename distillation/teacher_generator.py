"""
Synthetic teacher-response generation for Model Lake distillation.

This module implements the first stage of the distillation workflow.

A collection of instruction prompts is sampled from the
`trl-lib/ultrafeedback-prompt` dataset. The selected teacher model is
then loaded from Hugging Face and used to generate one response for
each instruction.

The resulting instruction/response pairs form the synthetic dataset
used to train the smaller student model.

High-level flow:

    UltraFeedback prompts
            ↓
    Selected teacher model
            ↓
    Teacher-generated responses
            ↓
    Synthetic instruction/response dataset
            ↓
    data/distillation/synthetic/<job_id>.json

The synthetic dataset also preserves the teacher model identifier so
the derived student model can later be linked back to its source.

Revision pinning:

The teacher and the prompt dataset are loaded at fixed revisions
(commit SHAs) resolved by `provenance.resolve_job_revisions()` before
the job starts. Each synthetic record also stores the teacher
revision, so the training data identifies the exact teacher weights
that generated it.
"""

import json
import random

import torch

from datasets import (
    load_dataset,
)

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from utils import (
    PROJECT_ROOT,
)


# ============================================================
# SYNTHETIC DATA PATH
# ============================================================
#
# Every distillation job stores its generated teacher responses
# independently so that the training data used for a derived model
# remains available after training.
# ============================================================

SYNTHETIC_DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "distillation"
    / "synthetic"
)

SYNTHETIC_DATA_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# SOURCE PROMPT DATASET
# ============================================================
#
# This dataset provides the instructions sent to the selected
# teacher model. The teacher supplies the response portion used as
# the student's supervised training target.
# ============================================================

PROMPT_DATASET_ID = (
    "trl-lib/ultrafeedback-prompt"
)


# ============================================================
# LOAD TEACHER PROMPTS
# ============================================================

def load_teacher_prompts(
    num_samples: int,
    seed: int = 42,
    dataset_revision=None,
):
    """
    Load and sample instruction prompts for teacher generation.

    Parameters
    ----------
    num_samples:
        Number of instructions required for the distillation job.

    seed:
        Random seed used when shuffling the available prompts.

    dataset_revision:
        Commit SHA of the prompt dataset. When given, exactly this
        version of the dataset is loaded. None loads the current
        version, as in earlier versions of the platform.

    Returns
    -------
    list[str]
        Randomized subset of usable instruction prompts.

    Raises
    ------
    RuntimeError
        If the source dataset does not contain enough usable prompts.

    Notes
    -----
    The prompt field may contain either plain text or chat-style
    message structures. Both formats are normalized into a single
    text instruction before use.
    """

    print(
        f"Loading prompt dataset: "
        f"{PROMPT_DATASET_ID} "
        f"(revision: {dataset_revision or 'current'})"
    )


    # Loading a fixed revision keeps the sampled prompts identical
    # even if the dataset repository changes later.

    dataset = load_dataset(
        PROMPT_DATASET_ID,
        split="train",
        revision=dataset_revision,
    )


    prompts = []


    for item in dataset:

        prompt = (
            item.get(
                "prompt"
            )
        )


        if not prompt:

            continue


        # ----------------------------------------------------
        # Some prompt datasets may represent conversations as a
        # sequence of chat messages rather than one plain string.
        # Flatten those messages into one instruction.
        # ----------------------------------------------------

        if isinstance(
            prompt,
            list,
        ):

            pieces = []


            for message in prompt:

                if isinstance(
                    message,
                    dict,
                ):

                    content = (
                        message.get(
                            "content",
                            ""
                        )
                    )


                    if content:

                        pieces.append(
                            content
                        )


                else:

                    pieces.append(
                        str(
                            message
                        )
                    )


            prompt = "\n".join(
                pieces
            )


        prompt = str(
            prompt
        ).strip()


        if prompt:

            prompts.append(
                prompt
            )


    if len(
        prompts
    ) < num_samples:

        raise RuntimeError(
            f"Prompt dataset contains only "
            f"{len(prompts)} usable prompts, "
            f"but {num_samples} were requested."
        )


    # Use a local seeded Random instance so prompt sampling is
    # reproducible without modifying the application's global
    # random state.

    random.Random(
        seed
    ).shuffle(
        prompts
    )


    return prompts[
        :num_samples
    ]


# ============================================================
# BUILD TEACHER INPUT
# ============================================================

def build_teacher_input(
    tokenizer,
    instruction,
):
    """
    Format one instruction for the selected teacher model.

    When the tokenizer provides a chat template, the model-specific
    template is used. This is preferred because instruction-tuned
    models may require special control tokens or formatting.

    If no compatible chat template is available, the function falls
    back to a simple instruction/response format.
    """

    messages = [
        {
            "role":
                "user",

            "content":
                instruction,
        }
    ]


    try:

        formatted = (
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )


        return formatted


    except Exception:

        # Generic fallback for models that do not expose a usable
        # Hugging Face chat template.

        return (
            "### Instruction:\n"
            f"{instruction}\n\n"
            "### Response:\n"
        )


# ============================================================
# GENERATE TEACHER DATASET
# ============================================================

def generate_teacher_dataset(
    teacher_model_id: str,
    job_id: str,
    num_samples: int = 100,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_p: float = 0.9,
    seed: int = 42,
    progress_callback=None,
    teacher_revision=None,
    dataset_revision=None,
):
    """
    Generate the synthetic instruction/response dataset for one
    distillation job.

    Parameters
    ----------
    teacher_model_id:
        Hugging Face identifier of the selected teacher model.

    job_id:
        Model Lake distillation job identifier. It is also used to
        name the generated synthetic dataset.

    num_samples:
        Number of teacher responses requested.

    max_new_tokens:
        Maximum response length generated for each instruction.

    temperature:
        Sampling temperature used during teacher generation.
        A value greater than zero enables stochastic sampling.

    top_p:
        Nucleus-sampling probability used when sampling is enabled.

    seed:
        Seed used for deterministic prompt selection.

    progress_callback:
        Optional callback receiving `(current, total)` after each
        successfully processed generation step.

    teacher_revision:
        Commit SHA of the teacher repository. The tokenizer and the
        weights are both loaded at this revision. None loads the
        current version.

    dataset_revision:
        Commit SHA of the prompt dataset, passed to
        `load_teacher_prompts()`.

    Returns
    -------
    tuple
        `(synthetic_data, output_path)`

        synthetic_data:
            List of instruction/teacher-response records.

        output_path:
            JSON file containing the generated synthetic dataset.

    Raises
    ------
    RuntimeError
        If the teacher produces no usable responses.
    """

    print(
        "\n"
        + "=" * 60
    )


    print(
        "STEP 1 - TEACHER GENERATION"
    )


    print(
        "=" * 60
    )


    print(
        f"Teacher model: "
        f"{teacher_model_id}"
    )


    print(
        f"Teacher revision: "
        f"{teacher_revision or 'current'}"
    )


    print(
        f"Requested samples: "
        f"{num_samples}"
    )


    # ========================================================
    # SELECT EXECUTION DEVICE
    # ========================================================

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


    print(
        f"Teacher device: {device}"
    )


    # ========================================================
    # LOAD TEACHER TOKENIZER
    # ========================================================

    print(
        "Loading teacher tokenizer..."
    )


    # The tokenizer and the weights are loaded at the same pinned
    # revision so that they always belong together.

    tokenizer = (
        AutoTokenizer.from_pretrained(
            teacher_model_id,
            revision=teacher_revision,
        )
    )


    # Some causal language models do not define a separate padding
    # token. Reuse EOS when possible so generation can still pad
    # sequences safely.

    if (
        tokenizer.pad_token
        is None

        and tokenizer.eos_token
        is not None
    ):

        tokenizer.pad_token = (
            tokenizer.eos_token
        )


    # ========================================================
    # LOAD TEACHER MODEL
    # ========================================================

    print(
        "Loading teacher model..."
    )


    # Half precision reduces GPU memory consumption when CUDA is
    # available. CPU execution remains in FP32.

    if device == "cuda":

        dtype = (
            torch.float16
        )


    else:

        dtype = (
            torch.float32
        )


    model = (
        AutoModelForCausalLM
        .from_pretrained(
            teacher_model_id,
            revision=teacher_revision,
            torch_dtype=dtype,
        )
    )


    model.to(
        device
    )


    # Teacher generation is inference-only.

    model.eval()


    # ========================================================
    # LOAD SOURCE INSTRUCTIONS
    # ========================================================

    prompts = load_teacher_prompts(
        num_samples=num_samples,
        seed=seed,
        dataset_revision=dataset_revision,
    )


    synthetic_data = []


    # ========================================================
    # GENERATE TEACHER RESPONSES
    # ========================================================

    for index, instruction in enumerate(
        prompts,
        start=1,
    ):

        print(
            f"Generating teacher response "
            f"{index}/{num_samples}..."
        )


        # ----------------------------------------------------
        # Format the instruction according to the teacher's chat
        # conventions whenever possible.
        # ----------------------------------------------------

        formatted_prompt = (
            build_teacher_input(
                tokenizer,
                instruction,
            )
        )


        encoded = tokenizer(
            formatted_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )


        encoded = {

            key:
                value.to(
                    device
                )

            for key, value
            in encoded.items()
        }


        # The generated tensor contains both the original prompt
        # and newly generated tokens. Remember the prompt length so
        # only the teacher's newly generated response is decoded.

        input_length = (
            encoded[
                "input_ids"
            ]
            .shape[1]
        )


        generation_kwargs = {

            "max_new_tokens":
                max_new_tokens,

            "pad_token_id":
                tokenizer.pad_token_id,

            "eos_token_id":
                tokenizer.eos_token_id,
        }


        # ----------------------------------------------------
        # Enable probabilistic sampling only when temperature is
        # greater than zero. Otherwise generation is deterministic.
        # ----------------------------------------------------

        if (
            temperature
            and temperature > 0
        ):

            generation_kwargs.update(
                {
                    "do_sample":
                        True,

                    "temperature":
                        temperature,

                    "top_p":
                        top_p,
                }
            )


        else:

            generation_kwargs[
                "do_sample"
            ] = False


        # No gradients are required because this stage only uses
        # the teacher for inference.

        with torch.no_grad():

            generated = model.generate(
                **encoded,
                **generation_kwargs,
            )


        # Remove the original prompt portion and retain only the
        # newly generated teacher response.

        response_tokens = (
            generated[
                0,
                input_length:
            ]
        )


        output = tokenizer.decode(
            response_tokens,
            skip_special_tokens=True,
        ).strip()


        if not output:

            print(
                "Teacher produced an empty "
                "response. Skipping."
            )

            continue


        synthetic_data.append(
            {
                "instruction":
                    instruction,

                "output":
                    output,

                "teacher_model":
                    teacher_model_id,

                # Exact teacher weights that produced this response.

                "teacher_revision":
                    teacher_revision,
            }
        )


        if progress_callback is not None:

            progress_callback(
                index,
                num_samples,
            )


    # ========================================================
    # SAVE SYNTHETIC DATASET
    # ========================================================

    if not synthetic_data:

        raise RuntimeError(
            "Teacher produced no usable "
            "synthetic responses."
        )


    output_path = (
        SYNTHETIC_DATA_DIR
        / f"{job_id}.json"
    )


    with output_path.open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            synthetic_data,
            handle,
            indent=2,
            ensure_ascii=False,
        )


    print(
        f"Generated {len(synthetic_data)} "
        f"teacher responses."
    )


    print(
        "Synthetic dataset saved to:"
    )


    print(
        output_path
    )


    # ========================================================
    # RELEASE TEACHER RESOURCES
    # ========================================================
    #
    # The teacher is no longer required once all responses have
    # been generated. Releasing it here makes GPU memory available
    # for the student-training stage.
    # ========================================================

    del model

    del tokenizer


    torch.cuda.empty_cache()

    torch.cuda.ipc_collect()


    if torch.cuda.is_available():

        torch.cuda.empty_cache()


    return (
        synthetic_data,
        output_path,
    )