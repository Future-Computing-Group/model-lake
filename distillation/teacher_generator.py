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
# PATHS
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
# SOURCE DATASET
# ============================================================

PROMPT_DATASET_ID = (
    "trl-lib/ultrafeedback-prompt"
)


# ============================================================
# LOAD PROMPTS
# ============================================================

def load_teacher_prompts(
    num_samples: int,
    seed: int = 42,
):
    """
    Load instruction prompts used to query the teacher.
    """

    print(
        f"Loading prompt dataset: "
        f"{PROMPT_DATASET_ID}"
    )


    dataset = load_dataset(
        PROMPT_DATASET_ID,
        split="train",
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


        if isinstance(
            prompt,
            list,
        ):

            # Some datasets may expose chat messages.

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
                        str(message)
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


    if len(prompts) < num_samples:

        raise RuntimeError(
            f"Prompt dataset contains only "
            f"{len(prompts)} usable prompts, "
            f"but {num_samples} were requested."
        )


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
    Format an instruction for the selected teacher.

    Uses the model chat template when supported.
    """

    messages = [
        {
            "role": "user",
            "content": instruction,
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
):
    """
    Generate synthetic responses from the selected teacher.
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
        f"Requested samples: "
        f"{num_samples}"
    )


    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


    print(
        f"Teacher device: {device}"
    )


    # --------------------------------------------------------
    # TOKENIZER
    # --------------------------------------------------------

    print(
        "Loading teacher tokenizer..."
    )


    tokenizer = (
        AutoTokenizer.from_pretrained(
            teacher_model_id
        )
    )


    if (
        tokenizer.pad_token
        is None
        and tokenizer.eos_token
        is not None
    ):

        tokenizer.pad_token = (
            tokenizer.eos_token
        )


    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    print(
        "Loading teacher model..."
    )


    if (
        device == "cuda"
    ):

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
            torch_dtype=dtype,
        )
    )


    model.to(
        device
    )

    model.eval()


    # --------------------------------------------------------
    # PROMPTS
    # --------------------------------------------------------

    prompts = load_teacher_prompts(
        num_samples=num_samples,
        seed=seed,
    )


    synthetic_data = []


    # --------------------------------------------------------
    # GENERATION LOOP
    # --------------------------------------------------------

    for index, instruction in enumerate(
        prompts,
        start=1,
    ):

        print(
            f"Generating teacher response "
            f"{index}/{num_samples}..."
        )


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
            key: value.to(
                device
            )
            for key, value
            in encoded.items()
        }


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


        # Sampling only makes sense above temperature zero.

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


        with torch.no_grad():

            generated = model.generate(
                **encoded,
                **generation_kwargs,
            )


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
            }
        )


        if (
            progress_callback
            is not None
        ):

            progress_callback(
                index,
                num_samples,
            )


    # --------------------------------------------------------
    # SAVE DATASET
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # CLEANUP
    # --------------------------------------------------------

    del model
    del tokenizer

    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()

    if (
        torch.cuda.is_available()
    ):

        torch.cuda.empty_cache()


    return (
        synthetic_data,
        output_path,
    )