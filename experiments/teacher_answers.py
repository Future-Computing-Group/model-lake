"""
Generate teacher answers to the evaluation questions.

Run from the project root (a GPU is used when available):

    python -m experiments.teacher_answers

Why
---
The evaluation worker compares every student with Llama 3.2 3B, which
is not the teacher of the students. The similarity to Llama therefore
does not show how faithfully a student reproduces its own teacher.

This script asks the teacher (TinyLlama-1.1B-Chat) each of the ten
evaluation questions several times. `analyse.py` then compares every
stored student answer with the teacher answers to the same question,
which gives a second, teacher-based reference for the same rows.

The teacher is not deployed on Minikube because its FP32 weights do
not fit into the 4 GiB memory limit of a model-server Pod.

How the answers are produced
----------------------------
- The question is wrapped exactly as by the evaluation worker.
- The teacher receives it through its own chat template, as during
  distillation (`teacher_generator.build_teacher_input`).
- Sampling uses the settings of the student model server
  (temperature 0.6, top-p 0.9, repetition penalty 1.1) and the same
  limit of 60 new tokens, so teacher and student answers are
  generated under the same conditions.
- The teacher is loaded at the revision stored in the Model Lake
  catalog, or at the current revision if the catalog has none, and
  the revision is written to the output file.

Output: experiments/output/teacher_answers.json
"""

import json

from datetime import (
    datetime,
    timezone,
)

import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from distillation.provenance import (
    get_catalog_commit_hash,
    get_hub_model_revision,
)

from distillation.teacher_generator import (
    build_teacher_input,
)

from evaluation.prompts import (
    PROMPTS,
)

from experiments import config


def resolve_teacher_revision():
    """
    Return `(revision, source)` for the teacher.
    """

    catalog_revision = get_catalog_commit_hash(
        config.TEACHER_MODEL
    )


    if catalog_revision:

        try:

            return (
                get_hub_model_revision(
                    config.TEACHER_MODEL,
                    revision=catalog_revision,
                ),
                "catalog",
            )


        except Exception as exc:

            print(
                f"Catalog revision not available: {exc}"
            )


    return (
        get_hub_model_revision(
            config.TEACHER_MODEL
        ),
        "huggingface_current",
    )


def main():

    revision, revision_source = resolve_teacher_revision()


    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


    print(
        f"Teacher: {config.TEACHER_MODEL} @ {revision} "
        f"({revision_source}) on {device}"
    )


    tokenizer = AutoTokenizer.from_pretrained(
        config.TEACHER_MODEL,
        revision=revision,
    )


    # FP16 on the GPU, as in teacher generation during distillation.

    model = AutoModelForCausalLM.from_pretrained(
        config.TEACHER_MODEL,
        revision=revision,
        torch_dtype=(
            torch.float16
            if device == "cuda"
            else torch.float32
        ),
    ).to(
        device
    )

    model.eval()


    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )


    # One fixed seed for the whole run makes the answers repeatable.

    torch.manual_seed(
        config.TEACHER_SEED
    )


    answers = {}


    for prompt in PROMPTS:

        formatted = build_teacher_input(
            tokenizer,
            config.wrap_question(
                prompt["text"]
            ),
        )


        inputs = tokenizer(
            formatted,
            return_tensors="pt",
        ).to(
            device
        )


        input_length = inputs["input_ids"].shape[1]


        samples = []


        for _ in range(
            config.TEACHER_SAMPLES_PER_QUESTION
        ):

            with torch.inference_mode():

                output = model.generate(
                    **inputs,
                    max_new_tokens=config.MAX_NEW_TOKENS,
                    do_sample=True,
                    temperature=config.TEMPERATURE,
                    top_p=config.TOP_P,
                    repetition_penalty=config.REPETITION_PENALTY,
                    pad_token_id=pad_token_id,
                )


            samples.append(
                tokenizer.decode(
                    output[0, input_length:],
                    skip_special_tokens=True,
                ).strip()
            )


        answers[
            prompt["id"]
        ] = samples


        print(
            f"{prompt['id']}: {samples[0][:80]}..."
        )


    result = {
        "teacher_model": config.TEACHER_MODEL,
        "teacher_revision": revision,
        "teacher_revision_source": revision_source,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "settings": {
            "max_new_tokens": config.MAX_NEW_TOKENS,
            "temperature": config.TEMPERATURE,
            "top_p": config.TOP_P,
            "repetition_penalty": config.REPETITION_PENALTY,
            "samples_per_question": (
                config.TEACHER_SAMPLES_PER_QUESTION
            ),
            "seed": config.TEACHER_SEED,
            "device": device,
        },
        "answers": answers,
    }


    config.OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    config.TEACHER_ANSWERS_FILE.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


    print(
        f"\nSaved: {config.TEACHER_ANSWERS_FILE}"
    )


if __name__ == "__main__":

    main()
