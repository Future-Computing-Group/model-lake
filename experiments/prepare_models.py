"""
Prepare the comparison models for the runtime-signal experiment.

Run from the project root:

    python -m experiments.prepare_models

The script creates four model folders under `distilled_models/`:

    experiment-base-smollm2-135m     SmolLM2-135M without distillation
    experiment-base-smollm2-360m     SmolLM2-360M without distillation
    experiment-degraded-135m-mild    135M student, mild weight noise
    experiment-degraded-135m-strong  135M student, strong weight noise

The folders are placed under `distilled_models/` only because the
deployment layer accepts artifacts from that directory. They are not
distillations. Each folder contains an `experiment_model.json` file
that states what the model is and how it was made, so these models
can never be mistaken for distilled students.

At the end, the script prints one sample answer from every model of
the experiment, generated in the same way as by the deployed model
server. This is a quick check that the mild model still produces text
and that the strong model is clearly damaged.

Existing folders are kept. Use `--force` to recreate them.
"""

import argparse
import json
import shutil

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
    get_hub_model_revision,
)

from experiments import config


# ============================================================
# HELPERS
# ============================================================

def utc_now_iso():
    """
    Return the current UTC time as an ISO-8601 string.
    """

    return datetime.now(
        timezone.utc
    ).isoformat()


def write_record(
    folder,
    record,
):
    """
    Store the description of an experiment model in its folder.
    """

    record["created_at"] = utc_now_iso()

    with (folder / "experiment_model.json").open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            record,
            handle,
            indent=2,
        )


def prepare_folder(
    folder,
    force,
):
    """
    Decide whether a model folder has to be (re)created.

    Returns True when the model should be created.
    """

    if folder.exists() and not force:

        print(
            f"Exists, kept: {folder.name}"
        )

        return False


    if folder.exists():

        shutil.rmtree(
            folder
        )


    folder.mkdir(
        parents=True,
    )

    return True


# ============================================================
# BASE MODELS
# ============================================================

def prepare_base_model(
    label,
    model_id,
    force,
):
    """
    Save an undistilled base model as a deployable artifact.

    The model is loaded at a fixed Hugging Face revision, and the
    revision is recorded, so the baseline can be reproduced exactly.
    """

    folder = (
        config.DISTILLED_MODELS_DIR
        / config.MODELS[label]
    )


    if not prepare_folder(
        folder,
        force,
    ):

        return


    revision = get_hub_model_revision(
        model_id
    )


    print(
        f"Saving {model_id} at revision {revision} "
        f"to {folder.name}"
    )


    # FP32 matches the precision used by the model server.

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=torch.float32,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
    )


    model.save_pretrained(
        folder
    )

    tokenizer.save_pretrained(
        folder
    )


    write_record(
        folder,
        {
            "label": label,
            "kind": "baseline",
            "description": (
                "Base model without distillation, saved for the "
                "runtime-signal experiment."
            ),
            "source_model": model_id,
            "source_revision": revision,
        },
    )


# ============================================================
# DAMAGED MODELS
# ============================================================

def prepare_degraded_model(
    label,
    noise_level,
    force,
):
    """
    Create a deliberately damaged copy of the 135M student.

    Gaussian noise is added to the MLP weights of every layer. The
    noise standard deviation equals `noise_level` times the standard
    deviation of the weight matrix it is added to, so the damage is
    comparable across layers of different scale.
    """

    folder = (
        config.DISTILLED_MODELS_DIR
        / config.MODELS[label]
    )


    # A folder made with a different noise level (for example from an
    # earlier run) is recreated, so the deployed model always matches
    # DAMAGE_LEVELS in config.py.

    record_path = folder / "experiment_model.json"

    if record_path.exists() and not force:

        stored_level = json.loads(
            record_path.read_text(encoding="utf-8")
        ).get("noise_level")

        if stored_level != noise_level:

            print(
                f"{folder.name} was made with noise level "
                f"{stored_level}; recreating with {noise_level}."
            )

            force = True


    if not prepare_folder(
        folder,
        force,
    ):

        return


    source = (
        config.DISTILLED_MODELS_DIR
        / config.STUDENT_135M_JOB
    )


    if not (source / "config.json").exists():

        raise FileNotFoundError(
            f"Student artifact not found: {source}"
        )


    print(
        f"Creating {folder.name} from {source.name} "
        f"with noise level {noise_level}"
    )


    model = AutoModelForCausalLM.from_pretrained(
        source,
        torch_dtype=torch.float32,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        source
    )


    # A dedicated generator makes the noise identical on every run.

    generator = torch.Generator().manual_seed(
        config.DAMAGE_SEED
    )


    damaged_tensors = 0


    with torch.no_grad():

        for name, parameter in model.named_parameters():

            is_mlp_weight = (
                name.endswith("weight")
                and any(
                    layer in name
                    for layer in config.DAMAGED_LAYER_NAMES
                )
            )


            if not is_mlp_weight:

                continue


            noise = torch.randn(
                parameter.shape,
                generator=generator,
                dtype=parameter.dtype,
            )


            parameter.add_(
                noise
                * noise_level
                * parameter.std()
            )


            damaged_tensors += 1


    if damaged_tensors == 0:

        raise RuntimeError(
            "No MLP weights were found. Check "
            "DAMAGED_LAYER_NAMES in experiments/config.py."
        )


    model.save_pretrained(
        folder
    )

    tokenizer.save_pretrained(
        folder
    )


    write_record(
        folder,
        {
            "label": label,
            "kind": "degraded",
            "description": (
                "Deliberately damaged copy of a distilled student, "
                "created for the runtime-signal experiment."
            ),
            "source_artifact": config.STUDENT_135M_JOB,
            "noise_level": noise_level,
            "noise_seed": config.DAMAGE_SEED,
            "damaged_layers": list(
                config.DAMAGED_LAYER_NAMES
            ),
            "damaged_tensors": damaged_tensors,
        },
    )


# ============================================================
# SAMPLE ANSWERS
# ============================================================

def print_sample_answers():
    """
    Print one answer from every experiment model.

    The prompt, the instruction format and the sampling settings are
    the same as those of the deployed model server.
    """

    question = config.wrap_question(
        "What is machine learning?"
    )


    prompt = config.student_prompt(
        question
    )


    print(
        "\nSample answers to 'What is machine learning?'\n"
    )


    for label, folder_name in config.MODELS.items():

        folder = (
            config.DISTILLED_MODELS_DIR
            / folder_name
        )


        if not folder.exists():

            print(
                f"[{label}] missing: {folder}"
            )

            continue


        tokenizer = AutoTokenizer.from_pretrained(
            folder
        )

        model = AutoModelForCausalLM.from_pretrained(
            folder,
            torch_dtype=torch.float32,
        )

        model.eval()


        inputs = tokenizer(
            prompt,
            return_tensors="pt",
        )


        torch.manual_seed(
            0
        )


        with torch.inference_mode():

            output = model.generate(
                **inputs,
                max_new_tokens=config.MAX_NEW_TOKENS,
                do_sample=True,
                temperature=config.TEMPERATURE,
                top_p=config.TOP_P,
                repetition_penalty=config.REPETITION_PENALTY,
                pad_token_id=(
                    tokenizer.pad_token_id
                    or tokenizer.eos_token_id
                ),
            )


        answer = tokenizer.decode(
            output[
                0,
                inputs["input_ids"].shape[1]:
            ],
            skip_special_tokens=True,
        ).strip()


        print(
            f"[{label}]\n{answer}\n"
        )


        del model


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Prepare base and damaged models for the "
            "runtime-signal experiment."
        )
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Recreate model folders that already exist.",
    )

    parser.add_argument(
        "--skip-samples",
        action="store_true",
        help="Do not print the sample answers at the end.",
    )

    args = parser.parse_args()


    prepare_base_model(
        "base-135m",
        config.BASE_135M_MODEL,
        args.force,
    )

    prepare_base_model(
        "base-360m",
        config.BASE_360M_MODEL,
        args.force,
    )


    for label, level in config.DAMAGE_LEVELS.items():

        prepare_degraded_model(
            label,
            level,
            args.force,
        )


    if not args.skip_samples:

        print_sample_answers()


    print(
        "\nModels are ready. Next step: "
        "python -m experiments.deploy A"
    )


if __name__ == "__main__":

    main()
