"""
Student-model training for Model Lake distillation.

This module fine-tunes a lightweight causal language model using
synthetic responses produced earlier by a selected teacher model.

The implementation uses sequence-level synthetic-response
distillation:

    Teacher model
        ↓
    generates target responses
        ↓
    instruction/response training dataset
        ↓
    student causal-LM fine-tuning
        ↓
    distilled student model

This is different from logit-level knowledge distillation. The
student does not directly optimize against teacher logits or hidden
states. Instead, the teacher's generated text acts as the supervised
training target.

The module also:

- reports Hugging Face Trainer progress back to the pipeline,
- manages GPU memory,
- uses FP16 mixed-precision training when CUDA is available,
- stores the model/tokenizer artifact,
- and writes a `distillation.json` provenance record describing
  how the resulting model was produced.

Since the revision-pinning update, the provenance record also stores
the exact revisions of the teacher, the student base model and the
prompt dataset, SHA-256 hashes of the synthetic dataset and of the
saved artifact, and the software environment and Git commit of the
code that ran the job (see `provenance.py`).
"""

import gc
import json

from datetime import (
    datetime,
    timezone,
)

import torch

from transformers import (
    AutoModelForCausalLM,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    default_data_collator,
)

from utils import (
    PROJECT_ROOT,
)

from .provenance import (
    collect_environment,
    hash_artifact,
    sha256_file,
)


# ============================================================
# ARTIFACT PATH
# ============================================================
#
# Each completed job receives its own directory under
# `distilled_models/<job_id>`.
#
# This directory later becomes the artifact consumed by the
# deployment module.
# ============================================================

DISTILLED_MODELS_DIR = (
    PROJECT_ROOT
    / "distilled_models"
)


DISTILLED_MODELS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# TIME HELPER
# ============================================================

def utc_now_iso():
    """
    Return the current UTC timestamp in ISO format.
    """

    return (
        datetime.now(
            timezone.utc
        )
        .isoformat()
    )


# ============================================================
# MEMORY CLEANUP
# ============================================================

def cleanup_memory():
    """
    Release unused Python and CUDA memory where possible.

    Distillation involves loading and training transformer models,
    which can consume most of the available GPU memory. Explicit
    cleanup is therefore performed before loading the student and
    again after training completes.
    """

    gc.collect()


    if torch.cuda.is_available():

        torch.cuda.empty_cache()


        try:

            torch.cuda.ipc_collect()

        except Exception:

            # ipc_collect is not required on every CUDA setup.

            pass


# ============================================================
# TRAINING PROGRESS CALLBACK
# ============================================================

class DistillationProgressCallback(
    TrainerCallback
):
    """
    Bridge Hugging Face Trainer progress to the Model Lake pipeline.

    Hugging Face Trainer reports training progress through callback
    events. This adapter converts the current global training step
    into a normalized fraction between 0.0 and 1.0.

    The caller-provided callback can then persist that information,
    for example in the distillation SQLite job record displayed by
    the Streamlit dashboard.
    """

    def __init__(
        self,
        callback=None,
    ):

        self.callback = (
            callback
        )


    def on_log(
        self,
        args,
        state,
        control,
        logs=None,
        **kwargs,
    ):
        """
        Forward Trainer logging events and associated metrics.
        """

        if self.callback is None:

            return


        if not state.max_steps:

            return


        fraction = min(
            1.0,

            state.global_step
            / state.max_steps,
        )


        self.callback(
            fraction,
            logs or {},
        )


    def on_step_end(
        self,
        args,
        state,
        control,
        **kwargs,
    ):
        """
        Forward step-level progress even when no metrics are logged.
        """

        if self.callback is None:

            return


        if not state.max_steps:

            return


        fraction = min(
            1.0,

            state.global_step
            / state.max_steps,
        )


        self.callback(
            fraction,
            {},
        )


# ============================================================
# LOAD STUDENT MODEL
# ============================================================

def load_student_model(
    student_model_id: str,
    revision=None,
):
    """
    Load the trainable student model in FP32.

    The model parameters are intentionally loaded in full FP32.
    Hugging Face Trainer/Accelerate controls FP16 mixed-precision
    separately when CUDA is available.

    This separation avoids datatype conflicts between BF16 model
    parameters and FP16 GradScaler operations that occurred during
    earlier prototype development.

    Parameters
    ----------
    student_model_id:
        Hugging Face model identifier.

    revision:
        Commit SHA of the student repository. None loads the current
        version.

    Returns
    -------
    PreTrainedModel
        Student causal language model ready for fine-tuning.
    """

    print(
        "Loading student model..."
    )


    print(
        "Student parameters will be loaded in FP32."
    )


    print(
        "FP16 mixed-precision will be handled by Trainer."
    )


    model = (
        AutoModelForCausalLM
        .from_pretrained(

            student_model_id,

            # Same pinned revision as the student tokenizer.

            revision=revision,

            torch_dtype=torch.float32,
        )
    )


    return model


# ============================================================
# DISTILL MODEL
# ============================================================

def distill_model(
    student_model_id,
    train_dataset,
    tokenizer,
    job_id,
    teacher_model_id,
    synthetic_dataset_path,
    epochs=1,
    learning_rate=5e-5,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    seed=42,
    progress_callback=None,
    revisions=None,
):
    """
    Fine-tune a lightweight student model using synthetic responses
    generated by a selected teacher model.

    Parameters
    ----------
    student_model_id:
        Hugging Face identifier of the student model.

    train_dataset:
        Response-only tokenized dataset created by dataset_builder.

    tokenizer:
        Tokenizer associated with the student model.

    job_id:
        Model Lake distillation job identifier. It is also used as
        the output artifact directory name.

    teacher_model_id:
        Hugging Face identifier of the teacher model whose generated
        responses produced the synthetic dataset.

    synthetic_dataset_path:
        Location of the teacher-generated dataset. The path is
        recorded in the resulting provenance information.

    epochs:
        Number of student fine-tuning epochs.

    learning_rate:
        Optimizer learning rate.

    per_device_train_batch_size:
        Number of examples trained simultaneously on each device.

    gradient_accumulation_steps:
        Number of mini-batches accumulated before each optimizer
        update.

    seed:
        Random seed for reproducible training behavior.

    progress_callback:
        Optional callback used to expose normalized training progress
        and Trainer metrics to the surrounding pipeline.

    revisions:
        Optional dictionary returned by
        `provenance.resolve_job_revisions()`. When given, the student
        is loaded at the pinned `student_revision`, and the revisions
        are stored in the provenance record.

    Returns
    -------
    tuple
        `(artifact_dir, training_summary)`.

        artifact_dir:
            Directory containing the distilled model and tokenizer.

        training_summary:
            Dictionary describing the teacher/student relationship,
            training configuration, artifact location, precision,
            and resulting Trainer metrics.
    """

    print(
        "\n"
        + "=" * 60
    )


    print(
        "STEP 3 - STUDENT DISTILLATION"
    )


    print(
        "=" * 60
    )


    print(
        f"Teacher model: "
        f"{teacher_model_id}"
    )


    print(
        f"Student model: "
        f"{student_model_id}"
    )


    print(
        f"Training examples: "
        f"{len(train_dataset)}"
    )


    print(
        f"Epochs: "
        f"{epochs}"
    )


    print(
        f"Learning rate: "
        f"{learning_rate}"
    )


    print(
        f"Batch size: "
        f"{per_device_train_batch_size}"
    )


    print(
        f"Gradient accumulation steps: "
        f"{gradient_accumulation_steps}"
    )


    # ========================================================
    # RANDOM SEED
    # ========================================================

    torch.manual_seed(
        seed
    )


    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )


    # ========================================================
    # PRE-TRAINING MEMORY CLEANUP
    # ========================================================

    cleanup_memory()


    # ========================================================
    # ARTIFACT DIRECTORIES
    # ========================================================
    #
    # The final deployable model is stored directly under the
    # job-specific artifact directory. Hugging Face Trainer uses
    # a nested temporary/output directory for its own state.
    # ========================================================

    artifact_dir = (
        DISTILLED_MODELS_DIR
        / job_id
    )


    trainer_output_dir = (
        artifact_dir
        / "trainer"
    )


    artifact_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    trainer_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    print(
        f"Artifact directory: "
        f"{artifact_dir}"
    )


    # ========================================================
    # LOAD STUDENT MODEL
    # ========================================================

    student_revision = (
        revisions.get(
            "student_revision"
        )
        if revisions
        else None
    )


    model = (
        load_student_model(
            student_model_id,
            revision=student_revision,
        )
    )


    # ========================================================
    # TOKEN CONFIGURATION
    # ========================================================

    if tokenizer.pad_token_id is None:

        if tokenizer.eos_token_id is None:

            raise RuntimeError(
                "Student tokenizer does not define either "
                "a pad token or an EOS token."
            )


        tokenizer.pad_token = (
            tokenizer.eos_token
        )


    model.config.pad_token_id = (
        tokenizer.pad_token_id
    )


    # Disable generation cache during training because it is not
    # required for gradient-based optimization and consumes
    # additional memory.

    if hasattr(
        model.config,
        "use_cache",
    ):

        model.config.use_cache = False


    # ========================================================
    # TRAINING PRECISION
    # ========================================================
    #
    # Student parameters themselves remain FP32.
    #
    # When CUDA is available, Trainer performs the appropriate
    # forward/backward operations using FP16 mixed precision.
    # ========================================================

    use_cuda = (
        torch.cuda.is_available()
    )


    use_fp16 = (
        use_cuda
    )


    print(
        f"CUDA available: "
        f"{use_cuda}"
    )


    print(
        f"Trainer FP16 enabled: "
        f"{use_fp16}"
    )


    print(
        "Trainer BF16 enabled: False"
    )


    # ========================================================
    # HUGGING FACE TRAINING ARGUMENTS
    # ========================================================

    training_args = (
        TrainingArguments(

            output_dir=str(
                trainer_output_dir
            ),

            num_train_epochs=float(
                epochs
            ),

            learning_rate=float(
                learning_rate
            ),

            per_device_train_batch_size=int(
                per_device_train_batch_size
            ),

            gradient_accumulation_steps=int(
                gradient_accumulation_steps
            ),

            logging_strategy="steps",

            logging_steps=1,

            # The Model Lake saves the final artifact explicitly,
            # so intermediate Trainer checkpoints are disabled.

            save_strategy="no",

            # No external Trainer integrations such as WandB are
            # used by this prototype.

            report_to=[],

            fp16=use_fp16,

            bf16=False,

            seed=int(
                seed
            ),

            data_seed=int(
                seed
            ),

            remove_unused_columns=False,

            dataloader_pin_memory=use_cuda,
        )
    )


    # ========================================================
    # PROGRESS CALLBACK
    # ========================================================

    callbacks = []


    if progress_callback is not None:

        callbacks.append(
            DistillationProgressCallback(
                callback=progress_callback
            )
        )


    # ========================================================
    # TRAINER
    # ========================================================

    trainer = Trainer(

        model=model,

        args=training_args,

        train_dataset=train_dataset,

        data_collator=(
            default_data_collator
        ),

        callbacks=callbacks,
    )


    # ========================================================
    # TRAIN STUDENT
    # ========================================================

    print(
        "Starting student training..."
    )


    train_result = (
        trainer.train()
    )


    print(
        "Training completed."
    )


    # ========================================================
    # TRAINING METRICS
    # ========================================================

    training_metrics = dict(
        train_result.metrics
    )


    print(
        "Training metrics:"
    )


    print(
        training_metrics
    )


    # ========================================================
    # SAVE DISTILLED MODEL ARTIFACT
    # ========================================================
    #
    # Both the student weights/configuration and tokenizer are
    # stored together so the deployment module can later load
    # this directory directly.
    # ========================================================

    print(
        "Saving distilled model..."
    )


    trainer.save_model(
        str(
            artifact_dir
        )
    )


    tokenizer.save_pretrained(
        str(
            artifact_dir
        )
    )


    # ========================================================
    # RESTORE INFERENCE CONFIGURATION
    # ========================================================

    if hasattr(
        model.config,
        "use_cache",
    ):

        model.config.use_cache = True


        model.config.save_pretrained(
            str(
                artifact_dir
            )
        )


    # ========================================================
    # BUILD TRAINING / PROVENANCE SUMMARY
    # ========================================================
    #
    # This document captures the parent teacher model, student base
    # model, transformation type, training configuration, source
    # synthetic dataset, output artifact, precision, and metrics.
    #
    # It provides the lineage/provenance link between the source
    # teacher and the derived Model Lake model.
    # ========================================================

    training_summary = {

        "job_id":
            job_id,

        "created_at":
            utc_now_iso(),

        "teacher_model":
            teacher_model_id,

        "student_model":
            student_model_id,

        "student_base_model":
            student_model_id,

        "distillation_type": (
            "sequence-level "
            "synthetic-response distillation"
        ),

        "training_examples":
            len(
                train_dataset
            ),

        "epochs":
            float(
                epochs
            ),

        "learning_rate":
            float(
                learning_rate
            ),

        "per_device_train_batch_size":
            int(
                per_device_train_batch_size
            ),

        "gradient_accumulation_steps":
            int(
                gradient_accumulation_steps
            ),

        "synthetic_dataset_path":
            str(
                synthetic_dataset_path
            ),

        "artifact_path":
            str(
                artifact_dir
            ),

        "precision": (
            "fp16"
            if use_fp16
            else "fp32"
        ),

        "metrics":
            training_metrics,
    }


    # ========================================================
    # EXACT PROVENANCE
    # ========================================================
    #
    # The fields above identify the teacher and the student only by
    # name. The fields below identify the exact versions:
    #
    # - revisions: commit SHAs of the teacher, the student base
    #   model and the prompt dataset that were actually loaded,
    # - synthetic_dataset_sha256: hash of the generated training
    #   data file,
    # - artifact: hash of every deployable file of the student and
    #   one combined hash of the whole artifact,
    # - environment: library versions and the Git commit of the
    #   Model Lake code that ran the job.
    #
    # The artifact is hashed after all files have been saved and
    # before distillation.json is written.
    # ========================================================

    training_summary[
        "revisions"
    ] = revisions


    training_summary[
        "synthetic_dataset_sha256"
    ] = sha256_file(
        synthetic_dataset_path
    )


    training_summary[
        "artifact"
    ] = hash_artifact(
        artifact_dir
    )


    training_summary[
        "environment"
    ] = collect_environment()


    # ========================================================
    # SAVE DISTILLATION PROVENANCE
    # ========================================================
    #
    # Keeping this file beside the model artifact ensures that
    # someone receiving the distilled model can also determine how
    # it was derived.
    # ========================================================

    provenance_path = (
        artifact_dir
        / "distillation.json"
    )


    with provenance_path.open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            training_summary,
            handle,
            indent=2,
            ensure_ascii=False,
            default=str,
        )


    print(
        "Distillation provenance saved to:"
    )


    print(
        provenance_path
    )


    print(
        "Distilled model saved to:"
    )


    print(
        artifact_dir
    )


    # ========================================================
    # FINAL PROGRESS UPDATE
    # ========================================================

    if progress_callback is not None:

        progress_callback(
            1.0,
            training_metrics,
        )


    # ========================================================
    # MEMORY CLEANUP
    # ========================================================

    del trainer

    del model


    cleanup_memory()


    return (
        artifact_dir,
        training_summary,
    )