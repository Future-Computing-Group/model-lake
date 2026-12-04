"""
End-to-end orchestration of one Model Lake distillation job.

This module connects the individual distillation stages into one
managed lifecycle.

A distillation job progresses through:

    0. Revision resolution
    1. Teacher response generation
    2. Student dataset preparation
    3. Student fine-tuning
    4. Artifact finalization

Stage 0 fixes the exact commit SHAs of the teacher, the student base
model and the prompt dataset before anything is loaded. The same
revisions are passed to every later stage, so one job cannot mix
versions, and they are stored in the provenance record.

The job configuration is loaded from SQLite rather than passed
directly from the dashboard. This allows the long-running pipeline
to execute independently inside a background process.

During execution, the pipeline continuously updates:

- job status,
- overall progress,
- current processing stage,
- synthetic dataset path,
- distilled model artifact path,
- training summary,
- timestamps,
- and error information.

These database updates allow the Streamlit dashboard to monitor a
background distillation process without directly controlling the
training code.
"""

import gc
import traceback

import torch

from .database import (
    get_distillation_job,
    job_to_config,
    update_distillation_job,
    utc_now_iso,
)

from .dataset_builder import (
    build_training_dataset,
)

from .distiller import (
    distill_model,
)

from .provenance import (
    resolve_job_revisions,
)

from .teacher_generator import (
    PROMPT_DATASET_ID,
    generate_teacher_dataset,
)


# ============================================================
# MEMORY CLEANUP
# ============================================================

def cleanup_memory():
    """
    Release Python and CUDA memory where possible.

    The teacher-generation and student-training stages can each use
    substantial memory. Cleanup between stages reduces the chance
    that unused objects from the previous stage remain allocated.
    """

    gc.collect()


    if torch.cuda.is_available():

        torch.cuda.empty_cache()


# ============================================================
# RUN DISTILLATION JOB
# ============================================================

def run_distillation_job(
    job_id: str,
):
    """
    Execute one complete persisted distillation job.

    Parameters
    ----------
    job_id:
        Identifier of a distillation job previously created in the
        Model Lake SQLite database.

    Returns
    -------
    tuple
        `(artifact_dir, training_summary)` after successful
        completion.

    Raises
    ------
    RuntimeError
        If the requested job does not exist.

    Notes
    -----
    The pipeline assigns approximate portions of overall progress
    to each major stage:

        1–5%      initialization and revision resolution
        5–35%     teacher generation
        ~38–45%   dataset preparation
        45–90%    student training
        95–100%   artifact finalization

    These percentages are primarily for dashboard visibility; they
    do not represent measured computational cost.
    """

    # ========================================================
    # LOAD PERSISTED JOB CONFIGURATION
    # ========================================================

    job = get_distillation_job(
        job_id
    )


    if job is None:

        raise RuntimeError(
            f"Distillation job "
            f"'{job_id}' does not exist."
        )


    # Reconstruct the strongly defined DistillationConfig from the
    # persisted SQLite row.

    config = job_to_config(
        job
    )


    # ========================================================
    # MARK JOB AS STARTED
    # ========================================================

    update_distillation_job(
        job_id,
        status="running",
        progress=1,
        current_stage="Starting",
        started_at=utc_now_iso(),
        error_message=None,
    )


    print(
        "=" * 70
    )


    print(
        "MODEL LAKE DISTILLATION PIPELINE"
    )


    print(
        "=" * 70
    )


    print(
        f"Job ID: {job_id}"
    )


    print(
        f"Teacher: "
        f"{config.teacher_model}"
    )


    print(
        f"Student: "
        f"{config.student_model}"
    )


    print(
        f"Samples: "
        f"{config.num_samples}"
    )


    print(
        f"Epochs: "
        f"{config.epochs}"
    )


    print(
        f"Learning rate: "
        f"{config.learning_rate}"
    )


    print(
        "=" * 70
    )


    try:

        # ====================================================
        # STAGE 0: RESOLVE EXACT REVISIONS
        # ====================================================
        #
        # Resolving the revisions first means that the job fails
        # before any training if Hugging Face cannot be reached,
        # instead of training on versions that are not recorded.
        # ====================================================

        update_distillation_job(
            job_id,
            progress=3,
            current_stage=(
                "Resolving model revisions"
            ),
        )


        revisions = resolve_job_revisions(

            teacher_model_id=(
                config.teacher_model
            ),

            student_model_id=(
                config.student_model
            ),

            dataset_id=(
                PROMPT_DATASET_ID
            ),
        )


        # ====================================================
        # STAGE 1: GENERATE TEACHER RESPONSES
        # ====================================================

        update_distillation_job(
            job_id,
            progress=5,
            current_stage=(
                "Generating teacher responses"
            ),
        )


        def teacher_progress(
            current,
            total,
        ):
            """
            Convert teacher-generation progress into overall pipeline
            progress and persist it for the dashboard.
            """

            fraction = (
                current
                / max(
                    total,
                    1,
                )
            )


            # Teacher generation occupies approximately 5–35% of
            # the user-visible pipeline progress.

            progress = int(
                5
                + fraction * 30
            )


            update_distillation_job(
                job_id,
                progress=progress,
                current_stage=(
                    "Generating teacher responses "
                    f"({current}/{total})"
                ),
            )


        synthetic_data, synthetic_path = (
            generate_teacher_dataset(

                teacher_model_id=(
                    config.teacher_model
                ),

                job_id=job_id,

                num_samples=(
                    config.num_samples
                ),

                max_new_tokens=(
                    config.max_new_tokens
                ),

                temperature=(
                    config.temperature
                ),

                top_p=(
                    config.top_p
                ),

                seed=(
                    config.seed
                ),

                progress_callback=(
                    teacher_progress
                ),

                teacher_revision=(
                    revisions[
                        "teacher_revision"
                    ]
                ),

                dataset_revision=(
                    revisions[
                        "prompt_dataset_revision"
                    ]
                ),
            )
        )


        # Preserve the generated dataset path immediately so the
        # job retains its teacher-generation provenance even before
        # student training finishes.

        update_distillation_job(
            job_id,

            synthetic_dataset_path=(
                str(
                    synthetic_path
                )
            ),

            progress=38,

            current_stage=(
                "Preparing training dataset"
            ),
        )


        # Teacher generation has finished and its model has already
        # been released. Perform another cleanup before preparing
        # and training the student.

        cleanup_memory()


        # ====================================================
        # STAGE 2: BUILD STUDENT TRAINING DATASET
        # ====================================================

        train_dataset, tokenizer = (
            build_training_dataset(

                synthetic_data=(
                    synthetic_data
                ),

                student_model_id=(
                    config.student_model
                ),

                max_prompt_tokens=(
                    config.max_prompt_tokens
                ),

                max_train_length=(
                    config.max_train_length
                ),

                student_revision=(
                    revisions[
                        "student_revision"
                    ]
                ),
            )
        )


        # The original Python list is no longer required once the
        # tokenized Hugging Face Dataset has been created.

        del synthetic_data

        cleanup_memory()


        update_distillation_job(
            job_id,
            progress=45,
            current_stage=(
                "Loading and training student model"
            ),
        )


        # ====================================================
        # STAGE 3: TRAIN STUDENT MODEL
        # ====================================================

        def training_progress(
            fraction,
            logs,
        ):
            """
            Convert Hugging Face Trainer progress into the overall
            Model Lake job progress.

            Training occupies approximately 45–90% of the displayed
            pipeline progress.
            """

            progress = int(
                45
                + fraction * 45
            )


            stage = (
                "Training student model"
            )


            # Include the latest Trainer loss value in the dashboard
            # stage message when it is available.

            loss = (
                logs.get(
                    "loss"
                )
                if logs
                else None
            )


            if loss is not None:

                stage += (
                    f" - loss {loss}"
                )


            update_distillation_job(
                job_id,
                progress=progress,
                current_stage=stage,
            )


        artifact_dir, training_summary = (
            distill_model(

                student_model_id=(
                    config.student_model
                ),

                train_dataset=(
                    train_dataset
                ),

                tokenizer=tokenizer,

                job_id=job_id,

                teacher_model_id=(
                    config.teacher_model
                ),

                synthetic_dataset_path=(
                    synthetic_path
                ),

                epochs=(
                    config.epochs
                ),

                learning_rate=(
                    config.learning_rate
                ),

                per_device_train_batch_size=(
                    config
                    .per_device_train_batch_size
                ),

                gradient_accumulation_steps=(
                    config
                    .gradient_accumulation_steps
                ),

                seed=(
                    config.seed
                ),

                progress_callback=(
                    training_progress
                ),

                revisions=revisions,
            )
        )


        # ====================================================
        # STAGE 4: FINALIZE JOB
        # ====================================================

        update_distillation_job(
            job_id,
            progress=95,
            current_stage=(
                "Saving distilled model"
            ),
        )


        # The model artifact has already been written to disk by
        # distill_model(). Release remaining in-memory dataset and
        # tokenizer objects before marking the job complete.

        del tokenizer

        del train_dataset

        cleanup_memory()


        update_distillation_job(
            job_id,
            status="completed",
            progress=100,
            current_stage="Completed",

            artifact_path=str(
                artifact_dir
            ),

            training_summary=(
                training_summary
            ),

            completed_at=(
                utc_now_iso()
            ),
        )


        print(
            "\n"
            + "=" * 70
        )


        print(
            "DISTILLATION COMPLETED SUCCESSFULLY"
        )


        print(
            "=" * 70
        )


        print(
            f"Artifact: "
            f"{artifact_dir}"
        )


        return (
            artifact_dir,
            training_summary,
        )


    # ========================================================
    # FAILURE HANDLING
    # ========================================================

    except Exception as exc:

        # Persist failures so the dashboard and future users can
        # distinguish unsuccessful jobs from jobs that are still
        # running.

        error_message = (
            f"{type(exc).__name__}: "
            f"{exc}"
        )


        update_distillation_job(
            job_id,
            status="failed",
            current_stage="Failed",
            error_message=(
                error_message
            ),
            completed_at=(
                utc_now_iso()
            ),
        )


        print(
            "\n"
            + "=" * 70
        )


        print(
            "DISTILLATION FAILED"
        )


        print(
            "=" * 70
        )


        print(
            error_message
        )


        print(
            traceback.format_exc()
        )


        cleanup_memory()

        raise