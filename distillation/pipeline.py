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

from .teacher_generator import (
    generate_teacher_dataset,
)


# ============================================================
# CLEANUP
# ============================================================

def cleanup_memory():
    """
    Release Python and CUDA memory where possible.
    """

    gc.collect()


    if (
        torch.cuda.is_available()
    ):

        torch.cuda.empty_cache()


# ============================================================
# RUN JOB
# ============================================================

def run_distillation_job(
    job_id: str,
):
    """
    Execute one complete distillation job.
    """

    job = get_distillation_job(
        job_id
    )


    if job is None:

        raise RuntimeError(
            f"Distillation job "
            f"'{job_id}' does not exist."
        )


    config = job_to_config(
        job
    )


    # ========================================================
    # START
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
        # 1. TEACHER GENERATION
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

            fraction = (
                current
                / max(
                    total,
                    1,
                )
            )


            # Teacher generation occupies approximately
            # 5 -> 35 percent of total pipeline progress.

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
            )
        )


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


        cleanup_memory()


        # ====================================================
        # 2. DATASET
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
            )
        )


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
        # 3. TRAIN STUDENT
        # ====================================================

        def training_progress(
            fraction,
            logs,
        ):

            # Training occupies approximately
            # 45 -> 90 percent.

            progress = int(
                45
                + fraction * 45
            )


            stage = (
                "Training student model"
            )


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
            )
        )


        # ====================================================
        # 4. FINALIZE
        # ====================================================

        update_distillation_job(

            job_id,

            progress=95,

            current_stage=(
                "Saving distilled model"
            ),
        )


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
    # FAILURE
    # ========================================================

    except Exception as exc:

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