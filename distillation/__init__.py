"""
Model distillation package.

This package implements the Model Lake workflow for creating smaller
student models from selected teacher models.

The distillation subsystem is responsible for:

- defining distillation-job configuration,
- selecting supported lightweight student models,
- persisting distillation job state,
- preparing teacher-generated responses for student training,
- fine-tuning the selected student model,
- saving the resulting model artifact,
- and recording provenance describing how the distilled model
  was created.

High-level flow:

    Selected teacher model
            ↓
    Teacher-generated synthetic responses
            ↓
    Dataset preparation
            ↓
    Student model selection
            ↓
    Student fine-tuning
            ↓
    Distilled model artifact
            ↓
    Distillation provenance + job history

The dashboard and background worker use the database helpers exposed
here to track long-running distillation jobs.
"""

from .models import (
    DistillationConfig,
)

from .model_selector import (
    AVAILABLE_STUDENT_MODELS,
    get_student_model,
)

from .database import (
    initialize_database,
    create_distillation_job,
    get_distillation_job,
    get_distillation_jobs,
    update_distillation_job,
)