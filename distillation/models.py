from dataclasses import dataclass
from typing import Optional


# ============================================================
# DISTILLATION CONFIGURATION
# ============================================================

@dataclass
class DistillationConfig:
    """
    Configuration for one model-distillation job.
    """

    teacher_model: str

    student_model: str

    num_samples: int = 100

    epochs: int = 1

    learning_rate: float = 5e-5

    max_train_length: int = 256

    max_prompt_tokens: int = 128

    per_device_train_batch_size: int = 1

    gradient_accumulation_steps: int = 4

    max_new_tokens: int = 128

    temperature: float = 0.7

    top_p: float = 0.9

    seed: int = 42

    job_id: Optional[str] = None