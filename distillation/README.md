# Distillation Module

## 1. Purpose

The Distillation module creates smaller language models from selected teacher models.

The module is designed for Model Lake scenarios where a large model may not be suitable for deployment in a resource-constrained environment.

The current implementation uses **sequence-level synthetic-response distillation**.

The teacher model first generates responses to a collection of instructions. These generated responses are then used as supervised targets for fine-tuning a smaller student model.

---

## 2. High-Level Workflow

```text
Teacher Model
      ↓
Instruction Dataset
      ↓
Teacher Response Generation
      ↓
Synthetic Dataset
      ↓
Response-Only Tokenization
      ↓
Student Fine-Tuning
      ↓
Distilled Model
      ↓
Distillation Provenance
```

---

## 3. Files

```text
distillation/
├── __init__.py
├── models.py
├── model_selector.py
├── database.py
├── teacher_generator.py
├── dataset_builder.py
├── distiller.py
├── pipeline.py
└── worker.py
```

---

## 4. Responsibilities

### `models.py`

Defines `DistillationConfig`, which contains the configuration required to reproduce a job.

### `model_selector.py`

Defines the supported student models.

### `database.py`

Stores distillation jobs and their lifecycle state in SQLite.

### `teacher_generator.py`

Loads instructions and generates synthetic teacher responses.

### `dataset_builder.py`

Converts teacher responses into student training examples.

### `distiller.py`

Fine-tunes the student model and writes the final model artifact.

### `pipeline.py`

Coordinates all distillation stages.

### `worker.py`

Runs the pipeline as a background process and writes its console output to a persistent log.

---

## 5. Distillation Type

The implementation uses:

```text
sequence-level synthetic-response distillation
```

The workflow is:

```text
Teacher
   ↓
Generated Text
   ↓
Student Supervised Training
```

The student does not directly receive:

- teacher logits,
- hidden states,
- attention matrices,
- or probability distributions.

Therefore, this implementation is different from classical logit-level knowledge distillation.

---

## 6. Distillation Configuration

Each job is represented by a `DistillationConfig`.

Important fields include:

```text
teacher_model
student_model
num_samples
epochs
learning_rate
max_train_length
max_prompt_tokens
per_device_train_batch_size
gradient_accumulation_steps
max_new_tokens
temperature
top_p
seed
job_id
```

This configuration is persisted in SQLite before the background worker begins.

---

## 7. Supported Student Models

The current prototype supports:

### SmolLM2-135M

```text
HuggingFaceTB/SmolLM2-135M
```

This is the smaller option and is useful when resources are limited.

### SmolLM2-360M

```text
HuggingFaceTB/SmolLM2-360M
```

This is the default recommended student for the prototype.

---

## 8. Job Database

Distillation jobs are stored in:

```text
data/model_lake.db
```

Table:

```text
distillation_jobs
```

The record contains both configuration and lifecycle state.

Examples include:

```text
job_id
teacher_model
student_model
num_samples
epochs
learning_rate
status
progress
current_stage
artifact_path
synthetic_dataset_path
log_path
training_summary
error_message
created_at
started_at
completed_at
```

---

## 9. Job Lifecycle

A new job begins as:

```text
status = queued
progress = 0
current_stage = Queued
```

Once the worker starts:

```text
status = running
```

Successful jobs end as:

```text
status = completed
progress = 100
```

Failed jobs end as:

```text
status = failed
```

with the associated error stored in the database.

---

## 10. Background Execution

Distillation does not run directly inside Streamlit.

The workflow is:

```text
Dashboard
    ↓
Create SQLite Job
    ↓
Launch Background Worker
    ↓
worker.py
    ↓
pipeline.py
```

This prevents long-running model training from blocking the dashboard.

---

## 11. Worker Logging

Each worker writes stdout and stderr to:

```text
logs/distillation/<job_id>.log
```

The file is line-buffered so the dashboard can display new output while training is running.

```text
Worker
   ↓
stdout / stderr
   ↓
Log File
   ↓
Streamlit Live Console
```

Structured progress is stored separately in SQLite.

Therefore:

```text
SQLite  → status and progress
Log     → detailed console output
```

---

## 12. Pipeline Stages

The pipeline divides user-visible progress approximately as follows:

```text
1–5%      Initialization
5–35%     Teacher generation
38–45%    Dataset preparation
45–90%    Student training
95–100%   Finalization
```

These percentages are intended for user-interface feedback and do not represent measured computational cost.

---

# Stage 1 — Teacher Generation

## 13. Source Prompt Dataset

Teacher instructions are loaded from:

```text
trl-lib/ultrafeedback-prompt
```

The dataset is loaded through Hugging Face `datasets`.

A seeded random shuffle is used before selecting the requested number of prompts.

This makes prompt selection reproducible for the same seed.

---

## 14. Teacher Input Formatting

If the teacher tokenizer provides a chat template, the system uses:

```text
tokenizer.apply_chat_template()
```

This allows instruction-tuned models to receive the formatting they expect.

If no usable chat template is available, the system falls back to:

```text
### Instruction:
<instruction>

### Response:
```

---

## 15. Teacher Model Loading

The teacher is loaded using:

```text
AutoModelForCausalLM
```

Precision depends on the execution device.

### CUDA

```text
float16
```

### CPU

```text
float32
```

The teacher is placed in evaluation mode because no teacher training occurs.

---

## 16. Teacher Generation

Each selected instruction is sent to the teacher.

The generator supports:

```text
max_new_tokens
temperature
top_p
```

When:

```text
temperature > 0
```

sampling is enabled.

Otherwise generation is deterministic.

Only newly generated response tokens are decoded. The input prompt is removed from the returned response.

---

## 17. Synthetic Dataset

Each successful teacher generation produces:

```json
{
    "instruction": "...",
    "output": "...",
    "teacher_model": "..."
}
```

The complete dataset is stored under:

```text
data/distillation/synthetic/<job_id>.json
```

This file is retained as part of the distillation provenance.

---

# Stage 2 — Dataset Preparation

## 18. Student Tokenizer

The synthetic responses are tokenized using the **student tokenizer**, not the teacher tokenizer.

This ensures training inputs correspond to the student's vocabulary and tokenization.

---

## 19. Training Format

Each example is formatted conceptually as:

```text
### Instruction:
<instruction>

### Response:
<teacher response>
```

---

## 20. Response-Only Training

The student receives the complete sequence as input, but loss is calculated only for teacher-response tokens.

Conceptually:

```text
Input:
[Instruction Tokens] [Response Tokens]

Labels:
[-100 -100 -100 ...] [Response Token IDs]
```

In PyTorch/Hugging Face training, label value:

```text
-100
```

is ignored by the loss function.

Therefore:

- instruction tokens provide context,
- response tokens provide supervision,
- padding does not affect loss.

---

## 21. Sequence Length

The dataset builder controls:

```text
max_prompt_tokens
max_train_length
```

If necessary, the instruction is truncated.

The remaining sequence capacity is reserved for the teacher response.

Examples that contain no valid response target are discarded.

---

## 22. Padding

If the student tokenizer has no dedicated padding token but provides an EOS token, the EOS token is reused for padding.

Padding is performed on the right.

Padding labels receive:

```text
-100
```

so they do not contribute to the training loss.

---

# Stage 3 — Student Training

## 23. Student Model Loading

The student model is loaded using:

```text
AutoModelForCausalLM
```

Trainable parameters are intentionally loaded as:

```text
FP32
```

Mixed precision is controlled separately through Hugging Face Trainer.

---

## 24. Mixed Precision

When CUDA is available:

```text
fp16 = True
bf16 = False
```

When CUDA is unavailable:

```text
fp16 = False
```

This configuration was chosen to avoid datatype conflicts encountered with BF16 parameters and FP16 gradient scaling.

---

## 25. Training

Training uses Hugging Face:

```text
Trainer
TrainingArguments
```

Important parameters include:

```text
epochs
learning_rate
batch size
gradient accumulation
seed
```

Intermediate checkpoints are disabled because the Model Lake explicitly saves the final artifact.

---

## 26. Training Progress

A custom `TrainerCallback` forwards training progress to the pipeline.

The Trainer's:

```text
global_step / max_steps
```

is converted into a value between:

```text
0.0 and 1.0
```

The pipeline then maps that value to overall Model Lake job progress.

When available, training loss is included in the current stage text.

---

## 27. Artifact Storage

Every job receives:

```text
distilled_models/<job_id>/
```

The directory contains the final student model and associated tokenizer/configuration files.

The deployment module later consumes this directory.

---

## 28. Distillation Provenance

Each completed artifact contains:

```text
distillation.json
```

The provenance record includes information such as:

```text
job_id
teacher_model
student_model
student_base_model
distillation_type
training_examples
epochs
learning_rate
per_device_train_batch_size
gradient_accumulation_steps
synthetic_dataset_path
artifact_path
precision
training metrics
creation timestamp
```

This establishes a traceable relationship:

```text
Teacher Model
      ↓
Synthetic Dataset
      ↓
Student Base Model
      ↓
Distilled Artifact
```

---

## 29. Governance Role

Distillation is treated as a lifecycle transformation rather than merely a training operation.

The system preserves:

- source teacher,
- selected student,
- transformation type,
- training configuration,
- training data location,
- output artifact,
- job timestamps,
- training metrics,
- and errors.

This enables the resulting model to remain traceable after it is deployed.

---

## 30. Memory Management

Teacher and student models can consume significant GPU memory.

The implementation explicitly:

- deletes models when stages complete,
- invokes Python garbage collection,
- clears CUDA cache when available.

Teacher resources are released before student training begins.

---

## 31. Failure Handling

The entire pipeline runs inside exception handling.

If a stage fails, the job is updated with:

```text
status = failed
current_stage = Failed
error_message = ...
completed_at = ...
```

The traceback is also written to the worker log.

The exception is then re-raised so the background process exits with a failure status.

---

## 32. Outputs

A successful job produces:

### Synthetic Dataset

```text
data/distillation/synthetic/<job_id>.json
```

### Model Artifact

```text
distilled_models/<job_id>/
```

### Provenance

```text
distilled_models/<job_id>/distillation.json
```

### Worker Log

```text
logs/distillation/<job_id>.log
```

### SQLite Record

```text
distillation_jobs
```

---

## 33. Interaction with Other Modules

### Catalog

A catalog model can be selected as a teacher.

### Deployment

Completed distillation jobs with valid artifact paths become available for deployment.

### Evaluation

Once deployed, the distilled model can be continuously compared against the configured reference LLM.

---

## 34. Complete Architecture

```text
Dashboard
   │
   ▼
DistillationConfig
   │
   ▼
SQLite Job
   │
   ▼
worker.py
   │
   ├──────────────► Log File
   │
   ▼
pipeline.py
   │
   ├── teacher_generator.py
   │          ↓
   │     Synthetic Dataset
   │
   ├── dataset_builder.py
   │          ↓
   │     Tokenized Dataset
   │
   └── distiller.py
              ↓
        Distilled Model
              ↓
        distillation.json
```

---

## 35. Limitations and Future Work

Potential improvements include:

- direct logit-based knowledge distillation,
- richer student-model selection,
- automated hyperparameter selection,
- validation datasets,
- task-specific quality evaluation,
- model-size comparison,
- explicit compression metrics,
- resource-aware student selection,
- distributed training,
- and automatic registration of distilled artifacts into a richer model-lineage graph.