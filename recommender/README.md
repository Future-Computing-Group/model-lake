# Recommender Module

## 1. Purpose

The Recommender module helps users identify suitable models already available in the Model Lake based on the structure of an uploaded CSV dataset.

The module combines:

1. lightweight dataset profiling,
2. LLM-based task classification,
3. Model Lake catalog search,
4. and model ranking.

The LLM does not directly choose arbitrary Hugging Face model names.

Instead, it determines the most appropriate machine-learning task, and models are then retrieved from the existing Model Lake catalog.

---

## 2. High-Level Workflow

```text
Uploaded CSV
     ↓
CSVInterpreter
     ↓
Dataset Fingerprint
     ↓
Llama 3.2 via Ollama
     ↓
Task Classification
     ↓
Validate Against Model Lake Registry
     ↓
MLflow Catalog Search
     ↓
Exact Pipeline Match
     ↓
Deduplicate
     ↓
Rank by Downloads and Likes
     ↓
Recommended Models
```

---

## 3. Files

```text
recommender/
├── __init__.py
├── csv_interpreter.py
└── model_recommender.py
```

### `__init__.py`

Exports:

- `CSVInterpreter`
- `ModelRecommender`

### `csv_interpreter.py`

Profiles an uploaded CSV and produces a compact dataset description.

### `model_recommender.py`

Performs:

- LLM task classification,
- validation,
- MLflow catalog retrieval,
- deduplication,
- ranking,
- and complete recommendation generation.

---

## 4. Dataset Profiling

The complete CSV is not sent to the LLM.

Instead, `CSVInterpreter` creates a compact fingerprint.

Example structure:

```json
{
    "file_name": "example.csv",
    "row_count": 1000,
    "column_count": 4,
    "columns": [
        "text",
        "label",
        "source",
        "timestamp"
    ],
    "column_types": {
        "text": "object",
        "label": "object",
        "source": "object",
        "timestamp": "object"
    },
    "sample_data": [
        {}
    ]
}
```

The fingerprint contains:

- file name,
- row count,
- column count,
- column names,
- pandas data types,
- and a small number of sample records.

This reduces the amount of dataset information sent to the LLM.

---

## 5. Uploaded File Handling

The interpreter supports both:

- standard filesystem paths,
- and Streamlit `UploadedFile` objects.

If the source supports `seek()`, the file pointer is reset before reading.

This allows the same uploaded file to be analyzed more than once during a Streamlit session.

---

## 6. Dataset Validation

The interpreter checks that:

- the CSV contains rows,
- and the CSV contains columns.

Empty datasets raise an explicit `ValueError`.

---

## 7. Model Lake Capability Registry

The recommender reads:

```text
data/registry.json
```

This file is populated by the Harvester module.

It contains pipeline types that have already been discovered in the Model Lake.

Example:

```json
[
    "summarization",
    "text-classification",
    "text-generation"
]
```

The LLM is instructed to select only from these registered categories.

---

## 8. Fallback Task Registry

If `registry.json`:

- does not exist,
- cannot be parsed,
- is empty,
- or does not contain a valid list,

the recommender uses a built-in fallback list.

The fallback includes common Hugging Face pipeline categories such as:

- text generation,
- text classification,
- summarization,
- question answering,
- feature extraction,
- image classification,
- object detection,
- automatic speech recognition,
- and audio classification.

---

## 9. LLM-Based Task Classification

The dataset fingerprint and available task categories are included in a structured prompt.

The LLM is instructed to:

- select exactly one task,
- select only from registered tasks,
- use dataset structure and sample values,
- provide a short reason,
- and return only JSON.

Example expected response:

```json
{
    "task_category": "text-classification",
    "reason": "The dataset contains textual inputs together with a categorical target label."
}
```

---

## 10. Ollama Integration

The task-classification LLM is accessed through Ollama.

Configuration is read from environment variables:

```env
OLLAMA_URL=http://localhost:11435
OLLAMA_MODEL=llama3.2:3b
```

The current default model is:

```text
llama3.2:3b
```

Generation uses deterministic settings:

```text
temperature = 0
seed = 42
```

This reduces unnecessary variation when the same dataset is analyzed repeatedly.

---

## 11. Response Parsing

Although the prompt requests pure JSON, an LLM can occasionally include additional text.

The recommender therefore:

1. first attempts to parse the complete response as JSON,
2. if that fails, searches the response for a JSON object,
3. parses that object,
4. and validates the selected task.

---

## 12. Task Validation

Even though the LLM is instructed to choose from the registered tasks, the returned value is not trusted automatically.

The recommender checks:

```text
task_category in registry
```

If the task is not registered, the result becomes:

```text
task_category = "None"
```

No catalog recommendation is attempted.

---

## 13. Model Search

After a valid task has been identified, MLflow is searched for harvested Hugging Face models.

Only runs matching:

```text
source = huggingface
```

are considered.

The model's pipeline tag must exactly match the selected task.

Example:

```text
Selected task:
text-classification

Accepted:
pipeline = text-classification

Rejected:
pipeline = text-generation
pipeline = summarization
```

---

## 14. Candidate Information

For each matching model, the recommender retrieves information including:

- model ID,
- pipeline,
- license,
- downloads,
- likes,
- metadata URL,
- lineage URL,
- MLflow run ID,
- MLflow experiment ID.

---

## 15. Duplicate Removal

The same model may appear in multiple MLflow runs.

The recommender returns only one candidate per model ID.

Conceptually:

```text
Model A / Run 1
Model A / Run 2
Model B / Run 3
      ↓
Deduplication
      ↓
Model A
Model B
```

When duplicate records exist, the entry with the larger download count is retained.

---

## 16. Ranking

Matching candidates are currently ranked using:

1. downloads,
2. likes.

Downloads are the primary key.

Likes are used as the secondary key.

Example:

```text
Model A: 1,000,000 downloads, 100 likes
Model B:   500,000 downloads, 900 likes

Result:
1. Model A
2. Model B
```

---

## 17. Important Interpretation of Ranking

Downloads and likes are popularity indicators.

They are **not** measures of:

- benchmark accuracy,
- latency,
- memory efficiency,
- hardware suitability,
- fairness,
- robustness,
- or application-specific quality.

The recommendation therefore means:

> These models match the selected pipeline and are highly ranked according to the currently available catalog metadata.

It does not mean:

> This is guaranteed to be the best model for the dataset.

---

## 18. Complete Recommendation

`get_recommendation()` coordinates the complete process:

```text
Dataset Fingerprint
      ↓
get_task_recommendation()
      ↓
Task Category
      ↓
find_matching_models()
      ↓
Ranked Candidate Models
      ↓
Complete Result
```

The returned result contains:

- selected task,
- reason,
- reference LLM,
- available tasks,
- requested candidate limit,
- recommended models,
- and optional error information.

---

## 19. Interaction with the Harvester

The Harvester creates both types of information required by the Recommender.

```text
Harvester
   │
   ├────► data/registry.json
   │       pipeline capabilities
   │
   └────► MLflow
           model catalog
```

The recommender therefore operates only on models and task categories already represented in the Model Lake.

---

## 20. Interaction with Allas

The recommender does not directly enumerate Allas.

Instead, MLflow candidate entries contain:

```text
metadata_url
lineage_url
```

These URLs reference richer records stored in Allas.

---

## 21. Inputs

Main input:

```text
CSV dataset
```

Optional recommendation parameter:

```text
model_limit
```

Typical dashboard choices include:

```text
3
5
10
20
```

---

## 22. Outputs

The recommender produces:

```text
Task Category
Reason
Ranked Model Candidates
```

Each candidate includes identifying and catalog information.

---

## 23. Error Handling

The recommender converts LLM failures into structured results rather than allowing the dashboard to crash.

Potential failures include:

- Ollama connection failure,
- timeout,
- invalid JSON,
- unsupported task,
- MLflow search failure.

When task classification fails:

```text
task_category = None
recommended_models = []
```

---

## 24. Design Decisions

### Why not send the full dataset to the LLM?

The recommender only needs enough information to identify the likely machine-learning task.

A compact fingerprint:

- reduces prompt size,
- reduces unnecessary data transfer,
- simplifies classification,
- and makes the workflow faster.

### Why classify the task before recommending models?

This separates reasoning from catalog retrieval.

```text
LLM → identify task
MLflow → identify actual models
```

The LLM therefore cannot hallucinate a model that does not exist in the Model Lake.

---

## 25. Limitations and Future Improvements

Possible extensions include:

- benchmark-aware ranking,
- model-size-aware ranking,
- latency-aware ranking,
- hardware compatibility,
- memory constraints,
- license requirements,
- deployment history,
- evaluation history,
- and multi-objective recommendation.

A future recommender could rank models based on both task compatibility and deployment constraints rather than popularity alone.