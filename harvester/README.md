# Harvester Module

## 1. Purpose

The Harvester module is responsible for discovering machine-learning models from Hugging Face and ingesting their information into the Model Lake.

It acts as the main entry point through which external models become managed Model Lake assets.

The harvester does not download and permanently store every model weight. Its primary responsibility is to collect, organize, and index model metadata and provenance information.

---

## 2. Role in the Model Lake

The harvester connects Hugging Face with the Model Lake storage architecture.

```text
Hugging Face Hub
      │
      ▼
Model Harvester
      │
      ├──────────────► Allas Object Storage
      │                Full metadata
      │                Repository history
      │
      ├──────────────► MLflow
      │                Searchable model index
      │
      └──────────────► data/registry.json
                       Available pipeline types
```

The design intentionally separates:

- **rich model information** stored in Allas,
- **searchable information** stored in MLflow,
- and **known task capabilities** stored in the local registry.

---

## 3. Files

The module contains:

```text
harvester/
├── __init__.py
├── huggingface_harvester.py
└── worker.py
```

### `__init__.py`

Defines the public interface of the package.

It exposes:

- supported categories,
- sorting options,
- default harvesting configuration,
- `harvest_models()`,
- and `process_model()`.

---

### `huggingface_harvester.py`

Contains the main harvesting logic.

Responsibilities include:

- Hugging Face authentication,
- MLflow initialization,
- model discovery,
- metadata retrieval,
- repository-history retrieval,
- Allas storage,
- MLflow indexing,
- duplicate detection,
- capability-registry updates,
- and progress reporting.

---

### `worker.py`

Runs harvesting as an independent background process.

The worker:

- receives a JSON job configuration,
- starts the harvester,
- receives progress callbacks,
- updates a JSON status file,
- and writes console output used by the dashboard.

---

## 4. Supported Model Categories

The current configuration supports Hugging Face pipeline types including:

- text generation,
- text-to-text generation,
- summarization,
- question answering,
- text classification,
- token classification,
- fill mask,
- feature extraction,
- image classification,
- object detection,
- image segmentation,
- automatic speech recognition,
- and audio classification.

The user-facing dashboard displays readable category names while the underlying harvester uses Hugging Face pipeline tags.

Example:

```text
"Text Generation" → "text-generation"
```

---

## 5. Harvesting Workflow

The main harvesting flow is:

```text
Selected Categories
       ↓
Hugging Face list_models()
       ↓
Candidate Models
       ↓
Check Existing MLflow Index
       ↓
Process Each New Model
       │
       ├── Fetch model_info()
       ├── Record pipeline capability
       ├── Fetch repository commits
       ├── Store metadata in Allas
       ├── Store lineage in Allas
       └── Create MLflow index entry
```

---

## 6. Initialization

Before harvesting begins, the module initializes two services.

### Hugging Face

The project reads `HF_TOKEN` from the root configuration.

When a token is available, the harvester authenticates with Hugging Face.

Without a token, public repositories may still be accessible.

### MLflow

The shared MLflow tracking configuration is initialized through the project's root `utils.py`.

MLflow is used as the searchable model index.

---

## 7. Model Discovery

Models are discovered using Hugging Face pipeline categories.

The user can specify:

- one or more pipeline categories,
- number of models per category,
- sorting criterion,
- and whether already-indexed models should be skipped.

Supported sorting strategies include:

```text
downloads
likes
lastModified
```

---

## 8. Duplicate Detection

When `skip_existing=True`, the harvester first queries MLflow for existing runs where:

```text
source = huggingface
```

The associated `model_id` values are collected into an in-memory set.

Before processing each candidate model, the harvester checks whether the model ID is already present.

```text
Candidate Model
      ↓
Already indexed?
   ┌──┴──┐
   │     │
  Yes    No
   │     │
 Skip    Process
```

MLflow is used for duplicate detection because it is the searchable Model Lake index.

Allas is not enumerated for this purpose.

---

## 9. Processing One Model

`process_model()` handles one Hugging Face model.

The process is:

```text
Hugging Face Model ID
       ↓
api.model_info()
       ↓
Full Model Metadata
       │
       ├── Update registry.json
       │
       ├── Store metadata in Allas
       │
       ├── Fetch repository commits
       │
       ├── Store commits in Allas
       │
       └── Create MLflow catalog entry
```

---

## 10. Metadata Storage

Complete Hugging Face model metadata is converted into a serializable dictionary and stored in Allas.

The object naming convention is:

```text
metadata/<safe_model_name>_metadata.json
```

A safe model name is used because Hugging Face model identifiers can contain characters that are inconvenient for storage paths.

---

## 11. Lineage and Repository History

The harvester retrieves Hugging Face repository commits using:

```text
list_repo_commits()
```

For every commit, the normalized lineage record contains:

- commit SHA,
- timestamp,
- author,
- and commit message.

These records are stored in Allas under:

```text
lineage/<safe_model_name>_lineage.json
```

For harvested source models, this repository history provides important provenance information.

---

## 12. MLflow Catalog Entry

MLflow stores only lightweight searchable information.

Typical fields include:

```text
model_id
pipeline
license
downloads
metadata_url
lineage_url
source
model_type
commit_hash
likes
```

Full metadata and history remain in Allas.

This allows the catalog to search models efficiently without loading complete metadata records for every query.

---

## 13. Local Capability Registry

The harvester maintains:

```text
data/registry.json
```

Whenever a model with a previously unseen pipeline type is harvested, the pipeline is added to this file.

Example:

```json
[
    "question-answering",
    "summarization",
    "text-classification",
    "text-generation"
]
```

The file does not contain individual models.

Its purpose is to describe which machine-learning task categories are currently known to the Model Lake.

The recommender later uses this information to constrain task classification.

---

## 14. Gated Models

Some Hugging Face repositories require explicit access permission.

If the repository produces a `GatedRepoError`, the model is classified as skipped rather than failed.

This prevents inaccessible repositories from terminating the entire harvesting process.

---

## 15. Failure Isolation

A failure while processing one model does not stop the complete harvesting job.

Instead:

```text
Model A → success
Model B → failure recorded
Model C → processing continues
```

Similarly, failure to retrieve one selected category does not prevent the remaining categories from being processed.

---

## 16. Background Worker

The Streamlit dashboard does not run the full harvesting operation directly.

Instead:

```text
Dashboard
    ↓
Job Configuration JSON
    ↓
harvester.worker
    ↓
harvest_models()
```

The worker runs in a separate Python process.

This keeps the Streamlit application responsive while harvesting continues.

---

## 17. Progress Communication

The harvester accepts an optional progress callback.

The callback communicates information such as:

- current category,
- current model,
- number processed,
- total requested,
- number harvested,
- number skipped,
- and number failed.

The background worker writes these values into a JSON status file.

```text
harvest_models()
       ↓
progress_callback()
       ↓
Status JSON
       ↓
Streamlit Dashboard
```

---

## 18. Atomic Status Writes

The dashboard may read the status file while the worker is updating it.

To prevent Streamlit from reading partially written JSON, the worker uses an atomic-write pattern:

```text
New Status
    ↓
Temporary File
    ↓
Atomic Replace
    ↓
Final Status File
```

This ensures the dashboard sees either the previous complete state or the new complete state.

---

## 19. Inputs

The harvester accepts:

- pipeline categories,
- number of models per category,
- sorting strategy,
- duplicate-skipping preference.

Example conceptual configuration:

```text
Categories:
    text-generation
    summarization

Models per category:
    10

Sort:
    downloads

Skip existing:
    true
```

---

## 20. Outputs

A harvesting job produces:

### Allas Objects

```text
metadata/<model>_metadata.json
lineage/<model>_lineage.json
```

### MLflow Runs

Searchable catalog entries representing harvested models.

### Local Registry

```text
data/registry.json
```

### Job Result

Collections of:

```text
harvested
skipped
failed
```

---

## 21. Interaction with Other Modules

### Catalog

Uses the MLflow entries created by the harvester.

### Provenance View

Uses lineage and metadata references stored during harvesting.

### Recommender

Uses:

- pipeline types from `registry.json`,
- model entries stored in MLflow.

---

## 22. Design Decisions

### Why MLflow and Allas?

The system separates two different requirements:

```text
MLflow → search and indexing
Allas  → rich metadata and provenance storage
```

This prevents the catalog from needing to enumerate the object store every time a user searches for a model.

### Why a Local Registry?

The recommender needs a small list of task categories that currently exist in the Model Lake.

Loading complete model records for this purpose would be unnecessary.

---

## 23. Limitations and Possible Extensions

Current limitations include:

- the model catalog depends primarily on Hugging Face metadata,
- provenance for source models is largely based on repository history,
- harvesting does not evaluate model quality,
- and ranking/discovery depends on metadata exposed by Hugging Face.

Future work could include:

- additional model repositories,
- deeper model-card analysis,
- artifact-level provenance,
- automated license-policy checks,
- and richer metadata validation.