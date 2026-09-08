# Catalog Module

## 1. Purpose

The Catalog module provides the searchable read-side view of models stored in the Model Lake.

It combines:

- lightweight searchable records from MLflow,
- complete harvested metadata from CSC Allas Object Storage,
- and stored lineage information.

The module produces a normalized pandas DataFrame used by the dashboard and other components such as the AI Agent.

---

## 2. Main Design Principle

The catalog follows an important storage separation:

```text
MLflow
   ↓
Searchable Model Index

Allas
   ↓
Full Metadata and Lineage
```

MLflow determines which models belong to the catalog.

Allas provides the detailed metadata required to enrich those catalog records.

The Catalog module does **not** enumerate Allas objects to discover models.

---

## 3. High-Level Workflow

```text
MLflow
   │
   ▼
Search Indexed Runs
   │
   ▼
Model IDs
   │
   ├────────────► Check Lineage in Allas
   │
   └────────────► Load Metadata from Allas
                         │
                         ▼
                  Normalize Metadata
                         │
                         ▼
                  pandas DataFrame
                         │
                         ▼
                  Catalog Dashboard
```

---

## 4. Files

```text
catalog/
├── __init__.py
└── model_catalog.py
```

### `__init__.py`

Exports:

```python
get_catalog_models
get_model_metadata
get_model_lineage
```

### `model_catalog.py`

Implements:

- MLflow catalog retrieval,
- Allas metadata loading,
- Allas lineage loading,
- lineage existence checks,
- license extraction,
- author extraction,
- metadata normalization,
- deduplication,
- and catalog sorting.

---

## 5. Storage Prefixes

The Catalog uses the same object naming convention created by the Harvester.

Metadata objects are stored under:

```text
metadata/
```

Lineage objects are stored under:

```text
lineage/
```

For example:

```text
metadata/<safe_model_name>_metadata.json
lineage/<safe_model_name>_lineage.json
```

---

## 6. MLflow Configuration

MLflow configuration is initialized through the project's shared:

```python
setup_mlflow()
```

utility.

The active experiment name is obtained from this shared configuration.

---

## 7. Maximum MLflow Results

The number of MLflow runs considered by the catalog can be configured through:

```env
MAX_MLFLOW_RESULTS=100
```

If no value is configured, the module uses its default.

This limits the number of MLflow runs retrieved in one catalog query.

---

## 8. Loading Model Metadata

Detailed metadata is loaded using:

```python
get_model_metadata(model_id)
```

The model ID is converted to a storage-safe name using the same helper used during harvesting.

Conceptually:

```text
Hugging Face Model ID
       ↓
Safe Model Name
       ↓
metadata/<safe_name>_metadata.json
       ↓
Allas
```

---

## 9. Loading Model Lineage

Stored lineage is loaded using:

```python
get_model_lineage(model_id)
```

The expected object path is:

```text
lineage/<safe_name>_lineage.json
```

For harvested Hugging Face models, the lineage contains repository commit/version history collected by the Harvester.

---

## 10. Checking Lineage Availability

Before a model is added to the catalog, the module verifies that its lineage object exists.

This is done using an object-storage metadata request rather than downloading the full lineage file.

Conceptually:

```text
Model ID
   ↓
Expected Lineage Object
   ↓
Allas head_object()
   │
   ├── exists     → continue
   └── missing    → skip catalog entry
```

This helps exclude incomplete harvesting records.

---

## 11. Catalog Construction

The main function is:

```python
get_catalog_models()
```

The complete workflow is:

```text
1. Configure MLflow
2. Query MLflow experiment
3. Iterate over model runs
4. Extract model ID
5. Filter unsupported sources
6. Confirm lineage exists
7. Retrieve full Allas metadata
8. Normalize model information
9. Build pandas DataFrame
10. Remove duplicates
11. Sort by downloads
```

---

## 12. MLflow as the Catalog Index

MLflow runs contain lightweight searchable information.

The Catalog first retrieves these runs to identify potential model entries.

A run must contain:

```text
tags.model_id
```

to become a catalog candidate.

Runs without a usable model ID are skipped.

---

## 13. Source Filtering

When the MLflow run includes a source tag, the current Catalog accepts:

```text
source = huggingface
```

Runs with another explicitly defined source are ignored.

This ensures that the current catalog represents models harvested through the Hugging Face ingestion workflow.

---

## 14. Metadata Enrichment

Once a model ID has been identified from MLflow, the module loads the richer Allas record.

Information extracted from the metadata includes:

```text
model_id
author
created_at
last_modified
downloads
likes
pipeline
library
license
parent relationships
child relationships
namespace
```

This allows the user-facing catalog to contain more information than the lightweight MLflow index alone.

---

## 15. Model ID Normalization

The model ID originally obtained from MLflow can be replaced by a more authoritative value in the stored metadata.

The module checks:

```text
modelId
id
MLflow model_id
```

in that order.

This helps maintain consistency with the original Hugging Face metadata.

---

## 16. Author Extraction

Author information is determined using:

```text
metadata["author"]
```

when available.

If no explicit author is present, the Hugging Face namespace is used.

Example:

```text
HuggingFaceTB/SmolLM2-360M
```

produces:

```text
HuggingFaceTB
```

as the fallback author/namespace.

---

## 17. License Extraction

The module first attempts to retrieve the license from:

```text
card_data.license
```

If this is unavailable, it searches Hugging Face tags for entries such as:

```text
license:apache-2.0
```

If no license can be determined:

```text
unknown
```

is used.

License identifiers are normalized to lowercase.

---

## 18. Pipeline Information

The model task is read from:

```text
pipeline_tag
```

Examples may include:

```text
text-generation
text-classification
summarization
question-answering
```

This field is particularly important because other Model Lake modules, such as the Recommender, use pipeline categories when matching models to tasks.

---

## 19. Library Information

The underlying model library is read from:

```text
library_name
```

Example values may include:

```text
transformers
diffusers
```

When unavailable:

```text
unknown
```

is used.

---

## 20. Parent and Child Relationships

The module checks optional metadata fields:

```text
parent_model
child_models
```

These are normalized into:

```text
has_base_model
child_count
```

These values provide lightweight relationship indicators in the catalog.

They are separate from the repository commit lineage stored in Allas.

---

## 21. Namespace

The Hugging Face namespace is extracted from the model ID.

Example:

```text
TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

produces:

```text
TinyLlama
```

When the model ID does not contain a namespace, the value:

```text
other
```

is used.

---

## 22. Catalog Record Structure

Each normalized catalog row contains fields such as:

```text
model_id
author
created_at
last_modified
downloads
likes
pipeline
license
library
namespace
run_id
child_count
has_base_model
```

---

## 23. Deduplication

The same model can be represented by more than one MLflow run.

The user-facing catalog should contain one row per model.

Therefore:

```python
drop_duplicates(
    subset=["model_id"],
    keep="first"
)
```

is applied.

Conceptually:

```text
Model A / MLflow Run 1
Model A / MLflow Run 2
Model B / MLflow Run 3
        ↓
Deduplication
        ↓
Model A
Model B
```

---

## 24. Default Sorting

Catalog models are sorted by:

```text
downloads descending
```

The most downloaded models therefore appear first by default.

This is only a presentation ordering.

Downloads should not be interpreted as model quality or accuracy.

---

## 25. Failure Isolation

A failure while processing one MLflow run does not stop the complete catalog.

For example:

```text
Run A → valid
Run B → metadata missing
Run C → valid
```

The Catalog continues processing Run C.

Similarly, failure to load an individual Allas metadata record causes that model to be skipped rather than crashing the full catalog.

---

## 26. Empty Catalog Behaviour

The module returns an empty pandas DataFrame if:

- MLflow cannot be queried,
- the MLflow experiment contains no runs,
- no valid models remain after filtering,
- or all corresponding metadata/lineage objects are unavailable.

This allows the dashboard to handle the unavailable state cleanly.

---

## 27. Interaction with the Harvester

The Harvester produces the information consumed by the Catalog.

```text
Harvester
   │
   ├────────► MLflow
   │           searchable model entry
   │
   ├────────► Allas metadata/
   │           complete metadata
   │
   └────────► Allas lineage/
               repository history
```

The Catalog reads these records later.

---

## 28. Interaction with the Recommender

The Recommender also uses the Model Lake MLflow catalog.

The Catalog and Recommender serve different purposes:

### Catalog

```text
Human browsing and detailed inspection
```

### Recommender

```text
Task-based model retrieval and ranking
```

Both rely on the same underlying harvested information.

---

## 29. Interaction with the Agent

The AI Agent uses Catalog functions for:

- catalog summaries,
- individual model information,
- stored metadata,
- stored lineage.

Conceptually:

```text
Agent
   ↓
agent/tools.py
   ↓
Catalog
   ↓
MLflow + Allas
```

---

## 30. Complete Architecture

```text
                 Harvester
                    │
          ┌─────────┴─────────┐
          │                   │
          ▼                   ▼
       MLflow               Allas
     Model Index       Metadata + Lineage
          │                   │
          └─────────┬─────────┘
                    ▼
              Catalog Module
                    │
                    ▼
              pandas DataFrame
                    │
          ┌─────────┴─────────┐
          ▼                   ▼
      Dashboard             Agent
```

---

## 31. Design Decisions

### Why not build the catalog directly from Allas?

Allas is used as object storage for rich model information.

Object storage is not intended to serve as the primary searchable catalog index.

Using MLflow for model discovery provides a more appropriate searchable layer.

Therefore:

```text
MLflow → discover
Allas  → enrich
```

---

### Why require lineage?

The catalog currently checks for the expected lineage object before adding the model.

This acts as a lightweight indication that the harvesting process produced the expected provenance information.

---

## 32. Limitations and Future Work

Potential future improvements include:

- additional filtering,
- full-text metadata search,
- model-card search,
- richer lineage relationships,
- direct display of distilled models alongside harvested source models,
- benchmark information,
- model-size information,
- governance-policy status,
- deployment status,
- and evaluation-history integration.

A future unified catalog could combine:

```text
Harvested Models
      +
Distilled Models
      +
Deployed Variants
```

into a single lifecycle-oriented model view.