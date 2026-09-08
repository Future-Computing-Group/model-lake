"""
Model recommendation package.

This package provides the components required to recommend suitable
models from the Model Lake for a user-provided CSV dataset.

The recommendation workflow has two main stages:

    CSV dataset
        ↓
    CSVInterpreter
        ↓
    Compact dataset fingerprint
        ↓
    ModelRecommender
        ↓
    LLM-based task classification
        ↓
    Matching Model Lake models
        ↓
    Ranked recommendations

`CSVInterpreter` is responsible only for understanding the structure
of the uploaded dataset.

`ModelRecommender` uses that dataset description to identify an
appropriate machine-learning task and then searches the MLflow-backed
Model Lake catalog for suitable models.
"""

from .csv_interpreter import (
    CSVInterpreter,
)

from .model_recommender import (
    ModelRecommender,
)