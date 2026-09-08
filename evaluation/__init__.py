"""
Model evaluation package.

This package provides the components used to continuously evaluate
deployed Model Lake models.

The evaluation workflow compares the response of each deployed model
against a reference LLM using the same prompt.

High-level flow:

    Prompt bank
        ↓
    Reference LLM
        ↓
    Reference response
        │
        │ compare with
        ▼
    Deployed Model Lake model
        ↓
    Model response
        ↓
    Semantic similarity
        ↓
    Runtime telemetry
        ↓
    SQLite evaluation history

The package exposes database helpers, prompt selection, and semantic
similarity calculation for use by the evaluator and dashboard.
"""

from .database import (
    initialize_evaluation_database,
    save_evaluation_result,
    get_evaluation_results,
    get_latest_evaluation_for_model,
)

from .prompts import (
    PROMPTS,
    get_prompt,
)

from .similarity import (
    calculate_semantic_similarity,
)