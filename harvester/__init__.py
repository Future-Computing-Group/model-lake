"""
Model harvesting package.

This package provides the public interface for discovering and
ingesting models from Hugging Face into the Model Lake.

The main harvesting workflow is implemented in
`huggingface_harvester.py`. The functions and configuration
constants exposed here are imported by both the dashboard and
other Model Lake modules.

High-level harvesting flow:

    Hugging Face
        ↓
    Model discovery
        ↓
    Metadata + repository history
        ↓
    ┌──────────────────────┐
    │                      │
    ▼                      ▼
  Allas                  MLflow
  Full metadata          Searchable catalog
  and lineage            information
"""

from .huggingface_harvester import (
    HARVEST_CATEGORIES,
    HARVEST_SORT_OPTIONS,
    DEFAULT_CATEGORIES,
    DEFAULT_MODELS_PER_CATEGORY,
    DEFAULT_SORT_BY,
    harvest_models,
    process_model,
)