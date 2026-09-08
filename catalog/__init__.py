"""
Model catalog package.

This package provides the read-side interface for browsing models
that have already been harvested into the Model Lake.

The catalog combines two storage layers:

    MLflow
        -> searchable index of harvested models

    CSC Allas Object Storage
        -> complete model metadata and lineage information

The functions exposed here are used primarily by the dashboard to
build the model catalog and retrieve detailed information for an
individual model.
"""

from .model_catalog import (
    get_catalog_models,
    get_model_metadata,
    get_model_lineage,
)