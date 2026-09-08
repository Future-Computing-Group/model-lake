"""
Model catalog retrieval for the Model Lake.

This module builds a user-facing catalog of harvested models by
combining information stored in MLflow with richer metadata stored
in CSC Allas Object Storage.

Storage responsibilities are intentionally separated:

    MLflow
        - searchable index
        - model identifiers
        - source information
        - lightweight searchable tags

    Allas
        - complete Hugging Face metadata
        - repository lineage/history

The catalog first queries MLflow to determine which models are
registered. For each valid harvested model, the corresponding
metadata is then retrieved from Allas and normalized into a pandas
DataFrame used by the dashboard.

Allas is therefore not enumerated to discover models. MLflow remains
the primary searchable Model Lake index.
"""

import pandas as pd
import mlflow

from utils import (
    setup_mlflow,
    get_s3_client,
    get_bucket_name,
    load_json_from_allas,
    make_safe_model_name,
    get_env,
)


# ============================================================
# STORAGE CONFIGURATION
# ============================================================
#
# These prefixes match the object naming convention used by the
# Harvester module when metadata and lineage are uploaded to Allas.
# ============================================================

METADATA_PREFIX = "metadata"

LINEAGE_PREFIX = "lineage"


# Limit the number of MLflow runs considered when building the
# catalog. The value can be overridden through the root .env file.

MAX_MLFLOW_RESULTS = int(
    get_env(
        "MAX_MLFLOW_RESULTS",
        100,
    )
)


# ============================================================
# INITIALIZE MLFLOW
# ============================================================

def initialize_catalog():
    """
    Configure the shared MLflow tracking connection.

    Returns
    -------
    dict
        MLflow configuration information returned by the project's
        shared `setup_mlflow()` utility.
    """

    return setup_mlflow()


# ============================================================
# MODEL METADATA
# ============================================================

def get_model_metadata(
    model_id: str,
):
    """
    Load the complete stored metadata for one harvested model.

    Parameters
    ----------
    model_id:
        Hugging Face model identifier.

    Returns
    -------
    dict
        Metadata document retrieved from Allas.

    Notes
    -----
    The object name is reconstructed using the same safe-name
    convention used by the Harvester module.
    """

    safe_name = make_safe_model_name(
        model_id
    )


    metadata_key = (
        f"{METADATA_PREFIX}/"
        f"{safe_name}_metadata.json"
    )


    return load_json_from_allas(
        metadata_key
    )


# ============================================================
# MODEL LINEAGE
# ============================================================

def get_model_lineage(
    model_id: str,
):
    """
    Load the stored repository lineage/history for one model.

    Parameters
    ----------
    model_id:
        Hugging Face model identifier.

    Returns
    -------
    list | dict
        Lineage information previously stored in Allas by the
        Harvester module.
    """

    safe_name = make_safe_model_name(
        model_id
    )


    lineage_key = (
        f"{LINEAGE_PREFIX}/"
        f"{safe_name}_lineage.json"
    )


    return load_json_from_allas(
        lineage_key
    )


# ============================================================
# CHECK LINEAGE EXISTS
# ============================================================

def lineage_exists(
    model_id: str,
):
    """
    Check whether lineage information exists in Allas.

    The catalog only includes models whose lineage object can be
    found. This helps ensure that catalog entries represent models
    whose harvesting/provenance process completed sufficiently.

    Returns
    -------
    bool
        True when the expected lineage object exists.
    """

    safe_name = make_safe_model_name(
        model_id
    )


    lineage_key = (
        f"{LINEAGE_PREFIX}/"
        f"{safe_name}_lineage.json"
    )


    try:

        s3 = get_s3_client()


        # `head_object` checks for the object without downloading
        # the complete lineage document.

        s3.head_object(
            Bucket=get_bucket_name(),
            Key=lineage_key,
        )


        return True


    except Exception:

        return False


# ============================================================
# LICENSE EXTRACTION
# ============================================================

def extract_license(
    metadata: dict,
):
    """
    Extract and normalize a model license from Hugging Face metadata.

    License information is first read from `card_data`.

    When that field is unavailable, Hugging Face tags such as:

        license:apache-2.0

    are used as a fallback.

    Returns
    -------
    str
        Lowercase license identifier, or `unknown` when the license
        cannot be determined.
    """

    license_type = (
        "unknown"
    )


    # --------------------------------------------------------
    # Preferred source: Hugging Face model-card metadata
    # --------------------------------------------------------

    card_data = metadata.get(
        "card_data",
        {}
    )


    if isinstance(
        card_data,
        dict,
    ):

        license_type = (
            card_data.get(
                "license",
                "unknown",
            )
            or "unknown"
        )


    # --------------------------------------------------------
    # Fallback: inspect Hugging Face model tags
    # --------------------------------------------------------

    if (
        not license_type
        or license_type == "unknown"
    ):

        tags = metadata.get(
            "tags",
            []
        )


        if isinstance(
            tags,
            list,
        ):

            for tag in tags:

                if (
                    isinstance(
                        tag,
                        str,
                    )
                    and tag.startswith(
                        "license:"
                    )
                ):

                    license_type = (
                        tag.split(
                            ":",
                            1,
                        )[1]
                    )


                    break


    return str(
        license_type
    ).lower()


# ============================================================
# MODEL AUTHOR
# ============================================================

def extract_author(
    metadata: dict,
    model_id: str,
):
    """
    Determine the author or organization associated with a model.

    The explicit metadata author is preferred.

    If no author is provided, the Hugging Face namespace from a
    repository ID such as:

        organization/model-name

    is used as a fallback.
    """

    author = metadata.get(
        "author"
    )


    if author:

        return author


    if "/" in model_id:

        return model_id.split(
            "/",
            1,
        )[0]


    return "Unknown"


# ============================================================
# BUILD CATALOG
# ============================================================

def get_catalog_models():
    """
    Build the normalized Model Lake model catalog.

    Workflow
    --------
    1. Configure MLflow.
    2. Query the configured MLflow experiment.
    3. Inspect runs representing harvested models.
    4. Verify that lineage information exists in Allas.
    5. Load the complete model metadata from Allas.
    6. Normalize relevant fields into catalog records.
    7. Remove duplicate model IDs.
    8. Sort models by download count.

    Returns
    -------
    pandas.DataFrame
        One normalized row per catalog model.

        An empty DataFrame is returned when MLflow cannot be queried
        or when no valid catalog models are available.

    Notes
    -----
    MLflow determines which models belong to the catalog. Allas is
    used only to enrich those indexed models with detailed metadata.
    """

    # ========================================================
    # CONFIGURE MLFLOW
    # ========================================================

    mlflow_info = (
        initialize_catalog()
    )


    experiment_name = (
        mlflow_info[
            "experiment_name"
        ]
    )


    # ========================================================
    # RETRIEVE INDEXED MODEL RUNS
    # ========================================================

    try:

        runs = mlflow.search_runs(
            experiment_names=[
                experiment_name
            ],
            max_results=(
                MAX_MLFLOW_RESULTS
            ),
        )


    except Exception as exc:

        print(
            f"Could not query MLflow: "
            f"{exc}"
        )


        return pd.DataFrame()


    if runs.empty:

        return pd.DataFrame()


    catalog_models = []


    # ========================================================
    # PROCESS MLFLOW RUNS
    # ========================================================

    for _, run in runs.iterrows():

        try:

            run_id = run.get(
                "run_id"
            )


            model_id = run.get(
                "tags.model_id"
            )


            # Runs without a valid model identifier cannot be
            # represented as catalog models.

            if (
                not model_id
                or model_id == "Unknown"
            ):

                continue


            # ------------------------------------------------
            # Restrict the catalog to Hugging Face harvested
            # entries when a source tag is present.
            # ------------------------------------------------

            source = run.get(
                "tags.source",
                ""
            )


            model_type = run.get(
                "tags.model_type",
                ""
            )


            if (
                source
                and source != "huggingface"
            ):

                continue


            # ------------------------------------------------
            # Require stored lineage information.
            #
            # This excludes incomplete harvested entries where the
            # expected provenance object is not available.
            # ------------------------------------------------

            if not lineage_exists(
                model_id
            ):

                continue


            # ------------------------------------------------
            # Load complete metadata from Allas.
            # ------------------------------------------------

            try:

                metadata = (
                    get_model_metadata(
                        model_id
                    )
                )


            except Exception as exc:

                print(
                    f"Could not load metadata "
                    f"for {model_id}: {exc}"
                )


                continue


            # ------------------------------------------------
            # Normalize model ID using the richer stored metadata
            # when possible.
            # ------------------------------------------------

            model_id = (
                metadata.get(
                    "modelId"
                )
                or metadata.get(
                    "id"
                )
                or model_id
            )


            # =================================================
            # NORMALIZE BASIC MODEL METADATA
            # =================================================

            author = (
                extract_author(
                    metadata,
                    model_id,
                )
            )


            created_at = (
                metadata.get(
                    "created_at",
                    "Unknown",
                )
            )


            last_modified = (
                metadata.get(
                    "last_modified",
                    "Unknown",
                )
            )


            downloads = (
                metadata.get(
                    "downloads",
                    0,
                )
                or 0
            )


            likes = (
                metadata.get(
                    "likes",
                    0,
                )
                or 0
            )


            pipeline = (
                metadata.get(
                    "pipeline_tag",
                    "unknown",
                )
                or "unknown"
            )


            library = (
                metadata.get(
                    "library_name",
                    "unknown",
                )
                or "unknown"
            )


            license_type = (
                extract_license(
                    metadata
                )
            )


            # =================================================
            # OPTIONAL MODEL RELATIONSHIPS
            # =================================================
            #
            # These fields are included when present in the stored
            # metadata and allow the catalog to expose simple
            # parent/child relationship indicators.
            # =================================================

            child_models = (
                metadata.get(
                    "child_models",
                    [],
                )
            )


            if isinstance(
                child_models,
                list,
            ):

                child_count = len(
                    child_models
                )


            else:

                child_count = 0


            parent_model = (
                metadata.get(
                    "parent_model"
                )
            )


            has_base_model = bool(
                parent_model
                and parent_model != "None"
            )


            # =================================================
            # HUGGING FACE NAMESPACE
            # ========================================================
            #
            # For IDs such as `organization/model`, the namespace
            # provides a useful organization/author grouping field.
            # =================================================

            namespace = (
                model_id.split(
                    "/",
                    1,
                )[0]

                if "/" in model_id

                else "other"
            )


            # =================================================
            # ADD NORMALIZED CATALOG RECORD
            # =================================================

            catalog_models.append(
                {
                    "model_id":
                        model_id,

                    "author":
                        author,

                    "created_at":
                        created_at,

                    "last_modified":
                        last_modified,

                    "downloads":
                        int(
                            downloads
                        ),

                    "likes":
                        int(
                            likes
                        ),

                    "pipeline":
                        pipeline,

                    "license":
                        license_type,

                    "library":
                        library,

                    "namespace":
                        namespace,

                    "run_id":
                        run_id,

                    "child_count":
                        child_count,

                    "has_base_model":
                        has_base_model,
                }
            )


        except Exception as exc:

            # A malformed individual run should not prevent the
            # remaining catalog models from being processed.

            print(
                f"Failed processing "
                f"MLflow catalog run: "
                f"{exc}"
            )


            continue


    # ========================================================
    # BUILD FINAL DATAFRAME
    # ========================================================

    if not catalog_models:

        return pd.DataFrame()


    df = pd.DataFrame(
        catalog_models
    )


    # A single Hugging Face model can be represented by multiple
    # MLflow runs. The user-facing catalog should contain only one
    # row per model ID.

    df = df.drop_duplicates(
        subset=[
            "model_id"
        ],
        keep="first",
    )


    # Present the most downloaded models first by default.

    df = df.sort_values(
        by=[
            "downloads"
        ],
        ascending=False,
    )


    return df.reset_index(
        drop=True
    )