import pandas as pd
import mlflow

from utils import (
    setup_mlflow,
    get_s3_client,
    get_bucket_name,
    load_json_from_allas,
    make_safe_model_name,
    get_env
)


# ============================================================
# STORAGE PREFIXES
# ============================================================

METADATA_PREFIX = "metadata"
LINEAGE_PREFIX = "lineage"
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
    Configure MLflow using the shared project utilities.
    """

    return setup_mlflow()


# ============================================================
# MODEL METADATA
# ============================================================

def get_model_metadata(
    model_id: str,
):
    """
    Load metadata for one harvested model from Allas.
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
    Load lineage history for one harvested model from Allas.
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
    Check whether lineage information exists for a model.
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
    Extract license from Hugging Face metadata.

    First checks card_data, then falls back to tags such as:
        license:apache-2.0
    """

    license_type = "unknown"


    # --------------------------------------------------------
    # Model card metadata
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
    # Tag fallback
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
                    isinstance(tag, str)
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
    Extract author from metadata or fall back to the
    Hugging Face namespace.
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
# CATALOG
# ============================================================

def get_catalog_models():
    """
    Build the Model Lake catalog.

    MLflow acts as the searchable index of harvested models.
    Detailed metadata is then retrieved from Allas.
    """

    # --------------------------------------------------------
    # Configure MLflow
    # --------------------------------------------------------

    mlflow_info = initialize_catalog()

    experiment_name = (
        mlflow_info[
            "experiment_name"
        ]
    )


    # --------------------------------------------------------
    # Retrieve harvested model runs
    # --------------------------------------------------------

    try:

        runs = mlflow.search_runs(
            experiment_names=[
                experiment_name
            ],
            max_results=MAX_MLFLOW_RESULTS,
        )

    except Exception as e:

        print(
            f"Could not query MLflow: {e}"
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


            if (
                not model_id
                or model_id == "Unknown"
            ):

                continue


            # ------------------------------------------------
            # Optional:
            # Only include runs created by the harvester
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
            # Ensure lineage exists
            # ------------------------------------------------

            if not lineage_exists(
                model_id
            ):

                continue


            # ------------------------------------------------
            # Load metadata from Allas
            # ------------------------------------------------

            try:

                metadata = (
                    get_model_metadata(
                        model_id
                    )
                )

            except Exception as e:

                print(
                    f"Could not load metadata "
                    f"for {model_id}: {e}"
                )

                continue


            # ------------------------------------------------
            # Normalize model ID
            # ------------------------------------------------

            model_id = (
                metadata.get("modelId")
                or metadata.get("id")
                or model_id
            )


            # ------------------------------------------------
            # Basic metadata
            # ------------------------------------------------

            author = extract_author(
                metadata,
                model_id,
            )


            created_at = metadata.get(
                "created_at",
                "Unknown",
            )


            last_modified = metadata.get(
                "last_modified",
                "Unknown",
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


            # ------------------------------------------------
            # Parent / child relationships
            # ------------------------------------------------

            child_models = metadata.get(
                "child_models",
                [],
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


            parent_model = metadata.get(
                "parent_model"
            )


            has_base_model = bool(
                parent_model
                and parent_model != "None"
            )


            # ------------------------------------------------
            # Namespace
            # ------------------------------------------------

            namespace = (

                model_id.split(
                    "/",
                    1,
                )[0]

                if "/" in model_id

                else "other"
            )


            # ------------------------------------------------
            # Add catalog record
            # ------------------------------------------------

            catalog_models.append(
                {
                    "model_id": (
                        model_id
                    ),

                    "author": (
                        author
                    ),

                    "created_at": (
                        created_at
                    ),

                    "last_modified": (
                        last_modified
                    ),

                    "downloads": int(
                        downloads
                    ),

                    "likes": int(
                        likes
                    ),

                    "pipeline": (
                        pipeline
                    ),

                    "license": (
                        license_type
                    ),

                    "library": (
                        library
                    ),

                    "namespace": (
                        namespace
                    ),

                    "run_id": (
                        run_id
                    ),

                    "child_count": (
                        child_count
                    ),

                    "has_base_model": (
                        has_base_model
                    ),
                }
            )


        except Exception as e:

            print(
                f"Failed processing "
                f"MLflow catalog run: {e}"
            )

            continue


    # ========================================================
    # DATAFRAME
    # ========================================================

    if not catalog_models:

        return pd.DataFrame()


    df = pd.DataFrame(
        catalog_models
    )


    # One model may have several MLflow runs.
    df = df.drop_duplicates(
        subset=[
            "model_id"
        ],
        keep="first",
    )


    # Most popular models first.
    df = df.sort_values(
        by=[
            "downloads"
        ],
        ascending=False,
    )


    return df.reset_index(
        drop=True
    )