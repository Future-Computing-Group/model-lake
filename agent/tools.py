import json

from huggingface_hub import ModelCard

from catalog import (
    get_catalog_models,
    get_model_metadata,
    get_model_lineage,
)

from utils import (
    check_mlflow_status,
    check_allas_status,
    check_huggingface_status,
    check_agentic_backbone_status,
)


# ============================================================
# SERVICE STATUS
# ============================================================

def get_model_lake_services():
    """
    Return the status of important Model Lake services.
    """

    return {
        "MLflow": (
            "online"
            if check_mlflow_status()
            else "offline"
        ),

        "Allas Storage": (
            "online"
            if check_allas_status()
            else "offline"
        ),

        "Hugging Face": (
            "online"
            if check_huggingface_status()
            else "offline"
        ),

        "Agentic Backbone": (
            "online"
            if check_agentic_backbone_status()
            else "offline"
        ),
    }


# ============================================================
# CATALOG SUMMARY
# ============================================================

def get_catalog_summary():
    """
    Return basic statistics about the Model Lake catalog.
    """

    df = get_catalog_models()

    if df.empty:

        return {
            "total_models": 0,
            "pipeline_types": [],
            "pipeline_count": 0,
        }


    pipelines = sorted(
        df["pipeline"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )


    return {
        "total_models": len(df),

        "pipeline_count": len(
            pipelines
        ),

        "pipeline_types": pipelines,
    }


# ============================================================
# MOST DOWNLOADED MODEL
# ============================================================

def get_most_downloaded_model():
    """
    Return the most downloaded model in the Model Lake.
    """

    df = get_catalog_models()

    if df.empty:

        return {
            "error": "No models found."
        }


    row = (
        df.sort_values(
            "downloads",
            ascending=False,
        )
        .iloc[0]
    )


    return {
        "model_id": row["model_id"],

        "downloads": int(
            row.get(
                "downloads",
                0,
            )
        ),

        "likes": int(
            row.get(
                "likes",
                0,
            )
        ),

        "pipeline": row.get(
            "pipeline",
            "unknown",
        ),

        "license": row.get(
            "license",
            "unknown",
        ),
    }


# ============================================================
# MODEL LOOKUP
# ============================================================

def get_model_info(
    model_id: str,
):
    """
    Return catalog information about one model.
    """

    df = get_catalog_models()

    if df.empty:

        return {
            "error": "Model catalog is empty."
        }


    result = df[
        df["model_id"]
        .astype(str)
        .str.lower()
        ==
        model_id.lower()
    ]


    if result.empty:

        # Allow partial model-name search.

        result = df[
            df["model_id"]
            .astype(str)
            .str.contains(
                model_id,
                case=False,
                na=False,
                regex=False,
            )
        ]


    if result.empty:

        return {
            "error":
            f"Model '{model_id}' was not found."
        }


    row = result.iloc[0]


    return {
        "model_id": row.get(
            "model_id"
        ),

        "author": row.get(
            "author"
        ),

        "pipeline": row.get(
            "pipeline"
        ),

        "license": row.get(
            "license"
        ),

        "downloads": int(
            row.get(
                "downloads",
                0,
            )
        ),

        "likes": int(
            row.get(
                "likes",
                0,
            )
        ),

        "created_at": str(
            row.get(
                "created_at",
                ""
            )
        ),

        "last_modified": str(
            row.get(
                "last_modified",
                ""
            )
        ),
    }


# ============================================================
# MODEL METADATA
# ============================================================

def read_model_metadata(
    model_id: str,
):
    """
    Load harvested metadata for one model from Allas.
    """

    try:

        return get_model_metadata(
            model_id
        )

    except Exception as e:

        return {
            "error":
            f"Could not load metadata for "
            f"{model_id}: {e}"
        }


# ============================================================
# MODEL LINEAGE
# ============================================================

def read_model_lineage(
    model_id: str,
):
    """
    Load repository commit lineage for one harvested model.
    """

    try:

        lineage = get_model_lineage(
            model_id
        )


        return {
            "model_id": model_id,

            "commit_count": len(
                lineage
            ),

            "lineage": lineage,
        }


    except Exception as e:

        return {
            "error":
            f"Could not load lineage for "
            f"{model_id}: {e}"
        }


# ============================================================
# HUGGING FACE MODEL CARD
# ============================================================

def get_huggingface_model_card(
    model_id: str,
):
    """
    Retrieve the Hugging Face model card for a model.

    Used when the user asks what a model does, its intended
    usage, limitations, architecture, training information, etc.
    """

    try:

        card = ModelCard.load(
            model_id
        )


        text = (
            card.text
            or
            "No model-card description available."
        )


        # Keep the tool response manageable for the 3B model.
        max_chars = 12000

        if len(text) > max_chars:

            text = (
                text[:max_chars]
                + "\n\n[Model card truncated]"
            )


        metadata = {}


        if card.data:

            try:

                metadata = (
                    card.data.to_dict()
                )

            except Exception:

                metadata = {}


        return {
            "model_id": model_id,

            "model_card": text,

            "card_metadata": metadata,
        }


    except Exception as e:

        return {
            "error":
            f"Could not retrieve Hugging Face "
            f"model card for {model_id}: {e}"
        }


# ============================================================
# TOOL DISPATCHER
# ============================================================

TOOL_FUNCTIONS = {
    "get_model_lake_services":
        get_model_lake_services,

    "get_catalog_summary":
        get_catalog_summary,

    "get_most_downloaded_model":
        get_most_downloaded_model,

    "get_model_info":
        get_model_info,

    "read_model_metadata":
        read_model_metadata,

    "read_model_lineage":
        read_model_lineage,

    "get_huggingface_model_card":
        get_huggingface_model_card,
}


def execute_tool(
    tool_name: str,
    arguments: dict | None = None,
):
    """
    Execute one registered agent tool.
    """

    arguments = (
        arguments
        or {}
    )


    function = TOOL_FUNCTIONS.get(
        tool_name
    )


    if function is None:

        return {
            "error":
            f"Unknown tool: {tool_name}"
        }


    try:

        return function(
            **arguments
        )

    except TypeError as e:

        return {
            "error":
            f"Invalid arguments for "
            f"{tool_name}: {e}"
        }

    except Exception as e:

        return {
            "error":
            f"Tool {tool_name} failed: {e}"
        }