"""
Tool implementations used by the Model Lake AI Agent.

The language model itself does not directly query MLflow, Allas,
Hugging Face, or infrastructure services.

Instead, it requests one of the tools defined in this module.

These tools provide a controlled interface to:

- Model Lake service status,
- catalog statistics,
- individual model information,
- harvested metadata,
- harvested repository lineage,
- and live Hugging Face model-card documentation.

High-level relationship:

    Ollama Agent
        ↓
    Tool name + arguments
        ↓
    execute_tool()
        ↓
    Python tool function
        ↓
    Catalog / Allas / Hugging Face / service checks
        ↓
    Structured dictionary result
        ↓
    Ollama Agent

Returning structured dictionaries makes the tool results easier for
the LLM to interpret and combine.
"""

from huggingface_hub import (
    ModelCard,
)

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
# MODEL LAKE SERVICE STATUS
# ============================================================

def get_model_lake_services():
    """
    Return the availability of important Model Lake services.

    The checks are implemented in the shared project utilities.

    Returns
    -------
    dict
        Service names mapped to `online` or `offline`.
    """

    return {

        "MLflow":
            (
                "online"
                if check_mlflow_status()
                else "offline"
            ),

        "Allas Storage":
            (
                "online"
                if check_allas_status()
                else "offline"
            ),

        "Hugging Face":
            (
                "online"
                if check_huggingface_status()
                else "offline"
            ),

        "Agentic Backbone":
            (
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
    Return a compact summary of the current Model Lake catalog.

    The catalog is reconstructed through the Catalog module, which
    uses MLflow as the searchable index and Allas for detailed
    metadata.

    Returns
    -------
    dict
        Total model count and available pipeline categories.
    """

    df = (
        get_catalog_models()
    )


    if df.empty:

        return {

            "total_models":
                0,

            "pipeline_types":
                [],

            "pipeline_count":
                0,
        }


    pipelines = sorted(
        df[
            "pipeline"
        ]
        .dropna()
        .astype(
            str
        )
        .unique()
        .tolist()
    )


    return {

        "total_models":
            len(
                df
            ),

        "pipeline_count":
            len(
                pipelines
            ),

        "pipeline_types":
            pipelines,
    }


# ============================================================
# MOST DOWNLOADED MODEL
# ============================================================

def get_most_downloaded_model():
    """
    Return the most downloaded model currently in the catalog.

    Download and like values originate from Hugging Face metadata
    harvested into the Model Lake.
    """

    df = (
        get_catalog_models()
    )


    if df.empty:

        return {
            "error":
                "No models found."
        }


    row = (
        df.sort_values(
            "downloads",
            ascending=False,
        )
        .iloc[0]
    )


    return {

        "model_id":
            row[
                "model_id"
            ],

        "downloads":
            int(
                row.get(
                    "downloads",
                    0,
                )
            ),

        "likes":
            int(
                row.get(
                    "likes",
                    0,
                )
            ),

        "pipeline":
            row.get(
                "pipeline",
                "unknown",
            ),

        "license":
            row.get(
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
    Return normalized catalog information for one model.

    Lookup strategy
    ---------------
    1. Try an exact, case-insensitive model-ID match.
    2. If no exact match exists, perform a case-insensitive
       substring search.

    The first matching catalog result is returned.

    Parameters
    ----------
    model_id:
        Full Hugging Face model ID or partial model-name search
        string.
    """

    df = (
        get_catalog_models()
    )


    if df.empty:

        return {
            "error":
                "Model catalog is empty."
        }


    # --------------------------------------------------------
    # Prefer exact model-ID matches.
    # --------------------------------------------------------

    result = df[
        df[
            "model_id"
        ]
        .astype(
            str
        )
        .str.lower()
        ==
        model_id.lower()
    ]


    # --------------------------------------------------------
    # Fall back to partial model-name search so the user does not
    # always need to know the full Hugging Face namespace.
    # --------------------------------------------------------

    if result.empty:

        result = df[
            df[
                "model_id"
            ]
            .astype(
                str
            )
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


    row = (
        result.iloc[0]
    )


    return {

        "model_id":
            row.get(
                "model_id"
            ),

        "author":
            row.get(
                "author"
            ),

        "pipeline":
            row.get(
                "pipeline"
            ),

        "license":
            row.get(
                "license"
            ),

        "downloads":
            int(
                row.get(
                    "downloads",
                    0,
                )
            ),

        "likes":
            int(
                row.get(
                    "likes",
                    0,
                )
            ),

        "created_at":
            str(
                row.get(
                    "created_at",
                    ""
                )
            ),

        "last_modified":
            str(
                row.get(
                    "last_modified",
                    ""
                )
            ),
    }


# ============================================================
# HARVESTED MODEL METADATA
# ============================================================

def read_model_metadata(
    model_id: str,
):
    """
    Load detailed harvested metadata for one model from Allas.

    The Catalog module reconstructs the expected Allas object name
    using the model ID and returns the stored JSON document.

    Errors are converted into structured dictionaries so the agent
    can explain retrieval failures instead of crashing.
    """

    try:

        return get_model_metadata(
            model_id
        )


    except Exception as exc:

        return {
            "error":
                (
                    f"Could not load metadata for "
                    f"{model_id}: {exc}"
                )
        }


# ============================================================
# HARVESTED MODEL LINEAGE
# ============================================================

def read_model_lineage(
    model_id: str,
):
    """
    Load stored repository lineage for one harvested model.

    In the current Model Lake implementation, harvested-model
    lineage represents Hugging Face repository commit/version
    history.

    Returns
    -------
    dict
        Model ID, number of commits, and complete lineage records.
    """

    try:

        lineage = get_model_lineage(
            model_id
        )


        return {

            "model_id":
                model_id,

            "commit_count":
                len(
                    lineage
                ),

            "lineage":
                lineage,
        }


    except Exception as exc:

        return {
            "error":
                (
                    f"Could not load lineage for "
                    f"{model_id}: {exc}"
                )
        }


# ============================================================
# LIVE HUGGING FACE MODEL CARD
# ============================================================

def get_huggingface_model_card(
    model_id: str,
):
    """
    Retrieve the current Hugging Face model card for a model.

    This tool complements harvested Model Lake metadata.

    It is primarily intended for questions such as:

    - What does this model do?
    - What is its intended use?
    - What architecture does it use?
    - What limitations are documented?
    - How was it trained?

    Parameters
    ----------
    model_id:
        Hugging Face repository/model identifier.

    Returns
    -------
    dict
        Model-card text and structured card metadata.

    Notes
    -----
    The text is truncated before being returned to the LLM so that
    a very large model card does not overwhelm the context window
    of the relatively small agentic backbone.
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


        # ----------------------------------------------------
        # Keep tool output manageable for the 3B-class agent.
        # ----------------------------------------------------

        max_chars = (
            12000
        )


        if len(
            text
        ) > max_chars:

            text = (
                text[
                    :max_chars
                ]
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

            "model_id":
                model_id,

            "model_card":
                text,

            "card_metadata":
                metadata,
        }


    except Exception as exc:

        return {
            "error":
                (
                    "Could not retrieve Hugging Face "
                    f"model card for {model_id}: {exc}"
                )
        }


# ============================================================
# TOOL REGISTRY
# ============================================================
#
# This dictionary maps the function names exposed to Ollama to
# their actual Python implementations.
#
# Keeping tool registration centralized makes the execution layer
# independent of the LLM orchestration code.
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


# ============================================================
# TOOL DISPATCHER
# ============================================================

def execute_tool(
    tool_name: str,
    arguments: dict | None = None,
):
    """
    Execute one registered Model Lake agent tool.

    Parameters
    ----------
    tool_name:
        Function name selected by the LLM.

    arguments:
        Keyword arguments supplied by the LLM.

    Returns
    -------
    object
        Tool result, normally represented as a dictionary.

    Notes
    -----
    Tool errors are converted into structured error messages rather
    than propagated back through the agent loop.
    """

    arguments = (
        arguments
        or {}
    )


    function = (
        TOOL_FUNCTIONS.get(
            tool_name
        )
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


    except TypeError as exc:

        return {
            "error":
                (
                    f"Invalid arguments for "
                    f"{tool_name}: {exc}"
                )
        }


    except Exception as exc:

        return {
            "error":
                (
                    f"Tool {tool_name} failed: "
                    f"{exc}"
                )
        }