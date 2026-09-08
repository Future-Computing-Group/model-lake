"""
Supported student-model definitions for Model Lake distillation.

The current distillation workflow deliberately restricts student
selection to a small set of lightweight causal language models.

This provides predictable resource requirements and keeps the
prototype suitable for environments where GPU memory is limited.

Each entry contains:

- a display name,
- the corresponding Hugging Face model ID,
- a filesystem-friendly slug,
- and a short recommendation shown to the user.
"""


# ============================================================
# AVAILABLE STUDENT MODELS
# ============================================================

AVAILABLE_STUDENT_MODELS = {

    "SmolLM2-135M": {

        "name":
            "SmolLM2-135M",

        "hf_id":
            "HuggingFaceTB/SmolLM2-135M",

        "slug":
            "smollm2-135m",

        "note": (
            "Smallest option. Recommended when compute "
            "resources are limited."
        ),
    },


    "SmolLM2-360M": {

        "name":
            "SmolLM2-360M",

        "hf_id":
            "HuggingFaceTB/SmolLM2-360M",

        "slug":
            "smollm2-360m",

        "note": (
            "Recommended default for the Model Lake "
            "distillation workflow."
        ),
    },
}


# ============================================================
# GET STUDENT MODEL
# ============================================================

def get_student_model(
    model_name: str,
):
    """
    Return the configuration of a supported student model.

    Parameters
    ----------
    model_name:
        Human-readable student-model name used by the dashboard.

    Returns
    -------
    dict
        Copy of the configured student-model metadata.

    Raises
    ------
    ValueError
        If the requested model is not part of the supported
        distillation configuration.

    Notes
    -----
    Returning a copy prevents callers from unintentionally modifying
    the shared `AVAILABLE_STUDENT_MODELS` configuration.
    """

    model = AVAILABLE_STUDENT_MODELS.get(
        model_name
    )


    if model is None:

        raise ValueError(
            f"Unsupported student model: {model_name}"
        )


    return dict(
        model
    )