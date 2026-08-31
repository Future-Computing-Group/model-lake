# ============================================================
# AVAILABLE STUDENT MODELS
# ============================================================

AVAILABLE_STUDENT_MODELS = {
    "SmolLM2-135M": {
        "name": "SmolLM2-135M",
        "hf_id": "HuggingFaceTB/SmolLM2-135M",
        "slug": "smollm2-135m",
        "note": (
            "Smallest option. Recommended when compute "
            "resources are limited."
        ),
    },

    "SmolLM2-360M": {
        "name": "SmolLM2-360M",
        "hf_id": "HuggingFaceTB/SmolLM2-360M",
        "slug": "smollm2-360m",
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
    Return configuration for a supported student model.
    """

    model = AVAILABLE_STUDENT_MODELS.get(
        model_name
    )

    if model is None:

        raise ValueError(
            f"Unsupported student model: {model_name}"
        )

    return dict(model)