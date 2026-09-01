import pandas as pd
import streamlit as st

from recommender import (
    CSVInterpreter,
    ModelRecommender,
)


# ============================================================
# TASK DISPLAY NAMES
# ============================================================

TASK_DISPLAY_NAMES = {

    "text-generation":
        "Text Generation",

    "text2text-generation":
        "Text-to-Text Generation",

    "text-classification":
        "Text Classification",

    "token-classification":
        "Token Classification",

    "question-answering":
        "Question Answering",

    "summarization":
        "Summarization",

    "feature-extraction":
        "Feature Extraction",

    "fill-mask":
        "Fill Mask",

    "image-classification":
        "Image Classification",

    "object-detection":
        "Object Detection",

    "image-segmentation":
        "Image Segmentation",

    "automatic-speech-recognition":
        "Automatic Speech Recognition",

    "audio-classification":
        "Audio Classification",
}


# ============================================================
# DISPLAY TASK
# ============================================================

def format_task_name(
    task,
):

    return (
        TASK_DISPLAY_NAMES.get(
            task,
            task,
        )
    )


# ============================================================
# DATASET PROFILE
# ============================================================

def render_dataset_profile(
    fingerprint,
):

    st.subheader(
        "Dataset Profile"
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    metric1, metric2, metric3 = (
        st.columns(3)
    )


    metric1.metric(
        "Rows",
        fingerprint.get(
            "row_count",
            0,
        ),
    )


    metric2.metric(
        "Columns",
        fingerprint.get(
            "column_count",
            0,
        ),
    )


    metric3.metric(
        "Sample Rows",
        len(
            fingerprint.get(
                "sample_data",
                [],
            )
        ),
    )


    # ========================================================
    # SCHEMA
    # ========================================================

    st.markdown(
        "#### Schema"
    )


    column_types = (
        fingerprint.get(
            "column_types",
            {}
        )
    )


    schema_df = (
        pd.DataFrame(
            [

                {

                    "Column":
                        column,

                    "Detected Type":
                        dtype,
                }

                for column, dtype
                in column_types.items()
            ]
        )
    )


    st.dataframe(

        schema_df,

        use_container_width=True,

        hide_index=True,
    )


    # ========================================================
    # SAMPLE
    # ========================================================

    st.markdown(
        "#### Data Sample"
    )


    sample_data = (
        fingerprint.get(
            "sample_data",
            []
        )
    )


    if sample_data:

        sample_df = (
            pd.DataFrame(
                sample_data
            )
        )


        st.dataframe(

            sample_df,

            use_container_width=True,

            hide_index=True,
        )


# ============================================================
# RECOMMENDATION RESULT
# ============================================================

def render_recommendation(
    recommendation,
):

    task_category = (
        recommendation.get(
            "task_category"
        )
        or "None"
    )


    reason = (
        recommendation.get(
            "reason"
        )
        or ""
    )


    if task_category == "None":

        st.error(
            reason
            or "No recommendation could be generated."
        )

        return


    st.success(
        "A suitable Model Lake task was identified."
    )


    st.subheader(
        "Recommended Task"
    )


    # ========================================================
    # RESULT
    # ========================================================

    result_col1, result_col2 = (
        st.columns(
            [
                1,
                2,
            ]
        )
    )


    with result_col1:

        st.metric(

            "Task Category",

            format_task_name(
                task_category
            ),
        )


    with result_col2:

        st.markdown(
            "**Why this task?**"
        )

        st.write(
            reason
        )


    # ========================================================
    # TECHNICAL CATEGORY
    # ========================================================

    with st.expander(
        "Technical Details",
        expanded=False,
    ):

        st.markdown(
            "**Pipeline tag**"
        )

        st.code(
            task_category,
            language=None,
        )


        reference_model = (
            recommendation.get(
                "reference_model"
            )
        )


        if reference_model:

            st.markdown(
                "**Recommendation model**"
            )

            st.code(
                reference_model,
                language=None,
            )


# ============================================================
# PAGE
# ============================================================

def render_recommender_page():

    st.title(
        "AI Model Recommender"
    )


    st.caption(
        "Analyze a dataset and identify the most suitable "
        "machine-learning task available in the Model Lake."
    )


    st.info(
        "The recommender profiles the uploaded dataset and "
        "uses the Model Lake agentic backbone to classify "
        "the most appropriate model task."
    )


    st.divider()


    # ========================================================
    # INPUT
    # ========================================================

    st.subheader(
        "Dataset"
    )


    input_col1, input_col2 = (
        st.columns(
            [
                3,
                1,
            ]
        )
    )


    with input_col1:

        uploaded_file = (
            st.file_uploader(

                "Upload CSV",

                type=[
                    "csv",
                ],

                help=(
                    "Only a small sample and the detected "
                    "schema are sent to the recommendation "
                    "model."
                ),
            )
        )


    with input_col2:

        sample_rows = (
            st.number_input(

                "Profile Rows",

                min_value=1,

                max_value=10,

                value=3,

                step=1,
            )
        )


    # ========================================================
    # NO DATASET
    # ========================================================

    if uploaded_file is None:

        st.write("")

        st.caption(
            "Upload a CSV dataset to begin."
        )

        return


    # ========================================================
    # PROFILE
    # ========================================================

    try:

        interpreter = (
            CSVInterpreter(

                file_source=(
                    uploaded_file
                ),

                file_name=(
                    uploaded_file.name
                ),
            )
        )


        fingerprint = (
            interpreter.profile_data(

                sample_rows=int(
                    sample_rows
                )
            )
        )


    except Exception as exc:

        st.error(
            "Could not profile the uploaded dataset."
        )

        st.exception(
            exc
        )

        return


    # ========================================================
    # DATASET
    # ========================================================

    st.divider()


    render_dataset_profile(
        fingerprint
    )


    # ========================================================
    # RECOMMEND
    # ========================================================

    st.divider()


    st.subheader(
        "Task Recommendation"
    )


    st.caption(
        "The Model Lake recommender will inspect the "
        "dataset profile and select one registered "
        "machine-learning task."
    )


    if st.button(

        "Generate Recommendation",

        type="primary",

        use_container_width=True,
    ):

        with st.spinner(
            "Analyzing dataset..."
        ):

            recommender = (
                ModelRecommender()
            )


            recommendation = (
                recommender
                .get_recommendation(
                    fingerprint
                )
            )


            st.session_state[
                "latest_model_recommendation"
            ] = recommendation


            st.session_state[
                "latest_recommendation_file"
            ] = uploaded_file.name


    # ========================================================
    # STORED RESULT
    # ========================================================

    recommendation = (
        st.session_state.get(
            "latest_model_recommendation"
        )
    )


    recommendation_file = (
        st.session_state.get(
            "latest_recommendation_file"
        )
    )


    if (
        recommendation
        and recommendation_file
        == uploaded_file.name
    ):

        st.divider()


        render_recommendation(
            recommendation
        )