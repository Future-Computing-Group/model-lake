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
# FORMAT TASK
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
# FORMAT DOWNLOADS
# ============================================================

def format_downloads(
    value,
):

    try:

        value = float(
            value
        )

    except Exception:

        return "N/A"


    if value >= 1_000_000_000:

        return (
            f"{value / 1_000_000_000:.1f}B"
        )


    if value >= 1_000_000:

        return (
            f"{value / 1_000_000:.1f}M"
        )


    if value >= 1_000:

        return (
            f"{value / 1_000:.1f}K"
        )


    return str(
        int(
            value
        )
    )


# ============================================================
# FORMAT LIKES
# ============================================================

def format_likes(
    value,
):

    try:

        value = float(
            value
        )

    except Exception:

        return "0"


    if value >= 1_000_000:

        return (
            f"{value / 1_000_000:.1f}M"
        )


    if value >= 1_000:

        return (
            f"{value / 1_000:.1f}K"
        )


    return str(
        int(
            value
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
    # SUMMARY METRICS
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
        "Profile Sample",
        len(
            fingerprint.get(
                "sample_data",
                [],
            )
        ),
    )


    # ========================================================
    # DATASET DETAILS
    # ========================================================

    with st.expander(
        "Inspect Dataset Profile",
        expanded=False,
    ):

        # ----------------------------------------------------
        # Schema
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # Sample
        # ----------------------------------------------------

        st.markdown(
            "#### Sample"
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
# MODEL RECOMMENDATIONS
# ============================================================

def render_model_recommendations(
    models,
    task_category,
    requested_count,
):

    st.subheader(
        "Recommended Model Lake Models"
    )


    st.caption(
        (
            "Candidates already available in the Model Lake "
            f"with pipeline `{task_category}`, ranked by "
            "downloads and likes."
        )
    )


    # ========================================================
    # NO MATCHES
    # ========================================================

    if not models:

        st.warning(
            (
                "No harvested models with this pipeline are "
                "currently available in the Model Lake. "
                "Use the Harvester page to ingest models "
                f"for `{task_category}`."
            )
        )

        return


    # ========================================================
    # RESULT COUNT
    # ========================================================

    actual_count = (
        len(
            models
        )
    )


    if actual_count < requested_count:

        st.caption(
            (
                f"Showing all **{actual_count}** matching "
                f"models currently available in the catalog. "
                f"You requested {requested_count}."
            )
        )

    else:

        st.caption(
            (
                f"Showing the top **{actual_count}** "
                "matching models."
            )
        )


    # ========================================================
    # TOP RECOMMENDATION
    # ========================================================

    top_model = (
        models[
            0
        ]
    )


    st.markdown(
        "#### Top Recommendation"
    )


    top1, top2, top3, top4 = (
        st.columns(
            [
                3,
                1,
                1,
                1,
            ]
        )
    )


    with top1:

        st.markdown(
            f"### {top_model.get('model_id')}"
        )


        st.caption(
            (
                f"Pipeline: "
                f"{format_task_name(task_category)}"
            )
        )


    top2.metric(

        "Downloads",

        format_downloads(
            top_model.get(
                "downloads"
            )
        ),
    )


    top3.metric(

        "Likes",

        format_likes(
            top_model.get(
                "likes"
            )
        ),
    )


    top4.metric(

        "License",

        top_model.get(
            "license"
        )
        or "unknown",
    )


    st.divider()


    # ========================================================
    # RANKED CANDIDATES
    # ========================================================

    st.markdown(
        "#### Ranked Candidates"
    )


    candidate_rows = []


    for rank, model in enumerate(
        models,
        start=1,
    ):

        candidate_rows.append(
            {

                "Rank":
                    rank,

                "Model":
                    model.get(
                        "model_id"
                    ),

                "Pipeline":
                    format_task_name(
                        model.get(
                            "pipeline"
                        )
                    ),

                "Downloads":
                    format_downloads(
                        model.get(
                            "downloads"
                        )
                    ),

                "Likes":
                    format_likes(
                        model.get(
                            "likes"
                        )
                    ),

                "License":
                    (
                        model.get(
                            "license"
                        )
                        or "unknown"
                    ),
            }
        )


    candidate_df = (
        pd.DataFrame(
            candidate_rows
        )
    )


    st.dataframe(

        candidate_df,

        use_container_width=True,

        hide_index=True,
    )


    # ========================================================
    # INDIVIDUAL MODEL DETAILS
    # ========================================================

    st.markdown(
        "#### Candidate Details"
    )


    for rank, model in enumerate(
        models,
        start=1,
    ):

        with st.expander(
            (
                f"#{rank}  "
                f"{model.get('model_id')}"
            ),
            expanded=False,
        ):

            detail1, detail2, detail3 = (
                st.columns(3)
            )


            detail1.metric(

                "Downloads",

                format_downloads(
                    model.get(
                        "downloads"
                    )
                ),
            )


            detail2.metric(

                "Likes",

                format_likes(
                    model.get(
                        "likes"
                    )
                ),
            )


            detail3.metric(

                "License",

                model.get(
                    "license"
                )
                or "unknown",
            )


            # ------------------------------------------------
            # Model ID
            # ------------------------------------------------

            st.markdown(
                "**Model ID**"
            )


            st.code(
                model.get(
                    "model_id"
                ),
                language=None,
            )


            # ------------------------------------------------
            # Pipeline
            # ------------------------------------------------

            st.markdown(
                "**Pipeline**"
            )


            st.code(
                model.get(
                    "pipeline"
                ),
                language=None,
            )


# ============================================================
# RECOMMENDATION RESULT
# ============================================================

def render_recommendation(
    recommendation,
    candidate_count,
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


    # ========================================================
    # FAILED RECOMMENDATION
    # ========================================================

    if task_category == "None":

        st.error(
            reason
            or "No recommendation could be generated."
        )

        return


    # ========================================================
    # SUCCESS
    # ========================================================

    st.success(
        "Dataset analysis completed successfully."
    )


    # ========================================================
    # RECOMMENDED PIPELINE
    # ========================================================

    st.subheader(
        "Recommended Pipeline"
    )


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

            "Pipeline",

            format_task_name(
                task_category
            ),
        )


    with result_col2:

        st.markdown(
            "**Why this pipeline?**"
        )


        st.write(
            reason
        )


    # ========================================================
    # TECHNICAL DETAILS
    # ========================================================

    with st.expander(
        "Recommendation Details",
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


    # ========================================================
    # MODEL CANDIDATES
    # ========================================================

    st.divider()


    render_model_recommendations(

        models=(
            recommendation.get(
                "recommended_models",
                [],
            )
        ),

        task_category=(
            task_category
        ),

        requested_count=(
            candidate_count
        ),
    )


# ============================================================
# REFRESH CANDIDATES
# ============================================================

def refresh_candidate_models(
    recommendation,
    candidate_count,
):
    """
    Refresh only the catalog-search stage.

    This deliberately does NOT call the LLM again.

    Therefore, changing the candidate-count dropdown updates
    the displayed candidate models immediately while keeping
    the already identified pipeline.
    """

    if not recommendation:

        return recommendation


    task_category = (
        recommendation.get(
            "task_category"
        )
    )


    if (
        not task_category
        or task_category == "None"
    ):

        return recommendation


    previous_limit = (
        recommendation.get(
            "candidate_limit"
        )
    )


    # --------------------------------------------------------
    # Nothing changed
    # --------------------------------------------------------

    if previous_limit == candidate_count:

        return recommendation


    # --------------------------------------------------------
    # Refresh catalog candidates only
    # --------------------------------------------------------

    try:

        recommender = (
            ModelRecommender()
        )


        models = (
            recommender.find_matching_models(

                pipeline=(
                    task_category
                ),

                limit=(
                    candidate_count
                ),
            )
        )


        recommendation[
            "recommended_models"
        ] = models


        recommendation[
            "candidate_limit"
        ] = candidate_count


        recommendation.pop(
            "model_search_error",
            None,
        )


    except Exception as exc:

        recommendation[
            "recommended_models"
        ] = []


        recommendation[
            "candidate_limit"
        ] = candidate_count


        recommendation[
            "model_search_error"
        ] = (

            f"{type(exc).__name__}: "
            f"{exc}"
        )


    return recommendation


# ============================================================
# PAGE
# ============================================================

def render_recommender_page():

    st.title(
        "AI Model Recommender"
    )


    st.caption(
        "Analyze a dataset, identify the appropriate "
        "machine-learning pipeline, and discover suitable "
        "models already available in the Model Lake."
    )


    st.info(
        "The recommender first classifies the dataset using "
        "the Model Lake agentic backbone, then searches the "
        "MLflow-backed catalog for compatible harvested models."
    )


    st.divider()


    # ========================================================
    # DATASET INPUT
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


    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    with input_col1:

        uploaded_file = (
            st.file_uploader(

                "Upload CSV",

                type=[
                    "csv",
                ],

                help=(
                    "Only the dataset schema and a small "
                    "sample are sent to the recommendation "
                    "model."
                ),

                key="recommender_csv_upload",
            )
        )


    # --------------------------------------------------------
    # Number of sample rows
    # --------------------------------------------------------

    with input_col2:

        sample_rows = (
            st.number_input(

                "Profile Rows",

                min_value=1,

                max_value=10,

                value=3,

                step=1,

                key="recommender_profile_rows",
            )
        )


    # ========================================================
    # NO DATASET
    # ========================================================

    if uploaded_file is None:

        st.caption(
            "Upload a CSV dataset to begin."
        )

        return


    # ========================================================
    # PROFILE DATASET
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
    # DATASET PROFILE
    # ========================================================

    st.divider()


    render_dataset_profile(
        fingerprint
    )


    # ========================================================
    # RECOMMENDATION SETTINGS
    # ========================================================

    st.divider()


    st.subheader(
        "Recommendation"
    )


    st.caption(
        "Select how many matching models should be returned "
        "from the current Model Lake catalog."
    )


    # ========================================================
    # CANDIDATE COUNT DROPDOWN
    # ========================================================

    candidate_count = (
        st.selectbox(

            "Number of candidate models",

            options=[
                3,
                5,
                10,
                20,
            ],

            index=1,

            key=(
                "recommender_candidate_count"
            ),
        )
    )


    # ========================================================
    # DATASET IDENTITY
    # ========================================================

    current_file_name = (
        uploaded_file.name
    )


    previous_file_name = (
        st.session_state.get(
            "latest_recommendation_file"
        )
    )


    # --------------------------------------------------------
    # New file uploaded:
    # remove previous recommendation
    # --------------------------------------------------------

    if (
        previous_file_name
        and previous_file_name
        != current_file_name
    ):

        st.session_state.pop(
            "latest_model_recommendation",
            None,
        )


        st.session_state.pop(
            "latest_recommendation_file",
            None,
        )


    # ========================================================
    # ANALYZE BUTTON
    # ========================================================

    if st.button(

        "Analyze & Recommend Models",

        type="primary",

        use_container_width=True,

        key=(
            "analyze_recommend_models"
        ),
    ):

        with st.spinner(
            "Analyzing dataset and searching Model Lake..."
        ):

            recommender = (
                ModelRecommender()
            )


            recommendation = (
                recommender.get_recommendation(

                    data_fingerprint=(
                        fingerprint
                    ),

                    model_limit=int(
                        candidate_count
                    ),
                )
            )


            st.session_state[
                "latest_model_recommendation"
            ] = recommendation


            st.session_state[
                "latest_recommendation_file"
            ] = current_file_name


    # ========================================================
    # LOAD STORED RESULT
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


    # ========================================================
    # REFRESH CANDIDATES WHEN DROPDOWN CHANGES
    # ========================================================

    if (
        recommendation
        and recommendation_file
        == current_file_name
    ):

        recommendation = (
            refresh_candidate_models(

                recommendation=(
                    recommendation
                ),

                candidate_count=int(
                    candidate_count
                ),
            )
        )


        st.session_state[
            "latest_model_recommendation"
        ] = recommendation


    # ========================================================
    # DISPLAY RESULT
    # ========================================================

    if (
        recommendation
        and recommendation_file
        == current_file_name
    ):

        st.divider()


        # ----------------------------------------------------
        # Catalog search error
        # ----------------------------------------------------

        model_search_error = (
            recommendation.get(
                "model_search_error"
            )
        )


        if model_search_error:

            st.warning(
                (
                    "The pipeline was identified, but the "
                    "Model Lake catalog search encountered "
                    f"an error: {model_search_error}"
                )
            )


        render_recommendation(

            recommendation=(
                recommendation
            ),

            candidate_count=int(
                candidate_count
            ),
        )