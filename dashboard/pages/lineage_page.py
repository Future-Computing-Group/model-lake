import pandas as pd
import plotly.express as px
import streamlit as st

from huggingface_hub import (
    ModelCard,
)

from catalog import (
    get_model_metadata,
    get_model_lineage,
)


# ============================================================
# LINEAGE PAGE
# ============================================================

def render_lineage_page():

    # ========================================================
    # BACK BUTTON
    # ========================================================

    if st.button(
        "← Back to Models"
    ):

        st.session_state[
            "dashboard_page"
        ] = "Models"

        st.rerun()


    # ========================================================
    # SELECTED MODEL
    # ========================================================

    model_id = (
        st.session_state.get(
            "selected_model_id"
        )
    )


    if not model_id:

        st.warning(
            "No model has been selected."
        )


        if st.button(
            "Go to Models"
        ):

            st.session_state[
                "dashboard_page"
            ] = "Models"

            st.rerun()


        return


    st.title(
        "Model Lineage"
    )


    st.markdown(
        f"### `{model_id}`"
    )


    # ========================================================
    # LOAD MODEL DATA
    # ========================================================

    try:

        metadata = (
            get_model_metadata(
                model_id
            )
        )

    except Exception as e:

        st.error(
            f"Could not load model metadata: {e}"
        )

        metadata = {}


    try:

        lineage = (
            get_model_lineage(
                model_id
            )
        )

    except Exception as e:

        st.error(
            f"Could not load model lineage: {e}"
        )

        lineage = []


    # ========================================================
    # MODEL SUMMARY
    # ========================================================

    st.subheader(
        "Model Overview"
    )


    author = (
        model_id.split(
            "/",
            1,
        )[0]

        if "/" in model_id

        else "Unknown"
    )


    card_data = (
        metadata.get(
            "card_data"
        )
        or {}
    )


    if isinstance(
        card_data,
        dict,
    ):

        license_value = (
            card_data.get(
                "license",
                "unknown",
            )
        )

    else:

        license_value = (
            "unknown"
        )


    col1, col2, col3, col4 = (
        st.columns(4)
    )


    col1.metric(
        "Author",
        author,
    )


    col2.metric(
        "Pipeline",
        metadata.get(
            "pipeline_tag",
            "unknown",
        ),
    )


    col3.metric(
        "License",
        license_value,
    )


    col4.metric(
        "Downloads",
        f"{metadata.get('downloads', 0):,}",
    )


    col1, col2, col3 = (
        st.columns(3)
    )


    col1.metric(
        "Likes",
        metadata.get(
            "likes",
            0,
        ),
    )


    col2.metric(
        "Current Commit",
        str(
            metadata.get(
                "sha",
                "N/A",
            )
        )[:8],
    )


    col3.metric(
        "Versions / Commits",
        len(lineage),
    )


    st.divider()


    # ========================================================
    # EVOLUTION HISTORY
    # ========================================================

    st.subheader(
        "Evolution History"
    )


    if not lineage:

        st.info(
            "No lineage history is available."
        )

    else:

        df = pd.DataFrame(
            lineage
        )


        if (
            "date"
            in df.columns
        ):

            df[
                "date"
            ] = pd.to_datetime(

                df["date"],

                errors="coerce",

                utc=True,

            )


            df = (
                df.sort_values(
                    "date"
                )
            )


        # ----------------------------------------------------
        # Timeline
        # ----------------------------------------------------

        if (
            "date"
            in df.columns
        ):

            chart_df = (
                df.copy()
            )


            chart_df[
                "Version"
            ] = [

                f"v{i + 1}"

                for i
                in range(
                    len(chart_df)
                )

            ]


            fig = px.scatter(

                chart_df,

                x="date",

                y="Version",

                hover_data=[

                    column

                    for column
                    in [
                        "sha",
                        "author",
                        "message",
                    ]

                    if column
                    in chart_df.columns

                ],

                title=(
                    "Model Repository Evolution"
                ),
            )


            fig.update_traces(
                marker={
                    "size": 12
                }
            )


            fig.update_layout(

                height=380,

                showlegend=False,

            )


            st.plotly_chart(

                fig,

                use_container_width=True,

            )


        # ----------------------------------------------------
        # Lineage table
        # ----------------------------------------------------

        table_df = (
            df.copy()
        )


        if (
            "date"
            in table_df.columns
        ):

            table_df[
                "date"
            ] = (
                table_df[
                    "date"
                ]
                .dt.strftime(
                    "%d %b %Y %H:%M"
                )
            )


        if (
            "sha"
            in table_df.columns
        ):

            table_df[
                "sha"
            ] = (
                table_df[
                    "sha"
                ]
                .astype(str)
                .str[:10]
            )


        st.dataframe(

            table_df,

            use_container_width=True,

            hide_index=True,

            column_config={

                "sha":
                    "Commit",

                "date":
                    "Date",

                "author":
                    "Author",

                "message":
                    "Change / Commit Message",

            },
        )


    # ========================================================
    # HUGGING FACE MODEL CARD
    # ========================================================

    st.divider()


    st.subheader(
        "Hugging Face Model Card"
    )


    with st.spinner(
        "Loading model documentation "
        "from Hugging Face..."
    ):

        try:

            card = (
                ModelCard.load(
                    model_id
                )
            )


            tab1, tab2, tab3 = (
                st.tabs(
                    [
                        "Overview",
                        "Metadata",
                        "Raw Markdown",
                    ]
                )
            )


            # ------------------------------------------------
            # MODEL CARD
            # ------------------------------------------------

            with tab1:

                if card.text:

                    st.markdown(
                        card.text
                    )

                else:

                    st.info(
                        "No model description is available."
                    )


            # ------------------------------------------------
            # YAML METADATA
            # ------------------------------------------------

            with tab2:

                if card.data:

                    try:

                        card_metadata = (
                            card.data.to_dict()
                        )

                    except Exception:

                        card_metadata = {}


                    if card_metadata:

                        st.json(
                            card_metadata
                        )

                    else:

                        st.info(
                            "No model-card metadata available."
                        )

                else:

                    st.info(
                        "No model-card metadata available."
                    )


            # ------------------------------------------------
            # RAW README
            # ------------------------------------------------

            with tab3:

                st.code(

                    card.content,

                    language="markdown",

                )


        except Exception as e:

            st.warning(
                "Could not retrieve the live "
                f"Hugging Face model card: {e}"
            )