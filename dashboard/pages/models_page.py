import math

import pandas as pd
import streamlit as st

from catalog import (
    get_catalog_models,
)


# ============================================================
# MODELS PAGE
# ============================================================

def render_models_page():

    st.title(
        "Model Catalog"
    )

    st.caption(
        "Browse text-generation models harvested from "
        "Hugging Face and stored in the Model Lake."
    )


    # ========================================================
    # LOAD MODELS
    # ========================================================

    with st.spinner(
        "Loading Model Lake catalog..."
    ):

        try:

            df = get_catalog_models()

        except Exception as e:

            st.error(
                f"Could not load model catalog: {e}"
            )

            return


    if df.empty:

        st.warning(
            "No models found in the Model Lake."
        )

        return


    # ========================================================
    # SUMMARY
    # ========================================================

    col1, col2, col3 = st.columns(3)


    col1.metric(
        "Cataloged Models",
        len(df),
    )


    total_downloads = int(
        df["downloads"]
        .fillna(0)
        .sum()
    )


    col2.metric(
        "Combined Downloads",
        f"{total_downloads:,}",
    )


    author_count = (
        df["author"]
        .nunique()
    )


    col3.metric(
        "Model Authors",
        author_count,
    )


    st.divider()


    # ========================================================
    # FILTERS
    # ========================================================

    st.subheader(
        "Search & Filter"
    )


    # Text search over identifier, author and task, together with
    # filters for task, library and licence, the three catalog fields
    # named in requirement R-3.

    col_search, col_task, col_library, col_license = (
        st.columns(
            [2, 1, 1, 1]
        )
    )


    with col_search:

        search_query = (
            st.text_input(

                "Search Models",

                placeholder=(
                    "Model ID, author, pipeline..."
                ),

                key="catalog_search",
            )
        )


    with col_task:

        tasks = sorted(
            df["pipeline"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        selected_task = (
            st.selectbox(
                "Task",
                [
                    "All"
                ] + tasks,
                key="catalog_task",
            )
        )

    with col_library:

        libraries = sorted(
            df["library"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        selected_library = (
            st.selectbox(
                "Library",
                [
                    "All"
                ] + libraries,
                key="catalog_library",
            )
        )

    with col_license:

        licenses = sorted(

            df["license"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()

        )


        selected_license = (
            st.selectbox(

                "License",

                [
                    "All"
                ] + licenses,

                key="catalog_license",
            )
        )


    # ========================================================
    # APPLY FILTERS
    # ========================================================

    filtered_df = (
        df.copy()
    )


    if search_query:

        query = (
            search_query.lower()
        )


        mask = (

            filtered_df[
                "model_id"
            ]
            .astype(str)
            .str.lower()
            .str.contains(
                query,
                na=False,
            )

            |

            filtered_df[
                "author"
            ]
            .astype(str)
            .str.lower()
            .str.contains(
                query,
                na=False,
            )

            |

            filtered_df[
                "pipeline"
            ]
            .astype(str)
            .str.lower()
            .str.contains(
                query,
                na=False,
            )

        )


        filtered_df = (
            filtered_df[
                mask
            ]
        )


    if (
        selected_license
        != "All"
    ):

        filtered_df = (

            filtered_df[

                filtered_df[
                    "license"
                ]

                == selected_license

            ]

        )


    # Exact matches on the selected task and library.

    if (
        selected_task
        != "All"
    ):

        filtered_df = (
            filtered_df[
                filtered_df[
                    "pipeline"
                ]
                .astype(str)
                == selected_task
            ]
        )

    if (
        selected_library
        != "All"
    ):

        filtered_df = (
            filtered_df[
                filtered_df[
                    "library"
                ]
                .astype(str)
                == selected_library
            ]
        )

    if filtered_df.empty:

        st.info(
            "No models match the current filters."
        )

        return


    # ========================================================
    # FORMAT DATES
    # ========================================================

    if (
        "created_at"
        in filtered_df.columns
    ):

        created = pd.to_datetime(

            filtered_df[
                "created_at"
            ],

            errors="coerce",

        )


        filtered_df[
            "created_at"
        ] = (

            created
            .dt.strftime(
                "%d %b %Y"
            )
            .fillna("N/A")

        )


    # ========================================================
    # PAGINATION
    # ========================================================

    st.divider()

    st.subheader(
        "Model Lake Catalog"
    )


    page_col1, page_col2, page_col3 = (
        st.columns(
            [1, 1, 3]
        )
    )


    with page_col1:

        page_size = (
            st.selectbox(

                "Rows per page",

                options=[
                    10,
                    25,
                    50,
                ],

                index=0,

                key="catalog_page_size",
            )
        )


    total_rows = len(
        filtered_df
    )


    total_pages = max(

        1,

        math.ceil(
            total_rows
            / page_size
        )

    )


    with page_col2:

        current_page = (
            st.number_input(

                "Page",

                min_value=1,

                max_value=total_pages,

                value=1,

                step=1,

                key="catalog_page",
            )
        )


    with page_col3:

        st.markdown(
            "<br>",
            unsafe_allow_html=True,
        )

        st.caption(
            f"Showing {total_rows} models "
            f"• Page {current_page} of {total_pages}"
        )


    start_index = (
        (current_page - 1)
        * page_size
    )


    end_index = (
        start_index
        + page_size
    )


    page_df = (

        filtered_df
        .iloc[
            start_index:
            end_index
        ]
        .reset_index(
            drop=True
        )

    )


    # ========================================================
    # TABLE HEADER
    # ========================================================

    header_columns = st.columns(
        [
            3.2,   # Model
            1.4,   # Author
            1.5,   # Pipeline
            1.2,   # License
            1.1,   # Downloads
            0.7,   # Likes
            1.2,   # Created
            1.8,   # Action
        ]
    )


    headers = [
        "Model",
        "Author",
        "Pipeline",
        "License",
        "Downloads",
        "Likes",
        "Created",
        "Actions",
    ]


    for column, header in zip(
        header_columns,
        headers,
    ):

        column.markdown(
            f"**{header}**"
        )


    st.divider()


    # ========================================================
    # TABLE ROWS
    # ========================================================

    for index, row in page_df.iterrows():

        row_columns = st.columns(
            [
                3.2,
                1.4,
                1.5,
                1.2,
                1.1,
                0.7,
                1.2,
                1.8,
            ]
        )


        model_id = str(
            row.get(
                "model_id",
                "Unknown",
            )
        )


        author = str(
            row.get(
                "author",
                "Unknown",
            )
        )


        pipeline = str(
            row.get(
                "pipeline",
                "unknown",
            )
        )


        license_value = str(
            row.get(
                "license",
                "unknown",
            )
        )


        downloads = int(
            row.get(
                "downloads",
                0,
            )
            or 0
        )


        likes = int(
            row.get(
                "likes",
                0,
            )
            or 0
        )


        created_at = str(
            row.get(
                "created_at",
                "N/A",
            )
        )


        # ----------------------------------------------------
        # MODEL
        # ----------------------------------------------------

        row_columns[0].markdown(
            f"`{model_id}`"
        )


        # ----------------------------------------------------
        # AUTHOR
        # ----------------------------------------------------

        row_columns[1].write(
            author
        )


        # ----------------------------------------------------
        # PIPELINE
        # ----------------------------------------------------

        row_columns[2].write(
            pipeline
        )


        # ----------------------------------------------------
        # LICENSE
        # ----------------------------------------------------

        row_columns[3].write(
            license_value
        )


        # ----------------------------------------------------
        # DOWNLOADS
        # ----------------------------------------------------

        row_columns[4].write(
            f"{downloads:,}"
        )


        # ----------------------------------------------------
        # LIKES
        # ----------------------------------------------------

        row_columns[5].write(
            f"{likes:,}"
        )


        # ----------------------------------------------------
        # CREATED
        # ----------------------------------------------------

        row_columns[6].write(
            created_at
        )


        # ----------------------------------------------------
        # ACTIONS
        # ----------------------------------------------------

        action_col1, action_col2 = (
            row_columns[7].columns(
                2
            )
        )


        # ----------------------------------------------------
        # LINEAGE
        # ----------------------------------------------------

        lineage_button_key = (
            f"lineage_"
            f"{start_index}_"
            f"{index}_"
            f"{model_id}"
        )


        if action_col1.button(
            "Lineage",
            key=lineage_button_key,
            use_container_width=True,
        ):

            st.session_state[
                "selected_model_id"
            ] = model_id


            st.session_state[
                "dashboard_page"
            ] = "Lineage"


            st.rerun()


        # ----------------------------------------------------
        # DISTILL
        # ----------------------------------------------------

        distill_button_key = (
            f"distill_"
            f"{start_index}_"
            f"{index}_"
            f"{model_id}"
        )


        if action_col2.button(
            "Distill",
            key=distill_button_key,
            use_container_width=True,
        ):

            st.session_state[
                "selected_model_id"
            ] = model_id


            st.session_state[
                "dashboard_page"
            ] = "Distillation"


            st.rerun()


    # ========================================================
    # FOOTER
    # ========================================================

    st.caption(
        f"Showing {len(page_df)} models "
        f"on this page • "
        f"{total_rows} matching models total."
    )