"""
CSV dataset inspection for the Model Lake recommender.

The recommender should not send an entire user dataset to the LLM.
Instead, this module converts an uploaded CSV file into a compact
dataset fingerprint containing only the information needed for
high-level task identification.

The generated fingerprint contains:

- file name,
- number of rows and columns,
- column names,
- pandas data types,
- and a small sample of records.

This compact representation is later supplied to the ModelRecommender,
which uses the configured LLM to infer the most appropriate Model Lake
task category.

The interpreter supports both normal filesystem paths and file-like
objects such as Streamlit's `UploadedFile`.
"""

import os

import pandas as pd


# ============================================================
# CSV INTERPRETER
# ============================================================

class CSVInterpreter:
    """
    Inspect a CSV dataset and generate a compact data fingerprint.

    Parameters
    ----------
    file_source:
        CSV source accepted by `pandas.read_csv`. This can be a
        filesystem path or a file-like object such as a Streamlit
        UploadedFile.

    file_name:
        Optional explicit display name for the dataset. If omitted,
        the interpreter attempts to derive the name from the source.

    Notes
    -----
    The purpose of this class is dataset profiling rather than
    machine-learning task classification. The generated fingerprint
    is passed to `ModelRecommender` for that second step.
    """

    def __init__(
        self,
        file_source,
        file_name=None,
    ):

        self.file_source = (
            file_source
        )

        self.file_name = (
            file_name
            or self._resolve_file_name()
        )


    # ========================================================
    # FILE NAME RESOLUTION
    # ========================================================

    def _resolve_file_name(
        self,
    ):
        """
        Determine a usable file name from the supplied CSV source.

        Streamlit UploadedFile objects expose a `name` attribute,
        while normal local files are typically represented by
        strings or Path-like objects.

        A generic name is used when neither form is available.
        """

        # ----------------------------------------------------
        # Streamlit UploadedFile or another file-like object
        # exposing a `name` attribute.
        # ----------------------------------------------------

        name = getattr(
            self.file_source,
            "name",
            None,
        )


        if name:

            return os.path.basename(
                name
            )


        # ----------------------------------------------------
        # Normal filesystem path
        # ----------------------------------------------------

        if isinstance(
            self.file_source,
            (
                str,
                os.PathLike,
            ),
        ):

            return os.path.basename(
                str(
                    self.file_source
                )
            )


        return "uploaded_dataset.csv"


    # ========================================================
    # PROFILE DATA
    # ========================================================

    def profile_data(
        self,
        sample_rows=3,
    ):
        """
        Read the CSV and create a compact dataset fingerprint.

        Only structural information and a small number of sample
        rows are returned. This avoids sending the entire dataset to
        the recommendation LLM and keeps the classification prompt
        small and predictable.

        Parameters
        ----------
        sample_rows:
            Number of leading dataset rows to include in the
            fingerprint.

        Returns
        -------
        dict
            Dataset fingerprint containing file information,
            dimensions, schema information, and representative
            sample records.

        Raises
        ------
        ValueError
            If the CSV contains no rows or no columns.
        """

        # ----------------------------------------------------
        # Streamlit's UploadedFile behaves like a file object.
        # Reset its cursor so repeated analysis can read from the
        # beginning of the file.
        # ----------------------------------------------------

        if hasattr(
            self.file_source,
            "seek",
        ):

            self.file_source.seek(
                0
            )


        # ----------------------------------------------------
        # Load dataset
        # ----------------------------------------------------

        df = pd.read_csv(
            self.file_source
        )


        # ----------------------------------------------------
        # Basic validation
        # ----------------------------------------------------

        if df.empty:

            raise ValueError(
                "The uploaded CSV contains no rows."
            )


        if len(
            df.columns
        ) == 0:

            raise ValueError(
                "The uploaded CSV contains no columns."
            )


        # ----------------------------------------------------
        # Capture pandas data types for every column.
        #
        # These types provide the LLM with useful hints about
        # whether a field is numeric, textual, categorical-like,
        # temporal, etc.
        # ----------------------------------------------------

        column_types = {

            column:
                str(
                    dtype
                )

            for column, dtype
            in df.dtypes.items()
        }


        # ----------------------------------------------------
        # Build a small representative sample.
        #
        # Pandas NaN values are converted to None so the resulting
        # structure is easier to serialize as JSON later.
        # ----------------------------------------------------

        sample = (

            df.head(
                sample_rows
            )

            .where(
                pd.notnull(
                    df.head(
                        sample_rows
                    )
                ),
                None,
            )

            .to_dict(
                orient="records"
            )
        )


        # ----------------------------------------------------
        # Return a compact fingerprint rather than the full
        # dataframe. This object is what the recommendation LLM
        # receives in the next stage.
        # ----------------------------------------------------

        return {

            "file_name":
                self.file_name,

            "row_count":
                int(
                    len(
                        df
                    )
                ),

            "column_count":
                int(
                    len(
                        df.columns
                    )
                ),

            "columns":
                list(
                    df.columns
                ),

            "column_types":
                column_types,

            "sample_data":
                sample,
        }