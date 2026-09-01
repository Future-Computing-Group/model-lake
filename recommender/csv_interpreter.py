import os

import pandas as pd


# ============================================================
# CSV INTERPRETER
# ============================================================

class CSVInterpreter:
    """
    Inspect a CSV dataset and generate a compact data
    fingerprint suitable for the Model Lake recommender.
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
    # FILE NAME
    # ========================================================

    def _resolve_file_name(
        self,
    ):

        # Streamlit UploadedFile
        name = getattr(
            self.file_source,
            "name",
            None,
        )

        if name:

            return os.path.basename(
                name
            )


        # Normal path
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
        Read the CSV and generate a compact description.

        Only schema information and a small sample are sent
        to the LLM.
        """

        # ----------------------------------------------------
        # Reset uploaded file pointer if supported
        # ----------------------------------------------------

        if hasattr(
            self.file_source,
            "seek",
        ):

            self.file_source.seek(
                0
            )


        # ----------------------------------------------------
        # Read CSV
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
        # Column types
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
        # Sample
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
        # Fingerprint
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