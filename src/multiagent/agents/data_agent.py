"""
DataAgent — loads, validates, and cleans raw data.
"""
import pandas as pd
from typing import Union
import logging

from ..base import BaseAgent

logger = logging.getLogger(__name__)


class DataAgent(BaseAgent):
    """Loads and cleans data. Accepts a file path or an existing DataFrame."""

    def __init__(self, verbose: bool = True):
        super().__init__(name="DataAgent", verbose=verbose)

    def run(self, data: Union[str, pd.DataFrame], **kwargs) -> dict:
        if isinstance(data, str):
            df = self._load(data)
        elif isinstance(data, pd.DataFrame):
            df = data.copy()
        else:
            raise TypeError(f"Expected str or DataFrame, got {type(data).__name__}")

        validation = self._validate(df)
        df_clean = self._clean(df)

        return {
            "dataframe": df_clean,
            "raw_shape": df.shape,
            "clean_shape": df_clean.shape,
            "validation_report": validation,
        }

    def _load(self, path: str) -> pd.DataFrame:
        loaders = {".csv": pd.read_csv, ".xlsx": pd.read_excel, ".xls": pd.read_excel, ".parquet": pd.read_parquet}
        ext = next((e for e in loaders if path.endswith(e)), None)
        if ext is None:
            raise ValueError(f"Unsupported format: {path}")
        return loaders[ext](path)

    def _validate(self, df: pd.DataFrame) -> dict:
        return {
            "n_rows": len(df),
            "n_cols": df.shape[1],
            "missing_total": int(df.isnull().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "dtypes": df.dtypes.astype(str).to_dict(),
        }

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.drop_duplicates()
        # Drop columns with >80% missing
        keep = df.columns[df.isnull().mean() <= 0.8]
        return df[keep].reset_index(drop=True)
