"""
EDAAgent — automated exploratory data analysis.
"""
import pandas as pd
import numpy as np
from scipy import stats
import logging

from ..base import BaseAgent

logger = logging.getLogger(__name__)


class EDAAgent(BaseAgent):
    """Computes descriptive stats, correlations, outliers, and skewness."""

    def __init__(self, verbose: bool = True):
        super().__init__(name="EDAAgent", verbose=verbose)

    def run(self, data: dict, **kwargs) -> dict:
        df = data["dataframe"]
        numeric = df.select_dtypes(include="number")
        categorical = df.select_dtypes(include=["object", "category"])

        eda = {
            "shape": df.shape,
            "numeric_summary": numeric.describe().to_dict(),
            "categorical_summary": {
                col: df[col].value_counts().head(5).to_dict() for col in categorical.columns
            },
            "missing": {
                col: int(df[col].isnull().sum()) for col in df.columns if df[col].isnull().any()
            },
            "correlations": numeric.corr().to_dict() if len(numeric.columns) > 1 else {},
            "outliers": self._outliers(numeric),
            "skewness": numeric.skew().round(4).to_dict(),
        }

        return {**data, "eda": eda}

    def _outliers(self, numeric: pd.DataFrame) -> dict:
        result = {}
        for col in numeric.columns:
            s = numeric[col].dropna()
            if len(s) < 4:
                continue
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            n = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
            if n:
                result[col] = n
        return result
