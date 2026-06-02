"""
ModelAgent — auto-detects task, benchmarks models, returns ranked leaderboard.
"""
import warnings
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from typing import Literal
import logging

from ..base import BaseAgent

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


class ModelAgent(BaseAgent):
    """Benchmarks classifiers or regressors with 5-fold CV."""

    def __init__(self, target: str, task: Literal["auto", "classification", "regression"] = "auto", verbose: bool = True):
        super().__init__(name="ModelAgent", verbose=verbose)
        self.target = target
        self.task = task

    def run(self, data: dict, **kwargs) -> dict:
        df = data["dataframe"]
        if self.target not in df.columns:
            raise ValueError(f"Target '{self.target}' not in columns: {df.columns.tolist()}")

        task = self._detect_task(df[self.target]) if self.task == "auto" else self.task
        X, y = self._prepare(df, task)
        results = self._benchmark(X, y, task)
        best = results.iloc[0]

        return {
            **data,
            "model_results": results.to_dict("records"),
            "best_model": best["Model"],
            "best_score": float(best["Mean Score"]),
            "task": task,
            "target": self.target,
            "n_features": X.shape[1],
        }

    def _detect_task(self, y: pd.Series) -> str:
        return "regression" if pd.api.types.is_numeric_dtype(y) and y.nunique() > 10 else "classification"

    def _prepare(self, df: pd.DataFrame, task: str):
        X = df.drop(columns=[self.target]).copy()
        y = df[self.target].copy()
        for col in X.select_dtypes(include=["object", "category"]).columns:
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))
        X = pd.DataFrame(StandardScaler().fit_transform(SimpleImputer().fit_transform(X)), columns=X.columns)
        if task == "classification" and not pd.api.types.is_numeric_dtype(y):
            y = pd.Series(LabelEncoder().fit_transform(y))
        return X, y

    def _benchmark(self, X, y, task: str) -> pd.DataFrame:
        if task == "classification":
            models = {
                "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
                "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
                "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
            }
            cv, scoring = StratifiedKFold(n_splits=5), "f1_weighted"
        else:
            models = {
                "Ridge": Ridge(),
                "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
            }
            cv, scoring = KFold(n_splits=5), "neg_root_mean_squared_error"

        rows = []
        for name, model in models.items():
            scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
            rows.append({"Model": name, "Mean Score": round(scores.mean(), 4), "Std Dev": round(scores.std(), 4)})
        return pd.DataFrame(rows).sort_values("Mean Score", ascending=False).reset_index(drop=True)
