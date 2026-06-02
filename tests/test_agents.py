import sys
sys.path.insert(0, "src")

import pytest
import pandas as pd
import numpy as np
import seaborn as sns

from multiagent.orchestrator import Orchestrator
from multiagent.agents import DataAgent, EDAAgent, ModelAgent, ReportAgent


@pytest.fixture(scope="module")
def titanic():
    return sns.load_dataset("titanic")


@pytest.fixture(scope="module")
def data_out(titanic):
    return DataAgent(verbose=False).run(titanic)


@pytest.fixture(scope="module")
def eda_out(data_out):
    return EDAAgent(verbose=False).run(data_out)


@pytest.fixture(scope="module")
def model_out(eda_out):
    return ModelAgent(target="survived", task="classification", verbose=False).run(eda_out)


# DataAgent tests
def test_data_agent_output_keys(data_out):
    for k in ("dataframe", "raw_shape", "clean_shape", "validation_report"):
        assert k in data_out


def test_data_agent_returns_dataframe(data_out):
    assert isinstance(data_out["dataframe"], pd.DataFrame)
    assert data_out["clean_shape"][1] > 0


def test_data_agent_removes_duplicates():
    df = pd.DataFrame({"a": [1, 1, 2], "b": [3, 3, 4]})
    result = DataAgent(verbose=False).run(df)
    assert result["clean_shape"][0] == 2


def test_data_agent_drops_high_missing_cols():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [None, None, None]})
    result = DataAgent(verbose=False).run(df)
    assert "b" not in result["dataframe"].columns


# EDAAgent tests
def test_eda_agent_output_keys(eda_out):
    assert "eda" in eda_out
    for k in ("numeric_summary", "missing", "correlations", "outliers", "skewness"):
        assert k in eda_out["eda"]


def test_eda_agent_passthrough(eda_out, data_out):
    assert eda_out["dataframe"].equals(data_out["dataframe"])


# ModelAgent tests
def test_model_agent_output_keys(model_out):
    for k in ("model_results", "best_model", "best_score", "task"):
        assert k in model_out


def test_model_agent_task_detected(model_out):
    assert model_out["task"] == "classification"


def test_model_agent_has_results(model_out):
    assert len(model_out["model_results"]) >= 2


def test_model_agent_best_score_range(model_out):
    assert 0.0 <= model_out["best_score"] <= 1.0


# ReportAgent tests
def test_report_agent_generates_report(model_out):
    result = ReportAgent(verbose=False).run(model_out)
    assert "report" in result
    assert "RECOMMENDATION" in result["report"]
    assert "MULTI-AGENT ANALYSIS REPORT" in result["report"]


# Full pipeline test
def test_full_pipeline(titanic):
    pipeline = Orchestrator(
        agents=[
            DataAgent(verbose=False),
            EDAAgent(verbose=False),
            ModelAgent(target="survived", task="classification", verbose=False),
            ReportAgent(verbose=False),
        ]
    )
    results = pipeline.run(titanic)
    assert "DataAgent" in results
    assert "ReportAgent" in results
    assert "error" not in results["ReportAgent"]
    assert "report" in results["ReportAgent"]
