"""
End-to-end multi-agent analysis of the Titanic dataset.
Run from repo root: python examples/titanic_pipeline.py
"""
import sys
sys.path.insert(0, "src")

import seaborn as sns

from multiagent.orchestrator import Orchestrator
from multiagent.agents import DataAgent, EDAAgent, ModelAgent, ReportAgent


def main():
    df = sns.load_dataset("titanic")
    print(f"Loaded Titanic dataset: {df.shape}")

    pipeline = Orchestrator(
        agents=[
            DataAgent(),
            EDAAgent(),
            ModelAgent(target="survived", task="classification"),
            ReportAgent(),
        ]
    )

    results = pipeline.run(df)
    print(results["ReportAgent"]["report"])


if __name__ == "__main__":
    main()
