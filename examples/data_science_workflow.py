"""
Data Science Workflow — using the Multi-Agent System for end-to-end analysis.

Demonstrates how to use the system for data science tasks:
- Automated EDA guidance and data profiling
- Model selection and evaluation advice
- Results interpretation and insight generation
- Literature review on ML techniques
"""
from core.orchestration import MultiAgentSystem


def run_eda_workflow() -> None:
    """Ask the system to guide a full EDA and modelling workflow."""
    system = MultiAgentSystem()

    task = """
    I have a customer churn dataset with the following schema:
      - tenure (int): months as a customer, range 0-72
      - monthly_charges (float): $18-$119
      - total_charges (float): derived from tenure * monthly_charges
      - contract_type (str): Month-to-month | One year | Two year
      - internet_service (str): DSL | Fiber optic | No
      - payment_method (str): Electronic check | Mailed check | Bank transfer | Credit card
      - churn (binary target): Yes | No  (26.5% positive rate)

    Please:
    1. Design a complete EDA plan for this dataset — what to check and why.
    2. Identify the most important features to investigate for churn prediction.
    3. Recommend preprocessing steps and how to handle the 26.5% class imbalance.
    4. Suggest 3 models to benchmark with justification for each.
    5. Define the right evaluation metric for this business problem.
    """

    result = system.run(task, stream=True)
    print(result.final_answer)
    print()
    print(result.summary())


def run_model_interpretation() -> None:
    """Interpret classification results in a business context."""
    system = MultiAgentSystem()

    task = """
    My Random Forest churn classifier achieved these holdout results (20% test set):
      Accuracy : 0.8212
      Precision (churn=1): 0.74    Recall (churn=1): 0.79    F1: 0.76
      AUC-ROC  : 0.852

    Top 5 feature importances:
      1. tenure                     0.28
      2. monthly_charges            0.23
      3. contract_type_Two_year     0.18
      4. total_charges              0.15
      5. internet_service_Fiber     0.09

    Business context:
      - Each churned customer = $500 lost revenue
      - Proactive retention intervention = $50 per customer

    Please:
    1. Is 79% recall good enough? What probability threshold should I use?
    2. What do the feature importances tell us about churn drivers?
    3. What are the top 3 actionable business recommendations?
    """

    result = system.run(task, stream=True)
    print(result.final_answer)


def run_technique_research() -> None:
    """Survey the latest research on imbalanced learning."""
    system = MultiAgentSystem()

    task = """
    Research the latest best practices (2024-2025) for handling class imbalance
    in binary classification for churn prediction. Specifically:
      1. Compare SMOTE, ADASYN, and class_weight approaches on tabular data.
      2. What does recent empirical research say about the best strategy?
      3. How does the choice affect the precision-recall tradeoff?
      4. Are there any newer approaches (e.g. BalancedBaggingClassifier, focal loss) worth trying?
    """

    result = system.run(task, stream=True)
    print(result.final_answer)


if __name__ == "__main__":
    print("=" * 60)
    print("EDA & Modelling Workflow")
    print("=" * 60)
    run_eda_workflow()

    print()
    print("=" * 60)
    print("Model Interpretation")
    print("=" * 60)
    run_model_interpretation()

    print()
    print("=" * 60)
    print("Technique Research")
    print("=" * 60)
    run_technique_research()
