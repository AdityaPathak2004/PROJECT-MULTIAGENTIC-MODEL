<div align="center">

# 🤖 Multi-Agent Data Science Pipeline

### Autonomous AI agents that collaborate to analyse any dataset end-to-end

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![CI](https://github.com/adityapathak2004/project-multiagentic-model/actions/workflows/ci.yml/badge.svg)](https://github.com/adityapathak2004/project-multiagentic-model/actions/workflows/ci.yml)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen?style=for-the-badge)](https://github.com/adityapathak2004/project-multiagentic-model/pulls)

**Four specialised agents — Data, EDA, Model, Report — orchestrated into a single pipeline that takes raw data and delivers a full analysis report automatically.**

[Architecture](#-architecture) • [Agents](#-agents) • [Quick Start](#-quick-start) • [Usage](#-usage) • [Example Output](#-example-output)

</div>

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Orchestrator                        │
│                                                         │
│  ┌─────────┐   ┌────────┐   ┌─────────┐   ┌─────────┐  │
│  │DataAgent│→│EDAAgent │→│ModelAgent│→│ReportAgt│  │
│  └─────────┘   └────────┘   └─────────┘   └─────────┘  │
│  Load &         Auto-EDA      Benchmark       Plain-     │
│  Clean          & Stats       3 Models        English    │
│  Data           Report        + Rank          Report     │
└─────────────────────────────────────────────────────────────┘
        input ─────────────────────────────────▶ report
        (CSV / DataFrame)
```

---

## 🤖 Agents

| Agent | Role | Output |
|-------|------|--------|
| **DataAgent** | Load CSV/Excel/Parquet, remove duplicates, drop high-missing columns | Clean `DataFrame` + validation report |
| **EDAAgent** | Compute stats, correlations, outlier counts, skewness per column | Structured EDA dict |
| **ModelAgent** | Auto-detect task (classification/regression), benchmark 3 models with 5-fold CV | Ranked leaderboard + best model |
| **ReportAgent** | Synthesise all outputs into a human-readable plain-English report | Printed analysis summary |

---

## 🚀 Quick Start

```bash
# Clone
git clone https://github.com/adityapathak2004/project-multiagentic-model.git
cd project-multiagentic-model

# Install
pip install -r requirements.txt
pip install -e .

# Run the Titanic example
python examples/titanic_pipeline.py

# Run tests
pytest tests/ -v
```

---

## 🎯 Usage

```python
import pandas as pd
from multiagent.orchestrator import Orchestrator
from multiagent.agents.data_agent import DataAgent
from multiagent.agents.eda_agent import EDAAgent
from multiagent.agents.model_agent import ModelAgent
from multiagent.agents.report_agent import ReportAgent

# Works with a file path or any existing DataFrame
df = pd.read_csv('your_data.csv')

pipeline = Orchestrator(
    agents=[
        DataAgent(),
        EDAAgent(),
        ModelAgent(target='your_target_column', task='auto'),
        ReportAgent(),
    ]
)

results = pipeline.run(df)
print(results['ReportAgent']['report'])
```

---

## 📝 Example Output

```
============================================================
  MULTI-AGENT ANALYSIS REPORT
============================================================

📊 DATA OVERVIEW
  Rows: 891  |  Columns: 9
  Duplicates removed: 0

🔍 EDA HIGHLIGHTS
  Columns with missing values: ['age', 'embarked']
  Outliers detected in: ['fare']

🤖 MODEL BENCHMARKING  (target: 'survived', task: classification)
  ⭐ Random Forest          score: 0.8216 ± 0.0189
     Gradient Boosting      score: 0.8143 ± 0.0231
     Logistic Regression    score: 0.7891 ± 0.0144

✅ RECOMMENDATION
  Best model: Random Forest  (CV score: 0.8216)

============================================================
```

---

## 📁 Project Structure

```
project-multiagentic-model/
├── .github/workflows/ci.yml
├── src/multiagent/
│   ├── base.py            # Abstract BaseAgent
│   ├── message.py         # Inter-agent message types
│   ├── orchestrator.py    # Pipeline coordinator
│   └── agents/
│       ├── data_agent.py
│       ├── eda_agent.py
│       ├── model_agent.py
│       └── report_agent.py
├── examples/
│   └── titanic_pipeline.py
├── tests/
│   └── test_agents.py
├── requirements.txt
└── setup.py
```

---

## 🛠️ Tech Stack

| Category | Libraries |
|----------|-----------|
| Core | Python 3.9+, NumPy, Pandas |
| ML | Scikit-learn |
| Statistics | SciPy |
| Testing | pytest |
| CI | GitHub Actions |

---

## 📄 License

MIT — use it, extend it, ship it.

---

<div align="center">

**[⭐ Star this repo](https://github.com/adityapathak2004/project-multiagentic-model)** if it's useful!

</div>
