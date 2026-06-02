"""
ReportAgent — synthesises pipeline outputs into a plain-English report.
"""
from ..base import BaseAgent


class ReportAgent(BaseAgent):
    """Generates a human-readable analysis summary from all upstream agent outputs."""

    def __init__(self, verbose: bool = True):
        super().__init__(name="ReportAgent", verbose=verbose)

    def run(self, data: dict, **kwargs) -> dict:
        lines = []
        sep = "=" * 60
        lines += [sep, "  MULTI-AGENT ANALYSIS REPORT", sep]

        # Data section
        if "clean_shape" in data:
            r, c = data["clean_shape"]
            raw_r = data.get("raw_shape", (r,))[0]
            lines += ["", "📊 DATA OVERVIEW", f"  Rows: {r:,}  |  Columns: {c}"]
            if raw_r > r:
                lines.append(f"  Duplicates removed: {raw_r - r}")

        # EDA section
        eda = data.get("eda", {})
        if eda:
            lines += ["", "🔍 EDA HIGHLIGHTS"]
            missing = eda.get("missing", {})
            lines.append(f"  Columns with missing values: {list(missing.keys())}" if missing else "  No missing values.")
            outliers = eda.get("outliers", {})
            if outliers:
                lines.append(f"  Outliers detected in: {list(outliers.keys())}")

        # Model section
        model_results = data.get("model_results", [])
        if model_results:
            target = data.get("target", "target")
            task = data.get("task", "?")
            best = data.get("best_model")
            best_score = data.get("best_score", 0.0)
            lines += ["", f"🤖 MODEL BENCHMARKING  (target: '{target}', task: {task})"]
            for row in model_results:
                star = "⭐" if row["Model"] == best else "  "
                lines.append(f"  {star} {row['Model']:<25} score: {row['Mean Score']:.4f} ± {row['Std Dev']:.4f}")
            lines += ["", "✅ RECOMMENDATION", f"  Best model: {best}  (CV score: {best_score:.4f})"]

        lines += ["", sep]
        report = "\n".join(lines)
        return {**data, "report": report}
