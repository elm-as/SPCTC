"""End-to-end CLI for SPCTC: audit repeated materials, compare three K-fold schemes, hold out whole families."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.core.spctc_config import SpctcPipelineConfig
from src.evaluation.tc_evaluation import build_spctc_evaluation_report
from src.ingestion.material_loader import load_material_records
from src.visualization.spctc_static_figures import FIGURE_FILES, render_spctc_figures


def _records(table: pd.DataFrame) -> list[dict]:
    """JSON-ready rows."""
    return json.loads(table.to_json(orient="records"))


def execute_spctc_pipeline(root_dir: Path) -> dict:
    """Run the full pipeline, write results.json and figures, and return the results dictionary."""
    config = SpctcPipelineConfig.create_default(root_dir)
    records = load_material_records(config.paths.archive_path)
    report = build_spctc_evaluation_report(records, config.model)
    schemes = report.scheme_df.set_index("scheme")["rmse_k"]
    iron = report.family_holdout_df.set_index("family").loc["iron-based"]
    results = {
        "audit": records.audit,
        "families": _records(records.family_df),
        "kpis": {"rmse_shuffled_k": float(schemes.iloc[0]), "rmse_formula_grouped_k": float(schemes.iloc[1]),
                 "rmse_element_set_grouped_k": float(schemes.iloc[2]),
                 "iron_based_mean_tc_k": float(iron["mean_tc_k"]), "iron_based_mean_predicted_k": float(iron["mean_predicted_k"])},
        "schemes": _records(report.scheme_df),
        "family_holdout": _records(report.family_holdout_df),
    }
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    render_spctc_figures(report, config.paths.images_dir)
    return results


if __name__ == "__main__":
    output = execute_spctc_pipeline(Path(__file__).parent)
    print(json.dumps(output, indent=2))
    print("Figures:", ", ".join(FIGURE_FILES))
