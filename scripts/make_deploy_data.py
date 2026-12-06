"""Copy (never move) the files the deployed app reads from results/ into deploy_data/. Run after `python -m itgnn.ui_export all`.
    python scripts/make_deploy_data.py"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["ui_scores.parquet", "ui_weeks.parquet", "ui_edges.parquet", "ui_eval.parquet", "ui_week_facts.parquet", "ui_domains.parquet",
         "final_model_rows.parquet", "final_xgb_main.json", "final_xgb_generic.json", "final_model_meta.json",
         "ui_metrics.json", "ui_budget_curve.json", "ui_rigor_facts.json"]

if __name__ == "__main__":
    (ROOT / "deploy_data").mkdir(exist_ok=True)
    for f in FILES:
        shutil.copy2(ROOT / "results" / f, ROOT / "deploy_data" / f)
    print(f"copied {len(FILES)} files to deploy_data/")
