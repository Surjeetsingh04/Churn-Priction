"""
ChurnIQ - Automated Weekly Prediction Job
----------------------------------------------
Re-scores the customer base on a schedule and sends an email alert if
new high-risk customers are detected.

Two ways to run this:

1. BUILT-IN SCHEDULER (good for demos / always-on machines):
       python scheduler.py
   Runs forever, executing the job every Monday at 08:00 (edit SCHEDULE below).

2. CRON (recommended for production servers):
   Add this to your crontab (`crontab -e`):
       0 8 * * 1 cd /path/to/ChurnIQ && /path/to/venv/bin/python scheduler.py --once
   This runs the job once, every Monday at 08:00.
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import pandas as pd
from src import model as model_mod, clv as clv_mod, recommendations, email_alerts, database, explainability


def run_weekly_job():
    print(f"\n[{datetime.now()}] Running ChurnIQ weekly prediction job...")

    df = pd.read_csv(BASE_DIR / "data" / "processed" / "churn_segmented.csv")
    model = model_mod.MODEL_DIR / "churn_model.pkl"
    import joblib
    model = joblib.load(model)
    feature_names = joblib.load(model_mod.MODEL_DIR / "feature_names.pkl")

    preds, X_all = model_mod.score_all_customers(df, model, feature_names)
    full = df.merge(preds, on="customerID")
    full = clv_mod.calculate_clv(full)

    explainer, _ = explainability.get_explainer(model)
    explanations_map = {}
    high_risk = full[full["risk_segment"] == "High Risk"]
    for idx in high_risk.index:
        row_X = X_all.loc[[idx]]
        _, expl = explainability.explain_customer(row_X, explainer, top_n=3)
        explanations_map[full.loc[idx, "customerID"]] = expl

    full = recommendations.add_recommendations(full, explanations_map)
    full["PredictionDate"] = datetime.now().strftime("%Y-%m-%d")
    full.to_csv(BASE_DIR / "data" / "processed" / "predictions_latest.csv", index=False)

    high_risk_final = full[full["risk_segment"] == "High Risk"]
    email_alerts.send_alert_email(high_risk_final)

    # Log the run
    engine = database.get_engine()
    log_df = pd.DataFrame([{
        "run_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "customers_flagged": len(high_risk_final),
        "email_sent": 1,
        "notes": "Weekly automated run"
    }])
    database.write_table(log_df, "alert_log", engine, if_exists="append")

    print(f"[{datetime.now()}] Job complete. {len(high_risk_final)} high-risk customers flagged.\n")


def main():
    parser = argparse.ArgumentParser(description="ChurnIQ weekly prediction scheduler")
    parser.add_argument("--once", action="store_true", help="Run the job once and exit (use with cron)")
    args = parser.parse_args()

    if args.once:
        run_weekly_job()
        return

    # Built-in scheduler mode (uses the `schedule` library)
    import schedule
    import time

    schedule.every().monday.at("08:00").do(run_weekly_job)
    print("ChurnIQ scheduler started. Job will run every Monday at 08:00.")
    print("Press Ctrl+C to stop. (Or run with --once for a single run, e.g. from cron.)")

    # Run once immediately so the user sees output right away in demos
    run_weekly_job()

    while True:
        schedule.run_pending()
        time.sleep(60)


if __name__ == "__main__":
    main()
