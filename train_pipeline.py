"""
ChurnIQ - Master Pipeline
-----------------------------
Runs the FULL pipeline end-to-end:
  1. Generate/Load raw data
  2. ETL (clean)
  3. Feature engineering
  4. Customer segmentation
  5. Train churn model
  6. Score all customers
  7. Compute CLV
  8. SHAP explanations (top global drivers + per-customer top factors)
  9. Generate retention recommendations
  10. Save to SQL database
  11. Save final report CSV (data/processed/predictions_latest.csv)

Usage:
    python train_pipeline.py
"""

import sys
import json
from pathlib import Path
from datetime import datetime

import pandas as pd
import joblib

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src import data_generator, etl, feature_engineering, segmentation, model as model_mod
from src import explainability, clv as clv_mod, recommendations, database

RAW_PATH = BASE_DIR / "data" / "raw" / "telco_churn.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def main():
    print("=" * 60)
    print("ChurnIQ — Full Pipeline Run")
    print("=" * 60)

    # 1. Raw data
    if not RAW_PATH.exists():
        print("\n[1/9] No raw data found — generating synthetic Telco-style dataset...")
        data_generator.main()
    else:
        print("\n[1/9] Raw data found, skipping generation.")

    # 2. ETL
    print("\n[2/9] Running ETL pipeline...")
    df_clean = etl.run_etl()

    # 3. Feature engineering
    print("\n[3/9] Engineering features...")
    df_feat = feature_engineering.add_engineered_features(df_clean)
    df_feat.to_csv(PROCESSED_DIR / "churn_features.csv", index=False)

    # 4. Segmentation
    print("\n[4/9] Running customer segmentation (KMeans)...")
    df_seg, seg_summary, seg_labels = segmentation.segment_customers(df_feat)
    df_seg.to_csv(PROCESSED_DIR / "churn_segmented.csv", index=False)
    print(seg_summary)

    # 5. Train model
    print("\n[5/9] Training churn prediction model...")
    model, metrics, feature_names = model_mod.train_model(df_seg)
    print(f"   Model: {metrics['model_name']} | ROC-AUC: {metrics['roc_auc']} | F1: {metrics['f1_score']}")

    # 6. Score all customers
    print("\n[6/9] Scoring full customer base...")
    preds, X_all = model_mod.score_all_customers(df_seg, model, feature_names)
    full = df_seg.merge(preds, on="customerID")

    # 7. CLV
    print("\n[7/9] Calculating Customer Lifetime Value...")
    full = clv_mod.calculate_clv(full)

    # 8. SHAP explanations
    print("\n[8/9] Computing SHAP explanations...")
    explainer, _ = explainability.get_explainer(model)
    global_imp = explainability.global_importance(X_all, explainer)
    global_imp.to_csv(PROCESSED_DIR / "global_feature_importance.csv", index=False)
    print("   Top 5 global churn drivers:")
    print(global_imp.head())

    explanations_map = {}
    top_factors_col = []
    # Explain top 200 highest-risk customers individually (keeps runtime reasonable)
    high_risk_idx = full.sort_values("churn_probability", ascending=False).head(200).index
    for idx in full.index:
        if idx in high_risk_idx:
            row_X = X_all.loc[[idx]]
            _, expl = explainability.explain_customer(row_X, explainer, top_n=3)
            explanations_map[full.loc[idx, "customerID"]] = expl
            top_factors_col.append("; ".join(expl))
        else:
            top_factors_col.append("")
    full["TopRiskFactors"] = top_factors_col

    # 9. Recommendations
    print("\n[9/9] Generating retention recommendations...")
    full = recommendations.add_recommendations(full, explanations_map)

    full["PredictionDate"] = datetime.now().strftime("%Y-%m-%d")
    full.to_csv(PROCESSED_DIR / "predictions_latest.csv", index=False)

    # Save to SQL DB
    print("\nSaving to SQL database...")
    engine = database.get_engine()
    database.init_schema(engine)
    database.write_table(df_seg, "customers", engine)
    database.write_table(
        full[["customerID", "churn_probability", "risk_segment", "predicted_churn",
              "CLV_Estimate", "TopRiskFactors", "Recommendation", "PredictionDate"]]
        .rename(columns={"CLV_Estimate": "clv_estimate", "TopRiskFactors": "top_risk_factors",
                          "Recommendation": "recommendation", "PredictionDate": "prediction_date"}),
        "predictions", engine
    )
    database.write_table(df_seg[["customerID", "SegmentID", "SegmentLabel"]]
                          .rename(columns={"SegmentID": "segment_id", "SegmentLabel": "segment_label"}),
                          "segments", engine)

    print("\n" + "=" * 60)
    print("✅ Pipeline complete!")
    print(f"   Total customers scored: {len(full)}")
    print(f"   High-risk customers: {(full['risk_segment'] == 'High Risk').sum()}")
    print(f"   Total CLV at risk (Med+High): "
          f"${full[full['risk_segment'] != 'Low Risk']['CLV_Estimate'].sum():,.0f}")
    print(f"   Outputs saved to: {PROCESSED_DIR}")
    print("=" * 60)
    print("\n👉 Next step: run `streamlit run app.py` to launch the dashboard.")


if __name__ == "__main__":
    main()
