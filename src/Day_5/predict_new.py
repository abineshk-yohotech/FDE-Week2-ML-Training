"""Run locally: python predict_new.py --input data/new_customers.csv"""
from pathlib import Path
import argparse
import joblib
import pandas as pd
# The fitted pipeline imports row-wise feature engineering from this module.
from churn_utils import RAW_COLUMNS

PROJECT = Path(__file__).resolve().parents[2]

def predict_file(input_path, output_path, model_path=None):
    model_path = Path(model_path or PROJECT / "models" / "Day_5" / "churn_model.joblib")
    if not model_path.exists():
        raise FileNotFoundError("Run Task 8 to save the trained churn model first.")
    bundle = joblib.load(model_path)
    df = pd.read_csv(input_path)
    missing = sorted(set(bundle["raw_columns"]) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required customer columns: {missing}")
    probability = bundle["model"].predict_proba(df[bundle["raw_columns"]])[:, 1]
    output = pd.DataFrame({"customerID": df["customerID"] if "customerID" in df else range(1, len(df)+1),
                           "churn_probability": probability,
                           "predicted_churn": (probability >= bundle["threshold"]).astype(int)})
    output["prediction_label"] = output["predicted_churn"].map({0: "No", 1: "Yes"})
    output["decision_threshold"] = bundle["threshold"]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(output.to_string(index=False))
    return output

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(PROJECT / "data" / "Day_5" / "new_customers.csv"))
    parser.add_argument("--output", default=str(PROJECT / "reports" / "Day_5" / "predictions.csv"))
    args = parser.parse_args()
    predict_file(args.input, args.output)
