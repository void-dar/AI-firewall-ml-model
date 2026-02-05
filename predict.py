import joblib
import pandas as pd
from pathlib import Path
import sys
from typing import Dict

# ────────────────────────────────────────────────
#  CONFIG
# ────────────────────────────────────────────────

MODEL_PATH = "ai_fw_model/unsw_nb15_rf_pipeline.joblib"

EXPECTED_LABELS = {0: "Normal", 1: "Attack"}

# Features we will ask the user for (most discriminative ones)
INTERACTIVE_FEATURES = [
    "dur", "proto", "service", "state",
    "spkts", "dpkts", "sbytes", "dbytes",
    "rate", "sttl", "dttl", "sload", "dload",
    "sloss", "dloss", "sinpkt", "dinpkt"
]

# Default / fallback values for features not asked
DEFAULT_VALUES = {
    "dur": 0.0,
    "proto": "tcp",
    "service": "-",
    "state": "INT",
    "spkts": 1,
    "dpkts": 0,
    "sbytes": 100,
    "dbytes": 0,
    "rate": 0.0,
    "sttl": 64,
    "dttl": 0,
    "sload": 0.0,
    "dload": 0.0,
    "sloss": 0,
    "dloss": 0,
    "sinpkt": 0.0,
    "dinpkt": 0.0,
    # Most other columns can stay 0
}

# ────────────────────────────────────────────────
def load_model():
    if not Path(MODEL_PATH).is_file():
        print(f"Error: Model file not found → {MODEL_PATH}")
        print("Please train and save the model first (unsw_nb15_rf_pipeline.joblib)")
        sys.exit(1)
    return joblib.load(MODEL_PATH)


def create_single_flow_input() -> pd.DataFrame:
    print("\n┌────────────────────────────────────────────┐")
    print("│         Enter network flow features        │")
    print("│  (press Enter to use default value)        │")
    print("└────────────────────────────────────────────┘\n")

    data: Dict[str, any] = DEFAULT_VALUES.copy()

    for feat in INTERACTIVE_FEATURES:
        default = DEFAULT_VALUES.get(feat, "")
        prompt = f"{feat:8}  (default = {default}): "
        val = input(prompt).strip()

        if val:
            try:
                if feat in ["spkts", "dpkts", "sbytes", "dbytes", "sttl", "dttl", "sloss", "dloss"]:
                    data[feat] = int(val)
                else:
                    data[feat] = float(val) if '.' in val or 'e' in val.lower() else val
            except ValueError:
                print(f"  → Invalid value, keeping default: {default}")
        # else: keep default

    # Create DataFrame with ONE row
    df = pd.DataFrame([data])
    return df


def predict_and_explain(model, df: pd.DataFrame):
    try:
        pred = model.predict(df)
        prob = model.predict_proba(df)[0]
        label_idx = int(pred[0])
        verdict = EXPECTED_LABELS.get(label_idx, "Unknown")
        confidence = prob[label_idx] * 100

        print("\n" + "═" * 50)
        print(f"Prediction:       {verdict}")
        print(f"Confidence:       {confidence:.2f}%")
        print(f"Raw probabilities: Normal = {prob[0]*100:.2f}%, Attack = {prob[1]*100:.2f}%")
        print("═" * 50 + "\n")

        if label_idx == 1:
            print("⚠️  FIREWALL ACTION: BLOCK / ALERT")
        else:
            print("✓  FIREWALL ACTION: ALLOW")

    except Exception as e:
        print("Error during prediction:")
        print(e)


def batch_predict_from_csv(model, path: str):
    if not Path(path).is_file():
        print(f"File not found: {path}")
        return

    try:
        df = pd.read_csv(path)
        print(f"\nLoaded {len(df)} flows from {path}")

        # Keep only columns the model was trained on
        # (this is a bit naive — in production you'd align columns properly)
        X = df.drop(columns=["label"], errors="ignore")

        preds = model.predict(X)
        probs = model.predict_proba(X)[:, 1]  # probability of attack

        results = pd.DataFrame({
            "predicted_label": [EXPECTED_LABELS.get(p, "Unknown") for p in preds],
            "attack_prob_%": probs * 100,
            "action": ["BLOCK / ALERT" if p == 1 else "ALLOW" for p in preds]
        })

        print("\nBatch Results (first 10 rows):")
        print(results.head(10))
        true_attacks = df["label"].value_counts().get(1, 0)
        print(f"\nTrue attacks in dataset: {true_attacks}({true_attacks/len(df)*100:.1f}%) / {len(df)}")
        blocked = (preds == 1).sum()
        print(f"\nSummary: {blocked} / {len(preds)} flows flagged as ATTACK ({blocked/len(preds)*100:.1f}%)")

    except Exception as e:
        print("Error processing batch CSV:")
        print(e)


def main():
    print("╔════════════════════════════════════════════╗")
    print("║     UNSW-NB15 ML-based Firewall Demo       ║")
    print("║           (Random Forest Pipeline)         ║")
    print("╚════════════════════════════════════════════╝\n")

    model = load_model()
    print("Model loaded successfully ✓\n")

    while True:
        print("\nMenu:")
        print("  1. Single flow inspection (interactive)")
        print("  2. Batch prediction from CSV")
        print("  3. Exit")

        choice = input("\nSelect option (1-3): ").strip()

        if choice == "1":
            flow_df = create_single_flow_input()
            predict_and_explain(model, flow_df)

        elif choice == "2":
            path = input("Enter CSV path (must have same columns): ").strip()
            batch_predict_from_csv(model, path)

        elif choice in ("3", "q", "exit"):
            print("\nGoodbye. Stay secure! 🔒\n")
            break

        else:
            print("Invalid choice. Try again.")


if __name__ == "__main__":
    main()