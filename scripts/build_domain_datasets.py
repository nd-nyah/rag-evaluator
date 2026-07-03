from __future__ import annotations

import os
import json
import pandas as pd
from typing import List, Dict


BASE_DIR = "datasets"
CLAIMS_PATH = os.path.join(BASE_DIR, "claims/insurance_claims.csv")

FAQ_OUT = os.path.join(BASE_DIR, "faq/faq.json")
POLICY_OUT = os.path.join(BASE_DIR, "policies/policies.json")
REG_OUT = os.path.join(BASE_DIR, "regulations/regulations.json")


# -----------------------------
# LOAD DATA
# -----------------------------

def load_claims(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing dataset: {path}")

    df = pd.read_csv(path)
    df.columns = [c.lower().strip() for c in df.columns]
    return df


# -----------------------------
# FAQ GENERATION
# -----------------------------

def build_faq(df: pd.DataFrame) -> List[Dict]:
    faq = []

    if "claim_amount" in df.columns:
        avg = df["claim_amount"].mean()

        faq.append({
            "id": "faq_avg_claim",
            "question": "What is the average insurance claim amount?",
            "answer": f"The average claim amount is approximately {avg:.2f}.",
            "source": "insurance_claims.csv"
        })

    if "fraud_reported" in df.columns:
        fraud_rate = (df["fraud_reported"].str.lower() == "y").mean() * 100

        faq.append({
            "id": "faq_fraud_rate",
            "question": "What percentage of insurance claims are fraudulent?",
            "answer": f"Approximately {fraud_rate:.2f}% of claims are marked as fraud.",
            "source": "insurance_claims.csv"
        })

    faq.append({
        "id": "faq_general_process",
        "question": "How are insurance claims processed?",
        "answer": "Insurance claims are reviewed based on policy rules, documentation, and fraud checks before approval or rejection.",
        "source": "synthetic_policy"
    })

    return faq


# -----------------------------
# POLICY GENERATION
# -----------------------------

def build_policies(df: pd.DataFrame) -> List[Dict]:
    policies = []

    policies.append({
        "id": "policy_claim_validation",
        "title": "Claim Validation Policy",
        "text": "All insurance claims must be validated against policy coverage, documentation completeness, and consistency checks.",
        "rules": [
            "Verify claimant identity",
            "Check policy coverage validity",
            "Validate claim amount consistency"
        ]
    })

    policies.append({
        "id": "policy_fraud_detection",
        "title": "Fraud Detection Policy",
        "text": "Claims flagged as suspicious must undergo secondary review and fraud scoring analysis.",
        "rules": [
            "Flag inconsistent claims",
            "Review high-value claims",
            "Cross-check historical behavior"
        ]
    })

    return policies


# -----------------------------
# REGULATIONS GENERATION
# -----------------------------

def build_regulations(df: pd.DataFrame) -> List[Dict]:
    regulations = []

    regulations.append({
        "id": "reg_data_privacy",
        "title": "Data Privacy Compliance",
        "text": "Insurance data must comply with GDPR and relevant data protection laws.",
        "source": "GDPR"
    })

    regulations.append({
        "id": "reg_fair_treatment",
        "title": "Fair Claims Handling",
        "text": "Claims must be processed fairly, without bias, and within defined service timelines.",
        "source": "Insurance Regulatory Standards"
    })

    return regulations


# -----------------------------
# SAVE HELPERS
# -----------------------------

def save_json(path: str, data: List[Dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# -----------------------------
# MAIN
# -----------------------------

def main():
    print("📥 Loading claims dataset...")
    df = load_claims(CLAIMS_PATH)

    print("⚙️ Building FAQ...")
    faq = build_faq(df)

    print("📜 Building Policies...")
    policies = build_policies(df)

    print("⚖️ Building Regulations...")
    regulations = build_regulations(df)

    print("💾 Saving datasets...")
    save_json(FAQ_OUT, faq)
    save_json(POLICY_OUT, policies)
    save_json(REG_OUT, regulations)

    print("✅ Done!")
    print(f"FAQ → {FAQ_OUT}")
    print(f"Policies → {POLICY_OUT}")
    print(f"Regulations → {REG_OUT}")


if __name__ == "__main__":
    main()