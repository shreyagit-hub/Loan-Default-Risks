import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import GRADE_ORDER, RAW_COLS, raw_to_features

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = "../models"
REPORTS_DIR = "../reports"

EXPLANATION_GROUPS = {
    "Loan amount vs income": ["loan_amnt", "person_income"],
    "Lender grade and interest rate": ["loan_grade", "loan_int_rate"],
    "Home ownership": ["person_home_ownership"],
    "Loan purpose": ["loan_intent"],
    "Employment length": ["person_emp_length"],
    "Prior default on file": ["cb_person_default_on_file"],
    "Age and credit history": ["person_age", "cb_person_cred_hist_length"],
}
NUMERIC_INPUTS = ["person_age", "person_income", "person_emp_length", "loan_amnt", "loan_int_rate",
                  "cb_person_cred_hist_length"]
CATEGORICAL_INPUTS = ["person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"]


def build_app_reference(train_features: pd.DataFrame) -> dict:
    f = train_features
    raw = pd.DataFrame({
        "person_age": f["person_age"],
        "person_income": np.expm1(f["person_income_log"]).round(),
        "person_emp_length": f["person_emp_length"],
        "loan_amnt": f["loan_amnt"],
        "loan_int_rate": f["loan_int_rate"],
        "cb_person_cred_hist_length": f["cb_person_cred_hist_length"],
        "person_home_ownership": f["person_home_ownership"],
        "loan_intent": f["loan_intent"],
        "loan_grade": f["grade_num"].map(dict(enumerate(GRADE_ORDER))),
        "cb_person_default_on_file": np.where(f["cb_default_flag"] == 1, "Y", "N"),
    })
    numeric = {c: {"min": float(raw[c].min()), "max": float(raw[c].max()),
                   "p99_5": float(raw[c].quantile(0.995)), "median": float(raw[c].median())}
               for c in NUMERIC_INPUTS}
    categorical = {c: {"options": sorted(raw[c].dropna().unique().tolist()),
                       "mode": raw[c].mode().iloc[0]} for c in CATEGORICAL_INPUTS}
    return {"numeric": numeric, "categorical": categorical,
            "note": "Built from the training split only. Used for the app's input ranges and the 'typical borrower'."}


def make_raw_row(person_age, person_income, person_home_ownership, person_emp_length, loan_intent,
                 loan_grade, loan_amnt, loan_int_rate, cb_person_default_on_file,
                 cb_person_cred_hist_length, loan_percent_income=None) -> pd.DataFrame:
    if loan_percent_income is None:
        loan_percent_income = round(loan_amnt / person_income, 2) if person_income else np.nan
    row = {"person_age": person_age, "person_income": person_income,
           "person_home_ownership": person_home_ownership,
           "person_emp_length": np.nan if person_emp_length is None else person_emp_length,
           "loan_intent": loan_intent, "loan_grade": loan_grade, "loan_amnt": loan_amnt,
           "loan_int_rate": np.nan if loan_int_rate is None else loan_int_rate,
           "loan_percent_income": loan_percent_income,
           "cb_person_default_on_file": cb_person_default_on_file,
           "cb_person_cred_hist_length": cb_person_cred_hist_length}
    return pd.DataFrame([row])[RAW_COLS]


class LoanRiskScorer:
    def __init__(self, models_dir=MODELS_DIR, use_nn=True):
        models_dir = Path(models_dir)
        self.decision = json.loads((models_dir / "decision_config.json").read_text())
        self.reference = json.loads((models_dir / "app_reference.json").read_text())
        self.gb = joblib.load(models_dir / self.decision["model_file"])
        self.mlp, self.mlp_prep, self.nn_threshold = None, None, None
        if use_nn and (models_dir / "mlp.pt").exists():
            try:                                   
                from .mlp import load_mlp
                self.mlp, self.mlp_prep = load_mlp(str(models_dir))
                mlp_cfg = json.loads((models_dir / "mlp_config.json").read_text())
                self.nn_threshold = float(mlp_cfg["validation"]["best_threshold_by_cost"])
            except Exception:
                self.mlp = None

    
    @property
    def threshold(self) -> float:
        return float(self.decision["threshold"])

    @property
    def assumptions(self) -> dict:
        return self.decision["cost_assumptions"]

    @property
    def available_models(self):
        return ["Gradient boosting"] + (["Neural network"] if self.mlp is not None else [])

    def threshold_for(self, model="Gradient boosting") -> float:
        return self.nn_threshold if (model == "Neural network" and self.nn_threshold is not None) else self.threshold

    def predict(self, raw_df: pd.DataFrame, model="Gradient boosting") -> np.ndarray:
        feats = raw_to_features(raw_df)
        if model == "Neural network":
            from .mlp import predict_mlp
            return predict_mlp(feats, self.mlp, self.mlp_prep)
        return self.gb.predict_proba(feats)[:, 1]

    def score_dataframe(self, raw_df: pd.DataFrame, model="Gradient boosting", threshold=None) -> pd.DataFrame:
        thr = self.threshold_for(model) if threshold is None else threshold
        p = self.predict(raw_df, model)
        out = raw_df.copy()
        out["default_probability"] = np.round(p, 4)
        out["decision"] = np.where(p >= thr, "HIGHER RISK: refer or decline", "LOWER RISK: suitable to approve")
        return out

    def expected_costs(self, p, loan_amnt, int_rate=None):
        rate = self.reference["numeric"]["loan_int_rate"]["median"] if (int_rate is None or np.isnan(int_rate)) else int_rate
        lgd, years = self.assumptions["loss_given_default"], self.assumptions["interest_years"]
        cost_if_approved = p * lgd * loan_amnt
        cost_if_rejected = (1 - p) * loan_amnt * rate / 100 * years
        return float(cost_if_approved), float(cost_if_rejected)

    def typical_values(self) -> dict:
        ref = self.reference
        typical = {c: ref["numeric"][c]["median"] for c in NUMERIC_INPUTS}
        typical.update({c: ref["categorical"][c]["mode"] for c in CATEGORICAL_INPUTS})
        typical["loan_grade"] = "B"      
        return typical

    def explain(self, raw_row: pd.DataFrame, model="Gradient boosting") -> pd.DataFrame:
        base = float(self.predict(raw_row, model)[0])
        typical = self.typical_values()
        rows = []
        for label, fields in EXPLANATION_GROUPS.items():
            swapped = raw_row.copy()
            for fld in fields:
                swapped[fld] = typical[fld]
            if "loan_amnt" in fields or "person_income" in fields:
                swapped["loan_percent_income"] = (swapped["loan_amnt"] / swapped["person_income"]).round(2)
            p_swapped = float(self.predict(swapped, model)[0])
            rows.append({"factor": label,
                         "your_answer": ", ".join(_fmt(raw_row[f].iloc[0]) for f in fields),
                         "typical_borrower": ", ".join(_fmt(typical[f]) for f in fields),
                         "change_in_risk": base - p_swapped})
        return pd.DataFrame(rows).sort_values("change_in_risk", key=np.abs, ascending=False).reset_index(drop=True)


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return "unknown" if np.isnan(v) else (f"{v:,.0f}" if abs(v) >= 100 else f"{v:g}")
    return str(v)
