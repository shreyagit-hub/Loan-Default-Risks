## transferring from notebook "03_features_and_baselines.ipynb"

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "loan_status"
GRADE_ORDER = "ABCDEFG"


NUM_COLS = ["person_age", "person_income_log", "person_emp_length", "loan_amnt", "loan_int_rate",
            "loan_percent_income", "cb_person_cred_hist_length", "grade_num"]
BIN_COLS = ["cb_default_flag", "high_lpi", "emp_length_missing"]
CAT_COLS = ["person_home_ownership", "loan_intent"]
FEATURE_COLS = NUM_COLS + BIN_COLS + CAT_COLS


RAW_COLS = ["person_age", "person_income", "person_home_ownership", "person_emp_length", "loan_intent",
            "loan_grade", "loan_amnt", "loan_int_rate", "loan_percent_income",
            "cb_person_default_on_file", "cb_person_cred_hist_length"]


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()
    d["person_income_log"] = np.log1p(d["person_income"])
    d["grade_num"] = d["loan_grade"].map(dict(zip(GRADE_ORDER, range(7))))
    d["cb_default_flag"] = (d["cb_person_default_on_file"] == "Y").astype(int)
    d["high_lpi"] = (d["loan_percent_income"] > 0.30).astype(int)
    d["emp_length_missing"] = d["person_emp_length"].isna().astype(int)
    return d


def raw_to_features(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.copy()
    needed = [c for c in RAW_COLS if c != "loan_percent_income"]
    missing = [c for c in needed if c not in d.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    computed = (d["loan_amnt"] / d["person_income"]).round(2)
    if "loan_percent_income" in d.columns:
        d["loan_percent_income"] = d["loan_percent_income"].fillna(computed)
    else:
        d["loan_percent_income"] = computed
    return add_features(d)[FEATURE_COLS]


def make_preprocessor(scale: bool = True, drop=()) -> ColumnTransformer:
    nums = [c for c in NUM_COLS if c not in drop]
    bins = [c for c in BIN_COLS if c not in drop]
    cats = [c for c in CAT_COLS if c not in drop]

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer([
        ("num", Pipeline(num_steps), nums),
        ("bin", "passthrough", bins),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
    ])


def build_pipeline(model, scale: bool = False, drop=()) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(scale=scale, drop=drop)), ("model", model)])
