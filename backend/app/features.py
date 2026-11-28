"""Feature engineering shared by train_model.py and the API.

Keeping this in ONE place guarantees the model sees exactly the same
features at training time and at prediction time.
"""
import pandas as pd

NUMERIC_FEATURES = [
    "CNT_CHILDREN",
    "AMT_INCOME_TOTAL",
    "FLAG_WORK_PHONE",
    "FLAG_PHONE",
    "FLAG_EMAIL",
    "CNT_FAM_MEMBERS",
    "AGE",
    "EMPLOYMENT_YEARS",
    "INCOME_PER_FAMILY_MEMBER",
    "HAS_CHILDREN",
    "IS_WORKING",
]

CATEGORICAL_FEATURES = [
    "CODE_GENDER",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Expects columns: CNT_CHILDREN, AMT_INCOME_TOTAL, FLAG_WORK_PHONE, FLAG_PHONE,
    FLAG_EMAIL, CNT_FAM_MEMBERS, AGE, EMPLOYMENT_YEARS and the categorical columns."""
    out = df.copy()
    out["INCOME_PER_FAMILY_MEMBER"] = out["AMT_INCOME_TOTAL"] / out["CNT_FAM_MEMBERS"].clip(lower=1)
    out["HAS_CHILDREN"] = (out["CNT_CHILDREN"] > 0).astype(int)
    out["IS_WORKING"] = (out["EMPLOYMENT_YEARS"] > 0).astype(int)
    out["OCCUPATION_TYPE"] = out["OCCUPATION_TYPE"].fillna("Unknown")
    return out[MODEL_FEATURES]
