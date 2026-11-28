import json
from pathlib import Path

import joblib
import pandas as pd

from .features import engineer_features
from .schemas import ApplicantInput

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

MESSAGES = {
    "Low": "Low predicted risk. Standard approval flow is reasonable.",
    "Medium": "Elevated predicted risk. Consider manual review or a lower credit limit.",
    "High": "High predicted risk. Recommend detailed review before approval.",
}


class ModelService:
    def __init__(self) -> None:
        model_path = MODEL_DIR / "credit_risk_pipeline.joblib"
        meta_path = MODEL_DIR / "model_metadata.json"
        if not model_path.exists():
            raise RuntimeError(
                "Model file not found. Run `python train_model.py` inside the backend/ folder first."
            )
        self.pipeline = joblib.load(model_path)
        self.metadata = json.loads(meta_path.read_text())
        self.thresholds = self.metadata["risk_thresholds"]

    @staticmethod
    def _to_frame(a: ApplicantInput) -> pd.DataFrame:
        """Map the friendly API fields to the dataset's column names."""
        row = {
            "CODE_GENDER": a.gender,
            "FLAG_OWN_CAR": "Y" if a.owns_car else "N",
            "FLAG_OWN_REALTY": "Y" if a.owns_realty else "N",
            "CNT_CHILDREN": a.children,
            "CNT_FAM_MEMBERS": a.family_members,
            "AMT_INCOME_TOTAL": a.annual_income,
            "NAME_INCOME_TYPE": a.income_type,
            "NAME_EDUCATION_TYPE": a.education,
            "NAME_FAMILY_STATUS": a.family_status,
            "NAME_HOUSING_TYPE": a.housing_type,
            "AGE": a.age,
            "EMPLOYMENT_YEARS": a.years_employed,
            "FLAG_WORK_PHONE": int(a.has_work_phone),
            "FLAG_PHONE": int(a.has_phone),
            "FLAG_EMAIL": int(a.has_email),
            "OCCUPATION_TYPE": a.occupation or "Unknown",
        }
        return engineer_features(pd.DataFrame([row]))

    def band(self, p: float) -> str:
        if p >= self.thresholds["high"]:
            return "High"
        if p >= self.thresholds["medium"]:
            return "Medium"
        return "Low"

    def predict(self, applicant: ApplicantInput) -> dict:
        p = float(self.pipeline.predict_proba(self._to_frame(applicant))[0, 1])
        band = self.band(p)
        return {
            "risk_score": round(p, 4),
            "risk_band": band,
            "message": MESSAGES[band],
        }
