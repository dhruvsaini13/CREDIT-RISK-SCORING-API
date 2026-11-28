from typing import Literal, Optional

from pydantic import BaseModel, Field

IncomeType = Literal["Working", "Commercial associate", "Pensioner", "State servant", "Student"]
EducationType = Literal[
    "Secondary / secondary special",
    "Higher education",
    "Incomplete higher",
    "Lower secondary",
    "Academic degree",
]
FamilyStatus = Literal["Married", "Single / not married", "Civil marriage", "Separated", "Widow"]
HousingType = Literal[
    "House / apartment",
    "With parents",
    "Municipal apartment",
    "Rented apartment",
    "Office apartment",
    "Co-op apartment",
]


class ApplicantInput(BaseModel):
    gender: Literal["M", "F"]
    owns_car: bool
    owns_realty: bool
    children: int = Field(ge=0, le=20)
    family_members: int = Field(ge=1, le=25)
    annual_income: float = Field(gt=0, le=10_000_000)
    income_type: IncomeType
    education: EducationType
    family_status: FamilyStatus
    housing_type: HousingType
    age: int = Field(ge=18, le=80)
    years_employed: float = Field(ge=0, le=60)
    has_work_phone: bool
    has_phone: bool
    has_email: bool
    occupation: Optional[str] = Field(default=None, description="Leave empty if unknown")


class PredictionResponse(BaseModel):
    risk_score: float  # 0-1, relative score (not a calibrated probability)
    risk_band: Literal["Low", "Medium", "High"]
    message: str
