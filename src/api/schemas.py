from typing import List, Literal
from pydantic import BaseModel, Field


class SessionPayload(BaseModel):
    Administrative: int = Field(..., ge=0, example=2)
    Administrative_Duration: float = Field(..., ge=0.0, example=60.0)
    Informational: int = Field(..., ge=0, example=1)
    Informational_Duration: float = Field(..., ge=0.0, example=20.0)
    ProductRelated: int = Field(..., ge=0, example=20)
    ProductRelated_Duration: float = Field(..., ge=0.0, example=600.0)
    BounceRates: float = Field(..., ge=0.0, le=1.0, example=0.02)
    ExitRates: float = Field(..., ge=0.0, le=1.0, example=0.04)
    PageValues: float = Field(..., ge=0.0, example=15.0)
    SpecialDay: float = Field(..., ge=0.0, le=1.0, example=0.0)
    Month: str = Field(..., example="Nov")
    OperatingSystems: int = Field(..., ge=0, example=2)
    Browser: int = Field(..., ge=0, example=2)
    Region: int = Field(..., ge=0, example=1)
    TrafficType: int = Field(..., ge=0, example=2)
    VisitorType: str = Field(..., example="Returning_Visitor")
    Weekend: bool = Field(..., example=False)


class FeatureContributor(BaseModel):
    feature: str
    shap_value: float
    direction: Literal["increases_purchase_intent", "decreases_purchase_intent"]


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    conversion_probability: float
    threshold_used: float
    confidence: str
    recommended_action: str
    top_contributors: List[FeatureContributor]