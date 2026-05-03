from pydantic import BaseModel, ConfigDict


class ClassifiedAmount(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str
    value: float
    label_confidence: float


class Stage3Output(BaseModel):
    model_config = ConfigDict(extra="forbid")

    amounts: list[ClassifiedAmount]
    confidence: float
    warnings: list[dict[str, object]]
