from pydantic import BaseModel, ConfigDict


class Stage2Output(BaseModel):
    model_config = ConfigDict(extra="forbid")

    normalized_amounts: list[float]
    normalization_confidence: float
