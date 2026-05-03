from pydantic import BaseModel, ConfigDict


class FinalAmount(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str
    value: float
    source: str
    label_confidence: float | None = None


class FinalOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    currency: str
    amounts: list[FinalAmount]
    status: str


class ResponseEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    status: str
    reason: str | None = None
    pipeline_halted_at: str | None
    pipeline_confidence: float | None
    elapsed_ms: dict[str, int]
    warnings: list[dict[str, object]]
    stages: dict[str, dict[str, object]]
    currency: str | None
    amounts: list[FinalAmount] | None
