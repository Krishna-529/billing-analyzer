from pydantic import BaseModel, ConfigDict


class FinalAmount(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str
    value: float
    source: str


class FinalOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    currency: str
    amounts: list[FinalAmount]
    status: str


class ResponseEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    currency: str | None = None
    amounts: list[FinalAmount] | None = None
    status: str
