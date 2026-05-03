from pydantic import BaseModel, ConfigDict, Field


class TokenSpan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token: str
    start: int
    end: int
    is_percent: bool = False


class Stage1Output(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    raw_tokens: list[str]
    currency_hint: str
    confidence: float
    spans: list[TokenSpan] | None = Field(default=None, alias="_spans")
