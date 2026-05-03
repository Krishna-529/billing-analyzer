from pydantic import BaseModel, ConfigDict


class ProcessRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str | None = None
    base64_image: str | None = None


class ExtractRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str


class NormalizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_tokens: list[str]


class ClassifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_text: str
    normalized_amounts: list[float]
    spans: list[dict[str, object]] | None = None


class FinalizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_text: str
    classified_amounts: list[dict[str, object]]
    spans: list[dict[str, object]] | None = None
