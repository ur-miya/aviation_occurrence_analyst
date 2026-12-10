from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


SufficiencyLabel = Literal[
    "none",
    "partial",
    "full",
]


SupportLabel = Literal[
    "supported",
    "partially_supported",
    "unsupported",
    "contradicted",
]


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )


class SufficiencyVerdict(StrictModel):
    insufficient_evidence_status: SufficiencyLabel

    rationale: str = Field(
        min_length=1
    )


class SemanticMatchVerdict(StrictModel):
    equivalent: bool

    rationale: str = Field(
        min_length=1
    )


class EvidenceSupportVerdict(StrictModel):
    support: SupportLabel

    rationale: str = Field(
        min_length=1
    )


class NormalizedFactor(StrictModel):
    report_id: str

    factor: str

    evidence: str | None = None

    page: int | None = None

    source: str | None = None


class NormalizedPrediction(StrictModel):
    query_id: str

    system: Literal["B0", "B1", "V1", "V2"]

    retrieved: list[str]

    factors: list[NormalizedFactor]

    refusal: bool | None = None

    insufficient_evidence_status: (
        SufficiencyLabel | None
    ) = None

    response_available: bool

    latency_ms: float | None = None

    prompt_tokens: int | None = None

    completion_tokens: int | None = None