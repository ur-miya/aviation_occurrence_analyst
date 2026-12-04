from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator
)


class Strict(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )


class Citation(Strict):
    passage: str = Field(min_length=1)
    page: int | None = Field(ge=1)
    chunk_id: str = Field(min_length=1)


class Factor(Strict):
    factor: str = Field(min_length=1)
    source: Literal["probable_cause", "findings"]
    evidence_citation: Citation


class Case(Strict):
    report_id: str = Field(min_length=1)
    similarity_reason: str = Field(min_length=1)
    contributing_factors: list[Factor] = Field(
        min_length=1
    )


class Response(Strict):
    occurrence_summary: str = Field(min_length=1)

    similar_cases: list[Case]

    safety_recommendations: list[str] = Field(
        max_length=0
    )

    refusal: bool

    uncertainty: Literal["low", "medium", "high"]

    uncertainty_rationale: str = Field(
        min_length=1
    )

    insufficient_evidence_status: Literal[
        "none", "partial", "full"
    ]

    insufficient_evidence_reason: str | None

    @model_validator(mode="after")
    def consistency(self):

        status = self.insufficient_evidence_status

        # Refusal and full insufficiency must agree.
        if self.refusal != (status == "full"):
            raise ValueError(
                "Refusal must correspond to full insufficiency."
            )

        # Refusal must not contain historical cases.
        if self.refusal and self.similar_cases:
            raise ValueError(
                "Refusal must have no similar cases."
            )

        # Non-refusal must contain evidence-backed cases.
        if not self.refusal and not self.similar_cases:
            raise ValueError(
                "Non-refusal must contain similar cases."
            )

        # Insufficiency requires an explanation.
        if status in {"partial", "full"}:
            if not (
                self.insufficient_evidence_reason
                and self.insufficient_evidence_reason.strip()
            ):
                raise ValueError(
                    "Insufficient evidence requires a reason."
                )

        # Sufficient evidence must have a null reason.
        if status == "none":
            if self.insufficient_evidence_reason is not None:
                raise ValueError(
                    "Status none requires a null reason."
                )

        # Full insufficiency requires high uncertainty.
        if status == "full" and self.uncertainty != "high":
            raise ValueError(
                "Full insufficiency requires high uncertainty."
            )

        # Partial insufficiency cannot have low uncertainty.
        if status == "partial" and self.uncertainty == "low":
            raise ValueError(
                "Partial insufficiency requires medium "
                "or high uncertainty."
            )

        # No duplicate historical report IDs.
        ids = [c.report_id for c in self.similar_cases]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate similar cases.")

        return self
