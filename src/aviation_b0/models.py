"""Pydantic models for golden records, predictions, and metric output."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator


class EvidenceCitation(BaseModel):
    """Source passage for an annotated factor."""

    passage: str
    page: int | None = None


class ContributingFactor(BaseModel):
    """Structured contributing factor in the supplied golden set."""

    factor: str
    source: str
    evidence_citation: EvidenceCitation


class SimilarCase(BaseModel):
    """A single human-annotated similar case."""

    report_id: str
    similarity_reason: str | None = None
    contributing_factors: list[str | ContributingFactor] | None = None


class InputMetadata(BaseModel):
    """Metadata attached to a golden record query."""

    aircraft_category: str | None = None
    phase: str | None = None
    weather: str | None = None
    aircraft_make_model: str | None = None
    event_date: str | None = None
    has_safety_rec_flag: bool | None = None


class GoldenInput(BaseModel):
    """Input payload for a golden record."""

    narrative: str
    has_interpretation_leakage: bool = False
    metadata: InputMetadata = Field(default_factory=InputMetadata)


class GoldenReference(BaseModel):
    """Reference payload for a golden record."""

    similar_cases: list[SimilarCase] = Field(default_factory=list)
    refusal: bool = False


class GoldenRecord(BaseModel):
    """Golden set record."""

    model_config = ConfigDict(extra="allow")

    id: str
    golden_set_version: str | None = None
    annotated_by: str | None = None
    input: GoldenInput
    reference: GoldenReference


class Prediction(BaseModel):
    """Model prediction for one query record."""
    model_config = ConfigDict(extra="allow")

    id: str
    retrieved: list[str]
    scores: list[float]

    @field_validator("scores")
    @classmethod
    def validate_lengths_match(cls, scores: list[float], info: ValidationInfo) -> list[float]:
        """Ensure retrieved and score arrays are aligned."""
        retrieved = info.data.get("retrieved", [])
        if len(scores) != len(retrieved):
            raise ValueError(
                f"scores length {len(scores)} does not match retrieved length {len(retrieved)}"
            )
        return scores


class MetricsSummary(BaseModel):
    """Serializable metrics payload."""

    model_config = ConfigDict(extra="allow")

    metrics: dict[str, Any]
    sanity: dict[str, Any]
    notes: list[str] = Field(default_factory=list)

