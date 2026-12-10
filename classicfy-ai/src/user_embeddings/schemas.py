"""JSON contract shared by the calculator and HTTP adapter.

Input vectors are validated before Pydantic can coerce booleans or strings.
Only the small norm error explicitly allowed by the contract is corrected.
"""

from datetime import datetime, timezone
import math
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

DIMENSION = 64
NORM_TOLERANCE = 0.001
ERA_ORDER = ("baroque", "classical_transition", "romantic_impressionist")
Era = Literal["baroque", "classical_transition", "romantic_impressionist"]


def validate_vector(value: object) -> list[float]:
    if not isinstance(value, list) or len(value) != DIMENSION:
        raise ValueError("embedding must contain exactly 64 numbers")
    numbers = []
    for item in value:
        if type(item) not in (int, float):
            raise ValueError("embedding values must be finite numbers")
        try:
            number = float(item)
        except OverflowError:
            raise ValueError("embedding values must be finite numbers") from None
        if not math.isfinite(number):
            raise ValueError("embedding values must be finite numbers")
        numbers.append(number)
    norm = math.hypot(*numbers)
    if not math.isfinite(norm) or norm == 0 or abs(norm - 1) > NORM_TOLERANCE:
        raise ValueError("embedding must be L2-normalized within 0.001")
    return [number / norm for number in numbers]


def validate_uuid(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("userID must be a UUID string")
    try:
        UUID(value)
    except ValueError:
        raise ValueError("userID must be a UUID string") from None
    return value  # Echo the supplied spelling; never generate a new identity.


def parse_timestamp(value: object) -> datetime:
    if not isinstance(value, str) or "T" not in value:
        raise ValueError("timestamp must be a timezone-aware ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError
        return parsed.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        raise ValueError("timestamp must be a timezone-aware ISO-8601 string") from None


Vector = Annotated[list[float], Field(min_length=64, max_length=64), BeforeValidator(validate_vector)]
UserID = Annotated[str, BeforeValidator(validate_uuid)]
Timestamp = Annotated[datetime, BeforeValidator(parse_timestamp)]
Count = Annotated[int, Field(strict=True, ge=0)]
Identifier = Annotated[str, Field(strict=True, min_length=1)]


class ContractModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class ABProfile(ContractModel):
    era_group: Era = Field(alias="eraGroup")
    embedding: Vector


class Like(ContractModel):
    performance_id: Identifier = Field(alias="performanceID")
    composition_id: Identifier = Field(alias="compositionID")
    era_group: Era = Field(alias="eraGroup")
    performance_embedding: Vector = Field(alias="performanceEmbedding")
    created_at: Timestamp = Field(alias="createdAt")


class CalculationRequest(ContractModel):
    user_id: UserID = Field(alias="userID")
    request_version: Count = Field(alias="requestVersion")
    ab_profiles: list[ABProfile] = Field(alias="abProfiles", max_length=3)
    likes: list[Like]

    @model_validator(mode="after")
    def reject_duplicates(self) -> Self:
        if len({item.era_group for item in self.ab_profiles}) != len(self.ab_profiles):
            raise ValueError("duplicate eraGroup in abProfiles")
        if len({item.performance_id for item in self.likes}) != len(self.likes):
            raise ValueError("duplicate performanceID in likes")
        return self


class EraEmbedding(ContractModel):
    era_group: Era = Field(alias="eraGroup")
    embedding: Vector
    like_count: Count = Field(alias="likeCount")
    work_count: Count = Field(alias="workCount")
    ab_weight: Literal[0.0, 0.3, 1.0] = Field(alias="abWeight")


class CalculationResponse(ContractModel):
    user_id: UserID = Field(alias="userID")
    request_version: Count = Field(alias="requestVersion")
    computed_at: Timestamp = Field(alias="computedAt")
    era_embeddings: list[EraEmbedding] = Field(alias="eraEmbeddings")


class ErrorResponse(BaseModel):
    detail: str
