"""Per-work aggregation, rank decay and fixed A/B blending; no DB or model I/O."""

from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
import math

from .schemas import CalculationRequest, CalculationResponse, DIMENSION, ERA_ORDER, EraEmbedding, Like

MIN_NORM = 1e-12
RANK_DECAY = 0.95


class CalculationError(ValueError):
    """At least one intermediate mean cannot be normalized (HTTP 422)."""


def normalize(vector: Sequence[float]) -> list[float]:
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or norm <= MIN_NORM:
        raise CalculationError("calculated vector cannot be normalized")
    return [value / norm for value in vector]


def mean(vectors: Sequence[Sequence[float]], weights: Sequence[float]) -> list[float]:
    total = math.fsum(weights)
    return [math.fsum(vector[index] * weight for vector, weight in zip(vectors, weights)) / total
            for index in range(DIMENSION)]


def like_preference(likes: Sequence[Like]) -> tuple[list[float], int]:
    works: dict[str, list[Like]] = defaultdict(list)
    for like in likes:
        works[like.composition_id].append(like)
    # Two stable sorts give newest instant first, then compositionID ascending.
    ranked = sorted(works.items())
    ranked.sort(key=lambda item: max(like.created_at for like in item[1]), reverse=True)
    vectors = []
    for _, performances in ranked:
        performances.sort(key=lambda like: like.performance_id)
        vectors.append(normalize(mean([like.performance_embedding for like in performances],
                                      [1.0] * len(performances))))
    weights = [RANK_DECAY ** rank for rank in range(len(vectors))]
    return normalize(mean(vectors, weights)), len(works)


def calculate(request: CalculationRequest) -> CalculationResponse:
    """Calculate the entire snapshot or fail without returning partial results.

Empty snapshots return an empty result. Backend normally skips those requests.
Only computedAt depends on the clock; preference vectors depend on rank, not age.
"""
    ab = {profile.era_group: profile.embedding for profile in request.ab_profiles}
    likes_by_era: dict[str, list[Like]] = defaultdict(list)
    for like in request.likes:
        likes_by_era[like.era_group].append(like)
    results = []
    for era in ERA_ORDER:
        likes = likes_by_era.get(era, [])
        if not likes and era not in ab:
            continue
        if not likes:
            embedding, work_count, ab_weight = ab[era], 0, 1.0
        else:
            preference, work_count = like_preference(likes)
            ab_weight = 0.3 if era in ab and work_count == 1 else 0.0
            embedding = (normalize(mean([ab[era], preference], [ab_weight, 1 - ab_weight]))
                         if ab_weight else preference)
        results.append(EraEmbedding(eraGroup=era, embedding=embedding, likeCount=len(likes),
                                    workCount=work_count, abWeight=ab_weight))
    return CalculationResponse(userID=request.user_id, requestVersion=request.request_version,
                               computedAt=datetime.now(timezone.utc).isoformat(), eraEmbeddings=results)
