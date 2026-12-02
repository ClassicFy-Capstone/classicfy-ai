"""Check the AI HTTP boundary against an explicitly selected backend checkout.

No DB access or network requests. The backend source must be trusted local code.
Run with the serving test requirements and PYTHONPATH=src from classicfy-ai.
"""

import argparse
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import sys
from uuid import UUID

from fastapi.testclient import TestClient

from user_embeddings.api import app
from user_embeddings.schemas import ERA_ORDER


def unit(index: int) -> list[float]:
    return [float(i == index) for i in range(64)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-src", type=Path, required=True,
                        help="Directory containing classicfy_backend from the target checkout")
    args = parser.parse_args()
    sys.path.insert(0, str(args.backend_src.resolve()))
    from classicfy_backend.schemas.ai import LikeInput, Snapshot, build_request, validate_response

    checked = 0
    with TestClient(app) as client:
        for ab_flags in product((False, True), repeat=3):
            for work_counts in product(range(3), repeat=3):
                ab_profiles = {era: unit(index) for index, (era, present)
                               in enumerate(zip(ERA_ORDER, ab_flags)) if present}
                likes = []
                for index, (era, count) in enumerate(zip(ERA_ORDER, work_counts)):
                    for work in range(count):
                        # Two distinct performances per work test likeCount != workCount.
                        for performance in range(2):
                            likes.append(LikeInput(
                                performance_id=f"p-{index}-{work}-{performance}",
                                composition_id=f"c-{index}-{work}", era_group=era,
                                embedding=unit(8 + index * 4 + work * 2 + performance),
                                created_at=datetime(2026, 11, 27, work, performance, tzinfo=timezone.utc),
                            ))
                snapshot = Snapshot(UUID("550e8400-e29b-41d4-a716-446655440000"), checked,
                                    ab_profiles, likes)
                response = client.post("/user-embeddings/calculate", json=build_request(snapshot))
                if response.status_code != 200:
                    raise AssertionError(f"case {checked}: HTTP {response.status_code}")
                results = validate_response(snapshot, response.json())
                if len(results) != len(snapshot.target_eras):
                    raise AssertionError(f"case {checked}: wrong era count")
                checked += 1
    print(f"Backend build_request -> AI HTTP -> backend validate_response: {checked} cases passed")


if __name__ == "__main__":
    main()
