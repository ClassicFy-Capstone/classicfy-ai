"""Small orthogonal vectors with analytically checkable expected results."""

USER = "550e8400-e29b-41d4-a716-446655440000"


def unit(index=0, scale=1.0):
    return [scale if i == index else 0.0 for i in range(64)]


def profile(era="baroque", vector=None):
    return {"eraGroup": era, "embedding": unit() if vector is None else vector}


def like(performance="p1", work="w1", era="baroque", vector=None,
         time="2026-11-27T00:00:00Z"):
    return {"performanceID": performance, "compositionID": work, "eraGroup": era,
            "performanceEmbedding": unit(1) if vector is None else vector, "createdAt": time}


def payload(ab=None, likes=None, version=7):
    return {"userID": USER, "requestVersion": version,
            "abProfiles": [] if ab is None else ab, "likes": [] if likes is None else likes}
