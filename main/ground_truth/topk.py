from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
from typing import Iterable

import numpy as np

from main.similarity import MetricConfig, create_metric


METRIC_NAMES = ("lsed", "dtw", "edr", "lcss", "dfd")


@dataclass(frozen=True)
class RankedTrajectory:
    rank: int
    trip_id: int
    score: float


@dataclass
class MetricResult:
    metric: str
    top_k: list[RankedTrajectory]
    elapsed_seconds: float
    candidates_evaluated: int


def compute_topk(
    query: np.ndarray,
    candidates: Iterable[tuple[int, np.ndarray]],
    k: int = 10,
    config: MetricConfig | None = None,
) -> dict[str, MetricResult]:
    if k <= 0:
        raise ValueError("k must be positive")

    if config is None:
        config = MetricConfig()

    metrics = {
        name: create_metric(name, config)
        for name in METRIC_NAMES
    }

    scores = {name: [] for name in METRIC_NAMES}
    timings = {name: 0.0 for name in METRIC_NAMES}

    count = 0
    seen_ids = set()

    for trip_id, trajectory in candidates:
        trip_id = int(trip_id)

        if trip_id in seen_ids:
            raise ValueError(f"Duplicate trip_id: {trip_id}")

        seen_ids.add(trip_id)
        count += 1

        for name, metric in metrics.items():
            start = perf_counter()

            score = float(metric.compute(query, trajectory))

            timings[name] += perf_counter() - start

            if not np.isfinite(score):
                raise ValueError(
                    f"Invalid {name} score for trip {trip_id}"
                )

            scores[name].append((trip_id, score))

    results = {}

    for name, metric in metrics.items():
        # rank_key handles ascending distances and descending LCSS.
        ordered = sorted(
            scores[name],
            key=lambda item: (
                metric.rank_key(item[1]),
                item[0],
            ),
        )

        top_k = [
            RankedTrajectory(
                rank=i,
                trip_id=trip_id,
                score=score,
            )
            for i, (trip_id, score)
            in enumerate(ordered[:k], start=1)
        ]

        results[name] = MetricResult(
            metric=name,
            top_k=top_k,
            elapsed_seconds=timings[name],
            candidates_evaluated=count,
        )

    return results