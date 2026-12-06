from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
import math
import numpy as np
from numpy.typing import ArrayLike, NDArray
from numba import njit


Points = NDArray[np.float64]


def validate_points(value: ArrayLike) -> Points:
    """Return a contiguous finite (N,2) float64 array"""
    a = np.asarray(value, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) == 0:
        raise ValueError('trajectory must be a nonempty (N, 2) array')
    if not np.isfinite(a).all():
        raise ValueError('trajectory coordinates must be finite')
    return np.ascontiguousarray(a)


@njit(cache=True)
def _point_distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


@njit(cache=True)
def _dtw(a, b):
    n, m = len(a), len(b)
    prev = np.full(m + 1, np.inf)
    curr = np.full(m + 1, np.inf)
    prev[0] = 0.0
    for i in range(1, n + 1):
        curr[0] = np.inf
        for j in range(1, m + 1):
            curr[j] = _point_distance(a[i-1], b[j-1]) + min(prev[j], curr[j-1], prev[j-1])
        prev, curr = curr, prev
    return prev[m]


@njit(cache=True)
def _dfd(a, b):
    n, m = len(a), len(b)
    prev = np.full(m, np.inf)
    curr = np.full(m, np.inf)
    for i in range(n):
        for j in range(m):
            d = _point_distance(a[i], b[j])
            if i == 0 and j == 0:
                curr[j] = d
            elif i == 0:
                curr[j] = max(d, curr[j-1])
            elif j == 0:
                curr[j] = max(d, prev[j])
            else:
                curr[j] = max(d, min(prev[j], curr[j-1], prev[j-1]))
        prev, curr = curr, prev
    return prev[m-1]


@njit(cache=True)
def _lcss(a, b, epsilon):
    n, m = len(a), len(b)
    prev = np.zeros(m + 1, dtype=np.int64)
    curr = np.zeros(m + 1, dtype=np.int64)
    for i in range(1, n+1):
        curr[0] = 0
        for j in range(1, m+1):
            if _point_distance(a[i-1], b[j-1]) <= epsilon:
                curr[j] = prev[j-1] + 1
            else:
                curr[j] = max(prev[j], curr[j-1])
        prev, curr = curr, prev
    return prev[m] / min(n, m)


@njit(cache=True)
def _edr(a, b, epsilon):
    n, m = len(a), len(b)
    prev = np.arange(m + 1, dtype=np.int64)
    curr = np.zeros(m + 1, dtype=np.int64)
    for i in range(1, n+1):
        curr[0] = i
        for j in range(1, m+1):
            sub = 0 if _point_distance(a[i-1], b[j-1]) <= epsilon else 1
            curr[j] = min(prev[j]+1, curr[j-1]+1, prev[j-1]+sub)
        prev, curr = curr, prev
    return float(prev[m]) / max(n, m)


def resample_arc_length(points: Points, count: int) -> Points:
    """Linear interpolation at equally spaced cumulative path lengths."""
    if not isinstance(count, int) or count < 2:
        raise ValueError('resample_points must be an integer >= 2')
    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(segment_lengths)]
    if cum[-1] == 0:
        return np.repeat(points[:1], count, axis=0)

    keep = np.r_[True, np.diff(cum) > 0]
    xs = cum[keep]
    pts = points[keep]
    target = np.linspace(0.0, xs[-1], count)
    return np.column_stack((np.interp(target, xs, pts[:,0]), np.interp(target, xs, pts[:,1])))


class MetricName(str, Enum):
    LSED = 'lsed'
    DTW = 'dtw'
    EDR = 'edr'
    LCSS = 'lcss'
    DFD = 'dfd'


@dataclass(frozen=True)
class MetricConfig:
    epsilon_m: float = 100.0
    resample_points: int = 64

    def __post_init__(self):
        if not math.isfinite(self.epsilon_m) or self.epsilon_m < 0:
            raise ValueError('epsilon_m must be finite and >= 0')
        if not isinstance(self.resample_points, int) or self.resample_points < 2:
            raise ValueError('resample_points must be an integer >= 2')


class TrajectoryMetric(ABC):
    """A metric's score and ranking direction. Inputs must be projected meters."""
    name: MetricName
    higher_is_better: bool = False

    def __init__(self, config: MetricConfig | None = None):
        self.config = config or MetricConfig()

    def compute(self, a: ArrayLike, b: ArrayLike) -> float:
        return float(self._compute(validate_points(a), validate_points(b)))

    @abstractmethod
    def _compute(self, a: Points, b: Points) -> float: ...

    def rank_key(self, score: float) -> float:
        return -score if self.higher_is_better else score


class LSED(TrajectoryMetric):
    """Mean lock-step Euclidean distance after arc-length resampling (meters)."""
    name = MetricName.LSED

    def _compute(self, a, b):
        x = resample_arc_length(a, self.config.resample_points)
        y = resample_arc_length(b, self.config.resample_points)
        return float(np.mean(np.linalg.norm(x - y, axis=1)))


class DTW(TrajectoryMetric):
    """Unconstrained DTW with summed Euclidean point costs (meter-sum)."""
    name = MetricName.DTW

    def _compute(self, a, b): return _dtw(a, b)


class EDR(TrajectoryMetric):
    """Thresholded edit distance normalized by max trajectory length, [0,1]."""
    name = MetricName.EDR

    def _compute(self, a, b): return _edr(a, b, self.config.epsilon_m)


class LCSS(TrajectoryMetric):
    """Longest common subsequence normalized by min length, [0,1]."""
    name = MetricName.LCSS
    higher_is_better = True

    def _compute(self, a, b): return _lcss(a, b, self.config.epsilon_m)


class DFD(TrajectoryMetric):
    """Discrete Fréchet distance for vertex sequences (meters)."""
    name = MetricName.DFD

    def _compute(self, a, b): return _dfd(a, b)


_METRICS = {cls.name.value: cls for cls in (LSED, DTW, EDR, LCSS, DFD)}


def create_metric(name: str | MetricName, config: MetricConfig | None = None) -> TrajectoryMetric:
    key = name.value if isinstance(name, MetricName) else str(name).lower()
    try:
        return _METRICS[key](config)
    except KeyError as exc:
        raise ValueError(f'unknown metric {name!r}; expected one of {tuple(_METRICS)}') from exc
