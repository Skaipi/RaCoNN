"""Clustering and neighbor graph diagnostics."""

import math
import operator
from dataclasses import dataclass
from typing import Iterable, Optional, Union

import numpy as np
import numpy.typing as npt

from ._bindings import RaCoNNExports

_MAX_INT32 = 2**31 - 1
_GRAPH_TYPES = {"ranked": 0, "knn": 1, "reciprocal_knn": 2}
_WEIGHTINGS = {"unit": 0, "rank_taper": 1}


def _as_2d_d64(data: npt.ArrayLike):
    x = np.asarray(data)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if x.ndim != 2:
        raise ValueError("expected a 2D array of shape (n, dim) or a 1D vector")
    n, dim = x.shape
    if n and dim == 0:
        raise ValueError("data rows must contain at least one coordinate")
    if max(n, dim, x.size) > _MAX_INT32:
        raise ValueError("data is too large for the native library")
    return np.require(x, dtype=np.float64, requirements=["C", "A"])


def _integer(value, name):
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None


def _candidates(values, name, minimum, maximum):
    candidates = [_integer(value, name) for value in values] if values is not None else []
    if not candidates or any(not minimum <= value <= maximum for value in candidates):
        raise ValueError(f"{name} must contain integers between {minimum} and {maximum}")
    return candidates


def _dense_labels(labels: npt.ArrayLike, n: int):
    y = np.asarray(labels)
    if y.shape != (n,):
        raise ValueError("provide one label per data row")
    unique, inverse = np.unique(y, return_inverse=True)
    return unique, np.ascontiguousarray(inverse, dtype=np.int32)


def cluster(
    data: npt.ArrayLike,
    k: Union[int, tuple[int, int]],
    threshold: int = 2,
    min_pts: int = 2,
    weighting: str = "unit",
    *,
    graph_type: str = "ranked",
    random_seed: Optional[int] = None,
) -> npt.NDArray[np.int32]:
    """Cluster data using hierarchical map-equation optimization on an undirected graph.

    Pass either an integer ``k`` with a separate ``threshold`` or a ``(k, T)`` tuple.

    ``graph_type="ranked"`` keeps reciprocal neighbors whose rank difference is
    at most ``threshold`` and uses the chosen ``weighting`` (``"unit"`` or
    ``"rank_taper"``). ``"knn"`` keeps pairs selected by either endpoint;
    ``"reciprocal_knn"`` keeps only pairs selected by both endpoints. Both
    baselines use unit weights and no rank threshold.

    Clusters smaller than ``min_pts`` are labeled -1; set it to 1 to keep all
    optimizer assignments.

    Set ``random_seed`` to a signed 32-bit integer to make the optimizer's
    trials reproducible. The default, None, uses a fresh seed on each run.
    """
    return RaCoNN(
        k, threshold, min_pts, weighting, graph_type=graph_type, random_seed=random_seed
    ).fit_predict(data)


@dataclass(frozen=True)
class ClusterEdgeCounts:
    """Unweighted edge counts split by whether the endpoint labels match."""

    intra_cluster: int
    inter_cluster: int

    def _except(self, subset: "ClusterEdgeCounts") -> "ClusterEdgeCounts":
        return ClusterEdgeCounts(
            self.intra_cluster - subset.intra_cluster,
            self.inter_cluster - subset.inter_cluster,
        )


@dataclass(frozen=True)
class GraphEdgeComparison:
    """Edge counts for graphs built from the same neighbor lists and labels."""

    knn: ClusterEdgeCounts
    reciprocal_knn: ClusterEdgeCounts
    ranked: ClusterEdgeCounts

    @property
    def removed_from_knn(self) -> ClusterEdgeCounts:
        """Edges in kNN that are absent from the ranked graph."""
        return self.knn._except(self.ranked)

    @property
    def removed_from_reciprocal_knn(self) -> ClusterEdgeCounts:
        """Edges in mutual kNN that are absent from the ranked graph."""
        return self.reciprocal_knn._except(self.ranked)


def compare_graph_edges(
    data: npt.ArrayLike, k: int, labels: npt.ArrayLike, threshold: int = 2
) -> GraphEdgeComparison:
    """Compare graph edges before clustering using one reference label per row.

    kNN includes any pair selected by either endpoint, mutual kNN requires
    both, and ranked also requires a rank difference <= threshold. Each
    undirected edge is counted once, irrespective of weight. Equal labels
    count as intra-cluster, including when both labels are -1. This diagnostic
    copies the coordinates and label IDs into managed arrays.
    """
    x = _as_2d_d64(data)
    n = x.shape[0]
    k = operator.index(k)
    threshold = operator.index(threshold)
    if k <= 0:
        raise ValueError("k must be positive")
    if threshold < 0:
        raise ValueError("threshold must be non-negative")

    _, label_ids = _dense_labels(labels, n)
    k = min(k, max(1, n - 1))
    counts = RaCoNNExports.compare_graph_edges(x.ravel(), *x.shape, label_ids, k, min(threshold, k - 1)).tolist()
    return GraphEdgeComparison(
        ClusterEdgeCounts(counts[0], counts[1]),
        ClusterEdgeCounts(counts[2], counts[3]),
        ClusterEdgeCounts(counts[4], counts[5]),
    )


@dataclass
class RankDifferenceStatistics:
    """Rank-difference histograms and optional per-label totals as NumPy arrays."""

    histogram: npt.NDArray[np.int64]
    intra_cluster_histogram: Optional[npt.NDArray[np.int64]]
    inter_cluster_histogram: Optional[npt.NDArray[np.int64]]
    cluster_labels: Optional[np.ndarray]
    cluster_edge_counts: Optional[npt.NDArray[np.int64]]
    cluster_rank_difference_sums: Optional[npt.NDArray[np.int64]]

    @property
    def cluster_mean_rank_differences(self) -> Optional[npt.NDArray[np.float64]]:
        """Mean absolute rank difference per label, with NaN for labels without edges."""
        counts = self.cluster_edge_counts
        if counts is None:
            return None
        return np.divide(
            self.cluster_rank_difference_sums,
            counts,
            out=np.full(counts.shape, np.nan),
            where=counts != 0,
        )


def rank_difference_statistics(
    data: npt.ArrayLike,
    k: int,
    labels: Optional[npt.ArrayLike] = None,
    threshold: Optional[int] = None,
) -> RankDifferenceStatistics:
    """Count absolute rank differences without running clustering.

    Bin d counts undirected reciprocal k-nearest-neighbor pairs whose ranks
    differ by d. There are min(k, max(0, n - 1)) bins. By default all such
    pairs are counted; a threshold counts only differences <= threshold.

    Supply one reference label per row to split the histogram into equal-
    and unequal-label pairs. Within-label counts, sums and means follow the
    order of ``cluster_labels`` (the sorted unique labels). Without labels,
    all fields except ``histogram`` are None. This diagnostic copies the inputs
    and returns independent NumPy arrays.
    """
    x = _as_2d_d64(data)
    n = x.shape[0]
    k = operator.index(k)
    if k <= 0:
        raise ValueError("k must be positive")
    k = min(k, max(1, n - 1))
    t = -1
    if threshold is not None:
        t = operator.index(threshold)
        if t < 0:
            raise ValueError("threshold must be non-negative")
        t = min(t, k - 1)

    cluster_labels, label_ids = (None, None) if labels is None else _dense_labels(labels, n)
    stats = RaCoNNExports.rank_differences(x.ravel(), *x.shape, label_ids, k, t)
    arrays = {
        name: None if values is None else np.asarray(values, dtype=np.int64)
        for name, values in stats.items()
    }
    return RankDifferenceStatistics(cluster_labels=cluster_labels, **arrays)


class RaCoNN:
    """Cluster data with a fixed ``(k, T)`` pair or use :meth:`automatic` to select it.

    Call :meth:`fit_predict` for labels or :meth:`fit` to store them in ``labels_``.
    The fixed mode also accepts ``k`` and ``threshold`` as separate arguments.
    """

    def __init__(
        self,
        k: Optional[Union[int, tuple[int, int]]],
        threshold: int = 2,
        min_pts: int = 2,
        weighting: str = "unit",
        *,
        graph_type: str = "ranked",
        random_seed: Optional[int] = None,
        neighborhood_sizes: Optional[Iterable[int]] = None,
        rank_tolerances: Optional[Iterable[int]] = None,
        target_degree: float = 8.0,
    ):
        self.k = k
        self.threshold = threshold
        self.min_pts = min_pts
        self.weighting = weighting
        self.graph_type = graph_type
        self.random_seed = random_seed
        self.neighborhood_sizes = neighborhood_sizes
        self.rank_tolerances = rank_tolerances
        self.target_degree = target_degree

    @classmethod
    def automatic(
        cls,
        neighborhood_sizes: Iterable[int],
        rank_tolerances: Iterable[int],
        *,
        target_degree: float = 8.0,
        min_pts: int = 2,
        weighting: str = "unit",
        random_seed: Optional[int] = None,
    ) -> "RaCoNN":
        """Select ``(k, T)`` at fit time to reach the target mean degree.

        Supply positive neighborhood sizes smaller than the number of rows
        and nonnegative rank tolerances. An unattainable target selects the
        most edges. Ties favor smaller tolerances, then smaller sizes.
        For empty and singleton inputs the graph is edgeless.
        """
        return cls(
            k=None,
            min_pts=min_pts,
            weighting=weighting,
            random_seed=random_seed,
            neighborhood_sizes=tuple(neighborhood_sizes),
            rank_tolerances=tuple(rank_tolerances),
            target_degree=target_degree,
        )

    def fit(self, X: npt.ArrayLike, y=None) -> "RaCoNN":
        """Cluster ``X`` and store the resulting labels on ``labels_``."""
        x = _as_2d_d64(X)
        self.labels_ = self._cluster(x)
        self.n_features_in_ = x.shape[1]
        return self

    def _cluster(self, x):
        min_pts = _integer(self.min_pts, "min_pts")
        if not 1 <= min_pts <= _MAX_INT32:
            raise ValueError("min_pts must be a positive signed 32-bit integer")
        if not isinstance(self.weighting, str) or self.weighting not in _WEIGHTINGS:
            raise ValueError("weighting must be 'unit' or 'rank_taper'")
        if not isinstance(self.graph_type, str) or self.graph_type not in _GRAPH_TYPES:
            raise ValueError("graph_type must be 'ranked', 'knn', or 'reciprocal_knn'")

        weighting = _WEIGHTINGS[self.weighting]
        seed = self.random_seed
        if seed is not None:
            seed = _integer(seed, "random_seed")
            if not -(_MAX_INT32 + 1) <= seed <= _MAX_INT32:
                raise ValueError("random_seed must fit in a signed 32-bit integer")

        if self.k is None:
            return self._cluster_automatic(x, min_pts, weighting, seed)
        if self.neighborhood_sizes is not None or self.rank_tolerances is not None:
            raise ValueError("candidate sets require automatic selection")

        k, threshold = self.k if isinstance(self.k, tuple) else (self.k, self.threshold)
        k = _integer(k, "k")
        threshold = _integer(threshold, "threshold")
        if k <= 0:
            raise ValueError("k must be positive")
        if not 0 <= threshold <= _MAX_INT32:
            raise ValueError("threshold must be a nonnegative signed 32-bit integer")
        k = min(k, max(1, x.shape[0] - 1))
        labels = np.empty(x.shape[0], dtype=np.int32)
        RaCoNNExports.cluster_fixed(
            x, labels, k, threshold, min_pts, weighting, _GRAPH_TYPES[self.graph_type],
            seed is not None, seed or 0,
        )
        return labels

    def _cluster_automatic(self, x, min_pts, weighting, seed):
        if self.graph_type != "ranked":
            raise ValueError("automatic selection requires graph_type='ranked'")
        if not math.isfinite(self.target_degree) or self.target_degree <= 0:
            raise ValueError("target_degree must be positive and finite")

        n = x.shape[0]
        sizes = _candidates(self.neighborhood_sizes, "neighborhood_sizes", 1, n - 1 if n >= 2 else _MAX_INT32)
        tolerances = _candidates(self.rank_tolerances, "rank_tolerances", 0, _MAX_INT32)
        labels = np.empty(n, dtype=np.int32)
        RaCoNNExports.cluster_automatic(
            x, labels, sizes, tolerances, self.target_degree, min_pts, weighting,
            seed is not None, seed or 0,
        )
        return labels

    def fit_predict(self, X: npt.ArrayLike, y=None) -> npt.NDArray[np.int32]:
        """Cluster ``X`` and return the assigned labels."""
        return self.fit(X, y).labels_

    def get_params(self, deep: bool = True):
        """Return the estimator configuration."""
        return {
            "k": self.k,
            "threshold": self.threshold,
            "min_pts": self.min_pts,
            "weighting": self.weighting,
            "graph_type": self.graph_type,
            "random_seed": self.random_seed,
            "neighborhood_sizes": self.neighborhood_sizes,
            "rank_tolerances": self.rank_tolerances,
            "target_degree": self.target_degree,
        }

    def set_params(self, **params):
        """Update the estimator configuration."""
        valid_params = self.get_params(deep=False)
        for name, value in params.items():
            if name not in valid_params:
                raise ValueError(
                    f"Invalid parameter {name!r} for estimator {type(self).__name__}."
                )
            setattr(self, name, value)
        return self
