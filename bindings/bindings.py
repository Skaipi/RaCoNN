"""
ctypes bindings for a C# RKNNC implementation
"""

import ctypes as ct
import operator
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import numpy.typing as npt


def _get_runtime_id():
    sysname = platform.system()
    arch = platform.machine().lower()
    if sysname == "Windows":
        return "win-arm64" if "arm" in arch else "win-x64"
    if sysname == "Linux":
        return "linux-arm64" if arch in ("aarch64", "arm64") else "linux-x64"
    if sysname == "Darwin":
        return "osx-arm64" if arch in ("arm64", "aarch64") else "osx-x64"
    raise RuntimeError(f"Unsupported platform: {sysname} {arch}")


def _get_lib_filename():
    if sys.platform.startswith("win"):
        return "NativeRKNNC.dll"
    if sys.platform == "darwin":
        return "NativeRKNNC.dylib"
    return "NativeRKNNC.so"


def _load_lib():
    rid = _get_runtime_id()
    _base_path = Path(__file__).resolve().parent
    _lib_path = _base_path / "artifacts" / "native" / rid / _get_lib_filename()
    if not _lib_path.exists():
        raise FileNotFoundError(f"Native library missing {_lib_path}")
    return ct.CDLL(str(_lib_path))


def _as_2d_d64(x: npt.ArrayLike, dim_expected=None):
    a = np.asarray(x, dtype=np.double)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if a.ndim != 2:
        raise ValueError("expected a 2D array of shape (n, dim) or a 1D vector")
    if dim_expected is not None and a.shape[1] != dim_expected:
        raise ValueError(f"expected dim={dim_expected}, got {a.shape[1]}")
    return a if a.flags["C_CONTIGUOUS"] else np.ascontiguousarray(a)


# Application Binary Interface
lib = _load_lib()
lib.cluster.restype = ct.c_int
lib.cluster.argtypes = [
    ct.POINTER(ct.c_double),  # data
    ct.POINTER(ct.c_int),  # cluster assignment vector
    ct.c_int,  # n
    ct.c_int,  # dim
    ct.c_int,  # k
    ct.c_int,  # t
    ct.c_int,  # min_pts
]

# Older native libraries remain usable for the ranked graph.
_cluster_weighted = getattr(lib, "cluster_weighted", None)
if _cluster_weighted is not None:
    _cluster_weighted.restype = ct.c_int
    _cluster_weighted.argtypes = lib.cluster.argtypes + [ct.c_int]

_cluster_with_graph = getattr(lib, "cluster_with_graph", None)
if _cluster_with_graph is not None:
    _cluster_with_graph.restype = ct.c_int
    _cluster_with_graph.argtypes = lib.cluster.argtypes + [ct.c_int, ct.c_int]

_cluster_seeded = getattr(lib, "cluster_seeded", None)
if _cluster_seeded is not None:
    _cluster_seeded.restype = ct.c_int
    _cluster_seeded.argtypes = lib.cluster.argtypes + [ct.c_int, ct.c_int, ct.c_int]

_rank_difference_statistics = getattr(lib, "rank_difference_statistics", None)
if _rank_difference_statistics is not None:
    _rank_difference_statistics.restype = ct.c_int
    _rank_difference_statistics.argtypes = [
        ct.POINTER(ct.c_double),  # data
        ct.POINTER(ct.c_int),  # optional dense label IDs
        ct.POINTER(ct.c_int64),  # histograms
        ct.POINTER(ct.c_int64),  # per-label counts and sums
        ct.c_int,  # n
        ct.c_int,  # dim
        ct.c_int,  # k
        ct.c_int,  # threshold (-1 means no cutoff)
        ct.c_int,  # number of distinct labels
    ]


_GRAPH_TYPES = {"ranked": 0, "knn": 1, "reciprocal_knn": 2}


def _cluster_array(
    x: np.ndarray,
    k: int,
    threshold: int,
    min_pts: int,
    weighting: str,
    graph_type: str,
    random_seed: Optional[int],
):
    n = int(x.shape[0])
    dim = int(x.shape[1])
    if k <= 0:
        raise ValueError("k must be positive")
    if threshold < 0:
        raise ValueError("threshold must be non-negative")
    if min_pts <= 0:
        raise ValueError("min_pts must be positive")
    if weighting not in ("unit", "rank_taper"):
        raise ValueError("weighting must be 'unit' or 'rank_taper'")
    if not isinstance(graph_type, str) or graph_type not in _GRAPH_TYPES:
        raise ValueError("graph_type must be 'ranked', 'knn', or 'reciprocal_knn'")
    if random_seed is not None:
        try:
            random_seed = operator.index(random_seed)
        except TypeError:
            raise TypeError("random_seed must be an integer or None") from None
        if not -(2**31) <= random_seed < 2**31:
            raise ValueError("random_seed must fit in a signed 32-bit integer")

    result = np.empty(n, dtype=np.int32)
    arguments = (
        x.ctypes.data_as(ct.POINTER(ct.c_double)),
        result.ctypes.data_as(ct.POINTER(ct.c_int)),
        n,
        dim,
        k,
        threshold,
        min_pts,
    )
    weighting_id = int(weighting == "rank_taper")
    graph_type_id = _GRAPH_TYPES[graph_type]
    if random_seed is not None:
        status = _cluster_seeded(*arguments, weighting_id, graph_type_id, random_seed)
    elif _cluster_with_graph is not None:
        status = _cluster_with_graph(*arguments, weighting_id, graph_type_id)
    elif graph_type != "ranked":
        raise RuntimeError(
            "The native library does not support graph selection; rebuild or upgrade rknnc"
        )
    elif weighting == "unit":
        status = lib.cluster(*arguments)
    elif _cluster_weighted is not None:
        status = _cluster_weighted(*arguments, 1)
    else:
        raise RuntimeError(
            "The native library does not support rank_taper; rebuild or upgrade rknnc"
        )
    if status < 0:
        raise RuntimeError("Native cluster failed")
    return result


def cluster(
    data: npt.ArrayLike,
    k: int,
    threshold: int = 2,
    min_pts: int = 2,
    weighting: str = "unit",
    *,
    graph_type: str = "ranked",
    random_seed: Optional[int] = None,
):
    """Cluster data using hierarchical map-equation optimization on an undirected graph.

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
    x = _as_2d_d64(data)
    return _cluster_array(x, k, threshold, min_pts, weighting, graph_type, random_seed)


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
    all fields except ``histogram`` are None.
    """
    x = _as_2d_d64(data)
    n, dim = x.shape
    k = operator.index(k)
    if k <= 0:
        raise ValueError("k must be positive")
    bins = min(k, max(0, n - 1))
    t = -1
    if threshold is not None:
        t = operator.index(threshold)
        if t < 0:
            raise ValueError("threshold must be non-negative")
        t = min(t, max(0, bins - 1))
    if max(n, dim, x.size) > np.iinfo(np.int32).max:
        raise ValueError("data is too large for the native library")

    cluster_labels = label_ids = cluster_totals = None
    if labels is not None:
        y = np.asarray(labels)
        if y.shape != (n,):
            raise ValueError("provide one label per data row")
        cluster_labels, inverse = np.unique(y, return_inverse=True)
        label_ids = np.ascontiguousarray(inverse, dtype=np.int32)
        cluster_totals = np.empty((len(cluster_labels), 2), dtype=np.int64)

    if _rank_difference_statistics is None:
        raise RuntimeError(
            "The native library does not support rank statistics; rebuild or upgrade rknnc"
        )

    histograms = np.empty((1 if labels is None else 3, bins), dtype=np.int64)
    status = _rank_difference_statistics(
        x.ctypes.data_as(ct.POINTER(ct.c_double)),
        (
            label_ids.ctypes.data_as(ct.POINTER(ct.c_int))
            if label_ids is not None
            else None
        ),
        histograms.ctypes.data_as(ct.POINTER(ct.c_int64)),
        (
            cluster_totals.ctypes.data_as(ct.POINTER(ct.c_int64))
            if cluster_totals is not None
            else None
        ),
        n,
        dim,
        max(1, bins),
        t,
        0 if cluster_labels is None else len(cluster_labels),
    )
    if status < 0:
        raise RuntimeError("Native rank difference statistics failed")
    if cluster_totals is None:
        return RankDifferenceStatistics(histograms[0], None, None, None, None, None)
    return RankDifferenceStatistics(
        histograms[0],
        histograms[1],
        histograms[2],
        cluster_labels,
        cluster_totals[:, 0],
        cluster_totals[:, 1],
    )


class RKNNC:
    """Scikit-learn-style estimator with the same options as :func:`cluster`."""

    def __init__(
        self,
        k: int,
        threshold: int = 2,
        min_pts: int = 2,
        weighting: str = "unit",
        *,
        graph_type: str = "ranked",
        random_seed: Optional[int] = None,
    ):
        self.k = k
        self.threshold = threshold
        self.min_pts = min_pts
        self.weighting = weighting
        self.graph_type = graph_type
        self.random_seed = random_seed

    def fit(self, X: npt.ArrayLike, y=None):
        """Cluster ``X`` and store the resulting labels on ``labels_``."""
        x = _as_2d_d64(X)
        self.labels_ = _cluster_array(
            x,
            self.k,
            self.threshold,
            self.min_pts,
            self.weighting,
            self.graph_type,
            self.random_seed,
        )
        self.n_features_in_ = int(x.shape[1])
        return self

    def fit_predict(self, X: npt.ArrayLike, y=None):
        """Cluster ``X`` and return the assigned labels."""
        return self.fit(X, y).labels_

    def get_params(self, deep: bool = True):
        """Return estimator parameters for compatibility with sklearn utilities."""
        return {
            "k": self.k,
            "threshold": self.threshold,
            "min_pts": self.min_pts,
            "weighting": self.weighting,
            "graph_type": self.graph_type,
            "random_seed": self.random_seed,
        }

    def set_params(self, **params):
        """Set estimator parameters for compatibility with sklearn utilities."""
        valid_params = self.get_params(deep=False)
        for name, value in params.items():
            if name not in valid_params:
                raise ValueError(
                    f"Invalid parameter {name!r} for estimator {type(self).__name__}."
                )
            setattr(self, name, value)
        return self
