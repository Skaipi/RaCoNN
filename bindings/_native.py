"""ctypes declarations and calls for the RaCoNN native library."""

import ctypes as ct
import platform
import sys
from pathlib import Path

import numpy as np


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
        return "NativeRaCoNN.dll"
    if sys.platform == "darwin":
        return "NativeRaCoNN.dylib"
    return "NativeRaCoNN.so"


def _load_lib():
    rid = _get_runtime_id()
    _base_path = Path(__file__).resolve().parent
    _lib_path = _base_path / "artifacts" / "native" / rid / _get_lib_filename()
    if not _lib_path.exists():
        raise FileNotFoundError(f"Native library missing {_lib_path}")
    return ct.CDLL(str(_lib_path))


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

_cluster_auto = getattr(lib, "cluster_auto", None)
if _cluster_auto is not None:
    _cluster_auto.restype = ct.c_int
    _cluster_auto.argtypes = lib.cluster.argtypes[:4] + [
        ct.POINTER(ct.c_int),  # candidate k values
        ct.c_int,  # number of k values
        ct.POINTER(ct.c_int),  # candidate T values
        ct.c_int,  # number of T values
        ct.c_double,  # target mean degree
        ct.c_int,  # min_pts
        ct.c_int,  # weighting
        ct.POINTER(ct.c_int),  # optional optimizer seed
    ]

_compare_graph_edges = getattr(lib, "compare_graph_edges", None)
if _compare_graph_edges is not None:
    _compare_graph_edges.restype = ct.c_int
    _compare_graph_edges.argtypes = [
        ct.POINTER(ct.c_double),  # data
        ct.POINTER(ct.c_int),  # label IDs
        ct.POINTER(ct.c_int64),  # six edge counts
        ct.c_int,  # n
        ct.c_int,  # dim
        ct.c_int,  # k
        ct.c_int,  # threshold
    ]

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


def cluster_fixed(data, pair, min_pts, weighting, graph_type, random_seed):
    arguments, labels = _cluster_buffers(data)
    arguments += (*pair, min_pts)
    graph_arguments = (*arguments, weighting, graph_type)
    if random_seed is not None:
        if _cluster_seeded is None:
            raise RuntimeError("The native library does not support random_seed; rebuild or upgrade raconn")
        status = _cluster_seeded(*graph_arguments, random_seed)
    elif _cluster_with_graph is not None:
        status = _cluster_with_graph(*graph_arguments)
    elif graph_type != 0:
        raise RuntimeError("The native library does not support graph selection; rebuild or upgrade raconn")
    elif weighting == 0:
        status = lib.cluster(*arguments)
    elif _cluster_weighted is not None:
        status = _cluster_weighted(*arguments, weighting)
    else:
        raise RuntimeError("The native library does not support rank_taper; rebuild or upgrade raconn")
    if status < 0:
        raise RuntimeError("Native clustering failed")
    return labels


def cluster_automatic(data, sizes, tolerances, target_degree, min_pts, weighting, random_seed):
    if _cluster_auto is None:
        raise RuntimeError("The native library does not support automatic selection; rebuild or upgrade raconn")

    arguments, labels = _cluster_buffers(data)
    sizes_buffer = (ct.c_int * len(sizes))(*sizes)
    tolerances_buffer = (ct.c_int * len(tolerances))(*tolerances)
    seed = ct.byref(ct.c_int(random_seed)) if random_seed is not None else None
    status = _cluster_auto(
        *arguments, sizes_buffer, len(sizes), tolerances_buffer, len(tolerances),
        target_degree, min_pts, weighting, seed,
    )
    if status < 0:
        raise RuntimeError("Native automatic clustering failed")
    return labels


def graph_edge_counts(data, label_ids, k, threshold):
    if _compare_graph_edges is None:
        raise RuntimeError("The native library does not support graph edge comparison; rebuild or upgrade raconn")
    counts = (ct.c_int64 * 6)()
    status = _compare_graph_edges(
        data.ctypes.data_as(ct.POINTER(ct.c_double)),
        label_ids.ctypes.data_as(ct.POINTER(ct.c_int)),
        counts, *data.shape, k, threshold,
    )
    if status < 0:
        raise RuntimeError("Native graph edge comparison failed")
    return counts


def rank_difference_counts(data, label_ids, cluster_count, bins, threshold):
    if _rank_difference_statistics is None:
        raise RuntimeError("The native library does not support rank statistics; rebuild or upgrade raconn")
    histograms = np.empty((1 if label_ids is None else 3, bins), dtype=np.int64)
    if label_ids is None:
        labels_buffer = totals = totals_buffer = None
    else:
        labels_buffer = label_ids.ctypes.data_as(ct.POINTER(ct.c_int))
        totals = np.empty((cluster_count, 2), dtype=np.int64)
        totals_buffer = totals.ctypes.data_as(ct.POINTER(ct.c_int64))
    status = _rank_difference_statistics(
        data.ctypes.data_as(ct.POINTER(ct.c_double)),
        labels_buffer,
        histograms.ctypes.data_as(ct.POINTER(ct.c_int64)),
        totals_buffer, *data.shape, max(1, bins), threshold, cluster_count,
    )
    if status < 0:
        raise RuntimeError("Native rank difference statistics failed")
    return histograms, totals


def _cluster_buffers(data):
    n, dim = data.shape
    labels = np.empty(n, dtype=np.int32)
    return (
        data.ctypes.data_as(ct.POINTER(ct.c_double)),
        labels.ctypes.data_as(ct.POINTER(ct.c_int)),
        n,
        dim,
    ), labels
