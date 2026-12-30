"""Exercise the public API of the installed wheel."""

import gc
import unittest
import weakref

import numpy as np

from raconn import (
    ClusterEdgeCounts,
    GraphEdgeComparison,
    RaCoNN,
    cluster,
    compare_graph_edges,
    rank_difference_statistics,
)


class ClusteringTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0.0], [1.0], [3.0], [7.0], [12.0]])

    def test_reconstructing_an_automatic_estimator_preserves_the_degree_target(self):
        model = RaCoNN.automatic([1, 2, 3], [0, 1, 2], target_degree=1.5, random_seed=7)
        model.fit(self.x, y=[0, 1, 2, 3, 4])
        np.testing.assert_array_equal(model.labels_, [0, 0, 0, 1, 1])

        restored = RaCoNN(**model.get_params()).set_params(min_pts=3)
        np.testing.assert_array_equal(restored.fit_predict(self.x), [0, 0, 0, -1, -1])

    def test_graph_type_controls_which_edges_reach_the_last_pair(self):
        # 7 and 12 rank each other differently. Both list 3, which lists neither.
        for graph, expected in (
            ("ranked", [0, 0, 0, -1, -1]),
            ("reciprocal_knn", [0, 0, 0, 1, 1]),
            ("knn", [0, 0, 0, 0, 0]),
        ):
            with self.subTest(graph=graph):
                labels = cluster(self.x, (2, 0), graph_type=graph, random_seed=7)
                np.testing.assert_array_equal(labels, expected)

    def test_rank_taper_weakens_the_bridge_between_groups(self):
        unit = cluster(self.x, (3, 1), weighting="unit", random_seed=7)
        tapered = cluster(self.x, (3, 1), weighting="rank_taper", random_seed=7)
        np.testing.assert_array_equal(unit, [0, 0, 0, 0, 0])
        np.testing.assert_array_equal(tapered, [0, 0, 0, 1, 1])

    def test_converting_non_native_inputs_preserves_row_order(self):
        x = self.x[[0, 3, 1, 4, 2]]
        unaligned = np.ndarray(x.shape, np.float64, buffer=bytearray(x.nbytes + 1), offset=1)
        unaligned[:] = x
        strided = np.column_stack((x, np.zeros_like(x)))[:, ::2]
        for values in (strided, x.astype(np.float32), x.astype(">f8"), unaligned):
            with self.subTest(dtype=values.dtype, strides=values.strides, aligned=values.flags.aligned):
                np.testing.assert_array_equal(cluster(values, 2, random_seed=7), [0, 1, 0, 1, 0])

    def test_refitting_releases_input_and_leaves_prior_labels_usable(self):
        model = RaCoNN(2, random_seed=7)
        x = np.tile(self.x, (1, 4)).copy()
        x.flags.writeable = False
        ref = weakref.ref(x)
        first = model.fit_predict(x)
        del x
        gc.collect()
        self.assertIsNone(ref())

        model.fit(self.x[:3])
        np.testing.assert_array_equal(first, [0, 0, 0, 1, 1])
        first[:] = 99
        np.testing.assert_array_equal(model.labels_, [0, 0, 0])

    def test_vector_is_one_sample_and_empty_matrix_has_no_samples(self):
        model = RaCoNN(100)
        np.testing.assert_array_equal(model.fit_predict([1, 2]), [-1])
        self.assertEqual(model.n_features_in_, 2)
        self.assertEqual(model.fit_predict(np.empty((0, 0))).shape, (0,))


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.x = [[0], [1], [3], [7], [16]]
        self.y = ["z", "a", "z", "a", "b"]

    def test_graph_filters_remove_different_intra_and_inter_cluster_edges(self):
        counts = compare_graph_edges(self.x, 3, self.y, threshold=0)
        self.assertEqual(counts, GraphEdgeComparison(
            ClusterEdgeCounts(2, 7), ClusterEdgeCounts(2, 4), ClusterEdgeCounts(1, 2)))

    def test_totals_follow_sorted_labels_including_clusters_without_edges(self):
        stats = rank_difference_statistics(self.x, 3, self.y)
        np.testing.assert_array_equal(stats.intra_cluster_histogram, [1, 1, 0])
        np.testing.assert_array_equal(stats.inter_cluster_histogram, [2, 1, 1])
        np.testing.assert_array_equal(stats.cluster_labels, ["a", "b", "z"])
        np.testing.assert_array_equal(stats.cluster_edge_counts, [1, 0, 1])
        np.testing.assert_array_equal(stats.cluster_rank_difference_sums, [1, 0, 0])
        np.testing.assert_array_equal(stats.cluster_mean_rank_differences, [1, np.nan, 0])
        for result in (stats.histogram, stats.intra_cluster_histogram, stats.inter_cluster_histogram,
                       stats.cluster_edge_counts, stats.cluster_rank_difference_sums):
            self.assertEqual(result.dtype, np.int64)
            self.assertTrue(result.flags.owndata)

    def test_omitted_labels_and_empty_labels_are_distinct(self):
        unlabeled = rank_difference_statistics(self.x, 3, threshold=1)
        np.testing.assert_array_equal(unlabeled.histogram, [3, 2, 0])
        self.assertIsNone(unlabeled.cluster_labels)
        self.assertIsNone(unlabeled.cluster_edge_counts)
        self.assertIsNone(unlabeled.intra_cluster_histogram)

        empty = rank_difference_statistics(np.empty((0, 2)), 3, labels=[])
        self.assertEqual(empty.histogram.shape, (0,))
        self.assertEqual(empty.cluster_edge_counts.shape, (0,))

    def test_strided_matrices_keep_their_rows_in_both_searches(self):
        for dimensions in (2, 5):
            x = np.zeros((len(self.x), dimensions * 2))
            x[:, 0] = np.ravel(self.x)
            points = x[:, ::2]
            points.flags.writeable = False
            stats = rank_difference_statistics(points, 3, self.y)
            np.testing.assert_array_equal(stats.histogram, [3, 2, 1])
            np.testing.assert_array_equal(stats.cluster_rank_difference_sums, [1, 0, 0])
