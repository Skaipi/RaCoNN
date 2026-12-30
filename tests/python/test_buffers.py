"""Check the contracts at the generated interface, including invalid callers."""

import gc
import unittest
import weakref
from unittest.mock import patch

import numpy as np

from raconn import cluster
from raconn._bindings import RaCoNNExports


class BufferTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0.0], [1.0], [3.0], [7.0], [16.0]])
        self.ids = np.array([0, 1, 0, 1, 2], dtype=np.int32)

    def test_compatible_input_and_result_are_passed_directly(self):
        self.x.flags.writeable = False
        with patch.object(RaCoNNExports, "cluster_fixed", wraps=RaCoNNExports.cluster_fixed) as call:
            labels = cluster(self.x, 3)
            x, output = call.call_args.args[:2]
            self.assertTrue(np.shares_memory(x, self.x))
            self.assertIs(labels, output)

    def test_invalid_or_overlapping_outputs_are_rejected_before_writing(self):
        args = (3, 1, 2, 0, 0, False, 0)
        before = self.x.copy()
        for labels in (np.empty(4, np.int32), np.empty((5, 1), np.int32),
                       self.x.view(np.int32).ravel()[1:6]):
            with self.assertRaises(ValueError):
                RaCoNNExports.cluster_fixed(self.x, labels, *args)
        np.testing.assert_array_equal(self.x, before)
        self.ids.flags.writeable = False
        # NumPy 1.26 reports a read-only buffer as ValueError, newer DLPack as BufferError.
        with self.assertRaises((BufferError, ValueError)):
            RaCoNNExports.cluster_fixed(self.x, self.ids, *args)
        np.testing.assert_array_equal(self.ids, [0, 1, 0, 1, 2])

    def test_failure_releases_inputs_and_destinations(self):
        data = self.x.copy()
        output = np.empty(len(data), dtype=np.int32)
        refs = weakref.ref(data), weakref.ref(output)
        with self.assertRaises(ValueError):
            RaCoNNExports.cluster_fixed(data, output, 3, 1, 0, 0, 0, False, 0)
        del data, output
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))
