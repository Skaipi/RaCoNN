"""Check fixed and automatic clustering with the installed wheel."""

import numpy as np

from raconn import RaCoNN


if __name__ == "__main__":
    points = [[0, 0], [0.1, 0], [10, 10], [10.1, 10]]
    labels = RaCoNN((1, 0), min_pts=2, random_seed=7).fit_predict(points)
    assert labels[0] == labels[1] and labels[2] == labels[3] and labels[0] != labels[2]
    assert np.all(labels >= 0)
    automatic = RaCoNN.automatic([1, 2], [0, 1], target_degree=1, min_pts=2, random_seed=7)
    np.testing.assert_array_equal(automatic.fit_predict(points), labels)
    print("RaCoNN smoke test passed")
