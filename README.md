# RaCoNN

Rank-Consistent Nearest Neighbor Clustering (RaCoNN) builds a rank-consistent neighbor graph and minimizes the hierarchical map equation to produce cluster labels.

Automatic selection implements Section 2.6 of the paper. It selects a graph that reaches the target mean degree, or retains the most edges if the target is unreachable. Ties favor the smallest rank tolerance `T`, then the smallest neighborhood size `k`. The default target degree is 8, as used in the paper's benchmarks. Supply nonempty candidate sets with `1 <= k < n` for datasets of at least two points and `T >= 0`. Empty and singleton datasets yield edgeless graphs.

## C#

```csharp
using Clusterer = RaCoNN.RaCoNN;

double[][] data = [[0.0], [1.0], [3.0], [7.0], [16.0]];
var automatic = new Clusterer(data, neighborhoodSizes: [1, 2, 3, 4], rankTolerances: [0, 1, 2],
    targetDegree: 2, minPoints: 2);
var (k, t) = automatic.Parameters;
int[] labels = automatic.Cluster();

var manual = new Clusterer(data, (3, 1), minPoints: 2);
int[] manualLabels = manual.Cluster();
```

## Python

```python
import numpy as np
from raconn import RaCoNN

data = np.random.default_rng(7).normal(size=(1000, 8))
labels = RaCoNN.automatic(
    neighborhood_sizes=range(5, 41),
    rank_tolerances=range(6),
    target_degree=8,
    min_pts=10,
).fit_predict(data)

manual_labels = RaCoNN((20, 2), min_pts=10).fit_predict(data)
```

## MapMinimizer

`MapMinimizer` can also optimize an explicitly supplied undirected weighted graph:

```csharp
using MapMinimizer;

var graph = new UndirectedGraph(4,
[
    new WeightedEdge(0, 1, 2.0),
    new WeightedEdge(1, 2, 0.1),
    new WeightedEdge(2, 3, 2.0),
]);

var optimizer = new MapEquationOptimizer(new MapEquationParameters
{
    Trials = 20,
    RandomSeed = 31337,
});

MapEquationResult result = optimizer.Optimize(graph);
int[] labels = result.GetCoarsestAssignments();
```

## Development

```bash
dotnet test MapMinimizer.Tests/MapMinimizer.Tests.csproj
dotnet build RaCoNN.slnx
```

Use `./build.sh` to publish the native library into the Python package artifact tree before building a wheel.
