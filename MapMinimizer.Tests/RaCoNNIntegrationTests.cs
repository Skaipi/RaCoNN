using MapMinimizer;
using RaCoNN;

namespace MapMinimizer.Tests;

[TestClass]
public class RaCoNNIntegrationTests
{
    [TestMethod]
    public void CoincidentPointsRemainDistinctNeighborsWhenKExceedsTheDataSize()
    {
        double[][] data = [[0], [0], [0]];
        var graph = CreateFixed(int.MaxValue).BuildGraph(data).Graph;
        var pairs = graph.Edges.ToArray().Select(edge =>
            (Math.Min(edge.Source, edge.Target), Math.Max(edge.Source, edge.Target)));

        CollectionAssert.AreEquivalent(new[] { (0, 1), (0, 2), (1, 2) }, pairs.ToArray());
    }

    [DataTestMethod]
    [DataRow(0.5, 2, 0)]
    [DataRow(1.2, 3, 0)]
    [DataRow(1.3, 4, 0)]
    [DataRow(1.7, 3, 1)]
    [DataRow(10.0, 4, 3)]
    public void AutomaticSelectionPrefersLowerToleranceThenSmallerNeighborhoods(double targetDegree, int k, int t)
    {
        double[][] data = [[0.0], [1.0], [3.0], [7.0], [16.0]];
        var automatic = new Clusterer(new RaCoNNParameters
        {
            Neighbors = NeighborParameters.Automatic([4, 2, 3, 2], [5, 1, 3, 0, 3], targetDegree),
            Weighting = EdgeWeighting.RankTaper,
        });
        var (graph, selected) = automatic.BuildGraph(data);
        var expected = CreateFixed(k, t, EdgeWeighting.RankTaper).BuildGraph(data).Graph;

        Assert.AreEqual((k, t), selected);
        CollectionAssert.AreEquivalent(expected.Edges.ToArray(), graph.Edges.ToArray());
    }

    [TestMethod]
    public void AutomaticSelectionSkipsTheSearchBelowTwoPoints()
    {
        var clusterer = new Clusterer(new RaCoNNParameters
        {
            Neighbors = NeighborParameters.Automatic([2], [0]),
            MinPoints = 1,
        });
        var empty = clusterer.Cluster([]);
        var singleton = clusterer.Cluster([[1.0]]);
        Assert.AreEqual((0, 0), empty.Parameters);
        Assert.AreEqual((0, 0), singleton.Parameters);
        CollectionAssert.AreEqual(Array.Empty<int>(), empty.Labels);
        CollectionAssert.AreEqual(new[] { 0 }, singleton.Labels);

        Assert.ThrowsException<ArgumentOutOfRangeException>(() => clusterer.Cluster([[0.0], [1.0]]));
    }

    [TestMethod]
    public void RankTaperMatchesEdgeSurvivalAcrossStricterGraphs()
    {
        double[][] data = [[0.0], [0.7], [2.1], [5.3], [9.7]];
        const int k = 3, t = 2;
        var unit = CreateFixed(k, t).BuildGraph(data).Graph.Edges.ToArray();
        var tapered = CreateFixed(k, t, weighting: EdgeWeighting.RankTaper).BuildGraph(data).Graph.Edges.ToArray();
        var occurrences = new Dictionary<(int, int), int>();

        for (int size = 1; size <= k; size++)
            for (int tolerance = 0; tolerance <= t; tolerance++)
                foreach (var edge in CreateFixed(size, tolerance).BuildGraph(data).Graph.Edges)
                {
                    var key = (edge.Source, edge.Target);
                    occurrences[key] = occurrences.GetValueOrDefault(key) + 1;
                }

        CollectionAssert.AreEquivalent(
            unit.Select(edge => (edge.Source, edge.Target)).ToArray(),
            tapered.Select(edge => (edge.Source, edge.Target)).ToArray());
        Assert.IsTrue(unit.All(edge => edge.Weight == 1.0));
        foreach (var edge in tapered)
        {
            double expected = occurrences[(edge.Source, edge.Target)] / (double)(k * (t + 1));
            Assert.AreEqual(expected, edge.Weight, 1e-12);
        }
    }

    [TestMethod]
    public void RankDifferenceStatisticsCountReciprocalPairsAndSplitByReferenceLabel()
    {
        double[][] data = [[0.0], [1.0], [3.0], [7.0], [16.0]];

        var stats = Clusterer.GetRankDifferenceStatistics(data, k: 3, labels: [-7, 42, -7, 42, 99]);

        // The last point has only one-way neighbors and contributes no edges.
        CollectionAssert.AreEqual(new long[] { 3, 2, 1 }, stats.Histogram);
        CollectionAssert.AreEqual(new long[] { 1, 1, 0 }, stats.IntraClusterHistogram);
        CollectionAssert.AreEqual(new long[] { 2, 1, 1 }, stats.InterClusterHistogram);
        Assert.IsNotNull(stats.PerCluster);
        Assert.AreEqual(new ClusterRankDifferenceStatistics(1, 0), stats.PerCluster[-7]);
        Assert.AreEqual(new ClusterRankDifferenceStatistics(1, 1), stats.PerCluster[42]);
        Assert.AreEqual(0L, stats.PerCluster[99].EdgeCount);
        Assert.IsNull(stats.PerCluster[99].MeanRankDifference);
    }

    [TestMethod]
    public void RankDifferenceStatisticsApplyTheClusteringThresholdInclusively()
    {
        double[][] data = [[0.0], [1.0], [3.0], [7.0], [16.0]];
        var stats = Clusterer.GetRankDifferenceStatistics(data, k: 3, labels: [0, 0, 0, 0, 0], threshold: 1);
        var graph = CreateFixed(k: 3, t: 1).BuildGraph(data).Graph;

        CollectionAssert.AreEqual(new long[] { 3, 2, 0 }, stats.Histogram);
        Assert.AreEqual((long)graph.Edges.Length, stats.Histogram.Sum());
        Assert.IsNotNull(stats.PerCluster);
        Assert.AreEqual(new ClusterRankDifferenceStatistics(5, 2), stats.PerCluster[0]);
        Assert.AreEqual(0.4, stats.PerCluster[0].MeanRankDifference);
    }

    private static Clusterer CreateFixed(int k, int t = 2, EdgeWeighting weighting = EdgeWeighting.Unit) =>
        new(new RaCoNNParameters
        {
            Neighbors = NeighborParameters.Fixed((k, t)),
            Weighting = weighting,
        });
}
