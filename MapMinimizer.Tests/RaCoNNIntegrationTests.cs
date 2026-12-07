using MapMinimizer;
using RaCoNN;
using Clusterer = RaCoNN.RaCoNN;

namespace MapMinimizer.Tests;

[TestClass]
public class RaCoNNIntegrationTests
{
    [TestMethod]
    public void RaCoNNBuildsUndirectedGraphAndReturnsAssignments()
    {
        double[][] data =
        [
            [0.0, 0.0],
            [0.1, 0.0],
            [10.0, 10.0],
            [10.1, 10.0],
        ];

        int[] assignments = CreateFixed(k: 1, minPoints: 1).Cluster(data).Labels;

        Assert.AreEqual(data.Length, assignments.Length);
        Assert.IsTrue(assignments.All(label => label >= 0));
    }

    [TestMethod]
    public void MinimumClusterSizeKeepsConnectedPair()
    {
        double[][] data =
        [
            [0.0, 0.0],
            [0.1, 0.0],
        ];

        int[] assignments = CreateFixed(k: 1, minPoints: 2).Cluster(data).Labels;

        CollectionAssert.AreEqual(new[] { 0, 0 }, assignments);
    }

    [DataTestMethod]
    [DataRow(1, 2)]
    [DataRow(2, 2)]
    [DataRow(1, int.MaxValue)]
    [DataRow(2, int.MaxValue)]
    public void DuplicateCoordinatesProduceAllReciprocalPairs(int dimensions, int k)
    {
        double[][] data = Enumerable.Range(0, 3).Select(_ => new double[dimensions]).ToArray();
        var raconn = CreateFixed(k, minPoints: 3);
        UndirectedGraph graph = raconn.BuildGraph(data).Graph;

        WeightedEdge[] edges = graph.Edges.ToArray();
        Assert.AreEqual(3, edges.Length);
        Assert.IsTrue(edges.All(edge => edge.Source != edge.Target));
        Assert.AreEqual(3, edges.Select(edge =>
            (Math.Min(edge.Source, edge.Target), Math.Max(edge.Source, edge.Target))).Distinct().Count());
        CollectionAssert.AreEqual(new[] { 0, 0, 0 }, raconn.Cluster(data).Labels);
    }

    [DataTestMethod]
    [DataRow(1)]
    [DataRow(2)]
    [DataRow(3)]
    public void SinglePointWithLargeKHasNoSelfEdges(int dimensions)
    {
        double[][] data = [new double[dimensions]];
        var raconn = CreateFixed(k: int.MaxValue, minPoints: 1);

        Assert.AreEqual(0, raconn.BuildGraph(data).Graph.Edges.Length);
        CollectionAssert.AreEqual(new[] { 0 }, raconn.Cluster(data).Labels);
    }

    [DataTestMethod]
    [DataRow(0.5, 2, 0)]
    [DataRow(1.2, 3, 0)]
    [DataRow(1.3, 4, 0)]
    [DataRow(1.7, 3, 1)]
    [DataRow(10.0, 4, 3)]
    public void AutomaticParametersFollowThePaperAndBuildTheSelectedGraph(double targetDegree, int k, int t)
    {
        double[][] data = [[0.0], [1.0], [3.0], [7.0], [16.0]];
        var automatic = new Clusterer(new RaCoNNParameters
        {
            Neighbors = NeighborParameters.Automatic([4, 2, 3, 2], [5, 1, 3, 0, 3], targetDegree),
            MinPoints = 1,
            Weighting = EdgeWeighting.RankTaper,
            MapEquation = new() { RandomSeed = 7 },
        });
        var manual = CreateFixed(k, t, minPoints: 1, weighting: EdgeWeighting.RankTaper);

        var result = automatic.Cluster(data);
        Assert.AreEqual((k, t), result.Parameters);
        CollectionAssert.AreEqual(manual.BuildGraph(data).Graph.Edges.ToArray(), automatic.BuildGraph(data).Graph.Edges.ToArray());
        CollectionAssert.AreEqual(manual.Cluster(data).Labels, result.Labels);
    }

    [TestMethod]
    public void AutomaticParametersHandleSmallInputsAndValidateTheSearchSpace()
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

        double[][] data = [[0.0], [1.0]];
        Assert.ThrowsException<ArgumentOutOfRangeException>(() => clusterer.Cluster(data));
        Assert.ThrowsException<ArgumentOutOfRangeException>(() => NeighborParameters.Automatic([1], []));
        Assert.ThrowsException<ArgumentOutOfRangeException>(() => NeighborParameters.Automatic([1], [0], double.NaN));
        Assert.ThrowsException<ArgumentException>(() => new Clusterer(new RaCoNNParameters
        {
            Neighbors = NeighborParameters.Automatic([1], [0]),
            GraphType = NeighborGraphType.Knn,
        }));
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
        Assert.IsTrue(tapered.Any(edge => edge.Weight < 1.0));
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

        var stats = RaCoNN.RaCoNN.GetRankDifferenceStatistics(data, k: 3, labels: [-7, 42, -7, 42, 99]);

        // The last point has only one-way neighbors and contributes no edges.
        CollectionAssert.AreEqual(new long[] { 3, 2, 1 }, stats.Histogram);
        CollectionAssert.AreEqual(new long[] { 1, 1, 0 }, stats.IntraClusterHistogram);
        CollectionAssert.AreEqual(new long[] { 2, 1, 1 }, stats.InterClusterHistogram);
        Assert.IsNotNull(stats.PerCluster);
        Assert.AreEqual(new RaCoNN.ClusterRankDifferenceStatistics(1, 0), stats.PerCluster[-7]);
        Assert.AreEqual(new RaCoNN.ClusterRankDifferenceStatistics(1, 1), stats.PerCluster[42]);
        Assert.AreEqual(1.0, stats.PerCluster[42].MeanRankDifference);
        Assert.AreEqual(0L, stats.PerCluster[99].EdgeCount);
        Assert.IsNull(stats.PerCluster[99].MeanRankDifference);
    }

    [TestMethod]
    public void RankDifferenceStatisticsApplyTheClusteringThresholdInclusively()
    {
        double[][] data = [[0.0], [1.0], [3.0], [7.0], [16.0]];
        var stats = RaCoNN.RaCoNN.GetRankDifferenceStatistics(data, k: 3, labels: [0, 0, 0, 0, 0], threshold: 1);
        var graph = CreateFixed(k: 3, t: 1).BuildGraph(data).Graph;

        CollectionAssert.AreEqual(new long[] { 3, 2, 0 }, stats.Histogram);
        Assert.AreEqual((long)graph.Edges.Length, stats.Histogram.Sum());
        Assert.IsNotNull(stats.PerCluster);
        Assert.AreEqual(new RaCoNN.ClusterRankDifferenceStatistics(5, 2), stats.PerCluster[0]);
        Assert.AreEqual(0.4, stats.PerCluster[0].MeanRankDifference);
    }

    [TestMethod]
    public void RankDifferenceStatisticsHandleUnlabeledAndSmallInputs()
    {
        var unlabeled = RaCoNN.RaCoNN.GetRankDifferenceStatistics([[0.0], [1.0]], k: int.MaxValue);
        CollectionAssert.AreEqual(new long[] { 1 }, unlabeled.Histogram);
        Assert.IsNull(unlabeled.IntraClusterHistogram);
        Assert.IsNull(unlabeled.InterClusterHistogram);
        Assert.IsNull(unlabeled.PerCluster);

        var singleton = RaCoNN.RaCoNN.GetRankDifferenceStatistics([[0.0]], k: 1, labels: [5]);
        Assert.AreEqual(0, singleton.Histogram.Length);
        Assert.IsNotNull(singleton.PerCluster);
        Assert.AreEqual(0L, singleton.PerCluster[5].EdgeCount);

        var empty = RaCoNN.RaCoNN.GetRankDifferenceStatistics([], k: 1, labels: []);
        Assert.AreEqual(0, empty.Histogram.Length);
        Assert.IsNotNull(empty.PerCluster);
        Assert.AreEqual(0, empty.PerCluster.Count);
    }

    [TestMethod]
    public void RankDifferenceStatisticsValidateArguments()
    {
        double[][] data = [[0.0], [1.0]];
        Assert.ThrowsException<ArgumentOutOfRangeException>(() =>
            RaCoNN.RaCoNN.GetRankDifferenceStatistics(data, k: 0));
        Assert.ThrowsException<ArgumentOutOfRangeException>(() =>
            RaCoNN.RaCoNN.GetRankDifferenceStatistics(data, k: 1, threshold: -1));
        Assert.ThrowsException<ArgumentException>(() =>
            RaCoNN.RaCoNN.GetRankDifferenceStatistics(data, k: 1, labels: [0]));
    }

    private static Clusterer CreateFixed(int k, int t = 2, int minPoints = 20, EdgeWeighting weighting = EdgeWeighting.Unit) =>
        new(new RaCoNNParameters
        {
            Neighbors = NeighborParameters.Fixed((k, t)),
            MinPoints = minPoints,
            Weighting = weighting,
            MapEquation = new() { RandomSeed = 7 },
        });
}
