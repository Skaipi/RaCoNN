using System.Reflection;
using MapMinimizer;

namespace MapMinimizer.Tests;

[TestClass]
public class RknncIntegrationTests
{
    [TestMethod]
    public void RknncBuildsUndirectedGraphAndReturnsAssignments()
    {
        double[][] data =
        [
            [0.0, 0.0],
            [0.1, 0.0],
            [10.0, 10.0],
            [10.1, 10.0],
        ];

        var rknnc = new RKNNC.RKNNC(data, k: 1, minPoints: 1);
        int[] assignments = rknnc.GetClusterAssignments();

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

        var rknnc = new RKNNC.RKNNC(data, k: 1, minPoints: 2);
        int[] assignments = rknnc.GetClusterAssignments();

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
        var rknnc = new RKNNC.RKNNC(data, k, minPoints: 3);
        UndirectedGraph graph = GetGraph(rknnc);

        WeightedEdge[] edges = graph.Edges.ToArray();
        Assert.AreEqual(3, edges.Length);
        Assert.IsTrue(edges.All(edge => edge.Source != edge.Target));
        Assert.AreEqual(3, edges.Select(edge =>
            (Math.Min(edge.Source, edge.Target), Math.Max(edge.Source, edge.Target))).Distinct().Count());
        CollectionAssert.AreEqual(new[] { 0, 0, 0 }, rknnc.GetClusterAssignments());
    }

    [DataTestMethod]
    [DataRow(1)]
    [DataRow(2)]
    [DataRow(3)]
    public void SinglePointWithLargeKHasNoSelfEdges(int dimensions)
    {
        var rknnc = new RKNNC.RKNNC([new double[dimensions]], k: int.MaxValue, minPoints: 1);

        Assert.AreEqual(0, GetGraph(rknnc).Edges.Length);
        CollectionAssert.AreEqual(new[] { 0 }, rknnc.GetClusterAssignments());
    }

    [TestMethod]
    public void RankTaperMatchesEdgeSurvivalAcrossStricterGraphs()
    {
        double[][] data = [[0.0], [0.7], [2.1], [5.3], [9.7]];
        const int k = 3, t = 2;
        var unit = GetGraph(new RKNNC.RKNNC(data, k, t)).Edges.ToArray();
        var tapered = GetGraph(new RKNNC.RKNNC(data, k, RKNNC.EdgeWeighting.RankTaper, t)).Edges.ToArray();
        var occurrences = new Dictionary<(int, int), int>();

        for (int size = 1; size <= k; size++)
            for (int tolerance = 0; tolerance <= t; tolerance++)
                foreach (var edge in GetGraph(new RKNNC.RKNNC(data, size, tolerance)).Edges)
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

        var stats = RKNNC.RKNNC.GetRankDifferenceStatistics(data, k: 3, labels: [-7, 42, -7, 42, 99]);

        // The last point has only one-way neighbors and contributes no edges.
        CollectionAssert.AreEqual(new long[] { 3, 2, 1 }, stats.Histogram);
        CollectionAssert.AreEqual(new long[] { 1, 1, 0 }, stats.IntraClusterHistogram);
        CollectionAssert.AreEqual(new long[] { 2, 1, 1 }, stats.InterClusterHistogram);
        Assert.IsNotNull(stats.PerCluster);
        Assert.AreEqual(new RKNNC.ClusterRankDifferenceStatistics(1, 0), stats.PerCluster[-7]);
        Assert.AreEqual(new RKNNC.ClusterRankDifferenceStatistics(1, 1), stats.PerCluster[42]);
        Assert.AreEqual(1.0, stats.PerCluster[42].MeanRankDifference);
        Assert.AreEqual(0L, stats.PerCluster[99].EdgeCount);
        Assert.IsNull(stats.PerCluster[99].MeanRankDifference);
    }

    [TestMethod]
    public void RankDifferenceStatisticsApplyTheClusteringThresholdInclusively()
    {
        double[][] data = [[0.0], [1.0], [3.0], [7.0], [16.0]];
        var stats = RKNNC.RKNNC.GetRankDifferenceStatistics(data, k: 3, labels: [0, 0, 0, 0, 0], threshold: 1);
        var graph = GetGraph(new RKNNC.RKNNC(data, k: 3, t: 1));

        CollectionAssert.AreEqual(new long[] { 3, 2, 0 }, stats.Histogram);
        Assert.AreEqual((long)graph.Edges.Length, stats.Histogram.Sum());
        Assert.IsNotNull(stats.PerCluster);
        Assert.AreEqual(new RKNNC.ClusterRankDifferenceStatistics(5, 2), stats.PerCluster[0]);
        Assert.AreEqual(0.4, stats.PerCluster[0].MeanRankDifference);
    }

    [TestMethod]
    public void RankDifferenceStatisticsHandleUnlabeledAndSmallInputs()
    {
        var unlabeled = RKNNC.RKNNC.GetRankDifferenceStatistics([[0.0], [1.0]], k: int.MaxValue);
        CollectionAssert.AreEqual(new long[] { 1 }, unlabeled.Histogram);
        Assert.IsNull(unlabeled.IntraClusterHistogram);
        Assert.IsNull(unlabeled.InterClusterHistogram);
        Assert.IsNull(unlabeled.PerCluster);

        var singleton = RKNNC.RKNNC.GetRankDifferenceStatistics([[0.0]], k: 1, labels: [5]);
        Assert.AreEqual(0, singleton.Histogram.Length);
        Assert.IsNotNull(singleton.PerCluster);
        Assert.AreEqual(0L, singleton.PerCluster[5].EdgeCount);

        var empty = RKNNC.RKNNC.GetRankDifferenceStatistics([], k: 1, labels: []);
        Assert.AreEqual(0, empty.Histogram.Length);
        Assert.IsNotNull(empty.PerCluster);
        Assert.AreEqual(0, empty.PerCluster.Count);
    }

    [TestMethod]
    public void RankDifferenceStatisticsValidateArguments()
    {
        double[][] data = [[0.0], [1.0]];
        Assert.ThrowsException<ArgumentOutOfRangeException>(() =>
            RKNNC.RKNNC.GetRankDifferenceStatistics(data, k: 0));
        Assert.ThrowsException<ArgumentOutOfRangeException>(() =>
            RKNNC.RKNNC.GetRankDifferenceStatistics(data, k: 1, threshold: -1));
        Assert.ThrowsException<ArgumentException>(() =>
            RKNNC.RKNNC.GetRankDifferenceStatistics(data, k: 1, labels: [0]));
    }

    private static UndirectedGraph GetGraph(RKNNC.RKNNC rknnc)
    {
        FieldInfo? graphField = typeof(RKNNC.RKNNC).GetField("graph", BindingFlags.Instance | BindingFlags.NonPublic);
        Assert.IsNotNull(graphField);
        return (UndirectedGraph)graphField.GetValue(rknnc)!;
    }
}
