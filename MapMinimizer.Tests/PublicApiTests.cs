using MapMinimizer;
using RaCoNN;
using Clusterer = RaCoNN.RaCoNN;

namespace MapMinimizer.Tests;

[TestClass]
public class PublicApiTests
{
    [TestMethod]
    public void NamedHierarchyCutsPreserveExistingApiAndReturnCopies()
    {
        var edges = new List<WeightedEdge>();
        for (int group = 0; group < 16; group++)
        {
            int node = group * 3;
            edges.Add(new(node, node + 1, 5));
            edges.Add(new(node, node + 2, 5));
            edges.Add(new(node + 1, node + 2, 5));
            edges.Add(new(node, 3 * ((group + 1) % 16), .5));
        }
        var optimizer = new MapEquationOptimizer(new() { Trials = 1, RandomSeed = 7 });
        var result = optimizer.Optimize(new(48, edges.ToArray()));

        Assert.IsTrue(result.LevelCount > 1);
        CollectionAssert.AreEqual(result.GetAssignments(), result.GetCoarsestAssignments());
        int[] coarse = result.GetCoarsestAssignments(), fine = result.GetFinestAssignments();
        coarse[0] = fine[0] = -123;
        Assert.IsTrue(result.GetCoarsestAssignments().All(label => label >= 0));
        Assert.IsTrue(result.GetFinestAssignments().All(label => label >= 0));
    }

    [TestMethod]
    public void ClusterAcceptsSettingsAndAppliesMinimumSizeFiltering()
    {
        double[][] data = [[0, 0], [.1, 0], [10, 10], [10.1, 10]];
        var neighbors = NeighborParameters.Fixed((1, 2));
        var model = new Clusterer(new RaCoNNParameters { Neighbors = neighbors, MinPoints = 2 });
        var result = model.Cluster(data);
        Assert.AreEqual((1, 2), result.Parameters);
        CollectionAssert.AreEqual(new[] { 0, 0, 1, 1 }, result.Labels);

        var stricter = new Clusterer(new RaCoNNParameters { Neighbors = neighbors, MinPoints = 3 });
        CollectionAssert.AreEqual(new[] { -1, -1, -1, -1 }, stricter.Cluster(data).Labels);
    }

    [TestMethod]
    public void ClustererCanReuseConfigurationAcrossDataSets()
    {
        int[] sizes = [1];
        var mapEquation = new MapEquationParameters { Trials = 1, RandomSeed = 7 };
        var model = new Clusterer(new RaCoNNParameters
        {
            Neighbors = NeighborParameters.Automatic(sizes, [0], targetDegree: 1),
            MinPoints = 2,
            MapEquation = mapEquation,
        });
        sizes[0] = 100;
        mapEquation.Trials = 0;

        var first = model.Cluster([[0.0], [0.1]]);
        var second = model.Cluster([[0.0], [0.1], [10.0], [10.1]]);
        Assert.AreEqual((1, 0), second.Parameters);
        CollectionAssert.AreEqual(new[] { 0, 0 }, first.Labels);
        CollectionAssert.AreEqual(new[] { 0, 0, 1, 1 }, second.Labels);
    }
}
