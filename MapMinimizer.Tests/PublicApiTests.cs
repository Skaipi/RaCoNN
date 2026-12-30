using MapMinimizer;
using RaCoNN;

namespace MapMinimizer.Tests;

[TestClass]
public class PublicApiTests
{
    [TestMethod]
    public void OnlyClustersSmallerThanMinPointsBecomeNoise()
    {
        double[][] data = [[0], [1], [3], [10], [11]];
        var model = new Clusterer(new RaCoNNParameters
        {
            Neighbors = NeighborParameters.Fixed((2, 1)),
            MinPoints = 3,
        });

        CollectionAssert.AreEqual(new[] { 0, 0, 0, -1, -1 }, model.Cluster(data).Labels);
    }

    [TestMethod]
    public void ReusingAClustererIgnoresLaterChangesToCallerSettings()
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
