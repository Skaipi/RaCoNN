using MapMinimizer;

namespace MapMinimizer.Tests;

[TestClass]
public class OptimizerTests
{
    [TestMethod]
    public void EdgelessGraphReturnsIdentityAssignments()
    {
        var optimizer = new MapEquationOptimizer(new() { Trials = 1, RandomSeed = 7 });

        MapEquationResult result = optimizer.Optimize(new UndirectedGraph(3, []));

        Assert.AreEqual(1, result.LevelCount);
        CollectionAssert.AreEqual(new[] { 0, 1, 2 }, result.GetAssignments());
    }

    [TestMethod]
    public void ConnectedPairProducesOneModule()
    {
        var optimizer = new MapEquationOptimizer(new() { Trials = 1, RandomSeed = 7 });
        var graph = new UndirectedGraph(2, [new WeightedEdge(0, 1, 1.0)]);

        MapEquationResult result = optimizer.Optimize(graph);

        CollectionAssert.AreEqual(new[] { 0, 0 }, result.GetAssignments());
        Assert.AreEqual(1.0, result.Codelength, 1e-12);
    }

    [TestMethod]
    public void AWeakBridgeKeepsTheTwoTrianglesInSeparateModules()
    {
        var graph = new UndirectedGraph(6,
        [
            new WeightedEdge(0, 1, 5.0),
            new WeightedEdge(1, 2, 5.0),
            new WeightedEdge(0, 2, 5.0),
            new WeightedEdge(3, 4, 5.0),
            new WeightedEdge(4, 5, 5.0),
            new WeightedEdge(3, 5, 5.0),
            new WeightedEdge(2, 3, 0.1),
        ]);
        var optimizer = new MapEquationOptimizer(new() { Trials = 1, RandomSeed = 7 });

        MapEquationResult result = optimizer.Optimize(graph);

        Assert.AreEqual(1, result.LevelCount);
        CollectionAssert.AreEqual(new[] { 0, 0, 0, 1, 1, 1 }, result.GetAssignments());
        Assert.AreEqual(1.6204240317717526, result.Codelength, 1e-12);
    }

    [TestMethod]
    public void NonImprovingSuperlevelsAreRejected()
    {
        var optimizer = new MapEquationOptimizer(new() { Trials = 1, RandomSeed = 7 });
        var result = optimizer.Optimize(CreateTriangleRing(4));

        Assert.AreEqual(1, result.LevelCount);
        AssertOneModulePerTriangle(result.GetAssignments(), 4);
    }

    [TestMethod]
    public void ImprovingSuperlevelsAreRetained()
    {
        UndirectedGraph graph = CreateTriangleRing(16);
        var flat = new MapEquationOptimizer(new()
        {
            Trials = 1, RandomSeed = 7, MaxLevels = 1, MaxRefinementDepth = 0,
        }).Optimize(graph);
        var hierarchical = new MapEquationOptimizer(new()
        {
            Trials = 1, RandomSeed = 7, MaxRefinementDepth = 0,
        }).Optimize(graph);

        Assert.IsTrue(hierarchical.Codelength < flat.Codelength - 1e-6);
        Assert.IsTrue(hierarchical.LevelCount > 1);
        AssertOneModulePerTriangle(hierarchical.GetFinestAssignments(), 16);
        int groups = hierarchical.GetCoarsestAssignments().Distinct().Count();
        Assert.IsTrue(groups > 1 && groups < 16);
    }

    [TestMethod]
    public void MutatingReturnedAssignmentsLeavesBothHierarchyCutsIntact()
    {
        var optimizer = new MapEquationOptimizer(new() { Trials = 1, RandomSeed = 7 });
        var result = optimizer.Optimize(CreateTriangleRing(16));
        int coarse = result.GetAssignments()[0];
        int fine = result.GetAssignments(result.LevelCount - 1)[0];

        result.GetCoarsestAssignments()[0] = -1;
        result.GetFinestAssignments()[0] = -1;

        Assert.AreEqual(coarse, result.GetCoarsestAssignments()[0]);
        Assert.AreEqual(fine, result.GetFinestAssignments()[0]);
    }

    [TestMethod]
    public void SeededParallelTrialsAreDeterministic()
    {
        // The ring admits multiple equally good ways to group neighboring triangles.
        var graph = CreateTriangleRing(16);
        var parameters = new MapEquationParameters
        {
            Trials = 4,
            MaxRefinementDepth = 0,
            RandomSeed = 1234,
        };

        MapEquationResult first = new MapEquationOptimizer(parameters).Optimize(graph);
        MapEquationResult second = new MapEquationOptimizer(parameters).Optimize(graph);

        Assert.AreEqual(first.LevelCount, second.LevelCount);
        Assert.AreEqual(first.Codelength, second.Codelength, 1e-12);
        for (int level = 0; level < first.LevelCount; level++)
            CollectionAssert.AreEqual(first.GetAssignments(level), second.GetAssignments(level));
    }

    private static void AssertOneModulePerTriangle(int[] labels, int triangleCount)
    {
        Assert.AreEqual(triangleCount, labels.Distinct().Count());
        for (int triangle = 0; triangle < triangleCount; triangle++)
        {
            int first = 3 * triangle;
            Assert.AreEqual(labels[first], labels[first + 1]);
            Assert.AreEqual(labels[first], labels[first + 2]);
        }
    }

    private static UndirectedGraph CreateTriangleRing(int triangleCount)
    {
        var edges = new List<WeightedEdge>();
        for (int triangle = 0; triangle < triangleCount; triangle++)
        {
            int first = 3 * triangle;
            edges.Add(new WeightedEdge(first, first + 1, 5.0));
            edges.Add(new WeightedEdge(first, first + 2, 5.0));
            edges.Add(new WeightedEdge(first + 1, first + 2, 5.0));
            edges.Add(new WeightedEdge(first, 3 * ((triangle + 1) % triangleCount), 0.5));
        }

        return new UndirectedGraph(3 * triangleCount, edges.ToArray());
    }
}
