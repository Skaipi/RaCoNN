using MapMinimizer;

namespace MapMinimizer.Tests;

[TestClass]
public class GraphTests
{
    [TestMethod]
    public void ChangingTheSourceArrayDoesNotChangeTheGraph()
    {
        var edges = new[] { new WeightedEdge(0, 1, 2.0) };
        var graph = new UndirectedGraph(2, edges);
        edges[0] = new WeightedEdge(1, 1, 10.0);

        Assert.AreEqual(new WeightedEdge(0, 1, 2.0), graph.Edges[0]);
    }

    [TestMethod]
    public void NormalizationCountsSelfLoopsOnceAndOtherEdgesInBothDirections()
    {
        var graph = new UndirectedGraph(2, [new WeightedEdge(0, 0, 2), new WeightedEdge(0, 1, 3)]);
        FlowNetwork network = FlowNetworkBuilder.Build(graph);

        Assert.AreEqual(5.0 / 8, network.Nodes[0].Prior);
        Assert.AreEqual(3.0 / 8, network.Nodes[1].Prior);
        CollectionAssert.AreEquivalent(new[] { (0, 2.0 / 8), (1, 3.0 / 8) },
            network.GetEdges(0).ToArray().Select(edge => (edge.Target, edge.Flow)).ToArray());
        Assert.AreEqual(3.0 / 8, network.GetEdges(1)[0].Flow);
    }

    [TestMethod]
    public void FlowNetworkUsesUniformPriorForEdgelessGraph()
    {
        FlowNetwork network = FlowNetworkBuilder.Build(new UndirectedGraph(3, []));

        for (int nodeId = 0; nodeId < 3; nodeId++)
        {
            Assert.AreEqual(1.0 / 3.0, network.Nodes[nodeId].Prior, 1e-12);
            Assert.AreEqual(0, network.GetEdges(nodeId).Length);
        }
    }

    [TestMethod]
    public void FlowNetworkRejectsOverflowingTotalWeight()
    {
        var graph = new UndirectedGraph(2, [new WeightedEdge(0, 1, double.MaxValue)]);
        Assert.ThrowsException<ArgumentException>(() => FlowNetworkBuilder.Build(graph));
    }
}
