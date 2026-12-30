using MapMinimizer;

namespace MapMinimizer.Tests;

[TestClass]
public class CandidateMoveTests
{
    [DataTestMethod]
    [DataRow("weighted")]
    [DataRow("induced")]
    [DataRow("coarsened")]
    [DataRow("edgeless")]
    public void CandidateScoresAndCommittedMovesMatchDirectCodebookEntropy(string kind)
    {
        FlowNetwork network = CreateNetwork(kind);
        int[][] partitions =
        [
            new int[network.NodeCount],
            Enumerable.Range(0, network.NodeCount).ToArray(),
            Enumerable.Range(0, network.NodeCount).Select(i => i % 3).ToArray(),
        ];

        foreach (int[] partition in partitions)
        {
            using var state = new PartitionState(network);
            state.Initialize(partition);
            AssertScoreMatchesDirectEntropy(network, state);

            for (int objectId = 0; objectId < network.NodeCount; objectId++)
            {
                int source = state.Assignments[objectId];
                double totalFlow = 0.0;
                var flowByModule = new double[state.ModuleSlotCount];
                foreach (EdgeData edge in network.GetEdges(objectId))
                {
                    if (edge.Target == objectId)
                        continue;
                    totalFlow += edge.Flow;
                    flowByModule[state.Assignments[edge.Target]] += edge.Flow;
                }

                int[] beforePartition = (int[])state.Assignments.Clone();
                double beforeScore = state.Codelength;
                double directBefore = DirectEntropy(network, beforePartition).Total;
                NodeMovePreparation preparation = state.Equation.PrepareMove(objectId, totalFlow, flowByModule[source]);

                // Reserving a singleton slot after preparing may resize the module array.
                int empty = state.CreateEmptyModule();
                var targets = beforePartition.Distinct().Append(empty);
                int chosenTarget = objectId % 2 == 0
                    ? empty
                    : beforePartition[(objectId + 1) % network.NodeCount];
                NodeMoveDelta chosenMove = default;

                foreach (int target in targets)
                {
                    double targetFlow = target < flowByModule.Length ? flowByModule[target] : 0.0;
                    double score = state.Equation.EvaluateMoveScore(in preparation, target, targetFlow);
                    NodeMoveDelta move = state.Equation.EvaluateMove(in preparation, target, targetFlow);
                    int[] afterPartition = (int[])beforePartition.Clone();
                    afterPartition[objectId] = target;
                    double expectedDelta = DirectEntropy(network, afterPartition).Total - directBefore;

                    Assert.AreEqual(expectedDelta, score, 1e-12,
                        $"{kind}, object {objectId}, source {source}, target {target}");
                    Assert.AreEqual(expectedDelta, move.CodelengthDelta, 1e-12);
                    if (target == chosenTarget)
                        chosenMove = move;
                }

                CollectionAssert.AreEqual(beforePartition, state.Assignments);
                Assert.AreEqual(beforeScore, state.Codelength);

                state.ApplyMove(chosenMove);
                beforePartition[objectId] = chosenTarget;
                CollectionAssert.AreEqual(beforePartition, state.Assignments);
                AssertScoreMatchesDirectEntropy(network, state);
                Assert.AreEqual(state.Assignments.Distinct().Count(), state.ActiveModuleCount);
                if (chosenTarget != empty)
                    state.ReleaseEmptyModule(empty);
            }
        }
    }

    [TestMethod]
    public void ReusedModuleSlotsStartEmptyAfterReinitialization()
    {
        FlowNetwork network = FlowNetworkBuilder.Build(new UndirectedGraph(3,
        [
            new WeightedEdge(0, 1, 2.0),
            new WeightedEdge(1, 2, 0.5),
        ]));
        using var state = new PartitionState(network);
        state.Initialize([0, 1, 2]);
        var firstMove = state.Equation.PrepareMove(0, 0.4, 0.0);
        int extra = state.CreateEmptyModule();
        state.ApplyMove(state.Equation.EvaluateMove(firstMove, extra, 0.0));

        state.Initialize([0, 0, 0]);
        AssertScoreMatchesDirectEntropy(network, state);
        var preparation = state.Equation.PrepareMove(0, 0.4, 0.4);
        Assert.ThrowsException<ArgumentOutOfRangeException>(() => state.Equation.EvaluateMoveScore(preparation, extra, 0.0));

        // Reserve enough singleton candidates to expose the previously used storage again.
        int target = 0;
        for (int i = 0; i < network.NodeCount; i++)
            target = state.CreateEmptyModule();

        state.ApplyMove(state.Equation.EvaluateMove(preparation, target, 0.0));
        Assert.AreEqual(2, state.ActiveModuleCount);
        AssertScoreMatchesDirectEntropy(network, state);
    }

    private static FlowNetwork CreateNetwork(string kind)
    {
        if (kind == "edgeless")
            return FlowNetworkBuilder.Build(new UndirectedGraph(4, []));

        FlowNetwork network = FlowNetworkBuilder.Build(new UndirectedGraph(8,
        [
            new WeightedEdge(0, 0, 0.7),
            new WeightedEdge(0, 1, 2.0),
            new WeightedEdge(0, 1, 0.3),
            new WeightedEdge(0, 2, 0.1),
            new WeightedEdge(1, 2, 3.0),
            new WeightedEdge(2, 3, 0.2),
            new WeightedEdge(2, 5, 0.4),
            new WeightedEdge(3, 4, 4.0),
            new WeightedEdge(3, 5, 0.6),
            new WeightedEdge(4, 5, 1.5),
            new WeightedEdge(5, 6, 0.8),
            new WeightedEdge(6, 6, 0.5),
            new WeightedEdge(6, 7, 0.0),
        ]));

        if (kind == "weighted")
            return network;

        network = InducedNetworkBuilder.Build(network, [0, 1, 2, 3, 4, 6, 7], 0, 7, new InducedNetworkWorkspace(network.NodeCount));
        if (kind == "coarsened")
            return FlowNetworkAggregator.BuildSuperNetwork(network, [0, 0, 1, 1, 2, 2, 3], 4);
        return network;
    }

    private static void AssertScoreMatchesDirectEntropy(FlowNetwork network, PartitionState state)
    {
        var expected = DirectEntropy(network, state.Assignments);
        Assert.AreEqual(expected.Index, state.IndexCodelength, 1e-12);
        Assert.AreEqual(expected.Module, state.ModuleCodelength, 1e-12);
        Assert.AreEqual(expected.Total, state.Codelength, 1e-12);
    }

    // Direct sum of codeword costs -p * log2(p / codebook mass), independent of the
    // incremental plogp expansion, cached module summaries, and move formulas.
    private static (double Index, double Module, double Total) DirectEntropy(FlowNetwork network, int[] partition)
    {
        var entryCodewords = new List<double> { network.Nodes.Sum(node => node.ExternalFlow) };
        double moduleEntropy = 0.0;
        foreach (var members in Enumerable.Range(0, network.NodeCount).GroupBy(node => partition[node]))
        {
            double boundary = 0.0;
            var codewords = new List<double>();
            foreach (int node in members)
            {
                codewords.Add(network.Nodes[node].Prior);
                boundary += network.Nodes[node].ExternalFlow;
                foreach (EdgeData edge in network.GetEdges(node))
                {
                    if (partition[edge.Target] != members.Key)
                        boundary += edge.Flow;
                }
            }

            entryCodewords.Add(boundary);
            codewords.Add(boundary);
            moduleEntropy += CodebookEntropy(codewords);
        }

        double indexEntropy = CodebookEntropy(entryCodewords);
        return (indexEntropy, moduleEntropy, indexEntropy + moduleEntropy);
    }

    private static double CodebookEntropy(List<double> codewords)
    {
        double total = codewords.Sum();
        double entropy = 0.0;
        foreach (double mass in codewords)
        {
            if (mass > 0.0)
                entropy -= mass * Math.Log2(mass / total);
        }
        return entropy;
    }
}
