using MapMinimizer;

namespace RaCoNN;

/// <summary>Builds an undirected graph from the selected neighborhood ranks.</summary>
internal static class GraphBuilder
{
    internal static UndirectedGraph Build(NeighborRanks ranks, (int K, int T) parameters, NeighborGraphType graphType,
        EdgeWeighting weighting)
    {
        int neighborCount = Math.Min(parameters.K, ranks.Size);
        int tolerance = parameters.T;
        var edges = new List<WeightedEdge>(checked(ranks.NodeCount * neighborCount));
        foreach (var (u, v, rankUV, rankVU) in ranks.Pairs(neighborCount, includeOneWay: graphType == NeighborGraphType.Knn))
        {
            double weight = 1.0;
            if (graphType == NeighborGraphType.Ranked)
            {
                int difference = Math.Abs(rankUV - rankVU);
                if (difference > tolerance) continue;

                // Fraction of stricter (neighborhood size, rank tolerance) graphs retaining this edge.
                if (weighting == EdgeWeighting.RankTaper)
                    weight = (neighborCount - Math.Max(rankUV, rankVU)) / (double)neighborCount
                        * ((tolerance + 1.0 - difference) / (tolerance + 1.0));
            }
            edges.Add(new WeightedEdge(u, v, weight));
        }

        return new UndirectedGraph(ranks.NodeCount, edges.ToArray());
    }
}
