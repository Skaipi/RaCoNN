using MapMinimizer;

namespace RKNNC;

/// <summary>
/// Builds undirected graphs from nearest-neighbor lists.
/// </summary>
internal class GraphBuilder
{
    private readonly NeighborSearch neighborSearch;

    internal GraphBuilder(NeighborSearch neighborSearch)
    {
        this.neighborSearch = neighborSearch;
    }

    internal UndirectedGraph Build(int k, NeighborGraphType graphType, int t, EdgeWeighting weighting)
    {
        int n = neighborSearch.Count;
        int neighborCount = EffectiveNeighborCount(k);
        var edges = new List<WeightedEdge>(checked(n * neighborCount));

        bool includeOneWay = graphType == NeighborGraphType.Knn;
        foreach (var (u, v, rankUV, rankVU) in EnumerateNeighborPairs(neighborCount, includeOneWay))
        {
            double weight = 1.0;
            if (graphType == NeighborGraphType.Ranked)
            {
                int diff = Math.Abs(rankUV - rankVU);
                if (diff > t)
                    continue;

                // Fraction of stricter (neighborhood size, rank tolerance) graphs retaining this edge.
                if (weighting == EdgeWeighting.RankTaper)
                    weight = (neighborCount - Math.Max(rankUV, rankVU)) / (double)neighborCount
                        * (((double)t + 1.0 - diff) / ((double)t + 1.0));
            }
            edges.Add(new WeightedEdge(u, v, weight));
        }

        return new UndirectedGraph(n, edges.ToArray());
    }

    internal GraphEdgeComparison CompareGraphEdges(int k, int t, int[] labels)
    {
        ClusterEdgeCounts knn = default, reciprocal = default, ranked = default;
        foreach (var (u, v, rankUV, rankVU) in EnumerateNeighborPairs(EffectiveNeighborCount(k), includeOneWay: true))
        {
            bool sameCluster = labels[u] == labels[v];
            knn = knn.AddEdge(sameCluster);
            if (rankVU < 0)
                continue;

            reciprocal = reciprocal.AddEdge(sameCluster);
            if (Math.Abs(rankUV - rankVU) <= t)
                ranked = ranked.AddEdge(sameCluster);
        }

        return new GraphEdgeComparison(knn, reciprocal, ranked);
    }

    internal RankDifferenceStatistics GetRankDifferenceStatistics(int k, int t, int[]? labels)
    {
        int neighborCount = EffectiveNeighborCount(k);
        var histogram = new long[neighborCount];
        var intra = labels == null ? null : new long[neighborCount];
        var inter = labels == null ? null : new long[neighborCount];
        var perCluster = labels == null ? null : new Dictionary<int, ClusterRankDifferenceStatistics>();
        if (labels != null)
            foreach (int label in labels)
                perCluster!.TryAdd(label, default);

        foreach (var (u, v, rankUV, rankVU) in EnumerateNeighborPairs(neighborCount, includeOneWay: false))
        {
            int diff = Math.Abs(rankUV - rankVU);
            if (diff > t)
                continue;

            histogram[diff]++;
            if (labels == null)
                continue;

            int label = labels[u];
            if (label == labels[v])
            {
                intra![diff]++;
                var totals = perCluster![label];
                perCluster[label] = new ClusterRankDifferenceStatistics(
                    totals.EdgeCount + 1, totals.RankDifferenceSum + diff);
            }
            else
            {
                inter![diff]++;
            }
        }

        return new RankDifferenceStatistics(histogram, intra, inter, perCluster);
    }

    private int EffectiveNeighborCount(int k) => Math.Clamp(neighborSearch.Count - 1, 0, k);

    private static Dictionary<int, int>[] BuildNeighborRanks(int[][] results)
    {
        int n = results.Length;
        var rankByNeighbor = new Dictionary<int, int>[n];
        for (int u = 0; u < n; u++)
        {
            var neighbors = results[u];
            var ranks = new Dictionary<int, int>(neighbors.Length);
            for (int j = 0; j < neighbors.Length; j++)
                ranks[neighbors[j]] = j;
            rankByNeighbor[u] = ranks;
        }

        return rankByNeighbor;
    }

    private IEnumerable<(int Source, int Target, int SourceRank, int TargetRank)> EnumerateNeighborPairs(
        int neighborCount, bool includeOneWay)
    {
        if (neighborCount == 0)
            yield break;

        var results = neighborSearch.FindNeighbors(neighborCount);
        var rankByNeighbor = BuildNeighborRanks(results);
        for (int u = 0; u < results.Length; u++)
        {
            var uNeighbors = results[u];
            for (int j = 0; j < uNeighbors.Length; j++)
            {
                int v = uNeighbors[j];
                if (v == u || (!includeOneWay && v > u))
                    continue;

                // Emit mutual pairs only once; one-way pairs have no reverse rank.
                if (rankByNeighbor[v].TryGetValue(u, out int rankVU))
                {
                    if (v < u)
                        yield return (u, v, j, rankVU);
                }
                else if (includeOneWay)
                {
                    yield return (u, v, j, -1);
                }
            }
        }
    }
}
