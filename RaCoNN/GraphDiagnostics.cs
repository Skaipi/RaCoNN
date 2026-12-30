namespace RaCoNN;

internal static class GraphDiagnostics
{
    /// <summary>
    /// Compares number and type of edges in different KNN graphs.
    /// </summary>
    internal static GraphEdgeComparison CompareEdges(NeighborSearch search, int k, int[] labels, int threshold)
    {
        Validate(search, k, threshold, labels.Length);
        var ranks = new NeighborRanks(search, k);
        ClusterEdgeCounts knn = default, reciprocal = default, ranked = default;

        foreach (var (u, v, rankUV, rankVU) in ranks.Pairs(ranks.Size, includeOneWay: true))
        {
            bool sameCluster = labels[u] == labels[v];
            knn = knn.AddEdge(sameCluster);
            if (rankVU < 0) continue;

            reciprocal = reciprocal.AddEdge(sameCluster);
            if (Math.Abs(rankUV - rankVU) <= threshold) ranked = ranked.AddEdge(sameCluster);
        }
        return new GraphEdgeComparison(knn, reciprocal, ranked);
    }

    /// <summary>
    /// Gather stats about rank differences within a dataset.
    /// </summary>
    internal static RankDifferenceStatistics CountRankDifferences(NeighborSearch search, int k, int[]? labels, int? threshold)
    {
        Validate(search, k, threshold, labels?.Length);

        var ranks = new NeighborRanks(search, k);
        var histogram = new long[ranks.Size];
        var intra = labels == null ? null : new long[ranks.Size];
        var inter = labels == null ? null : new long[ranks.Size];
        var perCluster = labels == null ? null : new Dictionary<int, ClusterRankDifferenceStatistics>();
        if (labels != null)
            foreach (int label in labels)
                perCluster!.TryAdd(label, default);

        int cutoff = threshold ?? int.MaxValue;
        foreach (var (u, v, rankUV, rankVU) in ranks.Pairs(ranks.Size))
        {
            int difference = Math.Abs(rankUV - rankVU);
            if (difference > cutoff) continue;
            histogram[difference]++;
            if (labels == null) continue;

            int label = labels[u];
            if (label == labels[v])
            {
                intra![difference]++;
                var totals = perCluster![label];
                perCluster[label] = new(totals.EdgeCount + 1, totals.RankDifferenceSum + difference);
            }
            else
            {
                inter![difference]++;
            }
        }

        return new RankDifferenceStatistics(histogram, intra, inter, perCluster);
    }

    private static void Validate(NeighborSearch search, int k, int? threshold, int? labelCount)
    {
        if (k <= 0) throw new ArgumentOutOfRangeException(nameof(k));
        if (threshold < 0) throw new ArgumentOutOfRangeException(nameof(threshold));
        if (labelCount.HasValue && labelCount != search.Count)
            throw new ArgumentException("Provide one label per data row.", "labels");
    }
}
