namespace RaCoNN;

internal static class GraphDiagnostics
{
    internal static GraphEdgeComparison CompareEdges(double[][] data, int k, int[] labels, int threshold)
    {
        ArgumentNullException.ThrowIfNull(labels);
        var ranks = GetRanks(data, k, labels, threshold);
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

    internal static RankDifferenceStatistics CountRankDifferences(double[][] data, int k, int[]? labels, int? threshold)
    {
        var ranks = GetRanks(data, k, labels, threshold);
        int cutoff = threshold ?? int.MaxValue;
        var histogram = new long[ranks.Size];
        var intra = labels == null ? null : new long[ranks.Size];
        var inter = labels == null ? null : new long[ranks.Size];
        var perCluster = labels == null ? null : new Dictionary<int, ClusterRankDifferenceStatistics>();
        if (labels != null)
            foreach (int label in labels)
                perCluster!.TryAdd(label, default);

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
                perCluster[label] = new ClusterRankDifferenceStatistics(
                    totals.EdgeCount + 1, totals.RankDifferenceSum + difference);
            }
            else
            {
                inter![difference]++;
            }
        }

        return new RankDifferenceStatistics(histogram, intra, inter, perCluster);
    }

    private static NeighborRanks GetRanks(double[][] data, int k, int[]? labels, int? threshold)
    {
        ArgumentNullException.ThrowIfNull(data);
        if (k <= 0) throw new ArgumentOutOfRangeException(nameof(k));
        if (threshold < 0) throw new ArgumentOutOfRangeException(nameof(threshold));
        if (labels != null && labels.Length != data.Length)
            throw new ArgumentException("Provide one label per data row.", nameof(labels));

        return new NeighborRanks(new NeighborSearch(data), k);
    }
}
