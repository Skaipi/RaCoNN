namespace RaCoNN;

/// <summary>Unweighted counts of reciprocal pairs by absolute rank difference.</summary>
/// <param name="Histogram">Bin d counts pairs whose ranks differ by d. There is one bin per effective neighbor rank.</param>
/// <param name="IntraClusterHistogram">Counts for equal labels, or null if no labels were supplied.</param>
/// <param name="InterClusterHistogram">Counts for unequal labels, or null if no labels were supplied.</param>
/// <param name="PerCluster">Within-cluster totals for each supplied label, or null if none were supplied.</param>
public sealed record RankDifferenceStatistics(
    long[] Histogram,
    long[]? IntraClusterHistogram,
    long[]? InterClusterHistogram,
    IReadOnlyDictionary<int, ClusterRankDifferenceStatistics>? PerCluster);

/// <summary>Within-cluster reciprocal pair count and sum of absolute rank differences.</summary>
public readonly record struct ClusterRankDifferenceStatistics(long EdgeCount, long RankDifferenceSum)
{
    /// <summary>The mean absolute rank difference, or null if the cluster has no counted pairs.</summary>
    public double? MeanRankDifference => EdgeCount == 0 ? null : (double)RankDifferenceSum / EdgeCount;
}
