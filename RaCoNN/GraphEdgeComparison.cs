namespace RaCoNN;

/// <summary>Unweighted edge counts split by whether the endpoint labels match.</summary>
public readonly record struct ClusterEdgeCounts(long IntraCluster, long InterCluster)
{
    internal ClusterEdgeCounts AddEdge(bool sameCluster) => sameCluster
        ? new(IntraCluster + 1, InterCluster)
        : new(IntraCluster, InterCluster + 1);

    internal ClusterEdgeCounts Except(ClusterEdgeCounts subset) =>
        new(IntraCluster - subset.IntraCluster, InterCluster - subset.InterCluster);
}

/// <summary>Edge counts for graphs built from the same neighbor lists and reference labels.</summary>
public sealed record GraphEdgeComparison(
    ClusterEdgeCounts Knn,
    ClusterEdgeCounts ReciprocalKnn,
    ClusterEdgeCounts Ranked)
{
    /// <summary>Edges in kNN that are absent from the ranked graph.</summary>
    public ClusterEdgeCounts RemovedFromKnn => Knn.Except(Ranked);

    /// <summary>Edges in mutual kNN that are absent from the ranked graph.</summary>
    public ClusterEdgeCounts RemovedFromReciprocalKnn => ReciprocalKnn.Except(Ranked);
}
