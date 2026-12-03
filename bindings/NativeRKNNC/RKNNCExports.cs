using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace NativeRKNNC;

public static unsafe class RKNNCExport
{
    [UnmanagedCallersOnly(EntryPoint = "cluster", CallConvs = new[] { typeof(CallConvCdecl) })]
    public static int Cluster(double* data, int* outLabels, int n, int dim, int k, int t, int minPoints)
        => ClusterCore(data, outLabels, n, dim, k, t, minPoints, RKNNC.EdgeWeighting.Unit, RKNNC.NeighborGraphType.Ranked);

    [UnmanagedCallersOnly(EntryPoint = "cluster_weighted", CallConvs = new[] { typeof(CallConvCdecl) })]
    public static int ClusterWeighted(double* data, int* outLabels, int n, int dim, int k, int t, int minPoints, int weighting)
        => ClusterCore(data, outLabels, n, dim, k, t, minPoints, (RKNNC.EdgeWeighting)weighting, RKNNC.NeighborGraphType.Ranked);

    [UnmanagedCallersOnly(EntryPoint = "cluster_with_graph", CallConvs = new[] { typeof(CallConvCdecl) })]
    public static int ClusterWithGraph(double* data, int* outLabels, int n, int dim, int k, int t, int minPoints,
        int weighting, int graphType)
        => ClusterCore(data, outLabels, n, dim, k, t, minPoints, (RKNNC.EdgeWeighting)weighting, (RKNNC.NeighborGraphType)graphType);

    [UnmanagedCallersOnly(EntryPoint = "cluster_seeded", CallConvs = new[] { typeof(CallConvCdecl) })]
    public static int ClusterSeeded(double* data, int* outLabels, int n, int dim, int k, int t, int minPoints,
        int weighting, int graphType, int randomSeed)
        => ClusterCore(data, outLabels, n, dim, k, t, minPoints,
            (RKNNC.EdgeWeighting)weighting, (RKNNC.NeighborGraphType)graphType, randomSeed);

    // outCounts holds (intra, inter) pairs for kNN, reciprocal kNN, and ranked, in that order.
    [UnmanagedCallersOnly(EntryPoint = "compare_graph_edges", CallConvs = new[] { typeof(CallConvCdecl) })]
    public static int CompareGraphEdges(double* data, int* labels, long* outCounts, int n, int dim, int k, int t)
    {
        if (outCounts == null || n < 0 || dim < 0 || k <= 0 || t < 0 ||
            (n > 0 && (data == null || labels == null)) || (long)n * dim > int.MaxValue)
            return -1;

        try
        {
            var managedLabels = new ReadOnlySpan<int>(labels, n).ToArray();
            var counts = RKNNC.RKNNC.CompareGraphEdges(ReadData(data, n, dim), k, managedLabels, t);
            outCounts[0] = counts.Knn.IntraCluster;
            outCounts[1] = counts.Knn.InterCluster;
            outCounts[2] = counts.ReciprocalKnn.IntraCluster;
            outCounts[3] = counts.ReciprocalKnn.InterCluster;
            outCounts[4] = counts.Ranked.IntraCluster;
            outCounts[5] = counts.Ranked.InterCluster;
            return 0;
        }
        catch
        {
            return -2;
        }
    }

    // t = -1 is unfiltered. With labels, histograms are packed as total, intra, inter,
    // and outClusters holds (edge count, difference sum) for each dense label ID.
    [UnmanagedCallersOnly(EntryPoint = "rank_difference_statistics", CallConvs = new[] { typeof(CallConvCdecl) })]
    public static int RankDifferenceStatistics(double* data, int* labels, long* outHistograms, long* outClusters,
        int n, int dim, int k, int t, int clusterCount)
    {
        if (data == null || outHistograms == null || n < 0 || dim < 0 || k <= 0 || t < -1 ||
            (long)n * dim > int.MaxValue || clusterCount < 0 || clusterCount > n ||
            (clusterCount > 0 && (labels == null || outClusters == null)))
            return -1;

        try
        {
            int[]? managedLabels = null;
            if (labels != null)
            {
                managedLabels = new ReadOnlySpan<int>(labels, n).ToArray();
                foreach (int label in managedLabels)
                    if ((uint)label >= (uint)clusterCount)
                        return -1;
            }

            var stats = RKNNC.RKNNC.GetRankDifferenceStatistics(ReadData(data, n, dim), k, managedLabels,
                t == -1 ? null : t);
            int bins = stats.Histogram.Length;
            stats.Histogram.AsSpan().CopyTo(new Span<long>(outHistograms, bins));
            if (managedLabels != null)
            {
                stats.IntraClusterHistogram.AsSpan().CopyTo(new Span<long>(outHistograms + bins, bins));
                stats.InterClusterHistogram.AsSpan().CopyTo(new Span<long>(outHistograms + 2L * bins, bins));
                for (int i = 0; i < clusterCount; i++)
                {
                    var totals = stats.PerCluster!.GetValueOrDefault(i);
                    outClusters[2L * i] = totals.EdgeCount;
                    outClusters[2L * i + 1] = totals.RankDifferenceSum;
                }
            }

            return 0;
        }
        catch
        {
            return -2;
        }
    }

    private static int ClusterCore(double* data, int* outLabels, int n, int dim, int k, int t, int minPoints,
        RKNNC.EdgeWeighting weighting, RKNNC.NeighborGraphType graphType, int? randomSeed = null)
    {
        if (data == null || outLabels == null || n < 0 || dim < 0 || k <= 0 || t < 0 || minPoints <= 0)
            return -1;
        if ((long)n * dim > int.MaxValue)
            return -1;
        if (!Enum.IsDefined(weighting) || !Enum.IsDefined(graphType))
            return -1;

        try
        {
            var rknnc = new RKNNC.RKNNC(ReadData(data, n, dim), k, graphType, t, minPoints, weighting);
            int[] assignments = rknnc.Cluster(randomSeed);
            for (int i = 0; i < n; i++)
                outLabels[i] = assignments[i];
            return 0;
        }
        catch
        {
            return -2;
        }
    }

    private static double[][] ReadData(double* data, int n, int dim)
    {
        var managedData = new double[n][];
        for (int i = 0; i < n; i++)
            managedData[i] = new ReadOnlySpan<double>(data + i * dim, dim).ToArray();
        return managedData;
    }
}
