using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using MapMinimizer;
using RaCoNN;
using Clusterer = RaCoNN.RaCoNN;

namespace NativeRaCoNN;

public static unsafe class RaCoNNExport
{
    [UnmanagedCallersOnly(EntryPoint = "cluster", CallConvs = new[] { typeof(CallConvCdecl) })]
    public static int Cluster(double* data, int* outLabels, int n, int dim, int k, int t, int minPoints)
        => ClusterFixed(data, outLabels, n, dim, (k, t), minPoints, EdgeWeighting.Unit, NeighborGraphType.Ranked);

    [UnmanagedCallersOnly(EntryPoint = "cluster_weighted", CallConvs = new[] { typeof(CallConvCdecl) })]
    public static int ClusterWeighted(double* data, int* outLabels, int n, int dim, int k, int t, int minPoints, int weighting)
        => ClusterFixed(data, outLabels, n, dim, (k, t), minPoints, (EdgeWeighting)weighting, NeighborGraphType.Ranked);

    [UnmanagedCallersOnly(EntryPoint = "cluster_with_graph", CallConvs = new[] { typeof(CallConvCdecl) })]
    public static int ClusterWithGraph(double* data, int* outLabels, int n, int dim, int k, int t, int minPoints,
        int weighting, int graphType)
        => ClusterFixed(data, outLabels, n, dim, (k, t), minPoints, (EdgeWeighting)weighting, (NeighborGraphType)graphType);

    [UnmanagedCallersOnly(EntryPoint = "cluster_seeded", CallConvs = new[] { typeof(CallConvCdecl) })]
    public static int ClusterSeeded(double* data, int* outLabels, int n, int dim, int k, int t, int minPoints,
        int weighting, int graphType, int randomSeed)
        => ClusterFixed(data, outLabels, n, dim, (k, t), minPoints,
            (EdgeWeighting)weighting, (NeighborGraphType)graphType, randomSeed);

    [UnmanagedCallersOnly(EntryPoint = "cluster_auto", CallConvs = new[] { typeof(CallConvCdecl) })]
    public static int ClusterAuto(double* data, int* outLabels, int n, int dim, int* sizes, int sizeCount,
        int* tolerances, int toleranceCount, double targetDegree, int minPoints, int weighting, int* randomSeed)
    {
        if (!ValidClusteringInput(data, outLabels, n, dim, minPoints, (EdgeWeighting)weighting) ||
            sizes == null || sizeCount <= 0 || tolerances == null || toleranceCount <= 0)
            return -1;

        try
        {
            var neighbors = NeighborParameters.Automatic(
                new ReadOnlySpan<int>(sizes, sizeCount).ToArray(),
                new ReadOnlySpan<int>(tolerances, toleranceCount).ToArray(),
                targetDegree);
            return RunClustering(data, outLabels, n, dim, new RaCoNNParameters
            {
                Neighbors = neighbors,
                MinPoints = minPoints,
                Weighting = (EdgeWeighting)weighting,
                MapEquation = new MapEquationParameters { RandomSeed = randomSeed == null ? null : *randomSeed },
            });
        }
        catch
        {
            return -2;
        }
    }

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
            var counts = Clusterer.CompareGraphEdges(ReadData(data, n, dim), k, managedLabels, t);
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

            var stats = Clusterer.GetRankDifferenceStatistics(ReadData(data, n, dim), k, managedLabels,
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

    private static int ClusterFixed(double* data, int* outLabels, int n, int dim, (int K, int T) pair, int minPoints,
        EdgeWeighting weighting, NeighborGraphType graphType, int? randomSeed = null)
    {
        if (!ValidClusteringInput(data, outLabels, n, dim, minPoints, weighting) ||
            pair.K <= 0 || pair.T < 0 || !Enum.IsDefined(graphType))
            return -1;

        try
        {
            return RunClustering(data, outLabels, n, dim, new RaCoNNParameters
            {
                Neighbors = NeighborParameters.Fixed(pair),
                MinPoints = minPoints,
                Weighting = weighting,
                GraphType = graphType,
                MapEquation = new MapEquationParameters { RandomSeed = randomSeed },
            });
        }
        catch
        {
            return -2;
        }
    }

    private static bool ValidClusteringInput(double* data, int* outLabels, int n, int dim, int minPoints,
        EdgeWeighting weighting) =>
        data != null && outLabels != null && n >= 0 && dim >= 0 && (long)n * dim <= int.MaxValue &&
        minPoints > 0 && Enum.IsDefined(weighting);

    private static int RunClustering(double* data, int* outLabels, int n, int dim, RaCoNNParameters parameters)
    {
        var result = new Clusterer(parameters).Cluster(ReadData(data, n, dim));
        result.Labels.AsSpan().CopyTo(new Span<int>(outLabels, n));
        return 0;
    }

    private static double[][] ReadData(double* data, int n, int dim)
    {
        var managedData = new double[n][];
        for (int i = 0; i < n; i++)
            managedData[i] = new ReadOnlySpan<double>(data + i * dim, dim).ToArray();
        return managedData;
    }
}
