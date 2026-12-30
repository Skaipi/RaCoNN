using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using MapMinimizer;
using SharpBind;

namespace RaCoNN.Python;

/// <summary>Clustering and graph diagnostics on contiguous matrices of row vectors.</summary>
public static class RaCoNNExports
{
    /// <summary>Cluster rows with fixed neighbor parameters.</summary>
    /// <param name="data">Read-only float64 matrix.</param>
    /// <param name="labels">Writable int32 assignment vector.</param>
    /// <param name="k">Neighborhood size.</param>
    /// <param name="threshold">Maximum rank difference.</param>
    /// <param name="minPoints">Minimum cluster size.</param>
    /// <param name="weighting">Edge weighting code.</param>
    /// <param name="graphType">Neighbor graph code.</param>
    /// <param name="hasSeed">Use a fixed optimizer seed.</param>
    /// <param name="seed">Signed optimizer seed.</param>
    [PythonExport]
    public static void ClusterFixed(Tensor<double> data, TensorView<int> labels, int k, int threshold,
        int minPoints, int weighting, int graphType, bool hasSeed, int seed)
    {
        Cluster(data, labels, new RaCoNNParameters
        {
            Neighbors = NeighborParameters.Fixed((k, threshold)),
            MinPoints = minPoints,
            Weighting = (EdgeWeighting)weighting,
            GraphType = (NeighborGraphType)graphType,
            MapEquation = new MapEquationParameters { RandomSeed = hasSeed ? seed : null },
        });
    }

    /// <summary>Select neighbor parameters and cluster the resulting ranked graph.</summary>
    /// <param name="data">Read-only float64 matrix.</param>
    /// <param name="labels">Writable int32 assignment vector.</param>
    /// <param name="sizes">Candidate neighborhood sizes.</param>
    /// <param name="tolerances">Candidate rank tolerances.</param>
    /// <param name="targetDegree">Target mean graph degree.</param>
    /// <param name="minPoints">Minimum cluster size.</param>
    /// <param name="weighting">Edge weighting code.</param>
    /// <param name="hasSeed">Use a fixed optimizer seed.</param>
    /// <param name="seed">Signed optimizer seed.</param>
    [PythonExport]
    public static void ClusterAutomatic(Tensor<double> data, TensorView<int> labels, int[] sizes,
        int[] tolerances, double targetDegree, int minPoints, int weighting, bool hasSeed, int seed)
    {
        Cluster(data, labels, new RaCoNNParameters
        {
            Neighbors = NeighborParameters.Automatic(sizes, tolerances, targetDegree),
            MinPoints = minPoints,
            Weighting = (EdgeWeighting)weighting,
            MapEquation = new MapEquationParameters { RandomSeed = hasSeed ? seed : null },
        });
    }

    private static void Cluster(Tensor<double> data, TensorView<int> labels, RaCoNNParameters parameters)
    {
        var search = Search(data);
        if (labels.Shape.Length != 1) throw new ArgumentException("Expected an assignment vector.", nameof(labels));
        var destination = labels.AsSpan();
        RequireDisjoint(data.Memory.Span, destination);
        new Clusterer(parameters).Cluster(search, destination);
    }

    /// <summary>Return intra- and inter-cluster counts for kNN, reciprocal kNN and ranked graphs.</summary>
    /// <param name="data">Copied row-major coordinates.</param>
    /// <param name="rows">Number of points.</param>
    /// <param name="dimensions">Coordinates per point.</param>
    /// <param name="labels">One int32 label per row.</param>
    /// <param name="k">Neighborhood size.</param>
    /// <param name="threshold">Maximum rank difference.</param>
    [PythonExport]
    public static long[] CompareGraphEdges(double[] data, int rows, int dimensions, int[] labels, int k, int threshold)
    {
        var search = new NeighborSearch(data, rows, dimensions);
        var counts = GraphDiagnostics.CompareEdges(search, k, labels, threshold);
        return [
            counts.Knn.IntraCluster, counts.Knn.InterCluster,
            counts.ReciprocalKnn.IntraCluster, counts.ReciprocalKnn.InterCluster,
            counts.Ranked.IntraCluster, counts.Ranked.InterCluster,
        ];
    }

    /// <summary>Return rank histograms and within-cluster totals in ascending label order.</summary>
    /// <param name="data">Copied row-major coordinates.</param>
    /// <param name="rows">Number of points.</param>
    /// <param name="dimensions">Coordinates per point.</param>
    /// <param name="labels">Optional reference label per row.</param>
    /// <param name="k">Neighborhood size.</param>
    /// <param name="threshold">Maximum rank difference, or -1 for no cutoff.</param>
    [PythonExport]
    public static Dictionary<string, IEnumerable<long>?> RankDifferences(
        double[] data, int rows, int dimensions, int[]? labels, int k, int threshold)
    {
        var search = new NeighborSearch(data, rows, dimensions);
        var stats = GraphDiagnostics.CountRankDifferences(search, k, labels, threshold == -1 ? null : threshold);
        var totals = stats.PerCluster?.OrderBy(pair => pair.Key).Select(pair => pair.Value).ToArray();
        return new()
        {
            ["histogram"] = stats.Histogram,
            ["intra_cluster_histogram"] = stats.IntraClusterHistogram,
            ["inter_cluster_histogram"] = stats.InterClusterHistogram,
            ["cluster_edge_counts"] = totals?.Select(t => t.EdgeCount),
            ["cluster_rank_difference_sums"] = totals?.Select(t => t.RankDifferenceSum),
        };
    }

    private static NeighborSearch Search(Tensor<double> data)
    {
        if (data.Shape.Length != 2 || !data.IsContiguous)
            throw new ArgumentException("Expected a contiguous matrix.", nameof(data));

        // The HNSW distance callback needs memory that can be captured for this call.
        return new NeighborSearch(data.Memory, checked((int)data.Shape[0]), checked((int)data.Shape[1]));
    }

    private static void RequireDisjoint(ReadOnlySpan<double> input, Span<int> output)
    {
        if (input.IsEmpty || output.IsEmpty) return;

        // A matrix may fit in a span of doubles but exceed the length limit of a byte span.
        nint offset = Unsafe.ByteOffset(
            ref Unsafe.As<double, byte>(ref MemoryMarshal.GetReference(input)),
            ref Unsafe.As<int, byte>(ref MemoryMarshal.GetReference(output)));
        if (offset < input.Length * (long)sizeof(double) && offset > -output.Length * (long)sizeof(int))
            throw new ArgumentException("Input and output buffers must be disjoint.");
    }
}
