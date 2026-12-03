using MapMinimizer;

namespace RKNNC;

public class RKNNC
{
    private readonly int minPoints;
    private readonly UndirectedGraph graph;

    public RKNNC(double[][] data, int k, int t = 2, int minPoints = 20)
        : this(data, k, EdgeWeighting.Unit, t, minPoints)
    {
    }

    public RKNNC(double[][] data, int k, EdgeWeighting weighting, int t = 2, int minPoints = 20)
        : this(data, k, NeighborGraphType.Ranked, t, minPoints, weighting)
    {
    }

    /// <summary>
    /// Builds the selected neighbor graph. The rank threshold and edge weighting only affect the ranked graph.
    /// </summary>
    public RKNNC(double[][] data, int k, NeighborGraphType graphType, int t = 2, int minPoints = 20,
        EdgeWeighting weighting = EdgeWeighting.Unit)
    {
        if (data == null) throw new ArgumentNullException(nameof(data));
        if (k <= 0) throw new ArgumentOutOfRangeException(nameof(k));
        if (t < 0) throw new ArgumentOutOfRangeException(nameof(t));
        if (minPoints <= 0) throw new ArgumentOutOfRangeException(nameof(minPoints));
        if (!Enum.IsDefined(weighting)) throw new ArgumentOutOfRangeException(nameof(weighting));
        if (!Enum.IsDefined(graphType)) throw new ArgumentOutOfRangeException(nameof(graphType));

        this.minPoints = minPoints;

        var neighborSearch = new NeighborSearch(data);
        var graphBuilder = new GraphBuilder(neighborSearch);
        graph = graphBuilder.Build(k, graphType, t, weighting);
    }

    /// <summary>
    /// Runs map-equation optimization and labels clusters smaller than minPoints as noise.
    /// </summary>
    public int[] Cluster() => Cluster(randomSeed: null);

    /// <summary>
    /// Runs map-equation optimization with an optional fixed seed and applies the minimum cluster size.
    /// </summary>
    public int[] Cluster(int? randomSeed)
    {
        var optimizer = new MapEquationOptimizer(new MapEquationParameters { RandomSeed = randomSeed });
        var assignments = optimizer.Optimize(graph).GetCoarsestAssignments();
        return ClusterFilter.Apply(assignments, minPoints);
    }

    /// <summary>
    /// Compatibility entry point for <see cref="Cluster()"/>.
    /// </summary>
    public int[] GetClusterAssignments() => Cluster();

    /// <summary>
    /// Compares undirected kNN, mutual kNN, and rank-consistent edge counts using one neighbor search,
    /// without running clustering. Edge weights are ignored.
    /// </summary>
    /// <param name="data">Input points in row order.</param>
    /// <param name="k">Number of neighbors to consider, capped at the number of other points.</param>
    /// <param name="labels">One reference label per point. All labels, including -1, are treated equally.</param>
    /// <param name="threshold">Inclusive rank-difference cutoff for the rank-consistent graph.</param>
    public static GraphEdgeComparison CompareGraphEdges(double[][] data, int k, int[] labels, int threshold = 2)
    {
        ArgumentNullException.ThrowIfNull(data);
        ArgumentNullException.ThrowIfNull(labels);
        if (k <= 0) throw new ArgumentOutOfRangeException(nameof(k));
        if (threshold < 0) throw new ArgumentOutOfRangeException(nameof(threshold));
        if (labels.Length != data.Length)
            throw new ArgumentException("Provide one label per data row.", nameof(labels));

        var graphBuilder = new GraphBuilder(new NeighborSearch(data));
        return graphBuilder.CompareGraphEdges(k, threshold, labels);
    }

    /// <summary>
    /// Counts absolute rank differences over undirected reciprocal k-nearest-neighbor pairs,
    /// without running clustering. An optional threshold keeps only differences at most that value.
    /// </summary>
    /// <param name="data">Input points in row order.</param>
    /// <param name="k">Number of neighbors to consider, capped at the number of other points.</param>
    /// <param name="labels">Optional reference label for each point. All label values are treated equally.</param>
    /// <param name="threshold">Optional inclusive rank-difference cutoff. Null counts all reciprocal pairs.</param>
    public static RankDifferenceStatistics GetRankDifferenceStatistics(
        double[][] data, int k, int[]? labels = null, int? threshold = null)
    {
        ArgumentNullException.ThrowIfNull(data);
        if (k <= 0) throw new ArgumentOutOfRangeException(nameof(k));
        if (threshold < 0) throw new ArgumentOutOfRangeException(nameof(threshold));
        if (labels != null && labels.Length != data.Length)
            throw new ArgumentException("Provide one label per data row.", nameof(labels));

        var graphBuilder = new GraphBuilder(new NeighborSearch(data));
        return graphBuilder.GetRankDifferenceStatistics(k, threshold ?? int.MaxValue, labels);
    }
}
