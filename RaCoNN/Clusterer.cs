using MapMinimizer;

namespace RaCoNN;

/// <summary>Builds a neighbor graph and clusters it using the hierarchical map equation.</summary>
public sealed class Clusterer
{
    private readonly RaCoNNParameters parameters;
    private readonly MapEquationOptimizer optimizer;

    public Clusterer(RaCoNNParameters parameters)
    {
        ArgumentNullException.ThrowIfNull(parameters);
        parameters.Validate();
        this.parameters = parameters;
        optimizer = new MapEquationOptimizer(parameters.MapEquation);
    }

    /// <summary>Clusters the input rows and labels communities smaller than MinPoints as noise.</summary>
    public RaCoNNResult Cluster(double[][] data)
    {
        var search = new NeighborSearch(data);
        var labels = new int[search.Count];
        var selected = Cluster(search, labels);
        return new RaCoNNResult(labels, selected);
    }

    internal (int K, int T) Cluster(NeighborSearch search, Span<int> labels)
    {
        if (labels.Length != search.Count)
            throw new ArgumentException("Expected one assignment per data row.", nameof(labels));

        var (graph, selected) = BuildGraph(search);
        optimizer.Optimize(graph).CopyCoarsestAssignmentsTo(labels);
        ClusterFilter.Apply(labels, parameters.MinPoints);
        return selected;
    }

    internal (UndirectedGraph Graph, (int K, int T) Parameters) BuildGraph(double[][] data) =>
        BuildGraph(new NeighborSearch(data));

    private (UndirectedGraph Graph, (int K, int T) Parameters) BuildGraph(NeighborSearch search)
    {
        var neighbors = parameters.Neighbors;
        var automatic = neighbors.AutomaticSelection;
        var ranks = new NeighborRanks(search, automatic?.GetSearchSize(search.Count) ?? neighbors.FixedPair.K);
        var selected = automatic?.Select(ranks) ?? neighbors.FixedPair;
        return (GraphBuilder.Build(ranks, selected, parameters.GraphType, parameters.Weighting), selected);
    }

    /// <summary>
    /// Compares undirected kNN, mutual kNN, and rank-consistent edge counts using one neighbor search.
    /// Equal reference labels count as intra-cluster edges, and edge weights are ignored.
    /// </summary>
    public static GraphEdgeComparison CompareGraphEdges(double[][] data, int k, int[] labels, int threshold = 2)
    {
        ArgumentNullException.ThrowIfNull(labels);
        return GraphDiagnostics.CompareEdges(new NeighborSearch(data), k, labels, threshold);
    }

    /// <summary>
    /// Counts rank differences over reciprocal k-nearest-neighbor pairs. Optional labels split the counts
    /// by whether the endpoint labels match. An optional threshold keeps differences at most that value.
    /// </summary>
    public static RankDifferenceStatistics GetRankDifferenceStatistics(
        double[][] data, int k, int[]? labels = null, int? threshold = null) =>
        GraphDiagnostics.CountRankDifferences(new NeighborSearch(data), k, labels, threshold);
}
