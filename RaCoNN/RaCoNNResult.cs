namespace RaCoNN;

/// <summary>Flat cluster assignments and the graph parameters used for the run.</summary>
public sealed class RaCoNNResult
{
    /// <summary>Cluster labels in input order. Noise is labeled -1.</summary>
    public int[] Labels { get; }

    /// <summary>The fixed or selected (k, T) pair. Automatic mode returns (0, 0) for fewer than two points.</summary>
    public (int K, int T) Parameters { get; }

    internal RaCoNNResult(int[] labels, (int K, int T) parameters)
    {
        Labels = labels;
        Parameters = parameters;
    }
}
