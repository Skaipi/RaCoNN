namespace RaCoNN;

/// <summary>Specifies a fixed (k, T) pair or a degree-targeting search for that pair.</summary>
public sealed class NeighborParameters
{
    internal (int K, int T) FixedPair { get; }
    internal AutomaticNeighborSelection? AutomaticSelection { get; }

    private NeighborParameters((int K, int T) fixedPair, AutomaticNeighborSelection? automaticSelection)
    {
        FixedPair = fixedPair;
        AutomaticSelection = automaticSelection;
    }

    /// <summary>Uses the supplied neighborhood size and inclusive rank-difference cutoff.</summary>
    public static NeighborParameters Fixed((int K, int T) parameters)
    {
        if (parameters.K <= 0) throw new ArgumentOutOfRangeException(nameof(parameters), "k must be positive.");
        if (parameters.T < 0) throw new ArgumentOutOfRangeException(nameof(parameters), "T must be nonnegative.");
        return new NeighborParameters(parameters, null);
    }

    /// <summary>Selects (k, T) using the prescribed mean degree and candidate sets.</summary>
    /// <param name="neighborhoodSizes">Positive candidate sizes, each smaller than the dataset for n >= 2.</param>
    /// <param name="rankTolerances">Nonnegative candidate rank tolerances.</param>
    /// <param name="targetDegree">Positive, finite target mean degree.</param>
    public static NeighborParameters Automatic(IEnumerable<int> neighborhoodSizes, IEnumerable<int> rankTolerances,
        double targetDegree = 8.0) =>
        new(default, new AutomaticNeighborSelection(neighborhoodSizes, rankTolerances, targetDegree));
}
