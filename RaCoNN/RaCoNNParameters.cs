using MapMinimizer;

namespace RaCoNN;

/// <summary>Configuration for rank-consistent neighbor clustering.</summary>
public sealed class RaCoNNParameters
{
    public required NeighborParameters Neighbors { get; init; }
    public int MinPoints { get; init; } = 20;
    public EdgeWeighting Weighting { get; init; } = EdgeWeighting.Unit;
    public NeighborGraphType GraphType { get; init; } = NeighborGraphType.Ranked;
    public MapEquationParameters MapEquation { get; init; } = new();

    internal void Validate()
    {
        ArgumentNullException.ThrowIfNull(Neighbors);
        ArgumentNullException.ThrowIfNull(MapEquation);
        if (MinPoints <= 0) throw new ArgumentOutOfRangeException(nameof(MinPoints));
        if (!Enum.IsDefined(Weighting)) throw new ArgumentOutOfRangeException(nameof(Weighting));
        if (!Enum.IsDefined(GraphType)) throw new ArgumentOutOfRangeException(nameof(GraphType));
        if (Neighbors.AutomaticSelection != null && GraphType != NeighborGraphType.Ranked)
            throw new ArgumentException("Automatic selection requires the ranked graph.", nameof(GraphType));
    }
}
