namespace RaCoNN;

/// <summary>
/// Determines which neighbor pairs are connected before map-equation optimization.
/// </summary>
public enum NeighborGraphType
{
    /// <summary>Reciprocal pairs whose rank difference meets the threshold.</summary>
    Ranked = 0,

    /// <summary>Pairs where either point selects the other as a neighbor, with unit weights.</summary>
    Knn = 1,

    /// <summary>All mutually selected pairs, with unit weights.</summary>
    ReciprocalKnn = 2,
}
