namespace RaCoNN;

/// <summary>Ordered neighbor lists and reciprocal rank lookups shared by graph operations.</summary>
internal sealed class NeighborRanks
{
    private readonly int[][] neighbors;
    private readonly Dictionary<int, int>[] ranks;

    internal int NodeCount { get; }
    internal int Size { get; }

    internal NeighborRanks(NeighborSearch search, int size)
    {
        NodeCount = search.Count;
        Size = Math.Clamp(NodeCount - 1, 0, size);
        neighbors = Size == 0 ? [] : search.FindNeighbors(Size);
        ranks = new Dictionary<int, int>[neighbors.Length];
        for (int u = 0; u < neighbors.Length; u++)
        {
            var row = neighbors[u];
            var lookup = new Dictionary<int, int>(row.Length);
            for (int rank = 0; rank < row.Length; rank++)
                lookup[row[rank]] = rank;
            ranks[u] = lookup;
        }
    }

    internal IEnumerable<(int Source, int Target, int SourceRank, int TargetRank)> Pairs(
        int size, bool includeOneWay = false)
    {
        for (int u = 0; u < neighbors.Length; u++)
        {
            var row = neighbors[u];
            int count = Math.Min(row.Length, size);
            for (int rank = 0; rank < count; rank++)
            {
                int v = row[rank];
                if (v == u || (!includeOneWay && v > u)) continue;

                // Emit each mutual pair once. One-way pairs have no reverse rank.
                if (ranks[v].TryGetValue(u, out int reverseRank) && reverseRank < size)
                {
                    if (v < u) yield return (u, v, rank, reverseRank);
                }
                else if (includeOneWay)
                {
                    yield return (u, v, rank, -1);
                }
            }
        }
    }
}
