namespace RaCoNN;

/// <summary>Chooses the smallest tolerance and size that reach the attainable target edge count.</summary>
internal sealed class AutomaticNeighborSelection
{
    private readonly int[] neighborhoodSizes;
    private readonly int[] tolerances;
    private readonly double targetDegree;

    internal AutomaticNeighborSelection(IEnumerable<int> neighborhoodSizes, IEnumerable<int> rankTolerances,
        double targetDegree)
    {
        ArgumentNullException.ThrowIfNull(neighborhoodSizes);
        ArgumentNullException.ThrowIfNull(rankTolerances);
        if (!double.IsFinite(targetDegree) || targetDegree <= 0)
            throw new ArgumentOutOfRangeException(nameof(targetDegree));

        this.neighborhoodSizes = neighborhoodSizes.Distinct().Order().ToArray();
        if (this.neighborhoodSizes.Length == 0 || this.neighborhoodSizes[0] <= 0)
            throw new ArgumentOutOfRangeException(nameof(neighborhoodSizes), "Provide positive neighborhood sizes.");

        tolerances = rankTolerances.Distinct().Order().ToArray();
        if (tolerances.Length == 0 || tolerances[0] < 0)
            throw new ArgumentOutOfRangeException(nameof(rankTolerances), "Provide nonnegative rank tolerances.");

        this.targetDegree = targetDegree;
    }

    internal int GetSearchSize(int nodeCount)
    {
        if (nodeCount < 2) return 0;
        if (neighborhoodSizes[^1] >= nodeCount)
            throw new ArgumentOutOfRangeException(nameof(neighborhoodSizes),
                "Neighborhood sizes must be smaller than the number of points.");
        return neighborhoodSizes[^1];
    }

    internal (int K, int T) Select(NeighborRanks ranks)
    {
        if (ranks.Size == 0) return (0, 0);

        int maxTolerance = tolerances[^1];
        var countsByDifference = new long[ranks.Size];
        long attainableEdges = 0;
        foreach (var (_, _, rankUV, rankVU) in ranks.Pairs(ranks.Size))
        {
            int difference = Math.Abs(rankUV - rankVU);
            if (difference > maxTolerance) continue;
            countsByDifference[difference]++;
            attainableEdges++;
        }

        // The largest candidates retain the most edges. Cap the target at that count, then
        // find the first tolerance at the largest size, followed by the first size at that tolerance.
        double requiredEdges = Math.Min((ranks.NodeCount / 2.0) * targetDegree, attainableEdges);
        int tolerance = FirstCandidateReaching(tolerances, countsByDifference, requiredEdges);
        var countsByRequiredSize = new long[ranks.Size + 1];
        foreach (var (_, _, rankUV, rankVU) in ranks.Pairs(ranks.Size))
            if (Math.Abs(rankUV - rankVU) <= tolerance)
                countsByRequiredSize[Math.Max(rankUV, rankVU) + 1]++;

        int size = FirstCandidateReaching(neighborhoodSizes, countsByRequiredSize, requiredEdges);
        return (size, tolerance);
    }

    private static int FirstCandidateReaching(int[] candidates, long[] counts, double requiredEdges)
    {
        long edges = 0;
        int bin = 0;
        foreach (int candidate in candidates)
        {
            while (bin < counts.Length && bin <= candidate)
                edges += counts[bin++];
            if (edges >= requiredEdges) return candidate;
        }

        throw new InvalidOperationException("The graph candidates do not reach the attainable edge count.");
    }
}
