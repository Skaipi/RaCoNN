using HNSWIndex;
using RaCoNN.KDTrees;

namespace RaCoNN;

/// <summary>
/// Finds neighbors in search order, using original data indices as point IDs.
/// </summary>
internal sealed class NeighborSearch
{
    private readonly double[][]? rows;
    private readonly ReadOnlyMemory<double> coordinates;
    private readonly int dimensions;

    internal int Count { get; }

    internal NeighborSearch(double[][] data)
    {
        ArgumentNullException.ThrowIfNull(data);
        rows = data;
        Count = data.Length;
        if (data.Length == 0) return;

        if (data[0] == null) throw new ArgumentException("Data rows cannot be null.", nameof(data));
        dimensions = data[0].Length;

        if (dimensions == 0) throw new ArgumentException("Data rows must contain at least one coordinate.", nameof(data));

        for (int i = 1; i < data.Length; i++)
        {
            if (data[i] == null || data[i].Length != dimensions)
                throw new ArgumentException("Data rows must be non-null and have equal dimensions.", nameof(data));
        }
    }

    internal NeighborSearch(ReadOnlyMemory<double> coordinates, int count, int dimensions)
    {
        if (count < 0 || dimensions < 0 || (count > 0 && dimensions == 0) ||
            (long)count * dimensions != coordinates.Length)
            throw new ArgumentException("Coordinates must match the row count and width.", nameof(coordinates));

        this.coordinates = coordinates;
        this.dimensions = dimensions;
        Count = count;
    }

    internal int EffectiveSize(int requested) => Math.Clamp(Count - 1, 0, requested);

    private ReadOnlySpan<double> FlatRow(ReadOnlySpan<double> data, int index) => data.Slice(index * dimensions, dimensions);

    internal int[][] FindNeighbors(int neighborCount)
    {
        return dimensions <= 3
            ? FindKDTreeNeighbors(neighborCount)
            : FindHNSWNeighbors(neighborCount);
    }

    private int[][] FindKDTreeNeighbors(int neighborCount)
    {
        var data = coordinates.Span;
        var tree = rows == null ? new KDTree<double>(data, dimensions) : new KDTree<double>(rows);
        var results = new int[Count][];

        for (int i = 0; i < Count; i++)
        {
            results[i] = new int[neighborCount];
            var point = rows == null ? FlatRow(data, i) : rows[i];
            tree.NearestNeighbors(point, results[i], excludedIndex: i);
        }
        return results;
    }

    private int[][] FindHNSWNeighbors(int neighborCount)
    {
        var parameters = new HNSWParameters<double>
        {
            CollectionSize = Count,
            MinNN = 50,
            MaxCandidates = 200,
            AllowRemovals = false,
        };
        var index = new HNSWIndex<int, double>(Distance, parameters);

        // Single-threaded insertion keeps IDs in original data order.
        //TODO: implement multi-threaded version for large datasets.
        for (int i = 0; i < Count; i++) index.Add(i);

        var results = new int[Count][];
        for (int i = 0; i < Count; i++)
        {
            var candidates = index.KnnQuery(i, neighborCount + 1);
            var neighbors = new int[neighborCount];
            int found = 0;
            foreach (var candidate in candidates)
            {
                if (candidate.Id == i) continue;
                neighbors[found++] = candidate.Id;
                if (found == neighborCount) break;
            }
            results[i] = found == neighborCount ? neighbors : neighbors[..found];
        }
        return results;
    }

    private double Distance(int first, int second)
    {
        if (rows != null) return L2(rows[first], rows[second]);

        var data = coordinates.Span;
        return L2(FlatRow(data, first), FlatRow(data, second));
    }

    //TODO: Wait for built-in squared euclidean distance in hnsw and remove this function
    private static double L2(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
    {
        double sum = 0;
        for (int i = 0; i < a.Length; i++)
        {
            var diff = a[i] - b[i];
            sum += diff * diff;
        }
        return Math.Sqrt(sum);
    }
}
