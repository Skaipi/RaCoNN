using RaCoNN;

namespace MapMinimizer.Tests;

[TestClass]
public class ContiguousInputTests
{
    [TestMethod]
    public void RowCountTimesWidthCannotWrapAroundToAnEmptyBuffer()
    {
        Assert.ThrowsException<ArgumentException>(() => new NeighborSearch(ReadOnlyMemory<double>.Empty, 1 << 30, 4));
    }

    [DataTestMethod]
    [DataRow(3)] // KD-tree
    [DataRow(4)] // HNSW
    public void BothLayoutsExcludeTheQueryByIndexEvenWhenCoordinatesCoincide(int dimensions)
    {
        double[][] rows = Enumerable.Range(0, 5).Select(_ => new double[dimensions]).ToArray();
        rows[2][^1] = 2;
        rows[3][^1] = 3;
        rows[4][^1] = 3;
        rows[4][0] = 6;
        double[] coordinates = rows.SelectMany(row => row).ToArray();

        var jagged = new NeighborSearch(rows);
        var contiguous = new NeighborSearch(coordinates, rows.Length, dimensions);
        int[] expected = [1, 0, 3, 2, 3];
        CollectionAssert.AreEqual(expected, jagged.FindNeighbors(1).SelectMany(row => row).ToArray());
        CollectionAssert.AreEqual(expected, contiguous.FindNeighbors(1).SelectMany(row => row).ToArray());
    }
}
