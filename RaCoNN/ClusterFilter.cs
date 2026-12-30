namespace RaCoNN;

internal static class ClusterFilter
{
    internal static void Apply(Span<int> labels, int minPoints)
    {
        if (minPoints <= 1) return;

        var counts = new Dictionary<int, int>();

        foreach (var label in labels)
        {
            if (label < 0) continue; // preserve existing noise labels
            counts[label] = counts.TryGetValue(label, out var c) ? c + 1 : 1;
        }

        for (int i = 0; i < labels.Length; i++)
        {
            var label = labels[i];
            if (label >= 0 && counts[label] < minPoints)
                labels[i] = -1;
        }
    }
}
