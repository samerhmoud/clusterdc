// Runs the original C# KDE on a CSV of points and writes its outputs for
// tests/test_kde_csharp.py.
//
// usage: KdeRef <points.csv> <scott|robust|local> <out_prefix> [nx] [k]
//   points.csv  header line then "x,y" rows
//   writes <out_prefix>_grid.csv (gx row, gy row, bandwidth scale),
//          <out_prefix>_density.csv (ny rows × nx), <out_prefix>_points.csv

using System.Globalization;
using KDE;

var inv = CultureInfo.InvariantCulture;
string path = args[0], mode = args[1], prefix = args[2];
int? n = args.Length > 3 && int.Parse(args[3], inv) > 0 ? int.Parse(args[3], inv) : null;
int k = args.Length > 4 ? int.Parse(args[4], inv) : -1;

var pts = File.ReadLines(path).Skip(1)
    .Where(l => l.Trim().Length > 0)
    .Select(l => l.Split(','))
    .Select(p => new Point2D(double.Parse(p[0], inv), double.Parse(p[1], inv)))
    .ToArray();

KdeResult res = mode == "local"
    ? KdeEstimator.LocalKde(pts, new LocalKdeOptions { Nx = n, Ny = n, NumNeighbors = k })
    : KdeEstimator.GlobalKde(pts, new GlobalKdeOptions { Nx = n, Ny = n, UseRobustBandwidth = mode == "robust" });

string Fmt(double v) => v.ToString("R", inv);

File.WriteAllLines(prefix + "_grid.csv", new[]
{
    string.Join(",", res.GridX.Select(Fmt)),
    string.Join(",", res.GridY.Select(Fmt)),
    Fmt(res.BandwidthScale),
});

var dens = new List<string>();
for (int iy = 0; iy < res.GridYNum; iy++)
{
    var row = new string[res.GridXNum];
    for (int ix = 0; ix < res.GridXNum; ix++) row[ix] = Fmt(res.Density[ix, iy]);
    dens.Add(string.Join(",", row));
}
File.WriteAllLines(prefix + "_density.csv", dens);

var fi = KdeUtilities.InterpolateDensityAtPoints(res, pts);
File.WriteAllLines(prefix + "_points.csv", fi.Select(Fmt));
