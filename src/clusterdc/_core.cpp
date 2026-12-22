// clusterdc._core — compiled kernels for ClusterDC.
//
// Every function here has a NumPy twin in clusterdc/_geometry.py or
// clusterdc/kde.py with identical semantics; tests/test_backend_parity.py
// checks the two against each other.
//
// Parallelism uses std::thread only (no OpenMP) so that binary wheels carry no
// runtime-library dependency on any platform.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <thread>
#include <tuple>
#include <vector>

namespace py = pybind11;

using darr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using iarr = py::array_t<int32_t, py::array::c_style | py::array::forcecast>;

namespace {

// ── threading ────────────────────────────────────────────────────────────────

std::atomic<int> g_num_threads{0};  // 0 = use all hardware threads

int max_threads() {
    const int requested = g_num_threads.load();
    if (requested > 0) return requested;
    const unsigned hw = std::thread::hardware_concurrency();
    return hw == 0 ? 1 : static_cast<int>(hw);
}

// Runs f(begin, end, thread_index) over [0, n) split into contiguous chunks.
// Work items below min_per_thread per thread are not worth a thread.
template <class F>
int parallel_for(int64_t n, int64_t min_per_thread, F&& f) {
    if (n <= 0) return 0;
    int64_t nt = std::min<int64_t>(max_threads(), std::max<int64_t>(1, n / std::max<int64_t>(1, min_per_thread)));
    if (nt <= 1) {
        f(int64_t{0}, n, 0);
        return 1;
    }
    const int64_t chunk = (n + nt - 1) / nt;
    nt = (n + chunk - 1) / chunk;
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nt - 1));
    for (int64_t t = 1; t < nt; ++t) {
        const int64_t b = t * chunk;
        const int64_t e = std::min(n, b + chunk);
        workers.emplace_back([&f, b, e, t] { f(b, e, static_cast<int>(t)); });
    }
    f(int64_t{0}, std::min(n, chunk), 0);
    for (auto& w : workers) w.join();
    return static_cast<int>(nt);
}

// ── geometry primitives ──────────────────────────────────────────────────────

// Ray-casting point-in-polygon. Points exactly on an edge count as outside.
inline bool pip(double px, double py, const double* xs, const double* ys, int n) {
    bool inside = false;
    for (int i = 0, j = n - 1; i < n; j = i++) {
        if (((ys[i] > py) != (ys[j] > py)) &&
            (px < (xs[j] - xs[i]) * (py - ys[i]) / (ys[j] - ys[i]) + xs[i]))
            inside = !inside;
    }
    return inside;
}

struct BBox {
    double xmin, xmax, ymin, ymax;
    bool contains(double x, double y) const {
        return !(x < xmin || x > xmax || y < ymin || y > ymax);
    }
};

inline BBox compute_bbox(const double* xs, const double* ys, int n) {
    BBox b{xs[0], xs[0], ys[0], ys[0]};
    for (int i = 1; i < n; ++i) {
        b.xmin = std::min(b.xmin, xs[i]);
        b.xmax = std::max(b.xmax, xs[i]);
        b.ymin = std::min(b.ymin, ys[i]);
        b.ymax = std::max(b.ymax, ys[i]);
    }
    return b;
}

inline double point_to_segment_dist(double px, double py, double x0, double y0, double x1, double y1) {
    const double vx = x1 - x0, vy = y1 - y0;
    const double wx = px - x0, wy = py - y0;
    const double c1 = wx * vx + wy * vy;
    const double c2 = vx * vx + vy * vy;
    double cx, cy;
    if (c2 <= 1e-300 || c1 <= 0.0) {
        cx = x0;
        cy = y0;
    } else if (c1 >= c2) {
        cx = x1;
        cy = y1;
    } else {
        const double t = c1 / c2;
        cx = x0 + t * vx;
        cy = y0 + t * vy;
    }
    const double dx = px - cx, dy = py - cy;
    return std::sqrt(dx * dx + dy * dy);
}

inline double boundary_distance(double px, double py, const double* xs, const double* ys, int n) {
    double d_min = std::numeric_limits<double>::infinity();
    for (int i = 0, j = n - 1; i < n; j = i++) {
        const double d = point_to_segment_dist(px, py, xs[j], ys[j], xs[i], ys[i]);
        if (d < d_min) d_min = d;
    }
    return d_min;
}

// Outer contains inner: inner bounding box inside outer bounding box and every
// inner vertex except the closing duplicate strictly inside outer.
inline bool poly_contains_raw(const double* ox, const double* oy, int on, const BBox& ob,
                              const double* ix, const double* iy, int in_n, const BBox& ib) {
    if (on < 4 || in_n < 4) return false;
    if (ib.xmin < ob.xmin || ib.xmax > ob.xmax || ib.ymin < ob.ymin || ib.ymax > ob.ymax)
        return false;
    for (int i = 0; i < in_n - 1; ++i)
        if (!pip(ix[i], iy[i], ox, oy, on)) return false;
    return true;
}

void check_same_size(const darr& a, const darr& b, const char* what) {
    if (a.size() != b.size()) throw std::invalid_argument(std::string(what) + ": length mismatch");
}

// ── KDE on a regular grid ────────────────────────────────────────────────────
//
// Each sample adds exp(-0.5 * m2) (divided by its own normaliser when the
// kernel is per-point) to every grid node with Mahalanobis² m2 <= cutoff.
// Only nodes inside the kernel's axis-aligned support box (plus one cell) are
// visited; the m2 test decides inclusion, as in the original gather loops.

py::array_t<double> kde_grid(darr px_, darr py_, darr gx_, darr gy_, darr a_, darr b_, darr c_,
                             darr norm_, double scale, double cutoff) {
    check_same_size(px_, py_, "kde_grid points");
    const int64_t n = px_.size();
    const int64_t nx = gx_.size(), ny = gy_.size();
    const bool per_point = a_.size() == n && n != 1;
    if (!per_point && (a_.size() != 1 || b_.size() != 1 || c_.size() != 1))
        throw std::invalid_argument("kde_grid: kernel arrays must have length 1 or N");
    if (per_point && (b_.size() != n || c_.size() != n || norm_.size() != n))
        throw std::invalid_argument("kde_grid: per-point kernel arrays must all have length N");
    if (nx < 2 || ny < 2) throw std::invalid_argument("kde_grid: grid needs >= 2 nodes per axis");

    py::array_t<double> out({ny, nx});
    double* res = out.mutable_data();
    std::fill(res, res + nx * ny, 0.0);
    if (n == 0) return out;

    const double *px = px_.data(), *py = py_.data(), *gx = gx_.data(), *gy = gy_.data();
    const double *A = a_.data(), *B = b_.data(), *C = c_.data(), *NORM = norm_.data();
    const int64_t G = nx * ny;
    {
        py::gil_scoped_release release;
        const int nt_max = max_threads();
        std::vector<std::vector<double>> partial(static_cast<size_t>(nt_max));
        const int used = parallel_for(n, 512, [&](int64_t b0, int64_t e0, int t) {
            std::vector<double>& acc = partial[static_cast<size_t>(t)];
            acc.assign(static_cast<size_t>(G), 0.0);
            for (int64_t i = b0; i < e0; ++i) {
                const int64_t k = per_point ? i : 0;
                const double a = A[k], b = B[k], c = C[k];
                const double det = a * c - b * b;
                const double c_eff = c > 1e-300 ? c : 1e-300;
                const double a_eff = a > 1e-300 ? a : 1e-300;
                const double x_rad = det > 1e-300 ? std::sqrt(cutoff * c_eff / det) : std::sqrt(cutoff / a_eff);
                const double y_rad = det > 1e-300 ? std::sqrt(cutoff * a_eff / det) : std::sqrt(cutoff / c_eff);
                const double xi = px[i], yi = py[i];
                int64_t ix0 = static_cast<int64_t>(std::lower_bound(gx, gx + nx, xi - x_rad) - gx) - 1;
                int64_t ix1 = static_cast<int64_t>(std::upper_bound(gx, gx + nx, xi + x_rad) - gx) + 1;
                int64_t iy0 = static_cast<int64_t>(std::lower_bound(gy, gy + ny, yi - y_rad) - gy) - 1;
                int64_t iy1 = static_cast<int64_t>(std::upper_bound(gy, gy + ny, yi + y_rad) - gy) + 1;
                ix0 = std::max<int64_t>(ix0, 0);
                iy0 = std::max<int64_t>(iy0, 0);
                ix1 = std::min<int64_t>(ix1, nx);
                iy1 = std::min<int64_t>(iy1, ny);
                const double inv_norm_div = per_point ? NORM[i] : 1.0;
                for (int64_t iy = iy0; iy < iy1; ++iy) {
                    const double dy = gy[iy] - yi;
                    double* row = acc.data() + iy * nx;
                    for (int64_t ix = ix0; ix < ix1; ++ix) {
                        const double dx = gx[ix] - xi;
                        const double m2 = a * dx * dx + 2.0 * b * dx * dy + c * dy * dy;
                        if (m2 <= cutoff) {
                            if (per_point)
                                row[ix] += std::exp(-0.5 * m2) / inv_norm_div;
                            else
                                row[ix] += std::exp(-0.5 * m2);
                        }
                    }
                }
            }
        });
        for (int t = 0; t < used; ++t) {
            const std::vector<double>& acc = partial[static_cast<size_t>(t)];
            for (int64_t g = 0; g < G; ++g) res[g] += acc[static_cast<size_t>(g)];
        }
        for (int64_t g = 0; g < G; ++g) res[g] *= scale;
    }
    return out;
}

// Fan–Marron linear binning: each sample spreads `weight` over the four
// corners of its cell. Indices are clamped to [0, n-2] and fractions to [0, 1].
py::array_t<double> bin_linear(darr px_, darr py_, double x0, double y0, double dx, double dy,
                               int64_t nx, int64_t ny, double weight) {
    check_same_size(px_, py_, "bin_linear");
    if (nx < 2 || ny < 2) throw std::invalid_argument("bin_linear: grid needs >= 2 nodes per axis");
    if (!(dx > 0.0) || !(dy > 0.0)) throw std::invalid_argument("bin_linear: spacing must be positive");
    py::array_t<double> out({ny, nx});
    double* bins = out.mutable_data();
    std::fill(bins, bins + nx * ny, 0.0);
    const double* px = px_.data();
    const double* py = py_.data();
    const int64_t n = px_.size();
    const double inv_dx = 1.0 / dx, inv_dy = 1.0 / dy;
    for (int64_t i = 0; i < n; ++i) {
        const double fx = (px[i] - x0) * inv_dx;
        const double fy = (py[i] - y0) * inv_dy;
        int64_t ix = static_cast<int64_t>(std::floor(fx));
        int64_t iy = static_cast<int64_t>(std::floor(fy));
        ix = std::min<int64_t>(std::max<int64_t>(ix, 0), nx - 2);
        iy = std::min<int64_t>(std::max<int64_t>(iy, 0), ny - 2);
        const double tx = std::min(std::max(fx - static_cast<double>(ix), 0.0), 1.0);
        const double ty = std::min(std::max(fy - static_cast<double>(iy), 0.0), 1.0);
        const int64_t r0 = iy * nx, r1 = (iy + 1) * nx;
        bins[r0 + ix] += (1.0 - tx) * (1.0 - ty) * weight;
        bins[r0 + ix + 1] += tx * (1.0 - ty) * weight;
        bins[r1 + ix] += (1.0 - tx) * ty * weight;
        bins[r1 + ix + 1] += tx * ty * weight;
    }
    return out;
}

// Per-point covariance of k neighbours (ddof = 1) with +1e-10 on the diagonal.
std::tuple<py::array_t<double>, py::array_t<double>, py::array_t<double>> local_covariance_batch(
    darr px_, darr py_, iarr idx_) {
    check_same_size(px_, py_, "local_covariance_batch");
    if (idx_.ndim() != 2 || idx_.shape(0) != px_.size())
        throw std::invalid_argument("local_covariance_batch: idx must be (N, k)");
    const int64_t n = px_.size();
    const int64_t k = idx_.shape(1);
    if (k < 1) throw std::invalid_argument("local_covariance_batch: k must be >= 1");
    py::array_t<double> s00(n), s01(n), s11(n);
    double *r00 = s00.mutable_data(), *r01 = s01.mutable_data(), *r11 = s11.mutable_data();
    const double* px = px_.data();
    const double* py = py_.data();
    const int32_t* idx = idx_.data();
    const double inv_k = 1.0 / static_cast<double>(k);
    const double inv_km1 = 1.0 / static_cast<double>(std::max<int64_t>(k - 1, 1));
    {
        py::gil_scoped_release release;
        parallel_for(n, 2048, [&](int64_t b0, int64_t e0, int) {
            for (int64_t i = b0; i < e0; ++i) {
                const int32_t* row = idx + i * k;
                double mx = 0.0, my = 0.0;
                for (int64_t j = 0; j < k; ++j) {
                    mx += px[row[j]];
                    my += py[row[j]];
                }
                mx *= inv_k;
                my *= inv_k;
                double va = 0.0, vb = 0.0, vc = 0.0;
                for (int64_t j = 0; j < k; ++j) {
                    const double dx = px[row[j]] - mx;
                    const double dy = py[row[j]] - my;
                    va += dx * dx;
                    vb += dx * dy;
                    vc += dy * dy;
                }
                r00[i] = va * inv_km1 + 1e-10;
                r01[i] = vb * inv_km1;
                r11[i] = vc * inv_km1 + 1e-10;
            }
        });
    }
    return {s00, s01, s11};
}

py::array_t<double> bilinear_interp_regular(darr xg_, darr yg_, darr grid_, darr qx_, darr qy_) {
    check_same_size(qx_, qy_, "bilinear_interp_regular");
    const int64_t nx = xg_.size(), ny = yg_.size(), m = qx_.size();
    if (nx < 2 || ny < 2) throw std::invalid_argument("bilinear_interp_regular: grid needs >= 2 nodes per axis");
    if (grid_.size() != nx * ny) throw std::invalid_argument("bilinear_interp_regular: grid must be (ny, nx)");
    const double *xg = xg_.data(), *yg = yg_.data(), *g = grid_.data(), *qx = qx_.data(), *qy = qy_.data();
    py::array_t<double> out(m);
    double* res = out.mutable_data();
    for (int64_t i = 0; i < m; ++i) {
        int64_t ix = static_cast<int64_t>(std::upper_bound(xg, xg + nx, qx[i]) - xg) - 1;
        ix = std::max<int64_t>(0, std::min<int64_t>(ix, nx - 2));
        int64_t iy = static_cast<int64_t>(std::upper_bound(yg, yg + ny, qy[i]) - yg) - 1;
        iy = std::max<int64_t>(0, std::min<int64_t>(iy, ny - 2));
        const double dxc = xg[ix + 1] - xg[ix];
        const double dyc = yg[iy + 1] - yg[iy];
        double tx = dxc > 1e-300 ? (qx[i] - xg[ix]) / dxc : 0.0;
        double ty = dyc > 1e-300 ? (qy[i] - yg[iy]) / dyc : 0.0;
        tx = std::max(0.0, std::min(tx, 1.0));
        ty = std::max(0.0, std::min(ty, 1.0));
        const double v00 = g[iy * nx + ix];
        const double v01 = g[iy * nx + ix + 1];
        const double v10 = g[(iy + 1) * nx + ix];
        const double v11 = g[(iy + 1) * nx + ix + 1];
        res[i] = v00 * (1 - tx) * (1 - ty) + v01 * tx * (1 - ty) + v10 * (1 - tx) * ty + v11 * tx * ty;
    }
    return out;
}

// ── polygon queries ──────────────────────────────────────────────────────────

int64_t count_points_in_polygon(darr px_, darr py_, darr polx_, darr poly_, int64_t max_count) {
    check_same_size(px_, py_, "count_points_in_polygon points");
    check_same_size(polx_, poly_, "count_points_in_polygon polygon");
    const int m = static_cast<int>(polx_.size());
    if (m < 3) return 0;
    const double *px = px_.data(), *py = py_.data(), *polx = polx_.data(), *poly = poly_.data();
    const BBox bb = compute_bbox(polx, poly, m);
    const int64_t n = px_.size();
    int64_t count = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (!bb.contains(px[i], py[i])) continue;
        if (pip(px[i], py[i], polx, poly, m) && ++count >= max_count) return count;
    }
    return count;
}

py::array_t<uint8_t> points_in_polygon(darr px_, darr py_, darr polx_, darr poly_) {
    check_same_size(px_, py_, "points_in_polygon points");
    check_same_size(polx_, poly_, "points_in_polygon polygon");
    const int64_t n = px_.size();
    py::array_t<uint8_t> out(n);
    uint8_t* res = out.mutable_data();
    std::fill(res, res + n, uint8_t{0});
    const int m = static_cast<int>(polx_.size());
    if (m < 3) return out;
    const double *px = px_.data(), *py = py_.data(), *polx = polx_.data(), *poly = poly_.data();
    const BBox bb = compute_bbox(polx, poly, m);
    {
        py::gil_scoped_release release;
        parallel_for(n, 4096, [&](int64_t b0, int64_t e0, int) {
            for (int64_t i = b0; i < e0; ++i)
                if (bb.contains(px[i], py[i])) res[i] = pip(px[i], py[i], polx, poly, m) ? 1 : 0;
        });
    }
    return out;
}

py::array_t<uint8_t> points_in_polygon_batch(darr px_, darr py_, iarr off_, darr xs_, darr ys_) {
    check_same_size(px_, py_, "points_in_polygon_batch points");
    check_same_size(xs_, ys_, "points_in_polygon_batch polygons");
    const int64_t n = px_.size();
    const int64_t k = off_.size() - 1;
    if (k < 0) throw std::invalid_argument("points_in_polygon_batch: offsets must have length K+1");
    py::array_t<uint8_t> out({n, k});
    uint8_t* res = out.mutable_data();
    std::fill(res, res + n * k, uint8_t{0});
    if (k == 0 || n == 0) return out;
    const double *px = px_.data(), *py = py_.data(), *xs = xs_.data(), *ys = ys_.data();
    const int32_t* off = off_.data();
    std::vector<BBox> boxes(static_cast<size_t>(k));
    for (int64_t j = 0; j < k; ++j) {
        const int m = off[j + 1] - off[j];
        if (m >= 3) boxes[static_cast<size_t>(j)] = compute_bbox(xs + off[j], ys + off[j], m);
    }
    {
        py::gil_scoped_release release;
        parallel_for(n, 1024, [&](int64_t b0, int64_t e0, int) {
            for (int64_t i = b0; i < e0; ++i) {
                for (int64_t j = 0; j < k; ++j) {
                    const int m = off[j + 1] - off[j];
                    if (m < 3 || !boxes[static_cast<size_t>(j)].contains(px[i], py[i])) continue;
                    res[i * k + j] = pip(px[i], py[i], xs + off[j], ys + off[j], m) ? 1 : 0;
                }
            }
        });
    }
    return out;
}

py::array_t<double> distance_to_polygon_boundary_batch(darr px_, darr py_, iarr off_, darr xs_, darr ys_) {
    check_same_size(px_, py_, "distance_to_polygon_boundary_batch points");
    check_same_size(xs_, ys_, "distance_to_polygon_boundary_batch polygons");
    const int64_t n = px_.size();
    const int64_t k = off_.size() - 1;
    if (k < 0) throw std::invalid_argument("distance_to_polygon_boundary_batch: offsets must have length K+1");
    py::array_t<double> out({n, k});
    double* res = out.mutable_data();
    std::fill(res, res + n * k, 0.0);
    if (k == 0 || n == 0) return out;
    const double *px = px_.data(), *py = py_.data(), *xs = xs_.data(), *ys = ys_.data();
    const int32_t* off = off_.data();
    {
        py::gil_scoped_release release;
        parallel_for(n, 256, [&](int64_t b0, int64_t e0, int) {
            for (int64_t i = b0; i < e0; ++i) {
                for (int64_t j = 0; j < k; ++j) {
                    const int m = off[j + 1] - off[j];
                    if (m < 3) continue;
                    const double d = boundary_distance(px[i], py[i], xs + off[j], ys + off[j], m);
                    res[i * k + j] = pip(px[i], py[i], xs + off[j], ys + off[j], m) ? d : -d;
                }
            }
        });
    }
    return out;
}

py::array_t<int32_t> mahalanobis_assign(darr px_, darr py_, darr cx_, darr cy_, darr a_, darr b_, darr c_) {
    check_same_size(px_, py_, "mahalanobis_assign points");
    const int64_t n = px_.size(), k = cx_.size();
    if (cy_.size() != k || a_.size() != k || b_.size() != k || c_.size() != k)
        throw std::invalid_argument("mahalanobis_assign: centre arrays must all have length K");
    py::array_t<int32_t> out(n);
    int32_t* res = out.mutable_data();
    const double *px = px_.data(), *py = py_.data(), *cx = cx_.data(), *cy = cy_.data();
    const double *A = a_.data(), *B = b_.data(), *C = c_.data();
    {
        py::gil_scoped_release release;
        parallel_for(n, 8192, [&](int64_t b0, int64_t e0, int) {
            for (int64_t i = b0; i < e0; ++i) {
                double best = std::numeric_limits<double>::infinity();
                int32_t bi = 0;
                for (int64_t j = 0; j < k; ++j) {
                    const double dx = px[i] - cx[j], dy = py[i] - cy[j];
                    const double m2 = A[j] * (dx * dx) + 2.0 * B[j] * (dx * dy) + C[j] * (dy * dy);
                    if (m2 < best) {
                        best = m2;
                        bi = static_cast<int32_t>(j);
                    }
                }
                res[i] = bi;
            }
        });
    }
    return out;
}

bool polygon_contains_polygon(darr ox_, darr oy_, darr ix_, darr iy_) {
    check_same_size(ox_, oy_, "polygon_contains_polygon outer");
    check_same_size(ix_, iy_, "polygon_contains_polygon inner");
    const int on = static_cast<int>(ox_.size()), in_n = static_cast<int>(ix_.size());
    if (on < 4 || in_n < 4) return false;
    const BBox ob = compute_bbox(ox_.data(), oy_.data(), on);
    const BBox ib = compute_bbox(ix_.data(), iy_.data(), in_n);
    return poly_contains_raw(ox_.data(), oy_.data(), on, ob, ix_.data(), iy_.data(), in_n, ib);
}

// Density-weighted centroid and maximum density of the samples inside a
// polygon; the vertex mean with density 0 when no sample is inside.
std::tuple<double, double, double> density_weighted_centroid(darr px_, darr py_, darr den_, darr polx_, darr poly_) {
    check_same_size(px_, py_, "density_weighted_centroid points");
    check_same_size(px_, den_, "density_weighted_centroid density");
    check_same_size(polx_, poly_, "density_weighted_centroid polygon");
    const int m = static_cast<int>(polx_.size());
    if (m < 4) return {0.0, 0.0, 0.0};
    const double *px = px_.data(), *py = py_.data(), *den = den_.data(), *polx = polx_.data(), *poly = poly_.data();
    const BBox bb = compute_bbox(polx, poly, m);
    double sum_wx = 0.0, sum_wy = 0.0, sum_w = 0.0, sum_ux = 0.0, sum_uy = 0.0, max_d = -1e300;
    int64_t n_in = 0;
    const int64_t n = px_.size();
    for (int64_t i = 0; i < n; ++i) {
        const double xi = px[i], yi = py[i];
        if (!bb.contains(xi, yi) || !pip(xi, yi, polx, poly, m)) continue;
        const double di = den[i];
        sum_wx += xi * di;
        sum_wy += yi * di;
        sum_w += di;
        sum_ux += xi;
        sum_uy += yi;
        if (di > max_d) max_d = di;
        ++n_in;
    }
    if (n_in == 0) {
        double vx = 0.0, vy = 0.0;
        for (int i = 0; i < m; ++i) {
            vx += polx[i];
            vy += poly[i];
        }
        return {vx / m, vy / m, 0.0};
    }
    const double cx = sum_w > 1e-300 ? sum_wx / sum_w : sum_ux / static_cast<double>(n_in);
    const double cy = sum_w > 1e-300 ? sum_wy / sum_w : sum_uy / static_cast<double>(n_in);
    return {cx, cy, max_d};
}

// Contour containment tree.
//   Pass 1: (i, j) with level[j] == level[i] + 1, density[j] > density[i] and
//           polygon i containing polygon j. Emitted ordered by level of i,
//           then position of i, then position of j.
//   Pass 2: every polygon contained by another polygon of the same level.
// Returns positions into the input arrays (not original contour indices).
std::tuple<std::vector<int32_t>, std::vector<int32_t>, std::vector<int32_t>> build_containment(
    darr xs_, darr ys_, iarr off_, iarr lev_, darr den_) {
    check_same_size(xs_, ys_, "build_containment polygons");
    const int64_t m = lev_.size();
    if (off_.size() != m + 1 || den_.size() != m)
        throw std::invalid_argument("build_containment: offsets must be M+1 and levels/densities M");
    const double *xs = xs_.data(), *ys = ys_.data(), *den = den_.data();
    const int32_t *off = off_.data(), *lev = lev_.data();

    std::vector<BBox> boxes(static_cast<size_t>(m));
    std::vector<int> sizes(static_cast<size_t>(m));
    std::map<int32_t, std::vector<int32_t>> by_level;
    for (int64_t i = 0; i < m; ++i) {
        sizes[static_cast<size_t>(i)] = off[i + 1] - off[i];
        if (sizes[static_cast<size_t>(i)] >= 4)
            boxes[static_cast<size_t>(i)] = compute_bbox(xs + off[i], ys + off[i], sizes[static_cast<size_t>(i)]);
        by_level[lev[i]].push_back(static_cast<int32_t>(i));
    }
    auto contains = [&](int32_t a, int32_t b) {
        const size_t sa = static_cast<size_t>(a), sb = static_cast<size_t>(b);
        if (sizes[sa] < 4 || sizes[sb] < 4) return false;
        return poly_contains_raw(xs + off[a], ys + off[a], sizes[sa], boxes[sa], xs + off[b], ys + off[b],
                                 sizes[sb], boxes[sb]);
    };

    std::vector<int32_t> p1_outer, p1_inner, deleted;
    {
        py::gil_scoped_release release;
        for (const auto& kv : by_level) {
            auto it = by_level.find(kv.first + 1);
            if (it == by_level.end()) continue;
            const std::vector<int32_t>& parents = kv.second;
            const std::vector<int32_t>& children = it->second;
            const int64_t np = static_cast<int64_t>(parents.size());
            const int nt_max = max_threads();
            std::vector<std::vector<std::pair<int32_t, int32_t>>> found(static_cast<size_t>(nt_max));
            const int used = parallel_for(np, 4, [&](int64_t b0, int64_t e0, int t) {
                for (int64_t ii = b0; ii < e0; ++ii) {
                    const int32_t i = parents[static_cast<size_t>(ii)];
                    for (const int32_t j : children)
                        if (den[j] > den[i] && contains(i, j)) found[static_cast<size_t>(t)].emplace_back(i, j);
                }
            });
            for (int t = 0; t < used; ++t)
                for (const auto& pr : found[static_cast<size_t>(t)]) {
                    p1_outer.push_back(pr.first);
                    p1_inner.push_back(pr.second);
                }
        }

        std::vector<uint8_t> del(static_cast<size_t>(m), 0);
        for (const auto& kv : by_level) {
            const std::vector<int32_t>& nodes = kv.second;
            const int64_t L = static_cast<int64_t>(nodes.size());
            if (L <= 1) continue;
            parallel_for(L, 4, [&](int64_t b0, int64_t e0, int) {
                for (int64_t bi = b0; bi < e0; ++bi) {
                    const int32_t b = nodes[static_cast<size_t>(bi)];
                    for (int64_t ai = 0; ai < L; ++ai) {
                        if (ai == bi) continue;
                        if (contains(nodes[static_cast<size_t>(ai)], b)) {
                            del[static_cast<size_t>(b)] = 1;
                            break;
                        }
                    }
                }
            });
        }
        for (int64_t i = 0; i < m; ++i)
            if (del[static_cast<size_t>(i)]) deleted.push_back(static_cast<int32_t>(i));
    }
    return {p1_outer, p1_inner, deleted};
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "Compiled kernels for clusterdc (KDE grids, polygon queries, contour tree).";

    m.def("set_num_threads", [](int n) { g_num_threads.store(std::max(0, n)); }, py::arg("n"),
          "Set the number of worker threads (0 = all hardware threads).");
    m.def("get_num_threads", &max_threads, "Number of worker threads currently used.");

    m.def("kde_grid", &kde_grid, py::arg("px"), py::arg("py"), py::arg("gx"), py::arg("gy"), py::arg("a"),
          py::arg("b"), py::arg("c"), py::arg("norm"), py::arg("scale"), py::arg("cutoff"),
          "Truncated Gaussian KDE on a regular (ny, nx) grid; global (length-1) or per-point kernels.");
    m.def("bin_linear", &bin_linear, py::arg("px"), py::arg("py"), py::arg("x0"), py::arg("y0"), py::arg("dx"),
          py::arg("dy"), py::arg("nx"), py::arg("ny"), py::arg("weight"), "Linear (bilinear) binning onto a grid.");
    m.def("local_covariance_batch", &local_covariance_batch, py::arg("px"), py::arg("py"), py::arg("idx"),
          "Per-point neighbour covariance (s00, s01, s11).");
    m.def("bilinear_interp_regular", &bilinear_interp_regular, py::arg("xg"), py::arg("yg"), py::arg("grid"),
          py::arg("qx"), py::arg("qy"), "Clamped bilinear interpolation on a regular grid.");
    m.def("count_points_in_polygon", &count_points_in_polygon, py::arg("px"), py::arg("py"), py::arg("polx"),
          py::arg("poly"), py::arg("max_count"), "Count points inside a polygon, stopping at max_count.");
    m.def("points_in_polygon", &points_in_polygon, py::arg("px"), py::arg("py"), py::arg("polx"),
          py::arg("poly"), "(N,) uint8 inside mask for one polygon.");
    m.def("points_in_polygon_batch", &points_in_polygon_batch, py::arg("px"), py::arg("py"), py::arg("offsets"),
          py::arg("xs"), py::arg("ys"), "(N, K) uint8 inside mask for K polygons in flat layout.");
    m.def("distance_to_polygon_boundary_batch", &distance_to_polygon_boundary_batch, py::arg("px"),
          py::arg("py"), py::arg("offsets"), py::arg("xs"), py::arg("ys"),
          "(N, K) signed distance to polygon boundaries (+ inside, - outside).");
    m.def("mahalanobis_assign", &mahalanobis_assign, py::arg("px"), py::arg("py"), py::arg("cx"), py::arg("cy"),
          py::arg("a"), py::arg("b"), py::arg("c"), "Index of the nearest centre by Mahalanobis distance.");
    m.def("polygon_contains_polygon", &polygon_contains_polygon, py::arg("outer_x"), py::arg("outer_y"),
          py::arg("inner_x"), py::arg("inner_y"), "Whether the outer polygon contains the inner polygon.");
    m.def("density_weighted_centroid", &density_weighted_centroid, py::arg("px"), py::arg("py"),
          py::arg("density"), py::arg("polx"), py::arg("poly"),
          "(cx, cy, max_density) of the samples inside a polygon.");
    m.def("build_containment", &build_containment, py::arg("xs"), py::arg("ys"), py::arg("offsets"),
          py::arg("levels"), py::arg("densities"),
          "Contour containment: (parent positions, child positions, same-level nested positions).");
}
