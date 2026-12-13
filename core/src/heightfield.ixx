module;
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>
export module ses.heightfield;
export import ses.marching_cubes;
export import ses.colormap;
export import ses.field;
export import ses.grid;
export import ses.vec;
import ses.parallel;


export namespace ses {

struct Heightfield {
    Mesh mesh;
    std::vector<Rgb> colors;
};

struct HeightfieldScratch {
    std::vector<double> hgt;
    std::vector<Rgb> col;
    std::vector<Vec3d> nrm;
};

// z = z_scale |psi|^2 / peak_density (the scene owns the peak; <= 0 -> flat).
// density_cut_fraction > 0 crops to the bounding box of |psi|^2 >= cut * peak
// (+1-cell skirt), source lattice coords kept.
// In-place workspace-reusing: zero steady-state heap allocations across frames.
inline void heightfield_surface(const Field3D& psi, double z_scale,
                                double peak_density, Heightfield& out,
                                HeightfieldScratch& scratch, int stride = 1,
                                double density_cut_fraction = 0.0) {
    const Grid3D& g = psi.grid();
    const int st = std::max(1, stride);
    const int sx = 1 + (g.x.n - 1) / st;
    const int sy = 1 + (g.y.n - 1) / st;
    const double gain = peak_density > 0.0 ? z_scale / peak_density : 0.0;

    int wi0 = 0;
    int wi1 = sx - 1;
    int wj0 = 0;
    int wj1 = sy - 1;
    if (density_cut_fraction > 0.0 && peak_density > 0.0) {
        const double cut = density_cut_fraction * peak_density;
        int lo_i = sx;
        int hi_i = -1;
        int lo_j = sy;
        int hi_j = -1;
        for (int jj = 0; jj < sy; ++jj) {
            for (int ii = 0; ii < sx; ++ii) {
                if (std::norm(psi(ii * st, jj * st, 0)) >= cut) {
                    lo_i = std::min(lo_i, ii);
                    hi_i = std::max(hi_i, ii);
                    lo_j = std::min(lo_j, jj);
                    hi_j = std::max(hi_j, jj);
                }
            }
        }
        if (hi_i < 0) {
            out.mesh.vertices.clear();
            out.mesh.normals.clear();
            out.colors.clear();
            return;
        }
        wi0 = std::max(0, lo_i - 1);
        wi1 = std::min(sx - 1, hi_i + 1);
        wj0 = std::max(0, lo_j - 1);
        wj1 = std::min(sy - 1, hi_j + 1);
    }
    const int wx = wi1 - wi0 + 1;
    const int wy = wj1 - wj0 + 1;
    const std::size_t samples =
        static_cast<std::size_t>(wx) * static_cast<std::size_t>(wy);
    const auto idx = [wx](int a, int b) noexcept -> std::size_t {
        return static_cast<std::size_t>(b) * static_cast<std::size_t>(wx) +
               static_cast<std::size_t>(a);
    };

    // Window-local (li,lj) -> sample (wi0+li, wj0+lj); disjoint rows.
    scratch.hgt.resize(samples);
    scratch.col.resize(samples);
    parallel_for(wy, [&](int lj) {
        const int j = (wj0 + lj) * st;
        for (int li = 0; li < wx; ++li) {
            const std::complex<double> z = psi((wi0 + li) * st, j, 0);
            const std::size_t o = idx(li, lj);
            scratch.hgt[o] = std::norm(z) * gain;
            scratch.col[o] = phase_color(std::arg(z));
        }
    });

    // Height finite-diff normals; one-sided at window edges.
    const double hx = st * g.x.spacing();
    const double hy = st * g.y.spacing();
    scratch.nrm.resize(samples);
    parallel_for(wy, [&](int lj) {
        for (int li = 0; li < wx; ++li) {
            auto at = [&](int a, int b) {
                a = std::clamp(a, 0, wx - 1);
                b = std::clamp(b, 0, wy - 1);
                return scratch.hgt[idx(a, b)];
            };
            const double sxw = li > 0 && li < wx - 1 ? 2.0 : 1.0;
            const double syw = lj > 0 && lj < wy - 1 ? 2.0 : 1.0;
            const double dhx = (at(li + 1, lj) - at(li - 1, lj)) / (sxw * hx);
            const double dhy = (at(li, lj + 1) - at(li, lj - 1)) / (syw * hy);
            scratch.nrm[idx(li, lj)] = normalized(Vec3d{-dhx, -dhy, 1.0});
        }
    });

    // Two tris per cell: a,b,d and a,d,c (corners a b / c d).
    const int cx = wx - 1;
    const int cy = wy - 1;
    if (cx <= 0 || cy <= 0) {
        out.mesh.vertices.clear();
        out.mesh.normals.clear();
        out.colors.clear();
        return;
    }
    const std::size_t nvert = static_cast<std::size_t>(cx) *
                              static_cast<std::size_t>(cy) * 6;
    out.mesh.vertices.resize(nvert);
    out.mesh.normals.resize(nvert);
    out.colors.resize(nvert);
    parallel_for(cy, [&](int lj) {
        for (int li = 0; li < cx; ++li) {
            const std::size_t base =
                (static_cast<std::size_t>(lj) * static_cast<std::size_t>(cx) +
                 static_cast<std::size_t>(li)) *
                6;
            const int corner_i[4] = {li, li + 1, li, li + 1};
            const int corner_j[4] = {lj, lj, lj + 1, lj + 1};
            const int pick[6] = {0, 1, 3, 0, 3, 2};
            for (int v = 0; v < 6; ++v) {
                const int ci = corner_i[pick[v]];
                const int cj = corner_j[pick[v]];
                const std::size_t s = idx(ci, cj);
                out.mesh.vertices[base + v] = Vec3d{g.x.coord((wi0 + ci) * st),
                                                    g.y.coord((wj0 + cj) * st),
                                                    scratch.hgt[s]};
                out.mesh.normals[base + v] = scratch.nrm[s];
                out.colors[base + v] = scratch.col[s];
            }
        }
    });
}

inline Heightfield heightfield_surface(const Field3D& psi, double z_scale,
                                       double peak_density, int stride = 1,
                                       double density_cut_fraction = 0.0) {
    Heightfield hf;
    HeightfieldScratch scratch;
    heightfield_surface(psi, z_scale, peak_density, hf, scratch, stride,
                        density_cut_fraction);
    return hf;
}

}  // namespace ses
