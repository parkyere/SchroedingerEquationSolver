module;
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <mutex>
#include <numbers>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>
export module ses.lcao;
export import ses.field;
export import ses.grid;
export import ses.observables;
export import ses.vec;
import ses.krylov;
import ses.parallel;
import ses.potential;
import ses.radial;

// First-order Ritz-Galerkin symmetry-adapted LCAO molecular orbitals built from
// grid-matched band-limited Coulomb radial eigenstates (ses.radial).
// Architecture:
//   1. AtomicTerm / synthesize_lcao: data-driven multi-center AO synthesizer.
//   2. Symmetry-Adapted Linear Combinations (SALCs) per exact D2h mirror sector.
//   3. FFT-free atomic-Hamiltonian decomposition:
//        H chi_mu = (eps_mu + V_mol - V_self_mu) chi_mu
//      assembled on one mirror octant and solved via Loewdin canonical
//      orthogonalization (ses.krylov::jacobi_eigen).
// Contract: tests/lcao_test.cpp.

export namespace ses {

enum class AtomicShell { S1, S2Outer, S3, P2, P3 };

struct AtomicTerm {
    Vec3d center{};
    double z{1.0};
    AtomicShell shell{AtomicShell::S1};
    Vec3d axis{};        // unit direction for P2 / P3
    double weight{1.0};
};

enum class BenzeneBand { Core1s, SigmaCC, Pi2pz };

struct BenzeneOrbitalSpec {
    int index{0};
    BenzeneBand band{BenzeneBand::Core1s};
    int angular_nodes{0};
    MirrorSector sector{1, 1, 1, 1.0};
    int sector_root{0};  // 0-based eigenroot index inside `sector`
    const char* irrep{""};
};

inline constexpr int kBenzeneOrbitals = 18;

namespace lcao_detail {

inline constexpr std::array<BenzeneOrbitalSpec, kBenzeneOrbitals>
    kBenzeneSpecs = {{
        // Carbon 1s core band (6)
        {0, BenzeneBand::Core1s, 0, {1, 1, 1, 1.0}, 0, "a1g"},
        {1, BenzeneBand::Core1s, 1, {-1, 1, 1, 1.0}, 0, "e1u"},
        {2, BenzeneBand::Core1s, 1, {1, -1, 1, 1.0}, 0, "e1u"},
        {3, BenzeneBand::Core1s, 2, {-1, -1, 1, 1.0}, 0, "e2g"},
        {4, BenzeneBand::Core1s, 2, {1, 1, 1, 1.0}, 1, "e2g"},
        {5, BenzeneBand::Core1s, 3, {-1, 1, 1, 1.0}, 1, "b1u"},
        // Valence C-C sigma ring band (6)
        {6, BenzeneBand::SigmaCC, 0, {1, 1, 1, 1.0}, 2, "a1g"},
        {7, BenzeneBand::SigmaCC, 1, {-1, 1, 1, 1.0}, 2, "e1u"},
        {8, BenzeneBand::SigmaCC, 1, {1, -1, 1, 1.0}, 1, "e1u"},
        {9, BenzeneBand::SigmaCC, 2, {-1, -1, 1, 1.0}, 1, "e2g"},
        {10, BenzeneBand::SigmaCC, 2, {1, 1, 1, 1.0}, 3, "e2g"},
        {11, BenzeneBand::SigmaCC, 3, {1, -1, 1, 1.0}, 2, "b2u"},
        // Valence C 2p_z/3p_z pi ring band (6)
        {12, BenzeneBand::Pi2pz, 0, {1, 1, -1, 1.0}, 0, "a2u"},
        {13, BenzeneBand::Pi2pz, 1, {-1, 1, -1, 1.0}, 0, "e1g"},
        {14, BenzeneBand::Pi2pz, 1, {1, -1, -1, 1.0}, 0, "e1g"},
        {15, BenzeneBand::Pi2pz, 2, {-1, -1, -1, 1.0}, 0, "e2u"},
        {16, BenzeneBand::Pi2pz, 2, {1, 1, -1, 1.0}, 1, "e2u"},
        {17, BenzeneBand::Pi2pz, 3, {-1, 1, -1, 1.0}, 1, "b2g"},
    }};

struct RadialProfile {
    RadialGrid rg{16.0, 1599};
    std::vector<double> u;
    double energy{0.0};
    int l{0};
    double sign{1.0};
    double angular_norm{1.0};
};

inline RadialProfile solve_band_limited_shell(double z, double grid_h,
                                              AtomicShell shell) {
    RadialProfile prof;
    const double rmax = std::max(16.0, 36.0 / std::max(z, 0.5));
    prof.rg = RadialGrid{rmax, 1599};
    std::vector<double> vr(static_cast<std::size_t>(prof.rg.n));
    for (int i = 0; i < prof.rg.n; ++i) {
        vr[static_cast<std::size_t>(i)] =
            -z * band_limited_coulomb(prof.rg.r(i), grid_h);
    }
    const double pi = std::numbers::pi;
    int radial_k = 0;
    switch (shell) {
        case AtomicShell::S1:
            prof.l = 0;
            radial_k = 0;
            prof.sign = 1.0;
            prof.angular_norm = 1.0 / std::sqrt(4.0 * pi);
            break;
        case AtomicShell::S2Outer:
            prof.l = 0;
            radial_k = 1;
            prof.sign = -1.0;  // outer valence lobe positive
            prof.angular_norm = 1.0 / std::sqrt(4.0 * pi);
            break;
        case AtomicShell::S3:
            prof.l = 0;
            radial_k = 2;
            prof.sign = 1.0;
            prof.angular_norm = 1.0 / std::sqrt(4.0 * pi);
            break;
        case AtomicShell::P2:
            prof.l = 1;
            radial_k = 0;
            prof.sign = 1.0;
            prof.angular_norm = std::sqrt(3.0 / (4.0 * pi));
            break;
        case AtomicShell::P3:
            prof.l = 1;
            radial_k = 1;
            prof.sign = -1.0;  // outer lobe positive
            prof.angular_norm = std::sqrt(3.0 / (4.0 * pi));
            break;
    }
    RadialState st =
        radial_eigenstate(prof.rg, radial_hamiltonian(prof.rg, vr, prof.l),
                          radial_k);
    prof.energy = st.energy;
    prof.u = std::move(st.u);
    return prof;
}

struct CarbonBasisProfiles {
    std::array<RadialProfile, 5> by_shell;

    const RadialProfile& get(AtomicShell s) const noexcept {
        return by_shell[static_cast<std::size_t>(s)];
    }
};

// Module linkage (non-inline): one shared cache across all importing TUs.
CarbonBasisProfiles make_carbon_profiles(double z_carbon, double grid_h) {
    struct Entry {
        double z = 0.0;
        double h = 0.0;
        CarbonBasisProfiles profs;
    };
    static std::mutex cache_mu;
    static std::vector<Entry> cache;
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        for (const Entry& e : cache) {
            if (e.z == z_carbon && e.h == grid_h) {
                return e.profs;
            }
        }
    }
    CarbonBasisProfiles p;
    p.by_shell[static_cast<std::size_t>(AtomicShell::S1)] =
        solve_band_limited_shell(z_carbon, grid_h, AtomicShell::S1);
    p.by_shell[static_cast<std::size_t>(AtomicShell::S2Outer)] =
        solve_band_limited_shell(z_carbon, grid_h, AtomicShell::S2Outer);
    p.by_shell[static_cast<std::size_t>(AtomicShell::S3)] =
        solve_band_limited_shell(z_carbon, grid_h, AtomicShell::S3);
    p.by_shell[static_cast<std::size_t>(AtomicShell::P2)] =
        solve_band_limited_shell(z_carbon, grid_h, AtomicShell::P2);
    p.by_shell[static_cast<std::size_t>(AtomicShell::P3)] =
        solve_band_limited_shell(z_carbon, grid_h, AtomicShell::P3);
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        for (const Entry& e : cache) {
            if (e.z == z_carbon && e.h == grid_h) {
                return e.profs;
            }
        }
        if (cache.size() >= 8) {
            cache.erase(cache.begin());
        }
        cache.push_back({z_carbon, grid_h, p});
    }
    return p;
}

inline double sample_profile(const RadialProfile& prof, Vec3d d,
                             Vec3d axis) noexcept {
    const double r2 = d.x * d.x + d.y * d.y + d.z * d.z;
    if (r2 >= prof.rg.rmax * prof.rg.rmax) {
        return 0.0;
    }
    const double r = std::sqrt(r2);
    const double h = prof.rg.h();
    if (r < h) {
        if (prof.l == 0) {
            return prof.sign * prof.angular_norm * (prof.u[0] / h);
        }
        return prof.sign * prof.angular_norm * (prof.u[0] / (h * h)) *
               dot(axis, d);
    }
    const double t = r / h - 1.0;
    const std::size_t i0 = static_cast<std::size_t>(t);
    if (i0 >= prof.u.size()) {
        return 0.0;
    }
    const double frac = t - static_cast<double>(i0);
    const double ui = (i0 + 1 < prof.u.size())
                          ? (1.0 - frac) * prof.u[i0] + frac * prof.u[i0 + 1]
                          : (1.0 - frac) * prof.u[i0];
    if (prof.l == 0) {
        return prof.sign * prof.angular_norm * (ui / r);
    }
    return prof.sign * prof.angular_norm * (ui / r2) * dot(axis, d);
}

// One Symmetry-Adapted Linear Combination (SALC) of atomic terms sharing the
// same radial shell energy eps_0.
struct SalcBasisFn {
    double eps{0.0};
    std::vector<AtomicTerm> terms;
    std::vector<int> carbon_indices;
};

// Build the D2h symmetry-adapted basis functions for a given mirror sector.
// Carbons follow the standard benzene indexing:
//   0: (+R, 0), 1: (+x, +y), 2: (-x, +y), 3: (-R, 0), 4: (-x, -y), 5: (+x, -y).
inline std::vector<SalcBasisFn> build_sector_salcs(
    std::span<const Vec3d> carbons, double z_carbon,
    const CarbonBasisProfiles& profs, MirrorSector sec) {
    if (carbons.size() != 6) {
        throw std::invalid_argument(
            "build_sector_salcs: benzene sector basis requires 6 carbons");
    }
    std::vector<SalcBasisFn> salcs;

    auto radial_dir = [&](std::size_t j) -> Vec3d {
        const double len = length(carbons[j]);
        return len > 0.0 ? (1.0 / len) * carbons[j] : Vec3d{1.0, 0.0, 0.0};
    };
    auto tangent_dir = [&](std::size_t j) -> Vec3d {
        const Vec3d r = radial_dir(j);
        return Vec3d{-r.y, r.x, 0.0};
    };

    if (sec.sz == -1) {
        // Out-of-plane pi manifold: 2p_z + 3p_z on {C0, C3} (when sy == +1)
        // and on {C1, C2, C4, C5}.
        for (AtomicShell sh : {AtomicShell::P2, AtomicShell::P3}) {
            const double eps = profs.get(sh).energy;
            if (sec.sy == 1) {
                SalcBasisFn axis_pair;
                axis_pair.eps = eps;
                axis_pair.terms = {
                    {carbons[0], z_carbon, sh, Vec3d{0.0, 0.0, 1.0}, 1.0},
                    {carbons[3], z_carbon, sh, Vec3d{0.0, 0.0, 1.0},
                     static_cast<double>(sec.sx)},
                };
                axis_pair.carbon_indices = {0, 3};
                salcs.push_back(std::move(axis_pair));
            }
            SalcBasisFn quad;
            quad.eps = eps;
            const double s1 = 1.0;
            const double s2 = static_cast<double>(sec.sx);
            const double s4 = static_cast<double>(sec.sx * sec.sy);
            const double s5 = static_cast<double>(sec.sy);
            quad.terms = {
                {carbons[1], z_carbon, sh, Vec3d{0.0, 0.0, 1.0}, s1},
                {carbons[2], z_carbon, sh, Vec3d{0.0, 0.0, 1.0}, s2},
                {carbons[4], z_carbon, sh, Vec3d{0.0, 0.0, 1.0}, s4},
                {carbons[5], z_carbon, sh, Vec3d{0.0, 0.0, 1.0}, s5},
            };
            quad.carbon_indices = {1, 2, 4, 5};
            salcs.push_back(std::move(quad));
        }
        return salcs;
    }

    // In-plane z-even manifold (1s core + 2s/3s + radial 2p/3p + tangent 2p/3p).
    // 1) Scalar/radial shells: S1, S2Outer, S3, P2_rad, P3_rad.
    struct RadSpec {
        AtomicShell shell;
        bool directed;
    };
    constexpr std::array<RadSpec, 5> kRadSpecs = {{
        {AtomicShell::S1, false},
        {AtomicShell::S2Outer, false},
        {AtomicShell::S3, false},
        {AtomicShell::P2, true},
        {AtomicShell::P3, true},
    }};
    for (const RadSpec& rs : kRadSpecs) {
        const double eps = profs.get(rs.shell).energy;
        if (sec.sy == 1) {
            SalcBasisFn axis_pair;
            axis_pair.eps = eps;
            axis_pair.terms = {
                {carbons[0], z_carbon, rs.shell,
                 rs.directed ? radial_dir(0) : Vec3d{}, 1.0},
                {carbons[3], z_carbon, rs.shell,
                 rs.directed ? radial_dir(3) : Vec3d{},
                 static_cast<double>(sec.sx)},
            };
            axis_pair.carbon_indices = {0, 3};
            salcs.push_back(std::move(axis_pair));
        }
        SalcBasisFn quad;
        quad.eps = eps;
        quad.terms = {
            {carbons[1], z_carbon, rs.shell,
             rs.directed ? radial_dir(1) : Vec3d{}, 1.0},
            {carbons[2], z_carbon, rs.shell,
             rs.directed ? radial_dir(2) : Vec3d{},
             static_cast<double>(sec.sx)},
            {carbons[4], z_carbon, rs.shell,
             rs.directed ? radial_dir(4) : Vec3d{},
             static_cast<double>(sec.sx * sec.sy)},
            {carbons[5], z_carbon, rs.shell,
             rs.directed ? radial_dir(5) : Vec3d{},
             static_cast<double>(sec.sy)},
        };
        quad.carbon_indices = {1, 2, 4, 5};
        salcs.push_back(std::move(quad));
    }

    // 2) Tangential shells P2_tan, P3_tan.
    // Under x -> -x: t_1 -> -t_2, t_0 -> -t_3. Under y -> -y: t_1 -> -t_5, t_0 -> -t_0.
    for (AtomicShell sh : {AtomicShell::P2, AtomicShell::P3}) {
        const double eps = profs.get(sh).energy;
        if (sec.sy == -1) {
            // t_0 = +y, t_3 = -y: under x -> -x, +y at C0 maps to +y = -t_3 at C3.
            SalcBasisFn axis_tan;
            axis_tan.eps = eps;
            axis_tan.terms = {
                {carbons[0], z_carbon, sh, tangent_dir(0), 1.0},
                {carbons[3], z_carbon, sh, tangent_dir(3),
                 -static_cast<double>(sec.sx)},
            };
            axis_tan.carbon_indices = {0, 3};
            salcs.push_back(std::move(axis_tan));
        }
        SalcBasisFn quad_tan;
        quad_tan.eps = eps;
        quad_tan.terms = {
            {carbons[1], z_carbon, sh, tangent_dir(1), 1.0},
            {carbons[2], z_carbon, sh, tangent_dir(2),
             -static_cast<double>(sec.sx)},
            {carbons[4], z_carbon, sh, tangent_dir(4),
             static_cast<double>(sec.sx * sec.sy)},
            {carbons[5], z_carbon, sh, tangent_dir(5),
             -static_cast<double>(sec.sy)},
        };
        quad_tan.carbon_indices = {1, 2, 4, 5};
        salcs.push_back(std::move(quad_tan));
    }

    return salcs;
}

// Solve generalized symmetric eigenproblem H c = E S c via Loewdin canonical
// orthogonalization ONCE for roots 0..max_root.
inline std::vector<std::vector<double>> solve_generalized_ritz_roots(
    const std::vector<double>& h, const std::vector<double>& s, int m,
    int max_root) {
    std::vector<std::vector<double>> cols(
        static_cast<std::size_t>(std::max(0, max_root + 1)),
        std::vector<double>(static_cast<std::size_t>(std::max(0, m)), 0.0));
    if (m <= 0 || max_root < 0) {
        return cols;
    }
    const SymEigen se = jacobi_eigen(s, m);
    const double s_max = std::max(se.values.back(), 1e-30);
    const double floor = 1e-8 * s_max;

    std::vector<int> kept;
    for (int j = 0; j < m; ++j) {
        if (se.values[static_cast<std::size_t>(j)] > floor) {
            kept.push_back(j);
        }
    }
    const int rdim = static_cast<int>(kept.size());
    if (rdim <= max_root) {
        throw std::invalid_argument(
            "solve_generalized_ritz_roots: rank-deficient LCAO overlap matrix");
    }

    // X (m x rdim): X_{i, p} = U_{i, kept[p]} / sqrt(lambda_{kept[p]}).
    std::vector<double> x(static_cast<std::size_t>(m * rdim), 0.0);
    for (int p = 0; p < rdim; ++p) {
        const int col = kept[static_cast<std::size_t>(p)];
        const double inv_s =
            1.0 / std::sqrt(se.values[static_cast<std::size_t>(col)]);
        for (int i = 0; i < m; ++i) {
            x[static_cast<std::size_t>(i * rdim + p)] = se.vec(i, col) * inv_s;
        }
    }

    // H_tilde = X^T H X (rdim x rdim), symmetrized.
    std::vector<double> ht(static_cast<std::size_t>(rdim * rdim), 0.0);
    for (int p = 0; p < rdim; ++p) {
        for (int q = p; q < rdim; ++q) {
            double acc = 0.0;
            for (int i = 0; i < m; ++i) {
                const double xip = x[static_cast<std::size_t>(i * rdim + p)];
                for (int j = 0; j < m; ++j) {
                    acc += xip * h[static_cast<std::size_t>(i * m + j)] *
                           x[static_cast<std::size_t>(j * rdim + q)];
                }
            }
            ht[static_cast<std::size_t>(p * rdim + q)] = acc;
            ht[static_cast<std::size_t>(q * rdim + p)] = acc;
        }
    }

    const SymEigen he = jacobi_eigen(std::move(ht), rdim);
    for (int root = 0; root <= max_root; ++root) {
        std::vector<double>& c = cols[static_cast<std::size_t>(root)];
        for (int i = 0; i < m; ++i) {
            double acc = 0.0;
            for (int p = 0; p < rdim; ++p) {
                acc += x[static_cast<std::size_t>(i * rdim + p)] *
                       he.vec(p, root);
            }
            c[static_cast<std::size_t>(i)] = acc;
        }
    }
    return cols;
}

inline bool profiles_equal(const CarbonBasisProfiles& a,
                           const CarbonBasisProfiles& b) noexcept {
    for (std::size_t i = 0; i < a.by_shell.size(); ++i) {
        const RadialProfile& pa = a.by_shell[i];
        const RadialProfile& pb = b.by_shell[i];
        if (pa.rg.rmax != pb.rg.rmax || pa.rg.n != pb.rg.n ||
            pa.energy != pb.energy || pa.l != pb.l || pa.sign != pb.sign ||
            pa.angular_norm != pb.angular_norm || pa.u != pb.u) {
            return false;
        }
    }
    return true;
}

inline bool is_d2h_planar_carbons(std::span<const Vec3d> c) noexcept {
    if (c.size() != 6) {
        return false;
    }
    constexpr double kTol = 1e-12;
    for (const Vec3d& p : c) {
        if (std::abs(p.z) > kTol) {
            return false;
        }
    }
    return std::abs(c[0].y) <= kTol && std::abs(c[3].y) <= kTol &&
           std::abs(c[0].x + c[3].x) <= kTol &&
           std::abs(c[1].x + c[2].x) <= kTol &&
           std::abs(c[1].y - c[2].y) <= kTol &&
           std::abs(c[4].x + c[5].x) <= kTol &&
           std::abs(c[4].y - c[5].y) <= kTol &&
           std::abs(c[1].x - c[5].x) <= kTol &&
           std::abs(c[1].y + c[5].y) <= kTol;
}

inline bool is_origin_symmetric_even(const Grid3D& g) noexcept {
    auto ok = [](const Grid1D& ax) {
        return ax.n >= 2 && (ax.n % 2 == 0) &&
               std::abs(ax.xmin + ax.xmax) <= 1e-12;
    };
    return ok(g.x) && ok(g.y) && ok(g.z);
}

struct HalfSample {
    int idx;
    double weight;
};

inline std::vector<HalfSample> exact_half_axis(const Grid1D& ax, int sign) {
    if (ax.n <= 0) {
        return {};
    }
    if (std::abs(ax.xmin + ax.xmax) > 1e-12) {
        std::vector<HalfSample> full;
        full.reserve(static_cast<std::size_t>(ax.n));
        for (int i = 0; i < ax.n; ++i) {
            full.push_back({i, 1.0});
        }
        return full;
    }
    if (ax.n == 1) {
        return sign == 1 ? std::vector<HalfSample>{{0, 1.0}}
                         : std::vector<HalfSample>{};
    }
    const int mid = ax.n / 2;
    std::vector<HalfSample> out;
    out.reserve(static_cast<std::size_t>(mid + 2));
    if (sign == 1) {
        out.push_back({0, 1.0});
        if (ax.n % 2 == 0) {
            out.push_back({mid, 1.0});
        }
    }
    for (int i = mid + 1; i < ax.n; ++i) {
        out.push_back({i, 2.0});
    }
    return out;
}

// Assemble S and H over the exact mirror-quotient octant (1/8 of the cells,
// exact full-grid inner product to round-off) and return the Ritz-optimal
// AtomicTerms for every root up to `max_root` in `sec`. Sector (S, H, SALC)
// matrices (~3 KB) are cached per exact (grid, carbons, z_carbon, sec) key so
// multiple roots in the same D2h sector and repeated orbital requests share
// one quadrature without caching 256^3 Field3D buffers.
std::vector<std::vector<AtomicTerm>> solve_sector_roots_terms(
    const Grid3D& grid, std::span<const Vec3d> carbons, double z_carbon,
    const CarbonBasisProfiles& profs, MirrorSector sec, int max_root) {
    struct SectorKey {
        int nx = 0;
        int ny = 0;
        int nz = 0;
        double xmin = 0.0;
        double xmax = 0.0;
        double ymin = 0.0;
        double ymax = 0.0;
        double zmin = 0.0;
        double zmax = 0.0;
        std::array<Vec3d, 6> carbons{};
        double z_carbon = 0.0;
        int sx = 0;
        int sy = 0;
        int sz = 0;

        bool operator==(const SectorKey& o) const noexcept {
            if (nx != o.nx || ny != o.ny || nz != o.nz || xmin != o.xmin ||
                xmax != o.xmax || ymin != o.ymin || ymax != o.ymax ||
                zmin != o.zmin || zmax != o.zmax || z_carbon != o.z_carbon ||
                sx != o.sx || sy != o.sy || sz != o.sz) {
                return false;
            }
            for (std::size_t i = 0; i < 6; ++i) {
                if (carbons[i].x != o.carbons[i].x ||
                    carbons[i].y != o.carbons[i].y ||
                    carbons[i].z != o.carbons[i].z) {
                    return false;
                }
            }
            return true;
        }
    };
    struct SectorCacheEntry {
        SectorKey key;
        CarbonBasisProfiles profs;
        std::vector<SalcBasisFn> salcs;
        std::vector<double> s_mat;
        std::vector<double> h_mat;
    };
    static std::mutex sector_cache_mu;
    static std::vector<SectorCacheEntry> sector_cache;

    if (carbons.size() != 6) {
        throw std::invalid_argument(
            "solve_sector_roots_terms: benzene sector basis requires 6 carbons");
    }

    auto expand_roots = [&](const std::vector<SalcBasisFn>& salc_list,
                            const std::vector<double>& h_m,
                            const std::vector<double>& s_m) {
        const int dim = static_cast<int>(salc_list.size());
        const std::vector<std::vector<double>> all_coeffs =
            solve_generalized_ritz_roots(h_m, s_m, dim, max_root);
        std::vector<std::vector<AtomicTerm>> roots(
            static_cast<std::size_t>(max_root + 1));
        for (int r = 0; r <= max_root; ++r) {
            const std::vector<double>& coeff =
                all_coeffs[static_cast<std::size_t>(r)];
            std::vector<AtomicTerm>& terms =
                roots[static_cast<std::size_t>(r)];
            for (int a = 0; a < dim; ++a) {
                const double ca = coeff[static_cast<std::size_t>(a)];
                if (std::abs(ca) <= 1e-14) {
                    continue;
                }
                for (const AtomicTerm& tm :
                     salc_list[static_cast<std::size_t>(a)].terms) {
                    AtomicTerm scaled = tm;
                    scaled.weight *= ca;
                    terms.push_back(scaled);
                }
            }
        }
        return roots;
    };

    SectorKey key;
    key.nx = grid.x.n;
    key.ny = grid.y.n;
    key.nz = grid.z.n;
    key.xmin = grid.x.xmin;
    key.xmax = grid.x.xmax;
    key.ymin = grid.y.xmin;
    key.ymax = grid.y.xmax;
    key.zmin = grid.z.xmin;
    key.zmax = grid.z.xmax;
    for (std::size_t i = 0; i < 6; ++i) {
        key.carbons[i] = carbons[i];
    }
    key.z_carbon = z_carbon;
    key.sx = sec.sx;
    key.sy = sec.sy;
    key.sz = sec.sz;
    {
        std::vector<SalcBasisFn> hit_salcs;
        std::vector<double> hit_s;
        std::vector<double> hit_h;
        bool hit = false;
        {
            std::lock_guard<std::mutex> lock(sector_cache_mu);
            for (const SectorCacheEntry& e : sector_cache) {
                if (e.key == key && profiles_equal(e.profs, profs)) {
                    hit_salcs = e.salcs;
                    hit_s = e.s_mat;
                    hit_h = e.h_mat;
                    hit = true;
                    break;
                }
            }
        }
        if (hit) {
            return expand_roots(hit_salcs, hit_h, hit_s);
        }
    }

    const std::vector<SalcBasisFn> salcs =
        build_sector_salcs(carbons, z_carbon, profs, sec);
    const int m = static_cast<int>(salcs.size());

    constexpr double kBenzeneCH = 2.06;
    const double z_h = z_carbon / 6.0;
    std::array<Vec3d, 6> hydrogens{};
    for (std::size_t j = 0; j < 6; ++j) {
        const double rc = length(carbons[j]);
        const Vec3d dir =
            rc > 0.0 ? (1.0 / rc) * carbons[j] : Vec3d{1.0, 0.0, 0.0};
        hydrogens[j] = carbons[j] + kBenzeneCH * dir;
    }

    // Bounding box of all active carbon radial profiles: cells outside vanish
    // identically in sample_profile, so skipping them changes zero bits of S/H.
    double max_rmax = 0.0;
    for (const RadialProfile& rp : profs.by_shell) {
        max_rmax = std::max(max_rmax, rp.rg.rmax);
    }
    double max_cx = 0.0;
    double max_cy = 0.0;
    double max_cz = 0.0;
    for (const Vec3d& c : carbons) {
        max_cx = std::max(max_cx, std::abs(c.x));
        max_cy = std::max(max_cy, std::abs(c.y));
        max_cz = std::max(max_cz, std::abs(c.z));
    }
    const double reach_x = max_cx + max_rmax;
    const double reach_y = max_cy + max_rmax;
    const double reach_z = max_cz + max_rmax;

    auto active_half = [](const Grid1D& ax, int sign, double reach) {
        std::vector<HalfSample> full = exact_half_axis(ax, sign);
        std::vector<HalfSample> clipped;
        clipped.reserve(full.size());
        for (const HalfSample& s : full) {
            if (std::abs(ax.coord(s.idx)) <= reach) {
                clipped.push_back(s);
            }
        }
        return clipped;
    };

    const auto ix_list = active_half(grid.x, sec.sx, reach_x);
    const auto iy_list = active_half(grid.y, sec.sy, reach_y);
    const auto iz_list = active_half(grid.z, sec.sz, reach_z);
    const double grid_h = grid.x.spacing();
    const double dv = grid.cell_volume();

    const std::size_t mat_len = static_cast<std::size_t>(m * m);
    std::vector<std::vector<double>> s_part(
        iz_list.size(), std::vector<double>(mat_len, 0.0));
    std::vector<std::vector<double>> h_part(
        iz_list.size(), std::vector<double>(mat_len, 0.0));

    parallel_for(static_cast<int>(iz_list.size()), [&](int kz) {
        const int k = iz_list[static_cast<std::size_t>(kz)].idx;
        const double wz = iz_list[static_cast<std::size_t>(kz)].weight;
        const double z = grid.z.coord(k);
        std::vector<double>& sp = s_part[static_cast<std::size_t>(kz)];
        std::vector<double>& hp = h_part[static_cast<std::size_t>(kz)];
        std::vector<double> phi(static_cast<std::size_t>(m));
        std::vector<double> hphi(static_cast<std::size_t>(m));
        std::array<double, 6> vc{};

        for (const auto& sy : iy_list) {
            const double y = grid.y.coord(sy.idx);
            const double wyz = wz * sy.weight;
            for (const auto& sx : ix_list) {
                const Vec3d pos{grid.x.coord(sx.idx), y, z};

                // Quick range reject when outside every carbon's radial sphere.
                double min_r2 = max_rmax * max_rmax;
                for (std::size_t c = 0; c < 6; ++c) {
                    const Vec3d dc = pos - carbons[c];
                    min_r2 = std::min(min_r2, dot(dc, dc));
                }
                if (min_r2 >= max_rmax * max_rmax) {
                    continue;
                }

                const double w = wyz * sx.weight * dv;

                double v_mol = 0.0;
                for (std::size_t c = 0; c < 6; ++c) {
                    vc[c] = -z_carbon *
                            band_limited_coulomb(length(pos - carbons[c]),
                                                 grid_h);
                    v_mol += vc[c];
                    v_mol -= z_h * band_limited_coulomb(
                                       length(pos - hydrogens[c]), grid_h);
                }

                for (int a = 0; a < m; ++a) {
                    const SalcBasisFn& fn = salcs[static_cast<std::size_t>(a)];
                    double val_acc = 0.0;
                    double h_acc = 0.0;
                    for (std::size_t t = 0; t < fn.terms.size(); ++t) {
                        const AtomicTerm& tm = fn.terms[t];
                        const std::size_t cidx = static_cast<std::size_t>(
                            fn.carbon_indices[t]);
                        const double chi =
                            tm.weight *
                            sample_profile(profs.get(tm.shell),
                                           pos - tm.center, tm.axis);
                        val_acc += chi;
                        h_acc += (fn.eps + v_mol - vc[cidx]) * chi;
                    }
                    phi[static_cast<std::size_t>(a)] = val_acc;
                    hphi[static_cast<std::size_t>(a)] = h_acc;
                }

                for (int a = 0; a < m; ++a) {
                    const double pa = phi[static_cast<std::size_t>(a)];
                    const double ha = hphi[static_cast<std::size_t>(a)];
                    for (int b = a; b < m; ++b) {
                        const double pb = phi[static_cast<std::size_t>(b)];
                        const double hb = hphi[static_cast<std::size_t>(b)];
                        sp[static_cast<std::size_t>(a * m + b)] += w * pa * pb;
                        hp[static_cast<std::size_t>(a * m + b)] +=
                            0.5 * w * (pa * hb + ha * pb);
                    }
                }
            }
        }
    });

    std::vector<double> s_mat(mat_len, 0.0);
    std::vector<double> h_mat(mat_len, 0.0);
    for (std::size_t kz = 0; kz < iz_list.size(); ++kz) {
        for (int a = 0; a < m; ++a) {
            for (int b = a; b < m; ++b) {
                const std::size_t ab = static_cast<std::size_t>(a * m + b);
                const std::size_t ba = static_cast<std::size_t>(b * m + a);
                s_mat[ab] += s_part[kz][ab];
                h_mat[ab] += h_part[kz][ab];
                s_mat[ba] = s_mat[ab];
                h_mat[ba] = h_mat[ab];
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(sector_cache_mu);
        const bool present = std::any_of(
            sector_cache.begin(), sector_cache.end(),
            [&](const SectorCacheEntry& e) {
                return e.key == key && profiles_equal(e.profs, profs);
            });
        if (!present) {
            if (sector_cache.size() >= 16) {
                sector_cache.erase(sector_cache.begin());
            }
            sector_cache.push_back({key, profs, salcs, s_mat, h_mat});
        }
    }

    return expand_roots(salcs, h_mat, s_mat);
}

inline constexpr bool same_sector(const MirrorSector& a,
                                  const MirrorSector& b) noexcept {
    return a.sx == b.sx && a.sy == b.sy && a.sz == b.sz;
}

inline void subtract_real_projection(Field3D& f, const Field3D& q) noexcept {
    const double c = inner_product(q, f).real();
    if (c == 0.0) {
        return;
    }
    for (std::size_t i = 0; i < f.data().size(); ++i) {
        f.data()[i] -= c * q.data()[i];
    }
}

struct PreparedTerm {
    Vec3d axis{};
    double weight{1.0};
    std::size_t profile_index{0};
};

struct CenterGroup {
    Vec3d center{};
    double rmax2{0.0};
    std::vector<PreparedTerm> terms;
};

}  // namespace lcao_detail

constexpr BenzeneOrbitalSpec benzene_orbital_spec(int k) noexcept {
    assert(k >= 0 && k < kBenzeneOrbitals);
    return lcao_detail::kBenzeneSpecs[static_cast<std::size_t>(k)];
}

inline Field3D synthesize_lcao_raw(const Grid3D& grid,
                                   std::span<const AtomicTerm> terms) {
    const double grid_h = grid.x.spacing();
    struct ProfileKey {
        double z;
        AtomicShell shell;
    };
    std::vector<ProfileKey> keys;
    std::vector<lcao_detail::RadialProfile> profiles;
    std::vector<lcao_detail::CenterGroup> groups;

    for (const AtomicTerm& t : terms) {
        if (std::abs(t.weight) <= 1e-15) {
            continue;
        }
        std::size_t pidx = keys.size();
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (keys[i].shell == t.shell &&
                std::abs(keys[i].z - t.z) <= 1e-12) {
                pidx = i;
                break;
            }
        }
        if (pidx == keys.size()) {
            keys.push_back({t.z, t.shell});
            profiles.push_back(
                lcao_detail::solve_band_limited_shell(t.z, grid_h, t.shell));
        }

        std::size_t gidx = groups.size();
        for (std::size_t g = 0; g < groups.size(); ++g) {
            const Vec3d diff = groups[g].center - t.center;
            if (dot(diff, diff) <= 1e-24) {
                gidx = g;
                break;
            }
        }
        if (gidx == groups.size()) {
            groups.push_back({t.center, 0.0, {}});
        }
        const double rm = profiles[pidx].rg.rmax;
        groups[gidx].rmax2 = std::max(groups[gidx].rmax2, rm * rm);

        // Coalesce terms of identical profile on the same center: scalar shells
        // add weights, directed P shells add weight * axis vectors.
        bool merged = false;
        for (lcao_detail::PreparedTerm& pt : groups[gidx].terms) {
            if (pt.profile_index != pidx) {
                continue;
            }
            if (profiles[pidx].l == 0) {
                pt.weight += t.weight;
            } else {
                const Vec3d v = pt.weight * pt.axis + t.weight * t.axis;
                const double vlen = length(v);
                pt.weight = vlen;
                pt.axis = vlen > 0.0 ? (1.0 / vlen) * v : Vec3d{};
            }
            merged = true;
            break;
        }
        if (!merged) {
            groups[gidx].terms.push_back({t.axis, t.weight, pidx});
        }
    }

    Field3D psi{grid};
    parallel_for(grid.z.n, [&](int k) {
        const double z = grid.z.coord(k);
        for (int j = 0; j < grid.y.n; ++j) {
            const double y = grid.y.coord(j);
            for (int i = 0; i < grid.x.n; ++i) {
                const Vec3d pos{grid.x.coord(i), y, z};
                double acc = 0.0;
                for (const lcao_detail::CenterGroup& cg : groups) {
                    const Vec3d d = pos - cg.center;
                    const double r2 = dot(d, d);
                    if (r2 >= cg.rmax2) {
                        continue;
                    }
                    const double r = std::sqrt(r2);
                    for (const lcao_detail::PreparedTerm& p : cg.terms) {
                        if (std::abs(p.weight) <= 1e-15) {
                            continue;
                        }
                        const lcao_detail::RadialProfile& prof =
                            profiles[p.profile_index];
                        const double h = prof.rg.h();
                        if (r < h) {
                            acc += p.weight * prof.sign * prof.angular_norm *
                                   (prof.l == 0
                                        ? (prof.u[0] / h)
                                        : (prof.u[0] / (h * h)) *
                                              dot(p.axis, d));
                            continue;
                        }
                        const double t = r / h - 1.0;
                        const std::size_t i0 = static_cast<std::size_t>(t);
                        if (i0 >= prof.u.size()) {
                            continue;
                        }
                        const double frac = t - static_cast<double>(i0);
                        const double ui =
                            (i0 + 1 < prof.u.size())
                                ? (1.0 - frac) * prof.u[i0] +
                                      frac * prof.u[i0 + 1]
                                : (1.0 - frac) * prof.u[i0];
                        acc += p.weight * prof.sign * prof.angular_norm *
                               (prof.l == 0 ? (ui / r)
                                            : (ui / r2) * dot(p.axis, d));
                    }
                }
                psi(i, j, k) = std::complex<double>{acc, 0.0};
            }
        }
    });
    return psi;
}

inline Field3D synthesize_lcao(const Grid3D& grid,
                               std::span<const AtomicTerm> terms) {
    Field3D psi = synthesize_lcao_raw(grid, terms);
    normalize(psi);
    return psi;
}

inline std::vector<AtomicTerm> benzene_lcao_terms(
    const Grid3D& grid, std::span<const Vec3d> carbons, double z_carbon,
    int k) {
    if (carbons.size() != 6 || k < 0 || k >= kBenzeneOrbitals) {
        throw std::invalid_argument(
            "benzene_lcao_terms: requires 6 carbons and valid orbital index");
    }
    const BenzeneOrbitalSpec spec = benzene_orbital_spec(k);
    const lcao_detail::CarbonBasisProfiles profs =
        lcao_detail::make_carbon_profiles(z_carbon, grid.x.spacing());
    std::vector<std::vector<AtomicTerm>> roots =
        lcao_detail::solve_sector_roots_terms(grid, carbons, z_carbon, profs,
                                              spec.sector, spec.sector_root);
    return std::move(roots[static_cast<std::size_t>(spec.sector_root)]);
}

inline Field3D synthesize_benzene_lcao(const Grid3D& grid,
                                       std::span<const Vec3d> carbons,
                                       double z_carbon, int k) {
    if (carbons.size() != 6 || k < 0 || k >= kBenzeneOrbitals) {
        throw std::invalid_argument(
            "synthesize_benzene_lcao: requires 6 carbons and valid orbital index");
    }
    const BenzeneOrbitalSpec spec = benzene_orbital_spec(k);
    const lcao_detail::CarbonBasisProfiles profs =
        lcao_detail::make_carbon_profiles(z_carbon, grid.x.spacing());
    const std::vector<std::vector<AtomicTerm>> roots =
        lcao_detail::solve_sector_roots_terms(grid, carbons, z_carbon, profs,
                                              spec.sector, spec.sector_root);

    // Fast octant-mirror synthesis on centered even grids with D2h planar
    // carbon positions: S_mat matches the exact full-grid inner product, so
    // root `sector_root` is already orthonormal to lower roots (<1e-14) and
    // evaluates on 1/8 of the cells.
    if (lcao_detail::is_origin_symmetric_even(grid) &&
        lcao_detail::is_d2h_planar_carbons(carbons)) {
        const std::span<const AtomicTerm> terms =
            roots[static_cast<std::size_t>(spec.sector_root)];
        std::vector<lcao_detail::CenterGroup> groups;
        for (const AtomicTerm& t : terms) {
            if (std::abs(t.weight) <= 1e-15) {
                continue;
            }
            const std::size_t pidx = static_cast<std::size_t>(t.shell);
            std::size_t gidx = groups.size();
            for (std::size_t g = 0; g < groups.size(); ++g) {
                const Vec3d diff = groups[g].center - t.center;
                if (dot(diff, diff) <= 1e-24) {
                    gidx = g;
                    break;
                }
            }
            if (gidx == groups.size()) {
                groups.push_back({t.center, 0.0, {}});
            }
            const double rm = profs.by_shell[pidx].rg.rmax;
            groups[gidx].rmax2 = std::max(groups[gidx].rmax2, rm * rm);
            bool merged = false;
            for (lcao_detail::PreparedTerm& pt : groups[gidx].terms) {
                if (pt.profile_index != pidx) {
                    continue;
                }
                if (profs.by_shell[pidx].l == 0) {
                    pt.weight += t.weight;
                } else {
                    const Vec3d v = pt.weight * pt.axis + t.weight * t.axis;
                    const double vlen = length(v);
                    pt.weight = vlen;
                    pt.axis = vlen > 0.0 ? (1.0 / vlen) * v : Vec3d{};
                }
                merged = true;
                break;
            }
            if (!merged) {
                groups[gidx].terms.push_back({t.axis, t.weight, pidx});
            }
        }

        const auto ix_list = lcao_detail::exact_half_axis(grid.x, spec.sector.sx);
        const auto iy_list = lcao_detail::exact_half_axis(grid.y, spec.sector.sy);
        const auto iz_list = lcao_detail::exact_half_axis(grid.z, spec.sector.sz);
        const int nx = grid.x.n;
        const int ny = grid.y.n;
        const int nz = grid.z.n;
        Field3D psi{grid};

        parallel_for(static_cast<int>(iz_list.size()), [&](int kz) {
            const int iz = iz_list[static_cast<std::size_t>(kz)].idx;
            const int mz = (nz - iz) % nz;
            const double z = grid.z.coord(iz);

            for (const auto& sy : iy_list) {
                const int iy = sy.idx;
                const int my = (ny - iy) % ny;
                const double y = grid.y.coord(iy);

                for (const auto& sx : ix_list) {
                    const int ix = sx.idx;
                    const int mx = (nx - ix) % nx;
                    const Vec3d pos{grid.x.coord(ix), y, z};

                    double val = 0.0;
                    for (const lcao_detail::CenterGroup& cg : groups) {
                        const Vec3d d = pos - cg.center;
                        const double r2 = dot(d, d);
                        if (r2 >= cg.rmax2) {
                            continue;
                        }
                        for (const lcao_detail::PreparedTerm& p : cg.terms) {
                            if (std::abs(p.weight) <= 1e-15) {
                                continue;
                            }
                            val += p.weight *
                                   lcao_detail::sample_profile(
                                       profs.by_shell[p.profile_index], d,
                                       p.axis);
                        }
                    }
                    if (val == 0.0) {
                        continue;
                    }

                    const double sx_f = static_cast<double>(spec.sector.sx);
                    const double sy_f = static_cast<double>(spec.sector.sy);
                    const double sz_f = static_cast<double>(spec.sector.sz);
                    psi(ix, iy, iz) = {val, 0.0};
                    if (mx != ix) {
                        psi(mx, iy, iz) = {sx_f * val, 0.0};
                    }
                    if (my != iy) {
                        psi(ix, my, iz) = {sy_f * val, 0.0};
                        if (mx != ix) {
                            psi(mx, my, iz) = {sx_f * sy_f * val, 0.0};
                        }
                    }
                    if (mz != iz) {
                        psi(ix, iy, mz) = {sz_f * val, 0.0};
                        if (mx != ix) {
                            psi(mx, iy, mz) = {sx_f * sz_f * val, 0.0};
                        }
                        if (my != iy) {
                            psi(ix, my, mz) = {sy_f * sz_f * val, 0.0};
                            if (mx != ix) {
                                psi(mx, my, mz) = {sx_f * sy_f * sz_f * val,
                                                   0.0};
                            }
                        }
                    }
                }
            }
        });

        normalize(psi);
        return psi;
    }

    std::vector<Field3D> lower;
    lower.reserve(static_cast<std::size_t>(spec.sector_root));
    for (int r = 0; r <= spec.sector_root; ++r) {
        Field3D f =
            synthesize_lcao_raw(grid, roots[static_cast<std::size_t>(r)]);
        project_mirror_sector(f, spec.sector);
        for (int pass = 0; pass < 2; ++pass) {
            for (const Field3D& q : lower) {
                lcao_detail::subtract_real_projection(f, q);
            }
        }
        project_mirror_sector(f, spec.sector);
        normalize(f);
        if (r == spec.sector_root) {
            return f;
        }
        lower.push_back(std::move(f));
    }
    return Field3D{grid};
}

}  // namespace ses
