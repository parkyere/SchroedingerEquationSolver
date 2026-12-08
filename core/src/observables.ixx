module;
#include <complex>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <utility>
#include <vector>
export module ses.observables;
export import ses.spectral;
export import ses.vec;
export import ses.fft;
export import ses.field;


// Scale-invariant (norm cancels) -> valid on unnormalized fields.


export namespace ses {

// Guards: den==0 -> 0 (avoid 0/0 NaN in readouts); clamp negative variance
// (FP cancellation) before sqrt.
inline double obs_ratio(double num, double den) noexcept {
    return den > 0.0 ? num / den : 0.0;
}
inline double obs_sigma(double second_moment, double mean) noexcept {
    return std::sqrt(std::max(0.0, second_moment - mean * mean));
}

inline double mean_position(const Field1D& f) noexcept {
    double num = 0.0;
    double den = 0.0;
    for (int i = 0; i < f.size(); ++i) {
        const double w = std::norm(f[i]);
        num += f.grid().coord(i) * w;
        den += w;
    }
    return obs_ratio(num, den);
}

inline double sigma_x(const Field1D& f) noexcept {
    double num = 0.0;
    double den = 0.0;
    for (int i = 0; i < f.size(); ++i) {
        const double x = f.grid().coord(i);
        const double w = std::norm(f[i]);
        num += x * x * w;
        den += w;
    }
    return obs_sigma(obs_ratio(num, den), mean_position(f));
}

inline double mean_momentum(const Field1D& f) {
    std::vector<std::complex<double>> phi = f.data();
    fft(phi);
    const std::vector<double> k = wavenumbers(f.grid());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t j = 0; j < phi.size(); ++j) {
        const double w = std::norm(phi[j]);
        num += k[j] * w;
        den += w;
    }
    return obs_ratio(num, den);
}

// Each term normalized separately -> Parseval factor cancels within the term.
inline double mean_energy(const Field1D& f, const std::vector<double>& potential) {
    double num_v = 0.0;
    double den_x = 0.0;
    for (int i = 0; i < f.size(); ++i) {
        const double w = std::norm(f[i]);
        num_v += potential[static_cast<std::size_t>(i)] * w;
        den_x += w;
    }

    std::vector<std::complex<double>> phi = f.data();
    fft(phi);
    const std::vector<double> k = wavenumbers(f.grid());
    double num_t = 0.0;
    double den_k = 0.0;
    for (std::size_t j = 0; j < phi.size(); ++j) {
        const double w = std::norm(phi[j]);
        num_t += 0.5 * k[j] * k[j] * w;
        den_k += w;
    }

    return obs_ratio(num_v, den_x) + obs_ratio(num_t, den_k);
}

// Var(H) = ||(H-<H>)psi||^2/||psi||^2 residual form
// (LOCK: observables_test HighEnergyEigenstate).
inline double energy_variance(const Field1D& f, const std::vector<double>& potential) {
    std::vector<std::complex<double>> hpsi = f.data();
    fft(hpsi);
    const std::vector<double> k = wavenumbers(f.grid());
    for (std::size_t j = 0; j < hpsi.size(); ++j) {
        hpsi[j] *= 0.5 * k[j] * k[j];
    }
    ifft(hpsi);
    double num_h = 0.0;
    double den = 0.0;
    for (int i = 0; i < f.size(); ++i) {
        const std::size_t s = static_cast<std::size_t>(i);
        hpsi[s] += potential[s] * f[i];
        den += std::norm(f[i]);
        num_h += (std::conj(f[i]) * hpsi[s]).real();
    }
    const double mean = obs_ratio(num_h, den);
    // Residual, not naive <H^2>-<H>^2: the latter's E^2-scaled cancellation
    // floor defeats the absolute 1e-8 eigenstate gate at high rungs.
    double num_var = 0.0;
    for (int i = 0; i < f.size(); ++i) {
        const std::size_t s = static_cast<std::size_t>(i);
        num_var += std::norm(hpsi[s] - mean * f[i]);
    }
    return obs_ratio(num_var, den);
}

// Deliberately NOT scale-invariant (unlike the others): tunneling readout is
// measured against the initial unit norm, so absorbed flux must reduce it.
inline double probability_in_range(const Field1D& f, double a, double b) noexcept {
    double acc = 0.0;
    for (int i = 0; i < f.size(); ++i) {
        const double x = f.grid().coord(i);
        if (x >= a && x < b) {
            acc += std::norm(f[i]);
        }
    }
    return acc * f.grid().spacing();
}

// ---- 3D observables ----
// Voxel sweeps share ses.grid for_each_cell (i inner, bitwise-fixed order).

inline Vec3d mean_position(const Field3D& f) noexcept {
    const Grid3D& g = f.grid();
    Vec3d num{};
    double den = 0.0;
    for_each_cell(g, [&](int i, int j, int k) {
        const double w = std::norm(f(i, j, k));
        num.x += g.x.coord(i) * w;
        num.y += g.y.coord(j) * w;
        num.z += g.z.coord(k) * w;
        den += w;
    });
    return Vec3d{obs_ratio(num.x, den), obs_ratio(num.y, den),
                 obs_ratio(num.z, den)};
}

inline Vec3d sigma_position(const Field3D& f) noexcept {
    const Grid3D& g = f.grid();
    Vec3d num{};
    double den = 0.0;
    for_each_cell(g, [&](int i, int j, int k) {
        const double w = std::norm(f(i, j, k));
        const double x = g.x.coord(i);
        const double y = g.y.coord(j);
        const double z = g.z.coord(k);
        num.x += x * x * w;
        num.y += y * y * w;
        num.z += z * z * w;
        den += w;
    });
    const Vec3d m = mean_position(f);
    return Vec3d{obs_sigma(obs_ratio(num.x, den), m.x),
                 obs_sigma(obs_ratio(num.y, den), m.y),
                 obs_sigma(obs_ratio(num.z, den), m.z)};
}

inline Vec3d mean_momentum(const Field3D& f) {
    Field3D phi = f;
    fft(phi);
    const Grid3D& g = f.grid();
    const std::vector<double> kx = wavenumbers(g.x);
    const std::vector<double> ky = wavenumbers(g.y);
    const std::vector<double> kz = wavenumbers(g.z);
    Vec3d num{};
    double den = 0.0;
    for_each_cell(g, [&](int i, int j, int k) {
        const double w = std::norm(phi(i, j, k));
        num.x += kx[static_cast<std::size_t>(i)] * w;
        num.y += ky[static_cast<std::size_t>(j)] * w;
        num.z += kz[static_cast<std::size_t>(k)] * w;
        den += w;
    });
    return Vec3d{obs_ratio(num.x, den), obs_ratio(num.y, den),
                 obs_ratio(num.z, den)};
}

// mass default 1.0: exact division by 1.0 is a no-op -> oracles untouched.
inline double mean_energy(const Field3D& f, const std::vector<double>& potential,
                          double mass = 1.0) {
    double num_v = 0.0;
    double den_x = 0.0;
    for (std::size_t i = 0; i < f.data().size(); ++i) {
        const double w = std::norm(f.data()[i]);
        num_v += potential[i] * w;
        den_x += w;
    }

    Field3D phi = f;
    fft(phi);
    const Grid3D& g = f.grid();
    const std::vector<double> kx = wavenumbers(g.x);
    const std::vector<double> ky = wavenumbers(g.y);
    const std::vector<double> kz = wavenumbers(g.z);
    double num_t = 0.0;
    double den_k = 0.0;
    for_each_cell(g, [&](int i, int j, int k) {
        const double w = std::norm(phi(i, j, k));
        const double kxx = kx[static_cast<std::size_t>(i)];
        const double kyy = ky[static_cast<std::size_t>(j)];
        const double kzz = kz[static_cast<std::size_t>(k)];
        num_t += 0.5 * (kxx * kxx + kyy * kyy + kzz * kzz) / mass * w;
        den_k += w;
    });

    return obs_ratio(num_v, den_x) + obs_ratio(num_t, den_k);
}

namespace mirror_detail {

// Flat index of the mirror image of (i, j, k) under the flips in `g`
// (bit 0 = x, 1 = y, 2 = z) about the box centre. Periodic origin-symmetric
// axis: cell i <-> n - i, cell 0 is its own image.
inline std::size_t image(const Grid3D& grid, int i, int j, int k, int g) noexcept {
    const int mi = (g & 1) != 0 ? (grid.x.n - i) % grid.x.n : i;
    const int mj = (g & 2) != 0 ? (grid.y.n - j) % grid.y.n : j;
    const int mk = (g & 4) != 0 ? (grid.z.n - k) % grid.z.n : k;
    return static_cast<std::size_t>(grid.flat(mi, mj, mk));
}

// Character of group element g in sector (sx, sy, sz).
inline constexpr double character(int g, int sx, int sy, int sz) noexcept {
    return static_cast<double>(((g & 1) != 0 ? sx : 1) * ((g & 2) != 0 ? sy : 1) *
                               ((g & 4) != 0 ? sz : 1));
}

}  // namespace mirror_detail

// <P_axis>: +1 even, -1 odd under u -> -u about the box centre.
inline double mirror_parity(const Field3D& f, int axis) noexcept {
    const Grid3D& g = f.grid();
    double num = 0.0;
    double den = 0.0;
    for_each_cell(g, [&](int i, int j, int k) {
        const std::complex<double> a = f(i, j, k);
        const std::size_t m = mirror_detail::image(g, i, j, k, 1 << axis);
        num += (std::conj(f.data()[m]) * a).real();
        den += std::norm(a);
    });
    return obs_ratio(num, den);
}

// P(distance to the nearest of `centers` < radius). Scale-invariant.
inline double probability_near(const Field3D& f, std::span<const Vec3d> centers,
                               double radius) noexcept {
    const Grid3D& g = f.grid();
    const double r2 = radius * radius;
    double inside = 0.0;
    double total = 0.0;
    for_each_cell(g, [&](int i, int j, int k) {
        const double w = std::norm(f(i, j, k));
        total += w;
        if (w == 0.0) {
            return;
        }
        const double x = g.x.coord(i);
        const double y = g.y.coord(j);
        const double z = g.z.coord(k);
        for (const Vec3d& c : centers) {
            const double dx = x - c.x;
            const double dy = y - c.y;
            const double dz = z - c.z;
            if (dx * dx + dy * dy + dz * dz < r2) {
                inside += w;
                break;
            }
        }
    });
    return obs_ratio(inside, total);
}

// One of the 8 parity sectors of the mirror group {x, y, z -> -x, -y, -z}
// about the box centre (D2h): signs +-1, and the share of the norm it holds.
struct MirrorSector {
    int sx{1};
    int sy{1};
    int sz{1};
    double weight{};
};

// The 8 sectors with their shares of |f|^2: index bit 0 = x odd, bit 1 = y
// odd, bit 2 = z odd.
inline std::array<MirrorSector, 8> mirror_sectors(const Field3D& f) noexcept {
    const Grid3D& grid = f.grid();
    double overlap[8] = {};  // Re <f | g f>
    for_each_cell(grid, [&](int i, int j, int k) {
        const std::complex<double> a = std::conj(f(i, j, k));
        for (int g = 0; g < 8; ++g) {
            overlap[g] +=
                (a * f.data()[mirror_detail::image(grid, i, j, k, g)]).real();
        }
    });
    std::array<MirrorSector, 8> out;
    for (int q = 0; q < 8; ++q) {
        const int sx = (q & 1) != 0 ? -1 : 1;
        const int sy = (q & 2) != 0 ? -1 : 1;
        const int sz = (q & 4) != 0 ? -1 : 1;
        double w = 0.0;
        for (int g = 0; g < 8; ++g) {
            w += mirror_detail::character(g, sx, sy, sz) * overlap[g];
        }
        out[static_cast<std::size_t>(q)] =
            MirrorSector{sx, sy, sz, obs_ratio(w / 8.0, overlap[0])};
    }
    return out;
}

// The heaviest of `sectors` (ties: first in +++, -++, +-+ ...).
inline MirrorSector heaviest_mirror_sector(
    const std::array<MirrorSector, 8>& sectors) noexcept {
    return *std::max_element(sectors.begin(), sectors.end(),
                             [](const MirrorSector& a, const MirrorSector& b) {
                                 return a.weight < b.weight;
                             });
}

// Sector with the largest share of |f|^2 (ties as above).
inline MirrorSector dominant_mirror_sector(const Field3D& f) noexcept {
    return heaviest_mirror_sector(mirror_sectors(f));
}

// f <- its component in sector s: (1/8) sum_g chi_s(g) f(g r). Not renormalized.
inline void project_mirror_sector(Field3D& f, const MirrorSector& s) {
    const Grid3D& grid = f.grid();
    std::vector<std::complex<double>> out(f.data().size());
    parallel_for_each_cell(grid, [&](int i, int j, int k, int flat) {
        std::complex<double> acc{};
        for (int g = 0; g < 8; ++g) {
            acc += mirror_detail::character(g, s.sx, s.sy, s.sz) *
                   f.data()[mirror_detail::image(grid, i, j, k, g)];
        }
        out[static_cast<std::size_t>(flat)] = acc / 8.0;
    });
    f.data() = std::move(out);
}

// f <- (f + sign * f(mirror r)) / 2 along `axis`: its even (sign +1) or odd
// (-1) part. Not renormalized.
inline void project_mirror_parity(Field3D& f, int axis, int sign) {
    const Grid3D& grid = f.grid();
    const double s = static_cast<double>(sign);
    std::vector<std::complex<double>> out(f.data().size());
    parallel_for_each_cell(grid, [&](int i, int j, int k, int flat) {
        const std::size_t n = static_cast<std::size_t>(flat);
        out[n] = 0.5 * (f.data()[n] +
                        s * f.data()[mirror_detail::image(grid, i, j, k, 1 << axis)]);
    });
    f.data() = std::move(out);
}

// Sector whose component has the lowest <H> among those holding at least
// `floor` of the norm (fewer than two such: the heaviest one). For a level
// pair split across two sectors that is the lower member when each component
// is one level; `floor` keeps a trace of some deeper state from being taken
// for one.
inline MirrorSector lowest_mirror_sector(const Field3D& f,
                                         const std::vector<double>& potential,
                                         double floor) {
    const std::array<MirrorSector, 8> sectors = mirror_sectors(f);
    const auto heavy = [floor](const MirrorSector& s) {
        return s.weight >= floor;
    };
    if (std::count_if(sectors.begin(), sectors.end(), heavy) < 2) {
        return heaviest_mirror_sector(sectors);
    }
    MirrorSector best;
    double best_energy = std::numeric_limits<double>::infinity();
    for (const MirrorSector& s : sectors) {
        if (!heavy(s)) {
            continue;
        }
        Field3D part = f;
        project_mirror_sector(part, s);
        const double e = mean_energy(part, potential);
        if (e < best_energy) {
            best_energy = e;
            best = s;
        }
    }
    return best;
}

}  // namespace ses
