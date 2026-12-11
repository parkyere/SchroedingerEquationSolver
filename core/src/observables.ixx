module;
#include <cassert>
#include <complex>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>
export module ses.observables;
export import ses.spectral;
export import ses.vec;
export import ses.fft;
export import ses.field;
import ses.parallel;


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
// `floor` of the norm (fewer than two such: the heaviest one). Lattice mirror
// flips i <-> (n - i) % n commute identically with the periodic DFT, so one 3D
// FFT evaluates the kinetic and potential energy of every candidate sector
// without allocating per-sector 3D fields.
inline MirrorSector lowest_mirror_sector(const Field3D& f,
                                         const std::vector<double>& potential,
                                         double floor) {
    const std::array<MirrorSector, 8> sectors = mirror_sectors(f);
    std::array<int, 8> cands{};
    int n_cand = 0;
    for (int q = 0; q < 8; ++q) {
        if (sectors[static_cast<std::size_t>(q)].weight >= floor) {
            cands[static_cast<std::size_t>(n_cand++)] = q;
        }
    }
    if (n_cand < 2) {
        return heaviest_mirror_sector(sectors);
    }

    const Grid3D& g = f.grid();
    std::array<double, 8> num_v{};
    std::array<double, 8> den_x{};
    for_each_cell(g, [&](int i, int j, int k) {
        const std::size_t flat = static_cast<std::size_t>(g.flat(i, j, k));
        std::complex<double> fx[8];
        for (int m = 0; m < 8; ++m) {
            fx[m] = f.data()[mirror_detail::image(g, i, j, k, m)];
        }
        const double v = potential[flat];
        for (int c = 0; c < n_cand; ++c) {
            const int q = cands[static_cast<std::size_t>(c)];
            const MirrorSector& s = sectors[static_cast<std::size_t>(q)];
            std::complex<double> acc{};
            for (int m = 0; m < 8; ++m) {
                acc += mirror_detail::character(m, s.sx, s.sy, s.sz) * fx[m];
            }
            const double w = std::norm(acc * 0.125);
            num_v[static_cast<std::size_t>(q)] += v * w;
            den_x[static_cast<std::size_t>(q)] += w;
        }
    });

    Field3D phi = f;
    fft(phi);
    const std::vector<double> kx = wavenumbers(g.x);
    const std::vector<double> ky = wavenumbers(g.y);
    const std::vector<double> kz = wavenumbers(g.z);
    std::array<double, 8> num_t{};
    std::array<double, 8> den_k{};
    for_each_cell(g, [&](int i, int j, int k) {
        std::complex<double> fk[8];
        for (int m = 0; m < 8; ++m) {
            fk[m] = phi.data()[mirror_detail::image(g, i, j, k, m)];
        }
        const double kxx = kx[static_cast<std::size_t>(i)];
        const double kyy = ky[static_cast<std::size_t>(j)];
        const double kzz = kz[static_cast<std::size_t>(k)];
        const double t_kin = 0.5 * (kxx * kxx + kyy * kyy + kzz * kzz);
        for (int c = 0; c < n_cand; ++c) {
            const int q = cands[static_cast<std::size_t>(c)];
            const MirrorSector& s = sectors[static_cast<std::size_t>(q)];
            std::complex<double> acc{};
            for (int m = 0; m < 8; ++m) {
                acc += mirror_detail::character(m, s.sx, s.sy, s.sz) * fk[m];
            }
            const double w = std::norm(acc * 0.125);
            num_t[static_cast<std::size_t>(q)] += t_kin * w;
            den_k[static_cast<std::size_t>(q)] += w;
        }
    });

    MirrorSector best;
    double best_energy = std::numeric_limits<double>::infinity();
    for (int c = 0; c < n_cand; ++c) {
        const std::size_t uq =
            static_cast<std::size_t>(cands[static_cast<std::size_t>(c)]);
        const double e =
            obs_ratio(num_v[uq], den_x[uq]) + obs_ratio(num_t[uq], den_k[uq]);
        if (e < best_energy) {
            best_energy = e;
            best = sectors[uq];
        }
    }
    return best;
}

namespace lz_detail {

inline std::vector<double> derivative_wavenumbers(const Grid1D& g) {
    std::vector<double> k = wavenumbers(g);
    if (g.n >= 2 && (g.n % 2 == 0)) {
        // Even-grid Nyquist mode cos(pi i) = (-1)^i has zero slope at every
        // lattice point; zeroing it preserves k_{-m} = -k_m so p = -i d/du is
        // strictly Hermitian and time-reversal odd.
        k[static_cast<std::size_t>(g.n / 2)] = 0.0;
    }
    return k;
}

}  // namespace lz_detail

// <a | L_z | b> with L_z = x p_y - y p_x (atomic units, hbar = 1), evaluated
// slab-by-slab via 1D spectral derivatives along x and y (no 3D scratch copy,
// bitwise deterministic across worker widths).
inline std::complex<double> matrix_element_lz(const Field3D& a,
                                              const Field3D& b) {
    assert(a.size() == b.size());
    const Grid3D& g = b.grid();
    const int nx = g.x.n;
    const int ny = g.y.n;
    const int nz = g.z.n;
    if (((nx & (nx - 1)) | (ny & (ny - 1))) != 0) {
        throw std::invalid_argument(
            "ses::matrix_element_lz: x and y sizes must be powers of two");
    }
    if (nx == 0 || ny == 0 || nz == 0) {
        return {};
    }

    const std::vector<double> kx = lz_detail::derivative_wavenumbers(g.x);
    const std::vector<double> ky = lz_detail::derivative_wavenumbers(g.y);
    const std::vector<std::complex<double>> wx =
        fft_twiddles(static_cast<std::size_t>(nx));
    const std::vector<std::complex<double>> wy =
        fft_twiddles(static_cast<std::size_t>(ny));

    std::vector<double> slab_re(static_cast<std::size_t>(nz), 0.0);
    std::vector<double> slab_im(static_cast<std::size_t>(nz), 0.0);
    const std::size_t slab_cells =
        static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    const std::size_t max_line =
        static_cast<std::size_t>(std::max(nx, ny));

    const std::size_t workers = static_cast<std::size_t>(parallel_workers());
    std::vector<std::vector<std::complex<double>>> worker_slabs(workers);
    std::vector<std::vector<std::complex<double>>> worker_lines(workers);

    parallel_ranges(nz, [&](int worker, int k_begin, int k_end) {
        std::vector<std::complex<double>>& lz_slab =
            worker_slabs[static_cast<std::size_t>(worker)];
        std::vector<std::complex<double>>& line =
            worker_lines[static_cast<std::size_t>(worker)];
        lz_slab.resize(slab_cells);
        line.resize(max_line);

        for (int k = k_begin; k < k_end; ++k) {
            if (nx < 2) {
                std::fill(lz_slab.begin(), lz_slab.end(),
                          std::complex<double>{});
            }
            if (nx >= 2) {
                const std::size_t unx = static_cast<std::size_t>(nx);
                for (int j = 0; j < ny; ++j) {
                    const std::size_t row_base =
                        static_cast<std::size_t>(g.flat(0, j, k));
                    for (std::size_t i = 0; i < unx; ++i) {
                        line[i] = b.data()[row_base + i];
                    }
                    fft(line.data(), unx, wx.data());
                    for (std::size_t i = 0; i < unx; ++i) {
                        line[i] *= kx[i];
                    }
                    ifft(line.data(), unx, wx.data());
                    const double neg_y = -g.y.coord(j);
                    const std::size_t srow = static_cast<std::size_t>(j) * unx;
                    for (std::size_t i = 0; i < unx; ++i) {
                        lz_slab[srow + i] = neg_y * line[i];
                    }
                }
            }

            if (ny >= 2) {
                const std::size_t unx = static_cast<std::size_t>(nx);
                const std::size_t uny = static_cast<std::size_t>(ny);
                for (int i = 0; i < nx; ++i) {
                    const std::size_t col_base =
                        static_cast<std::size_t>(g.flat(i, 0, k));
                    for (std::size_t j = 0; j < uny; ++j) {
                        line[j] = b.data()[col_base + j * unx];
                    }
                    fft(line.data(), uny, wy.data());
                    for (std::size_t j = 0; j < uny; ++j) {
                        line[j] *= ky[j];
                    }
                    ifft(line.data(), uny, wy.data());
                    const double x = g.x.coord(i);
                    const std::size_t ui = static_cast<std::size_t>(i);
                    for (std::size_t j = 0; j < uny; ++j) {
                        lz_slab[j * unx + ui] += x * line[j];
                    }
                }
            }

            double re = 0.0;
            double im = 0.0;
            const std::size_t unx = static_cast<std::size_t>(nx);
            for (int j = 0; j < ny; ++j) {
                const std::size_t row_base =
                    static_cast<std::size_t>(g.flat(0, j, k));
                const std::size_t srow = static_cast<std::size_t>(j) * unx;
                double row_re = 0.0;
                double row_im = 0.0;
                for (std::size_t i = 0; i < unx; ++i) {
                    const std::complex<double> prod =
                        std::conj(a.data()[row_base + i]) * lz_slab[srow + i];
                    row_re += prod.real();
                    row_im += prod.imag();
                }
                re += row_re;
                im += row_im;
            }
            slab_re[static_cast<std::size_t>(k)] = re;
            slab_im[static_cast<std::size_t>(k)] = im;
        }
    });

    double total_re = 0.0;
    double total_im = 0.0;
    for (int k = 0; k < nz; ++k) {
        total_re += slab_re[static_cast<std::size_t>(k)];
        total_im += slab_im[static_cast<std::size_t>(k)];
    }
    const double dv = g.cell_volume();
    return std::complex<double>{total_re * dv, total_im * dv};
}

// Scale-invariant orbital angular momentum expectation <L_z> in units of hbar.
inline double mean_lz(const Field3D& f) {
    const double den = norm_sq(f);
    if (!(den > 0.0)) {
        return 0.0;
    }
    return obs_ratio(matrix_element_lz(f, f).real(), den);
}

// Coupling between two orthogonal real standing-wave partners (a, b):
//   <a | L_z | b> = -i ell,   L_0 = |ell|.
// Choosing psi_+- = (a + i * phase_sign_for(+-1) * b) / sqrt(2) sign-locks
// <psi_+ | L_z | psi_+> = +L_0 and <psi_- | L_z | psi_-> = -L_0 regardless of
// arbitrary +-1 solver signs on a and b.
struct ChiralCoupling {
    double ell = 0.0;        // -Im <a | L_z | b>
    double magnitude = 0.0;  // L_0 = |ell| >= 0

    constexpr double phase_sign_for(int chirality) const noexcept {
        if (chirality == 0) {
            return 0.0;
        }
        const double base = ell >= 0.0 ? 1.0 : -1.0;
        return chirality > 0 ? base : -base;
    }
};

inline ChiralCoupling chiral_coupling(const Field3D& a, const Field3D& b) {
    const double ell = -matrix_element_lz(a, b).imag();
    return ChiralCoupling{ell, std::abs(ell)};
}

inline Field3D make_chiral_pair(const Field3D& a, const Field3D& b,
                                int chirality) {
    assert(a.size() == b.size() && chirality != 0);
    const ChiralCoupling coup = chiral_coupling(a, b);
    const std::complex<double> ib{0.0, coup.phase_sign_for(chirality)};
    const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
    Field3D out{a.grid()};
    for (std::size_t n = 0; n < out.data().size(); ++n) {
        out.data()[n] = inv_sqrt2 * (a.data()[n] + ib * b.data()[n]);
    }
    normalize(out);
    return out;
}

// Fast <L_z> for psi = c_a |a> + c_b |b> over real orthonormal partners (a, b)
// with ell_ab = -Im <a | L_z | b>: <psi | L_z | psi> / <psi | psi>.
inline double two_state_mean_lz(double ell_ab, std::complex<double> c_a,
                                std::complex<double> c_b,
                                double norm_sq_psi) noexcept {
    return obs_ratio(2.0 * ell_ab * (std::conj(c_a) * c_b).imag(), norm_sq_psi);
}

}  // namespace ses
