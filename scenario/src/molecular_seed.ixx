module;
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <complex>
#include <numbers>
#include <random>
#include <vector>
export module ses.scenario.molecular_seed;
export import ses.field;
export import ses.grid;
import ses.observables;


// Molecular seed helpers: random_molecular_seed supplies normalized random
// multi-Gaussian seeds (MoleculeDirectorBase::seed_random); the symmetry-tagged
// H2+ seeds remain for unit tests (the scenes use ses.spheroidal and ses.lcao).


export namespace ses_shell {

enum class MolOrbital { SigmaG, SigmaU, PiUy, PiUz, SigmaG2 };

// Only the irrep matters; ITP polishes the radial profile.
ses::Field3D molecular_orbital_seed(const ses::Grid3D& g, MolOrbital sym) {
    constexpr double kSeedSigma = 2.0;  // Bohr
    const double s2 = 4.0 * kSeedSigma * kSeedSigma;
    ses::Field3D f{g};
    for (int k = 0; k < g.z.n; ++k) {
        const double z = g.z.coord(k);
        for (int j = 0; j < g.y.n; ++j) {
            const double y = g.y.coord(j);
            for (int i = 0; i < g.x.n; ++i) {
                const double x = g.x.coord(i);
                const double env = std::exp(-(x * x + y * y + z * z) / s2);
                double factor = 1.0;
                switch (sym) {
                    case MolOrbital::SigmaG:
                        factor = 1.0;
                        break;
                    case MolOrbital::SigmaU:
                        factor = x;
                        break;
                    case MolOrbital::PiUy:
                        factor = y;
                        break;
                    case MolOrbital::PiUz:
                        factor = z;
                        break;
                    case MolOrbital::SigmaG2:
                        factor = 1.0 - (x * x + y * y + z * z) / s2;
                        break;
                }
                f(i, j, k) = std::complex<double>{factor * env, 0.0};
            }
        }
    }
    ses::normalize(f);
    return f;
}

// Symmetry-broken seed: random-phase Gaussian blobs, deterministic in `seed`.
ses::Field3D random_molecular_seed(const ses::Grid3D& g, std::uint64_t seed) {
    constexpr int kBlobs = 5;
    constexpr double kReach = 0.30;
    constexpr double kBlobSigma = 2.5;
    const double s2 = 4.0 * kBlobSigma * kBlobSigma;
    const double bx = std::max(std::abs(g.x.xmin), std::abs(g.x.xmax));
    const double by = std::max(std::abs(g.y.xmin), std::abs(g.y.xmax));
    const double bz = std::max(std::abs(g.z.xmin), std::abs(g.z.xmax));

    std::mt19937_64 rng{seed};
    std::uniform_real_distribution<double> pos(-1.0, 1.0);
    std::uniform_real_distribution<double> phase(0.0,
                                                 2.0 * std::numbers::pi);
    std::uniform_real_distribution<double> amp(0.5, 1.0);

    // The Gaussian factorizes: one table per axis and blob.
    const auto axis_table = [s2](const ses::Grid1D& ax, double c) {
        std::vector<double> t(static_cast<std::size_t>(ax.n));
        for (int i = 0; i < ax.n; ++i) {
            const double d = ax.coord(i) - c;
            t[static_cast<std::size_t>(i)] = std::exp(-d * d / s2);
        }
        return t;
    };
    struct Blob {
        std::vector<double> ex, ey, ez;
        std::complex<double> w;
    };
    std::vector<Blob> blobs(kBlobs);
    for (Blob& b : blobs) {
        b.ex = axis_table(g.x, kReach * bx * pos(rng));
        b.ey = axis_table(g.y, kReach * by * pos(rng));
        b.ez = axis_table(g.z, kReach * bz * pos(rng));
        const double ph = phase(rng);
        b.w = amp(rng) * std::complex<double>{std::cos(ph), std::sin(ph)};
    }

    ses::Field3D f{g};
    for (int k = 0; k < g.z.n; ++k) {
        for (int j = 0; j < g.y.n; ++j) {
            for (const Blob& b : blobs) {
                const std::complex<double> wyz =
                    b.w * (b.ey[static_cast<std::size_t>(j)] *
                           b.ez[static_cast<std::size_t>(k)]);
                for (int i = 0; i < g.x.n; ++i) {
                    f(i, j, k) += wyz * b.ex[static_cast<std::size_t>(i)];
                }
            }
        }
    }
    ses::normalize(f);
    return f;
}

}  // namespace ses_shell
