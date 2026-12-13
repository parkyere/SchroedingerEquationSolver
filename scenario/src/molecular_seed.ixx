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
import ses.wavepacket;


// Molecular seed helpers: random_molecular_seed supplies normalized random
// multi-Gaussian seeds (MoleculeDirectorBase::seed_random); symmetry-tagged
// H2+ / ring helpers remain for unit tests (H2+ uses ses.spheroidal, Benzene
// uses ses.lcao).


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

// Deflation-chain seed for state k of a planar molecule (nuclei at z = 0):
// one REAL Gaussian off every mirror plane, so each of the 8 parity sectors
// is populated (sigma and pi states alike are reachable) and degenerate
// pairs come out as standing waves, not ring currents. reach = ring radius.
ses::Field3D ladder_seed(const ses::Grid3D& g, int k, double reach) {
    // In units of reach: radii inside the ring, a lift off the plane, widths
    // that leave the packet on both sides of it.
    constexpr double kRhoInner = 0.60;
    constexpr double kRhoStep = 0.13;
    constexpr int kRhoSteps = 3;
    constexpr double kLift = 0.25;
    constexpr double kSigmaPlane = 0.50;
    constexpr double kSigmaZ = 0.34;
    // 22.5 deg + k * 45 deg: 22.5 deg off every in-plane mirror.
    const double theta = (2.0 * k + 1.0) * std::numbers::pi / 8.0;
    const double rho = reach * (kRhoInner + kRhoStep * (k % kRhoSteps));
    const double z0 = (k % 2 == 0 ? 1.0 : -1.0) * kLift * reach;
    return ses::gaussian_wavepacket(
        g, ses::Vec3d{rho * std::cos(theta), rho * std::sin(theta), z0},
        ses::Vec3d{kSigmaPlane * reach, kSigmaPlane * reach, kSigmaZ * reach},
        ses::Vec3d{});
}

// Seed of rung j of the z-odd (pi) chain: the z-odd part of every other
// ladder_seed (consecutive rungs a quarter turn apart), normalized. Off the
// in-plane mirrors: the four z-odd sectors populated, the z-even ones empty.
ses::Field3D pi_seed(const ses::Grid3D& g, int j, double reach) {
    ses::Field3D f = ladder_seed(g, 2 * j, reach);
    ses::project_mirror_parity(f, 2, -1);
    ses::normalize(f);
    return f;
}

}  // namespace ses_shell
