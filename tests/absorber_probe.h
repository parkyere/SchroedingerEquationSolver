// The absorber a BaseDirector scene steps with, against a free 1D packet.
// Include AFTER the ses module imports; no std includes, as in test_util.h
// (the consumer needs <cmath> <cstddef> <vector>, ses.field, ses.grid,
// ses.propagator, ses.wavepacket and ses.scenario.base_director).
#ifndef SES_TESTS_ABSORBER_PROBE_H
#define SES_TESTS_ABSORBER_PROBE_H

namespace ses_test {

// Never instantiated: names protected members through a derived class.
struct AbsorberProbe : ses_shell::BaseDirector {
    // Per-step mask of the CPU path along x through the box centre.
    static std::vector<double> x_mask(ses_shell::BaseDirector& d) {
        (d.*(&AbsorberProbe::advance_cpu))(0);  // builds the mask, no step
        const std::vector<double>& mask = d.*(&AbsorberProbe::cpu_mask_);
        const ses::Grid3D& g = d.grid();
        std::vector<double> line;
        for (int i = 0; i < g.x.n; ++i) {
            line.push_back(mask[static_cast<std::size_t>(
                g.flat(i, g.y.n / 2, g.z.n / 2))]);
        }
        return line;
    }
};

struct FreePacket {
    double x0;
    double sigma;
    double k0;
};

// Norm left after flying for time t through the mask.
inline double absorber_residue(const std::vector<double>& mask,
                               const ses::Grid1D& g, double dt, FreePacket p,
                               double t) {
    const std::vector<double> free_v(mask.size(), 0.0);
    const ses::SplitOperator1D prop{g, free_v, dt};
    ses::Field1D psi = ses::gaussian_wavepacket(g, p.x0, p.sigma, p.k0);
    const long steps = std::lround(t / dt);
    for (long s = 0; s < steps; ++s) {
        prop.step(psi);
        for (int i = 0; i < g.n; ++i) {
            psi[i] *= mask[static_cast<std::size_t>(i)];
        }
    }
    return ses::norm_sq(psi);
}

}  // namespace ses_test

#endif  // SES_TESTS_ABSORBER_PROBE_H
