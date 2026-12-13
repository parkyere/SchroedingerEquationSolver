// CPU reference relax weights == defining formulas (EXPECT_DOUBLE_EQ: 4 ULP).


#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>
import ses.imaginary_time;
import ses.grid;
import ses.spectral;
import ses.vec;
import ses.potential;

#define SES_TEST_UTIL_TABLES
#include "test_util.h"

namespace {

using ses::Grid3D;
using ses::Vec3d;

TEST(ImaginaryTables, HalfPotentialWeightMatchesFormula) {
    for (const Grid3D& g : ses_test::table_grids()) {
        const std::vector<double> v =
            ses::harmonic_potential(g, 2.0, Vec3d{1.0, 2.0, 3.0});
        const double dtau = 0.05;
        const ses::ImaginaryTimePropagator3D relaxer{g, v, dtau};

        const std::vector<double>& half = relaxer.half_potential_weight();
        ASSERT_EQ(half.size(), v.size());
        for (std::size_t idx = 0; idx < v.size(); ++idx) {
            EXPECT_DOUBLE_EQ(half[idx], std::exp(-0.5 * v[idx] * dtau));
        }
    }
}

TEST(ImaginaryTables, KineticWeightMatchesFormula) {
    for (const Grid3D& g : ses_test::table_grids()) {
        const std::vector<double> v(static_cast<std::size_t>(g.size()), 0.0);
        const double dtau = 0.05;
        const ses::ImaginaryTimePropagator3D relaxer{g, v, dtau};

        const std::vector<double> kx = ses::wavenumbers(g.x);
        const std::vector<double> ky = ses::wavenumbers(g.y);
        const std::vector<double> kz = ses::wavenumbers(g.z);

        const std::vector<double>& kin = relaxer.kinetic_weight();
        ASSERT_EQ(kin.size(), static_cast<std::size_t>(g.size()));
        ses::for_each_cell(g, [&](int i, int j, int k) {
            const double kxx = kx[static_cast<std::size_t>(i)];
            const double kyy = ky[static_cast<std::size_t>(j)];
            const double kzz = kz[static_cast<std::size_t>(k)];
            const std::size_t idx = static_cast<std::size_t>(g.flat(i, j, k));
            EXPECT_DOUBLE_EQ(kin[idx],
                             std::exp(-0.5 * (kxx * kxx + kyy * kyy + kzz * kzz) * dtau));
        });
    }
}

}  // namespace
