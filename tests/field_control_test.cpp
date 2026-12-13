// Static uniform E / B field controls behind the hydrogen panel sliders and
// the director's field gates. The user must be able to point either field
// in EITHER direction ALONG ANY AXIS: a negative value is a real, active field
// (E -> -E flips the potential tilt, B -> -B reverses the Larmor sense), so
// "field is on" means != 0, never > 0; and both fields carry a coordinate
// axis (0=x,1=y,2=z), not a hardwired +z. Contract for
// scenario/src/field_control.ixx.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

import ses.field;
import ses.grid;
import ses.imaginary_time;
import ses.observables;
import ses.potential;
import ses.scenario.field_control;
import ses.vec;
import ses.wavepacket;

namespace {

using ses_shell::FieldControl;
using ses_shell::field_active;

TEST(FieldControl, BothFieldsCarryAnAxisDefaultingToZ) {
    const FieldControl f{};
    EXPECT_EQ(f.e_axis, 2);
    EXPECT_EQ(f.b_axis, 2);
}

TEST(FieldControl, AxisCyclesXYZAndWraps) {
    FieldControl f{};
    f.cycle_e_axis();  // z -> x
    EXPECT_EQ(f.e_axis, 0);
    f.cycle_e_axis();  // x -> y
    EXPECT_EQ(f.e_axis, 1);
    f.cycle_e_axis();  // y -> z
    EXPECT_EQ(f.e_axis, 2);
    // Independent of B's axis.
    EXPECT_EQ(f.b_axis, 2);
    f.cycle_b_axis();
    EXPECT_EQ(f.b_axis, 0);
    EXPECT_EQ(f.e_axis, 2);
}

TEST(FieldControl, AxisNameIsXYZ) {
    EXPECT_STREQ(FieldControl::axis_name(0), "x");
    EXPECT_STREQ(FieldControl::axis_name(1), "y");
    EXPECT_STREQ(FieldControl::axis_name(2), "z");
}

TEST(FieldControl, ZeroIsOff) {
    EXPECT_FALSE(field_active(0.0));
    EXPECT_FALSE(field_active(-0.0));
}

TEST(FieldControl, PositiveIsOn) {
    EXPECT_TRUE(field_active(0.05));
    EXPECT_TRUE(field_active(1e-9));
}

TEST(FieldControl, NegativeIsOnToo) {
    // The defect this pins: a > 0 gate silently treats -0.05 as "no field".
    EXPECT_TRUE(field_active(-0.05));
    EXPECT_TRUE(field_active(-1e-9));
}

TEST(FieldControl, DefaultsAreBothOff) {
    const FieldControl f{};
    EXPECT_DOUBLE_EQ(f.e0, 0.0);
    EXPECT_DOUBLE_EQ(f.b, 0.0);
    EXPECT_FALSE(f.e_active());
    EXPECT_FALSE(f.b_active());
    EXPECT_FALSE(f.any_active());
}

TEST(FieldControl, EitherSignActivatesEachField) {
    FieldControl f{};
    f.e0 = -0.05;
    EXPECT_TRUE(f.e_active());
    EXPECT_FALSE(f.b_active());
    EXPECT_TRUE(f.any_active());
    f.e0 = 0.0;
    f.b = -0.2;
    EXPECT_FALSE(f.e_active());
    EXPECT_TRUE(f.b_active());
    EXPECT_TRUE(f.any_active());
}

// The E tilt E*z is odd in E: the potential added for -E is the negative of
// the one added for +E, so the field really points the other way.
TEST(FieldControl, ETiltIsOddInE) {
    EXPECT_DOUBLE_EQ(FieldControl::e_tilt(-0.05, 3.0),
                     -FieldControl::e_tilt(0.05, 3.0));
    EXPECT_DOUBLE_EQ(FieldControl::e_tilt(0.05, 3.0), 0.15);
    EXPECT_DOUBLE_EQ(FieldControl::e_tilt(0.05, -3.0), -0.15);
}

// ---- imaginary time under a static E ----

// Long along E, a transverse box that just holds the 1s; h = 1/2.
const ses::Grid3D kStarkGrid{ses::Grid1D{-64.0, 64.0, 256},
                             ses::Grid1D{-8.0, 8.0, 32},
                             ses::Grid1D{-8.0, 8.0, 32}};

TEST(RelaxTilt, IsTheUniformFieldInsideRcAndFlatOutside) {
    const std::vector<double> zero(static_cast<std::size_t>(kStarkGrid.size()),
                                   0.0);
    for (const double e0 : {0.02, -0.05}) {
        for (const double binding : {0.5, 0.125}) {
            const double rc = ses_shell::relax_tilt_radius(e0, binding);
            EXPECT_LT(std::abs(e0) * rc, binding);
            EXPECT_GT(std::abs(e0) * rc, 0.5 * binding);
            for (const int axis : {0, 1, 2}) {
                const std::vector<double> v = ses_shell::relax_tilted_potential(
                    zero, kStarkGrid, e0, axis, binding);
                for (const int p : {0, 7, 16, 31}) {
                    const int idx[3] = {axis == 0 ? 8 * p : 128,
                                        axis == 1 ? p : 16,
                                        axis == 2 ? p : 16};
                    const ses::Grid1D& ax =
                        axis == 0 ? kStarkGrid.x : kStarkGrid.y;
                    const double c = ax.coord(idx[axis]);
                    EXPECT_DOUBLE_EQ(
                        v[static_cast<std::size_t>(
                            kStarkGrid.flat(idx[0], idx[1], idx[2]))],
                        e0 * std::clamp(c, -rc, rc));
                }
            }
        }
    }
}

struct Relaxed {
    double energy;
    double x;
};

Relaxed relax_1s(const std::vector<double>& v, double tau) {
    constexpr double kDtau = 0.05;  // the app's
    ses::Field3D psi = ses::gaussian_wavepacket(
        kStarkGrid, ses::Vec3d{}, ses::Vec3d{1.3, 1.3, 1.3}, ses::Vec3d{});
    const ses::ImaginaryTimePropagator3D relaxer{kStarkGrid, v, kDtau};
    relaxer.relax(psi, static_cast<int>(std::lround(tau / kDtau)));
    return {ses::mean_energy(psi, v), ses::mean_position(psi).x};
}

// E = 0.02: <x> = -alpha E (alpha = 4.5; 4.81 at this h), dE = -(9/4) E^2.
// Control: the full tilt's box ground is the seam wall at x = -64, 1.28 Ha
// deep, and the same imaginary time falls into it.
TEST(RelaxTilt, ImaginaryTimeKeepsThePolarisedGroundState) {
    constexpr double kE0 = 0.02;
    constexpr double kTau = 32.0;
    const std::vector<double> bare =
        ses::regularized_coulomb_potential(kStarkGrid, 1.0, ses::Vec3d{});
    const Relaxed free = relax_1s(bare, 16.0);
    const Relaxed field = relax_1s(
        ses_shell::relax_tilted_potential(bare, kStarkGrid, kE0, 0, 0.5), kTau);
    EXPECT_NEAR(free.x, 0.0, 1e-6);
    EXPECT_NEAR(field.x, -4.5 * kE0, 0.1 * 4.5 * kE0);
    EXPECT_NEAR(field.energy - free.energy, -2.25 * kE0 * kE0,
                0.1 * 2.25 * kE0 * kE0);

    const Relaxed wall =
        relax_1s(ses::tilted_potential(bare, kStarkGrid, kE0, 0), kTau);
    EXPECT_LT(wall.x, -40.0);
}

}  // namespace
