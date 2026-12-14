module;
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>
export module ses.scenario.field_control;
import ses.grid;
import ses.vec;

// Static uniform E / B field controls (hydrogen scene): SIGNED magnitude +
// coordinate axis for each. Sign is physical (E -> -E flips the potential
// tilt; B -> -B reverses the Larmor sense) so "on" is != 0, never > 0.
// CONTRACT: tests/field_control_test.cpp.

export namespace ses_shell {

// A field is active in EITHER direction; only exactly zero is "off".
constexpr bool field_active(double x) noexcept { return x != 0.0; }

struct FieldControl {
    double e0 = 0.0;  // E magnitude (au), signed; 0 = off
    double b = 0.0;   // B magnitude (au), signed; 0 = off
    int e_axis = 2;   // 0=x 1=y 2=z
    int b_axis = 2;

    constexpr bool e_active() const noexcept { return field_active(e0); }
    constexpr bool b_active() const noexcept { return field_active(b); }
    constexpr bool any_active() const noexcept { return e_active() || b_active(); }

    // The same V on the device: the axis of a field that is off is ignored.
    constexpr bool same_potential(const FieldControl& o) const noexcept {
        return e0 == o.e0 && b == o.b && (!e_active() || e_axis == o.e_axis) &&
               (!b_active() || b_axis == o.b_axis);
    }

    constexpr ses::Vec3d e_vector() const noexcept {
        return {e_axis == 0 ? e0 : 0.0, e_axis == 1 ? e0 : 0.0,
                e_axis == 2 ? e0 : 0.0};
    }
    constexpr ses::Vec3d b_vector() const noexcept {
        return {b_axis == 0 ? b : 0.0, b_axis == 1 ? b : 0.0,
                b_axis == 2 ? b : 0.0};
    }

    // z -> x -> y -> z (matches the existing B-axis toggle order).
    void cycle_e_axis() noexcept { e_axis = (e_axis + 1) % 3; }
    void cycle_b_axis() noexcept { b_axis = (b_axis + 1) % 3; }

    // Potential tilt of a uniform E along the chosen axis: E * (coordinate
    // along that axis). Odd in E -- the field really points the other way.
    static constexpr double e_tilt(double e0, double coord_along_axis) noexcept {
        return e0 * coord_along_axis;
    }

    static constexpr const char* axis_name(int axis) noexcept {
        return axis == 0 ? "x" : (axis == 1 ? "y" : "z");
    }
};

// Saturation radius of the relax tilt: |E| Rc = 0.6 x the target's binding
// energy. A dressed level is a resonance; under the full tilt imaginary time
// leaves it for the box-seam wall, |E| x 80 a0 deep. Real time keeps the true
// field.
inline double relax_tilt_radius(double e0, double binding) noexcept {
    return 0.6 * binding / std::abs(e0);
}

// V + E clamp(r_axis, -Rc, Rc): the potential imaginary time runs in.
inline std::vector<double> relax_tilted_potential(std::vector<double> v,
                                                  const ses::Grid3D& g,
                                                  double e0, int axis,
                                                  double binding) {
    if (!field_active(e0)) {
        return v;
    }
    const double rc = relax_tilt_radius(e0, binding);
    ses::parallel_for_each_cell(g, [&](int i, int j, int k, int flat) {
        const double r[3] = {g.x.coord(i), g.y.coord(j), g.z.coord(k)};
        v[static_cast<std::size_t>(flat)] +=
            FieldControl::e_tilt(e0, std::clamp(r[axis], -rc, rc));
    });
    return v;
}

}  // namespace ses_shell
