module;
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>
export module ses.field;
export import ses.grid;
import ses.parallel;

export namespace ses {

// Direction tag for every ladder-operator API (ses.ladder, ses.lattice2d).
enum class Rung { Raise, Lower };

class Field1D {
public:
    explicit Field1D(Grid1D grid)
        : grid_(grid), data_(static_cast<std::size_t>(grid.n)) {}

    int size() const noexcept { return grid_.n; }
    const Grid1D& grid() const noexcept { return grid_; }

    std::complex<double>& operator[](int i) noexcept { return data_[static_cast<std::size_t>(i)]; }
    const std::complex<double>& operator[](int i) const noexcept { return data_[static_cast<std::size_t>(i)]; }

    std::vector<std::complex<double>>& data() noexcept { return data_; }
    const std::vector<std::complex<double>>& data() const noexcept { return data_; }

private:
    Grid1D grid_;
    std::vector<std::complex<double>> data_;
};

inline double norm_sq(const Field1D& f) noexcept {
    double acc = 0.0;
    for (int i = 0; i < f.size(); ++i) {
        acc += std::norm(f[i]);
    }
    return acc * f.grid().spacing();
}

namespace field_detail {

// norm_sq(f), after a power-of-two rescale of f when |psi|^2 over/underflows;
// 0 = f cannot be normalized (zero or non-finite) and is untouched.
template <class Field>
double rescued_norm_sq(Field& f) {
    const auto usable = [](double n2) { return std::isfinite(n2) && n2 > 0.0; };
    const double n2 = norm_sq(f);
    if (usable(n2)) {
        return n2;
    }
    double max_abs = 0.0;
    for (const std::complex<double>& z : f.data()) {
        const double re = std::abs(z.real());
        const double im = std::abs(z.imag());
        if (!std::isfinite(re) || !std::isfinite(im)) {
            return 0.0;
        }
        max_abs = std::max(max_abs, std::max(re, im));
    }
    if (!(max_abs > 0.0)) {
        return 0.0;
    }
    int exp = 0;
    std::frexp(max_abs, &exp);
    for (std::complex<double>& z : f.data()) {
        z = std::complex<double>{std::ldexp(z.real(), -exp),
                                 std::ldexp(z.imag(), -exp)};
    }
    const double rescaled = norm_sq(f);
    return usable(rescaled) ? rescaled : 0.0;
}

}  // namespace field_detail

inline void normalize(Field1D& f) noexcept {
    const double n2 = field_detail::rescued_norm_sq(f);
    if (n2 == 0.0) {
        return;
    }
    const double inv = 1.0 / std::sqrt(n2);
    for (std::complex<double>& z : f.data()) {
        z = inv * z;
    }
}

// <a|b> with the grid weight h; mirrors the Field3D overload.
inline std::complex<double> inner_product(const Field1D& a, const Field1D& b) noexcept {
    double re = 0.0;
    double im = 0.0;
    for (int i = 0; i < a.size(); ++i) {
        const std::complex<double> t = std::conj(a[i]) * b[i];
        re += t.real();
        im += t.imag();
    }
    const double h = a.grid().spacing();
    return std::complex<double>{re * h, im * h};
}

class Field3D {
public:
    explicit Field3D(Grid3D grid)
        : grid_(grid), data_(static_cast<std::size_t>(grid.size())) {}

    int size() const noexcept { return grid_.size(); }
    const Grid3D& grid() const noexcept { return grid_; }

    std::complex<double>& operator()(int i, int j, int k) noexcept {
        return data_[static_cast<std::size_t>(grid_.flat(i, j, k))];
    }
    const std::complex<double>& operator()(int i, int j, int k) const noexcept {
        return data_[static_cast<std::size_t>(grid_.flat(i, j, k))];
    }

    std::vector<std::complex<double>>& data() noexcept { return data_; }
    const std::vector<std::complex<double>>& data() const noexcept { return data_; }

private:
    Grid3D grid_;
    std::vector<std::complex<double>> data_;
};

namespace field_detail {

// term(flat) summed cell -> row -> slab -> total: rounding O((nx + ny + nz) eps),
// not O(nx ny nz eps). Rows run on the pool, partials combine in scan order:
// bitwise the same at any pool width.
template <class T, class Term>
T hierarchical_sum(const Grid3D& g, Term&& term) {
    std::vector<T> rows(static_cast<std::size_t>(g.y.n) *
                        static_cast<std::size_t>(g.z.n));
    parallel_for(static_cast<int>(rows.size()), [&](int r) {
        const std::size_t base = static_cast<std::size_t>(g.flat(0, r, 0));
        T row{};
        for (int i = 0; i < g.x.n; ++i) {
            row += term(base + static_cast<std::size_t>(i));
        }
        rows[static_cast<std::size_t>(r)] = row;
    });
    T total{};
    const T* row = rows.data();
    for (int k = 0; k < g.z.n; ++k) {
        T slab{};
        for (int j = 0; j < g.y.n; ++j) {
            slab += *row++;
        }
        total += slab;
    }
    return total;
}

}  // namespace field_detail

// Not noexcept (nor normalize, inner_product): a pool region can throw.
inline double norm_sq(const Field3D& f) {
    const std::complex<double>* p = f.data().data();
    return field_detail::hierarchical_sum<double>(
               f.grid(), [p](std::size_t c) { return std::norm(p[c]); }) *
           f.grid().cell_volume();
}

inline void normalize(Field3D& f) {
    const double n2 = field_detail::rescued_norm_sq(f);
    if (n2 == 0.0) {
        return;
    }
    const double inv = 1.0 / std::sqrt(n2);
    std::complex<double>* p = f.data().data();
    parallel_for(f.size(), [p, inv](int c) { p[c] = inv * p[c]; });
}

inline std::complex<double> inner_product(const Field3D& a, const Field3D& b) {
    const std::complex<double>* pa = a.data().data();
    const std::complex<double>* pb = b.data().data();
    const std::complex<double> total =
        field_detail::hierarchical_sum<std::complex<double>>(
            a.grid(), [pa, pb](std::size_t c) { return std::conj(pa[c]) * pb[c]; });
    const double dv = a.grid().cell_volume();
    return std::complex<double>{total.real() * dv, total.imag() * dv};
}

// no volume weight: a density, not an integral
inline std::vector<double> probability_density(const Field3D& f) {
    std::vector<double> rho(f.data().size());
    double* out = rho.data();
    const std::complex<double>* p = f.data().data();
    parallel_for(f.size(), [out, p](int c) { out[c] = std::norm(p[c]); });
    return rho;
}

}  // namespace ses
