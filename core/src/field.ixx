module;
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>
export module ses.field;
export import ses.grid;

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

inline void normalize(Field1D& f) noexcept {
    double n2 = norm_sq(f);
    if (!(std::isfinite(n2) && n2 > 0.0)) {
        double max_abs = 0.0;
        for (int i = 0; i < f.size(); ++i) {
            const double re = std::abs(f[i].real());
            const double im = std::abs(f[i].imag());
            if (!std::isfinite(re) || !std::isfinite(im)) {
                return;
            }
            max_abs = std::max(max_abs, std::max(re, im));
        }
        if (!(max_abs > 0.0)) {
            return;
        }
        int exp = 0;
        std::frexp(max_abs, &exp);
        for (int i = 0; i < f.size(); ++i) {
            f[i] = std::complex<double>{std::ldexp(f[i].real(), -exp),
                                        std::ldexp(f[i].imag(), -exp)};
        }
        n2 = norm_sq(f);
        if (!(std::isfinite(n2) && n2 > 0.0)) {
            return;
        }
    }
    const double inv = 1.0 / std::sqrt(n2);
    for (int i = 0; i < f.size(); ++i) {
        f[i] = inv * f[i];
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

// 3-level (slab -> row -> cell) hierarchical summation bounds FP64 rounding
// to O((nx + ny + nz) * eps) (~1e-15 on 256^3) instead of O(nx*ny*nz * eps)
// (~1e-11 flat serial drift across 16.7M voxels).
inline double norm_sq(const Field3D& f) noexcept {
    const Grid3D& g = f.grid();
    const std::complex<double>* p = f.data().data();
    double total = 0.0;
    for (int k = 0; k < g.z.n; ++k) {
        double slab = 0.0;
        for (int j = 0; j < g.y.n; ++j) {
            double row = 0.0;
            for (int i = 0; i < g.x.n; ++i) {
                row += std::norm(*p++);
            }
            slab += row;
        }
        total += slab;
    }
    return total * g.cell_volume();
}

inline void normalize(Field3D& f) noexcept {
    double n2 = norm_sq(f);
    if (!(std::isfinite(n2) && n2 > 0.0)) {
        double max_abs = 0.0;
        for (const std::complex<double>& z : f.data()) {
            const double re = std::abs(z.real());
            const double im = std::abs(z.imag());
            if (!std::isfinite(re) || !std::isfinite(im)) {
                return;
            }
            max_abs = std::max(max_abs, std::max(re, im));
        }
        if (!(max_abs > 0.0)) {
            return;
        }
        int exp = 0;
        std::frexp(max_abs, &exp);
        for (std::complex<double>& z : f.data()) {
            z = std::complex<double>{std::ldexp(z.real(), -exp),
                                     std::ldexp(z.imag(), -exp)};
        }
        n2 = norm_sq(f);
        if (!(std::isfinite(n2) && n2 > 0.0)) {
            return;
        }
    }
    const double inv = 1.0 / std::sqrt(n2);
    for (std::complex<double>& z : f.data()) {
        z = inv * z;
    }
}

inline std::complex<double> inner_product(const Field3D& a, const Field3D& b) noexcept {
    const Grid3D& g = a.grid();
    const std::complex<double>* pa = a.data().data();
    const std::complex<double>* pb = b.data().data();
    double total_re = 0.0;
    double total_im = 0.0;
    for (int k = 0; k < g.z.n; ++k) {
        double slab_re = 0.0;
        double slab_im = 0.0;
        for (int j = 0; j < g.y.n; ++j) {
            double row_re = 0.0;
            double row_im = 0.0;
            for (int i = 0; i < g.x.n; ++i) {
                const std::complex<double> t = std::conj(*pa++) * (*pb++);
                row_re += t.real();
                row_im += t.imag();
            }
            slab_re += row_re;
            slab_im += row_im;
        }
        total_re += slab_re;
        total_im += slab_im;
    }
    const double dv = g.cell_volume();
    return std::complex<double>{total_re * dv, total_im * dv};
}

// no volume weight: a density, not an integral
inline std::vector<double> probability_density(const Field3D& f) {
    std::vector<double> rho(f.data().size());
    for (std::size_t i = 0; i < rho.size(); ++i) {
        rho[i] = std::norm(f.data()[i]);
    }
    return rho;
}

}  // namespace ses
