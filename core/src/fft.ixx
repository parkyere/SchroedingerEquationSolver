module;
#include <algorithm>
#include <complex>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>
export module ses.fft;
export import ses.field;
import ses.parallel;


// Hand-written radix-2 Cooley-Tukey FFT (purist reinvention boundary: no FFTW).
//
// Convention (matches FFTW/NumPy, pinned by tests/fft_test.cpp):
//     forward:  X_k = sum_n x_n e^{-2 pi i k n / N}   (unnormalized)
//     inverse:  x_n = (1/N) sum_k X_k e^{+2 pi i k n / N}


export namespace ses {

// Twiddle table w[j] = e^{-2 pi i j / n}, computed directly not by the w *= wlen
// recurrence (drifts off the unit circle, damps norm; caught by
// SplitOperator.ConservesNorm). Stateless (no thread_local): 3D passes share one
// read-only table per axis, cheaper than a per-thread cache.
inline std::vector<std::complex<double>> fft_twiddles(std::size_t n) {
    std::vector<std::complex<double>> w(n / 2);
    if (w.empty()) {
        return w;  // n = 0 or 1: nothing to tabulate (and no 2 pi / 0)
    }
    const double ang = -2.0 * std::numbers::pi / static_cast<double>(n);
    for (std::size_t j = 0; j < n / 2; ++j) {
        const double th = ang * static_cast<double>(j);
        w[j] = std::complex<double>{std::cos(th), std::sin(th)};
    }
    return w;
}

inline void fft(std::complex<double>* a, std::size_t n, const std::complex<double>* w) {
    // Runtime guard not assert: under NDEBUG a mis-sized axis spins/garbles
    // (bit-reversal assumes a power of two).
    if ((n & (n - 1)) != 0) {
        throw std::invalid_argument("ses::fft: size must be a power of two");
    }
    if (n < 2) {
        return;
    }

    // Bit-reversal permutation.
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(a[i], a[j]);
        }
    }

    // Butterfly passes. Stage len uses w_len^j = w[j * n/len].
    for (std::size_t len = 2; len <= n; len <<= 1) {
        const std::size_t stride = n / len;
        for (std::size_t i = 0; i < n; i += len) {
            for (std::size_t j = 0; j < len / 2; ++j) {
                const std::complex<double> u = a[i + j];
                const std::complex<double> v = a[i + j + len / 2] * w[j * stride];
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
            }
        }
    }
}

inline void fft(std::complex<double>* a, std::size_t n) {
    if ((n & (n - 1)) != 0) {
        throw std::invalid_argument("ses::fft: size must be a power of two");
    }
    if (n < 2) {
        return;
    }
    const std::vector<std::complex<double>> w = fft_twiddles(n);
    fft(a, n, w.data());
}

inline void fft(std::vector<std::complex<double>>& a) { fft(a.data(), a.size()); }

// Conjugation identity: ifft(X) = conj(fft(conj(X))) / N. Caller-held
// twiddle table: the hot 1D propagators keep one across steps instead of
// recomputing n/2 sin/cos pairs per call.
inline void ifft(std::complex<double>* a, std::size_t n, const std::complex<double>* w) {
    // Refuse before touching a: fft() would throw on the already-conjugated
    // buffer and hand it back that way.
    if ((n & (n - 1)) != 0) {
        throw std::invalid_argument("ses::ifft: size must be a power of two");
    }
    if (n == 0) {
        return;  // nothing to transform (0 passes the power-of-two test)
    }
    for (std::size_t i = 0; i < n; ++i) {
        a[i] = conj(a[i]);
    }
    fft(a, n, w);
    const double inv = 1.0 / static_cast<double>(n);
    for (std::size_t i = 0; i < n; ++i) {
        a[i] = inv * conj(a[i]);
    }
}

inline void ifft(std::vector<std::complex<double>>& a) {
    const std::vector<std::complex<double>> w = fft_twiddles(a.size());
    ifft(a.data(), a.size(), w.data());
}

namespace fft_detail {

// Lines gathered together. Their elements sit 2^k apart, so a lone line evicts
// the cache lines its x-neighbours share before they are read.
constexpr int kLineBlock = 32;

// Strided-line pass (step `stride`, length `len`): line m starts at base_of(m),
// and the nx lines of an x-row start at consecutive cells. Gather a run of them
// into per-worker scratch, FFT each, scatter back. Each line owned by one
// worker -> bitwise identical to serial.
template <class BaseOf>
inline void strided_line_pass(std::vector<std::complex<double>>& a,
                              std::vector<std::vector<std::complex<double>>>& scratch,
                              int lines, int len, int stride, int nx,
                              BaseOf&& base_of) {
    if (len < 2) {
        return;  // a unit axis is its own transform (the 2D scenes' nz = 1)
    }
    const std::size_t ulen = static_cast<std::size_t>(len);
    const std::size_t step = static_cast<std::size_t>(stride);
    const std::vector<std::complex<double>> w = fft_twiddles(ulen);
    parallel_ranges(lines, [&](int worker, int begin, int end) {
        std::vector<std::complex<double>>& block =
            scratch[static_cast<std::size_t>(worker)];
        block.resize(static_cast<std::size_t>(kLineBlock) * ulen);
        int m = begin;
        while (m < end) {
            const std::size_t run = static_cast<std::size_t>(
                std::min({kLineBlock, end - m, nx - m % nx}));
            std::complex<double>* first = a.data() + base_of(m);
            for (std::size_t p = 0; p < ulen; ++p) {
                for (std::size_t q = 0; q < run; ++q) {
                    block[q * ulen + p] = first[p * step + q];
                }
            }
            for (std::size_t q = 0; q < run; ++q) {
                fft(block.data() + q * ulen, ulen, w.data());
            }
            for (std::size_t p = 0; p < ulen; ++p) {
                for (std::size_t q = 0; q < run; ++q) {
                    first[p * step + q] = block[q * ulen + p];
                }
            }
            m += static_cast<int>(run);
        }
    });
}

}  // namespace fft_detail

// 3D forward: 1D FFT per axis. x-lines contiguous; y/z gathered into per-worker
// scratch.
inline void fft(Field3D& f) {
    std::vector<std::complex<double>>& a = f.data();
    const Grid3D& g = f.grid();
    const int nx = g.x.n;
    const int ny = g.y.n;
    const int nz = g.z.n;

    // Validate up front: throw on the caller's thread, never inside the pool.
    if (((nx & (nx - 1)) | (ny & (ny - 1)) | (nz & (nz - 1))) != 0) {
        throw std::invalid_argument("ses::fft: size must be a power of two");
    }

    if (nx > 1) {
        const std::vector<std::complex<double>> w =
            fft_twiddles(static_cast<std::size_t>(nx));
        parallel_for(nz * ny, [&](int m) {
            const int k = m / ny;
            const int j = m % ny;
            fft(a.data() + g.flat(0, j, k), static_cast<std::size_t>(nx), w.data());
        });
    }

    // Scratch block per worker, reused across the y and z passes.
    std::vector<std::vector<std::complex<double>>> scratch(
        static_cast<std::size_t>(parallel_workers()));

    fft_detail::strided_line_pass(a, scratch, nz * nx, ny, nx, nx, [&](int m) {
        return g.flat(m % nx, 0, m / nx);
    });
    fft_detail::strided_line_pass(a, scratch, ny * nx, nz, nx * ny, nx, [&](int m) {
        return g.flat(m % nx, m / nx, 0);
    });
}

// 3D inverse: conjugation identity. Elementwise loops threaded
// (disjoint -> bitwise identical to serial).
inline void ifft(Field3D& f) {
    std::vector<std::complex<double>>& a = f.data();
    const Grid3D& g = f.grid();
    // Refuse before touching f (see the 1D ifft).
    if (((g.x.n & (g.x.n - 1)) | (g.y.n & (g.y.n - 1)) |
         (g.z.n & (g.z.n - 1))) != 0) {
        throw std::invalid_argument("ses::ifft: size must be a power of two");
    }
    const int n = static_cast<int>(a.size());
    if (n == 0) {
        return;  // an empty field: nothing to transform, no 1 / 0
    }
    parallel_for(n, [&](int i) {
        a[static_cast<std::size_t>(i)] = conj(a[static_cast<std::size_t>(i)]);
    });
    fft(f);
    const double inv = 1.0 / static_cast<double>(f.size());
    parallel_for(n, [&](int i) {
        a[static_cast<std::size_t>(i)] = inv * conj(a[static_cast<std::size_t>(i)]);
    });
}

}  // namespace ses
