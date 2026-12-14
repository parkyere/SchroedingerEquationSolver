// In-place D2h mirror-sector / axis-parity projection on psi:
// each canonical orbit representative (i <= mx, j <= my, k <= mz) gathers its
// disjoint mirror orbit of 1, 2, 4 or 8 cells, folds (1/|G|) sum_g chi(g) psi(g r),
// and writes chi(g) * avg back to the distinct cells of its own orbit.
import complex;
import grid;
import dispatch;

[[vk::binding(0, 0)]] RWStructuredBuffer<Complex, Std430DataLayout> psi;

struct Params {
    uint n;
    int nx;
    int ny;
    int nz;
    int sx;  // +1 even, -1 odd, 0 inactive along x
    int sy;  // +1 even, -1 odd, 0 inactive along y
    int sz;  // +1 even, -1 odd, 0 inactive along z
    int pad0;
};
[[vk::binding(1, 0)]] ConstantBuffer<Params, Std140DataLayout> params;

int mirror_idx(int idx, int len, int s) {
    if (s == 0 || idx == 0) {
        return idx;
    }
    return len - idx;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint flat = cell_index(tid);
    if (flat >= params.n) {
        return;
    }
    int3 ijk = unflatten_pow2(flat, params.nx, params.ny);
    int i = ijk.x;
    int j = ijk.y;
    int k = ijk.z;
    int mx = mirror_idx(i, params.nx, params.sx);
    int my = mirror_idx(j, params.ny, params.sy);
    int mk = mirror_idx(k, params.nz, params.sz);
    if (i > mx || j > my || k > mk) {
        return;
    }

    int gx_max = (params.sx != 0) ? 1 : 0;
    int gy_max = (params.sy != 0) ? 1 : 0;
    int gz_max = (params.sz != 0) ? 1 : 0;
    float inv_order = 1.0 / float((gx_max + 1) * (gy_max + 1) * (gz_max + 1));

    Complex acc = Complex(0.0, 0.0);
    for (int gz = 0; gz <= gz_max; ++gz) {
        int zk = (gz == 0) ? k : mk;
        int cz = (gz == 0) ? 1 : params.sz;
        for (int gy = 0; gy <= gy_max; ++gy) {
            int yj = (gy == 0) ? j : my;
            int cyz = cz * ((gy == 0) ? 1 : params.sy);
            for (int gx = 0; gx <= gx_max; ++gx) {
                int xi = (gx == 0) ? i : mx;
                float chi = float(cyz * ((gx == 0) ? 1 : params.sx));
                uint idx = uint(xi + params.nx * (yj + params.ny * zk));
                acc = acc + psi[idx] * chi;
            }
        }
    }
    Complex avg = acc * inv_order;

    int wx_max = (mx != i) ? gx_max : 0;
    int wy_max = (my != j) ? gy_max : 0;
    int wz_max = (mk != k) ? gz_max : 0;
    for (int gz = 0; gz <= wz_max; ++gz) {
        int zk = (gz == 0) ? k : mk;
        int cz = (gz == 0) ? 1 : params.sz;
        for (int gy = 0; gy <= wy_max; ++gy) {
            int yj = (gy == 0) ? j : my;
            int cyz = cz * ((gy == 0) ? 1 : params.sy);
            for (int gx = 0; gx <= wx_max; ++gx) {
                int xi = (gx == 0) ? i : mx;
                float chi = float(cyz * ((gx == 0) ? 1 : params.sx));
                uint idx = uint(xi + params.nx * (yj + params.ny * zk));
                psi[idx] = avg * chi;
            }
        }
    }
}
