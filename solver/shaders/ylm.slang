// Real Y_lm, l=0..5; shared by synth / mcwf_axpy / project_deposit.
module ylm;
import complex;

public static const float PI = kPi;

// r=0 singularity pinned by caller; normalize to unit (nx, ny, nz) so powers
// of r cannot underflow to 0/0 near the origin or overflow at large radii.
public float real_Ylm(int l, int m, float x, float y, float z) {
    if (l == 0) return 1.0 / (2.0 * sqrt(PI));
    float r2 = x * x + y * y + z * z;
    if (!(r2 >= 1.17549435e-38)) return 0.0;
    float inv_r = rsqrt(r2);
    float nx = x * inv_r;
    float ny = y * inv_r;
    float nz = z * inv_r;
    switch (l) {
    case 1: {
        float c = sqrt(3.0 / (4.0 * PI));
        switch (m) {
        case -1: return c * ny;
        case 0: return c * nz;
        default: return c * nx;
        }
    }
    case 2: {
        float c = sqrt(15.0 / PI);
        switch (m) {
        case -2: return 0.5 * c * nx * ny;
        case -1: return 0.5 * c * ny * nz;
        case 0: return 0.25 * sqrt(5.0 / PI) * (3.0 * nz * nz - 1.0);
        case 1: return 0.5 * c * nz * nx;
        default: return 0.25 * c * (nx * nx - ny * ny);
        }
    }
    case 3: {
        switch (m) {
        case -3: return 0.25 * sqrt(35.0 / (2.0 * PI)) * ny * (3.0 * nx * nx - ny * ny);
        case -2: return 0.5 * sqrt(105.0 / PI) * nx * ny * nz;
        case -1: return 0.25 * sqrt(21.0 / (2.0 * PI)) * ny * (5.0 * nz * nz - 1.0);
        case 0: return 0.25 * sqrt(7.0 / PI) * nz * (5.0 * nz * nz - 3.0);
        case 1: return 0.25 * sqrt(21.0 / (2.0 * PI)) * nx * (5.0 * nz * nz - 1.0);
        case 2: return 0.25 * sqrt(105.0 / PI) * nz * (nx * nx - ny * ny);
        default: return 0.25 * sqrt(35.0 / (2.0 * PI)) * nx * (nx * nx - 3.0 * ny * ny);
        }
    }
    case 4: {
        float nx2 = nx * nx;
        float ny2 = ny * ny;
        float nz2 = nz * nz;
        switch (m) {
        case -4: return 0.75 * sqrt(35.0 / PI) * nx * ny * (nx2 - ny2);
        case -3: return 0.75 * sqrt(35.0 / (2.0 * PI)) * ny * nz * (3.0 * nx2 - ny2);
        case -2: return 0.75 * sqrt(5.0 / PI) * nx * ny * (7.0 * nz2 - 1.0);
        case -1: return 0.75 * sqrt(5.0 / (2.0 * PI)) * ny * nz * (7.0 * nz2 - 3.0);
        case 0: return (3.0 / 16.0) * sqrt(1.0 / PI) *
                       (35.0 * nz2 * nz2 - 30.0 * nz2 + 3.0);
        case 1: return 0.75 * sqrt(5.0 / (2.0 * PI)) * nx * nz * (7.0 * nz2 - 3.0);
        case 2: return 0.375 * sqrt(5.0 / PI) * (nx2 - ny2) * (7.0 * nz2 - 1.0);
        case 3: return 0.75 * sqrt(35.0 / (2.0 * PI)) * nx * nz * (nx2 - 3.0 * ny2);
        default: return (3.0 / 16.0) * sqrt(35.0 / PI) *
                        (nx2 * nx2 - 6.0 * nx2 * ny2 + ny2 * ny2);
        }
    }
    default: {  // l == 5 (caller guarantees l<=5)
        float nx2 = nx * nx;
        float ny2 = ny * ny;
        float nz2 = nz * nz;
        float zpoly = 21.0 * nz2 * nz2 - 14.0 * nz2 + 1.0;
        switch (m) {
        case -5: return (1.0 / 32.0) * sqrt(1386.0 / PI) *
                        ny * (5.0 * nx2 * nx2 - 10.0 * nx2 * ny2 + ny2 * ny2);
        case -4: return (1.0 / 16.0) * sqrt(3465.0 / PI) * 4.0 * nx * ny * (nx2 - ny2) * nz;
        case -3: return (1.0 / 32.0) * sqrt(770.0 / PI) * ny * (3.0 * nx2 - ny2) * (9.0 * nz2 - 1.0);
        case -2: return (1.0 / 8.0) * sqrt(1155.0 / PI) * 2.0 * nx * ny * nz * (3.0 * nz2 - 1.0);
        case -1: return (1.0 / 16.0) * sqrt(165.0 / PI) * ny * zpoly;
        case 0: return (1.0 / 16.0) * sqrt(11.0 / PI) *
                       nz * (63.0 * nz2 * nz2 - 70.0 * nz2 + 15.0);
        case 1: return (1.0 / 16.0) * sqrt(165.0 / PI) * nx * zpoly;
        case 2: return (1.0 / 8.0) * sqrt(1155.0 / PI) * (nx2 - ny2) * nz * (3.0 * nz2 - 1.0);
        case 3: return (1.0 / 32.0) * sqrt(770.0 / PI) * nx * (nx2 - 3.0 * ny2) * (9.0 * nz2 - 1.0);
        case 4: return (1.0 / 16.0) * sqrt(3465.0 / PI) *
                       (nx2 * nx2 - 6.0 * nx2 * ny2 + ny2 * ny2) * nz;
        default: return (1.0 / 32.0) * sqrt(1386.0 / PI) * nx * (nx2 * nx2 - 10.0 * nx2 * ny2 + 5.0 * ny2 * ny2);
        }
    }
    }
}
