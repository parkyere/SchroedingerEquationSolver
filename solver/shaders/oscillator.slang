module oscillator;
import grid;

// std140; = ses_vk::OscillatorParams.
public struct OscillatorParams {
    public uint n;
    public int nx;
    public int ny;
    public int nz;
    public int momentum;  // q: 0 = position, 1 = wavenumber
    public int add;
    public float decay;
    public float pad0;
    public float4 origin;  // .xyz; 0 for wavenumbers
    public float4 step;    // .xyz: cell size, or 2 pi / L
    public float2 c0;
    public float2 cx;
    public float2 cy;
    public float2 cz;
};

public float3 oscillator_q(OscillatorParams p, uint i) {
    int3 cell = unflatten_pow2(i, p.nx, p.ny);
    if (p.momentum != 0) {
        cell = int3(signed_freq(cell.x, p.nx), signed_freq(cell.y, p.ny),
                    signed_freq(cell.z, p.nz));
    }
    return cell_pos(cell, p.origin.xyz, p.step.xyz);
}
