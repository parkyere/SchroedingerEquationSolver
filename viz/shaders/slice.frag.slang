// Colour/alpha + clip-side discard MIRROR ses::slice_shade /
// ses::clip_ray_interval (ses.cross_section, the tested source of truth).
import vec;
import viz_ubo;
import viz_util;

struct FSIn {
    float4 pos : SV_Position;
    [[vk::location(0)]] float3 v_world : TEXCOORD0;
};

[[vk::binding(0, 0)]] ConstantBuffer<Ubo, Std140DataLayout> ubo;

[[vk::binding(1, 0)]] Sampler3D<float4> psi_tex;
[[vk::binding(2, 0)]] Sampler1D<float4> phase_tex;

// ses::SliceMap (ses.cross_section).
static const int kSliceReal = 1;
static const int kSlicePhase = 2;

[shader("fragment")]
float4 main(FSIn input) : SV_Target {
    float3 v_world = input.v_world;
    // Along its own axis the sheet sits at exactly slice.z; the interpolated
    // coordinate is off by an ulp and would speckle a clip at the same offset.
    int clip_ax = int(ubo.clip.y + 0.5);
    float along = (clip_ax == int(ubo.slice.y + 0.5)) ? ubo.slice.z
                                                      : comp(v_world, clip_ax);
    if (ubo.clip.x > 0.5 && ubo.clip.z * (along - ubo.clip.w) > 0.0) {
        discard;
    }
    uint tw, th, td;
    psi_tex.GetDimensions(tw, th, td);
    float3 uvw = world_to_uvw(v_world, ubo.box_min.xyz, ubo.box_max.xyz,
                              float3(tw, th, td));
    float2 s = psi_tex.SampleLevel(uvw, 0.0).rg;
    float dens = dot(s, s) * ubo.inv_peak;      // |psi|^2
    float amp = sqrt(max(ubo.inv_peak, 0.0));

    int mode = int(ubo.slice.w + 0.5);
    float3 col;
    float bright;
    switch (mode) {
    case kSliceReal: {
        float r = clamp(s.r * amp, -1.0, 1.0);
        float3 pos = float3(1.0, 0.55, 0.15);
        float3 neg = float3(0.15, 0.45, 1.0);
        col = (r >= 0.0) ? lerp(float3(0.03, 0.03, 0.03), pos, r)
                         : lerp(float3(0.03, 0.03, 0.03), neg, -r);
        bright = abs(r);
        break;
    }
    case kSlicePhase: {
        float ph = phase01(s);
        col = phase_tex.SampleLevel(ph, 0.0).rgb;
        bright = sqrt(clamp(dens, 0.0, 1.0));
        col *= 0.25 + 0.75 * bright;
        break;
    }
    default: {  // density
        float dd = clamp(dens, 0.0, 1.0);
        col = float3(pow(dd, 1.6), pow(dd, 0.9), 0.25 + 0.75 * dd);
        bright = dd;
        break;
    }
    }
    // base alpha keeps nodal planes visible
    float alpha = clamp(0.45 + 0.5 * bright, 0.0, 0.95);
    return float4(col * alpha, alpha);  // premultiplied
}
