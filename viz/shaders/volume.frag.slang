// psi_tex = RG16F (re, im). Transcribes tested ses.volume formulas. UBO (binding 0) shared with the vertex stage.
import vec;
import viz_ubo;
import viz_util;

struct FSIn {
    float4 fragCoord : SV_Position;
    [[vk::location(0)]] float3 v_world : TEXCOORD0;
};

[[vk::binding(0, 0)]] ConstantBuffer<Ubo, Std140DataLayout> ubo;

[[vk::binding(1, 0)]] Sampler3D<float4> psi_tex;
[[vk::binding(2, 0)]] Sampler1D<float4> phase_tex;
[[vk::binding(3, 0)]] Sampler3D<float4> occ_tex;     // dilated block max (NEAREST)
[[vk::binding(4, 0)]] Sampler3D<float4> shadow_tex;  // key-light transmittance

float2 ray_box(float3 o, float3 d) {
    float3 sd = float3(abs(d.x) > 1e-12 ? d.x : (d.x >= 0.0 ? 1e-12 : -1e-12),
                       abs(d.y) > 1e-12 ? d.y : (d.y >= 0.0 ? 1e-12 : -1e-12),
                       abs(d.z) > 1e-12 ? d.z : (d.z >= 0.0 ? 1e-12 : -1e-12));
    float3 inv = 1.0 / sd;
    float3 t1 = (ubo.box_min.xyz - o) * inv;
    float3 t2 = (ubo.box_max.xyz - o) * inv;
    float3 tmin = min(t1, t2);
    float3 tmax = max(t1, t2);
    return float2(max(max(tmin.x, tmin.y), tmin.z),
                  min(min(tmax.x, tmax.y), tmax.z));
}

// Mirrors tested ses::ray_sphere; assumes unit direction.
float2 ray_sphere(float3 o, float3 d, float3 center, float radius) {
    float3 oc = o - center;
    float b = dot(oc, d);
    float c = dot(oc, oc) - radius * radius;
    float disc = b * b - c;
    if (disc < 0.0) {
        return float2(1.0, -1.0);  // empty interval = miss
    }
    float s = sqrt(disc);
    return float2(-b - s, -b + s);
}

static const float kMarkerOpaque = 0.999;    // ses::kMarkerOpaque
static const float kAlphaSaturated = 0.999;  // ses::kAlphaSaturated
static const int kMaxLayers = 8;             // ses::plan_markers capacity

float3 shade_marker(int m, float t, float3 dir) {
    float3 p = ubo.eye.xyz + t * dir;
    float3 n = (p - ubo.marker_cr[m].xyz) / ubo.marker_cr[m].w;
    float diffuse = max(dot(n, -dir), 0.0);
    float spec = pow(diffuse, 32.0);
    return ubo.marker_col[m].xyz * (0.25 + 0.75 * diffuse) +
           float3(0.2, 0.2, 0.2) * spec;
}

// Mirrors ses::clip_ray_interval: keep half-space clip.z*(p[axis]-offset) <= 0;
// false = nothing left.
bool clip_ray_interval(inout float tn, inout float t_stop, float3 dir) {
    int ax = int(ubo.clip.y + 0.5);
    float a = ubo.clip.z * comp(dir, ax);
    float b = ubo.clip.z * (ubo.clip.w - comp(ubo.eye.xyz, ax));
    if (abs(a) < 1e-8) {
        return b >= 0.0 && t_stop > tn;  // parallel: one side whole
    }
    float tp = b / a;
    if (a > 0.0) {
        t_stop = min(t_stop, tp);
    } else {
        tn = max(tn, tp);
    }
    return t_stop > tn;
}

struct MarkerPlan {
    int opaque_marker;          // ball ending the march at t_stop, -1 = none
    int n_layers;               // translucent entries, front to back
    float layer_t[kMaxLayers];
    int layer_m[kMaxLayers];
};

// Mirrors ses::plan_markers. Opaque ball: the march stops at the nearest
// entry (front cloud fogs it, back is occluded). Translucent balls in
// front of it: depth-ordered layers composited in passing.
MarkerPlan plan_markers(float3 dir, float tn, inout float t_stop) {
    MarkerPlan plan = {};
    plan.opaque_marker = -1;
    int n_markers = int(ubo.marker_meta.x + 0.5);
    for (int m = 0; m < n_markers; ++m) {
        if (ubo.marker_col[m].w < kMarkerOpaque) {
            continue;
        }
        float2 sp = ray_sphere(ubo.eye.xyz, dir, ubo.marker_cr[m].xyz,
                               ubo.marker_cr[m].w);
        if (sp.x <= sp.y && sp.x > tn && sp.x < t_stop) {
            plan.opaque_marker = m;
            t_stop = sp.x;
        }
    }
    for (int m = 0; m < n_markers; ++m) {
        float op = ubo.marker_col[m].w;
        if (op >= kMarkerOpaque || op <= 0.0) {
            continue;
        }
        float2 sp = ray_sphere(ubo.eye.xyz, dir, ubo.marker_cr[m].xyz,
                               ubo.marker_cr[m].w);
        if (sp.x > sp.y || sp.x <= tn || sp.x >= t_stop) {
            continue;
        }
        // Nearest first, equal depths keep the lower index; the farthest
        // falls off a full list.
        int at = plan.n_layers;
        while (at > 0 && plan.layer_t[at - 1] > sp.x) {
            --at;
        }
        if (at >= kMaxLayers) {
            continue;
        }
        for (int k = min(plan.n_layers, kMaxLayers - 1); k > at; --k) {
            plan.layer_t[k] = plan.layer_t[k - 1];
            plan.layer_m[k] = plan.layer_m[k - 1];
        }
        plan.layer_t[at] = sp.x;
        plan.layer_m[at] = m;
        plan.n_layers = min(plan.n_layers + 1, kMaxLayers);
    }
    return plan;
}

// Premultiplied front-to-back "over" of one marker layer.
void composite_layer(inout float3 C, inout float A, int m, float t,
                     float3 dir) {
    float w = (1.0 - A) * ubo.marker_col[m].w;
    C += w * shade_marker(m, t, dir);
    A += w;
}

[shader("fragment")]
float4 main(FSIn input) : SV_Target {
    float3 v_world = input.v_world;
    float3 dir = normalize(v_world - ubo.eye.xyz);
    float2 t = ray_box(ubo.eye.xyz, dir);
    float tn = max(t.x, 0.0);
    if (t.y <= tn) {
        discard;
    }
    float t_stop = t.y;
    if (ubo.clip.x > 0.5 && !clip_ray_interval(tn, t_stop, dir)) {
        discard;
    }
    MarkerPlan plan = plan_markers(dir, tn, t_stop);
    int next_layer = 0;

    const int kSteps = 384;  // samples per ray chord
    float step_len = (t_stop - tn) / float(kSteps);
    // IGN jitter kills banding, decorrelates accumulation.
    float jitter = ign(input.fragCoord.xy, ubo.jitter_frame);

    uint tw, th, tdp;
    psi_tex.GetDimensions(tw, th, tdp);
    float3 ext = ubo.box_max.xyz - ubo.box_min.xyz;
    // Empty-space skip: jump a block where occupancy is empty; fine-march at original step elsewhere.
    // One occupancy cell: the most the occ_dilate halo keeps conservative.
    uint ow, oh, od;
    occ_tex.GetDimensions(ow, oh, od);
    float3 cell = ext / float3(ow, oh, od);
    float skip_len = min(min(cell.x, cell.y), cell.z);

    float3 C = float3(0.0, 0.0, 0.0);
    float A = 0.0;
    float A_b = 0.0;  // barrier slab opacity budget
    float t_cur = tn + jitter * step_len;
    int fine_budget = kSteps;
    while (t_cur < t_stop && fine_budget > 0) {
        float3 pc = ubo.eye.xyz + t_cur * dir;
        float3 uvw_c = (pc - ubo.box_min.xyz) / ext;
        // Barrier slab has no occupancy: don't block-skip near it or the wall vanishes.
        bool near_slab = ubo.barrier.x > 0.5 &&
                         pc.x >= ubo.barrier.y - skip_len &&
                         pc.x < ubo.barrier.z + skip_len;
        if (!near_slab && occ_tex.SampleLevel(uvw_c, 0.0).r < 1e-5) {
            t_cur += skip_len;
            continue;
        }
        for (int k = 0; k < 8 && t_cur < t_stop && fine_budget > 0 &&
                        A < kAlphaSaturated; ++k) {
            // Mirrors ses::composite_with_layers: a layer goes ahead of
            // every sample at or behind its depth.
            while (next_layer < plan.n_layers &&
                   plan.layer_t[next_layer] <= t_cur) {
                composite_layer(C, A, plan.layer_m[next_layer],
                                plan.layer_t[next_layer], dir);
                ++next_layer;
            }
            float3 p = ubo.eye.xyz + t_cur * dir;
            float3 uvw = world_to_uvw(p, ubo.box_min.xyz, ubo.box_max.xyz,
                                      float3(tw, th, tdp));
            float2 s = psi_tex.SampleLevel(uvw, 0.0).rg;
            float dens = dot(s, s) * ubo.inv_peak;
            float alpha = 1.0 - exp(-ubo.absorbance * dens * step_len);
            float3 col = phase_tex.SampleLevel(phase01(s), 0.0).rgb;
            // 0.35 ambient floor keeps nodes readable.
            float3 uvw_s = (p - ubo.box_min.xyz) / ext;
            float T = shadow_tex.SampleLevel(uvw_s, 0.0).r;
            col *= 0.35 + 0.65 * T;
            float w = (1.0 - A) * alpha;
            C += w * col;
            A += w;
            // Barrier fog in the same march; opacity capped (A_b) so grazing rays don't white out.
            if (ubo.barrier.x > 0.5 && p.x >= ubo.barrier.y &&
                p.x < ubo.barrier.z && A_b < 0.35) {
                float ba = 1.0 - exp(-ubo.barrier.w * step_len);
                float bw = min((1.0 - A) * ba, 0.35 - A_b);
                C += bw * float3(0.50, 0.56, 0.68);
                A += bw;
                A_b += bw;
            }
            t_cur += step_len;
            --fine_budget;
        }
        if (A >= kAlphaSaturated) {
            break;
        }
    }

    // Layers the march skipped or saturated past (empty space behind the
    // last sample included).
    while (next_layer < plan.n_layers) {
        composite_layer(C, A, plan.layer_m[next_layer],
                        plan.layer_t[next_layer], dir);
        ++next_layer;
    }

    if (plan.opaque_marker >= 0) {
        C += (1.0 - A) * shade_marker(plan.opaque_marker, t_stop, dir);
        A = 1.0;
    }

    return float4(C, A);  // premultiplied alpha
}
