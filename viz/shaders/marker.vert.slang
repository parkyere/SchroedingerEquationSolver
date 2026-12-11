// Instanced unit-sphere glass-shell markers: binding 0 carries unit-sphere
// position and normal; binding 1 carries per-instance {center.xyz, radius}
// and {rgb, opacity}. Ubo byte-matches marker.frag's UBO.
struct VSIn {
    [[vk::location(0)]] float3 unit_pos : POSITION;
    [[vk::location(1)]] float3 normal   : NORMAL;
    [[vk::location(2)]] float4 inst_cr  : TEXCOORD0;
    [[vk::location(3)]] float4 inst_col : COLOR;
};
struct VSOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] float3 v_normal : TEXCOORD0;
    [[vk::location(1)]] float3 v_pos : TEXCOORD1;
    [[vk::location(2)]] float4 v_color : TEXCOORD2;
};

struct Ubo {
    float4x4 mvp;
    float4 eye;
};
[[vk::binding(0, 0)]] ConstantBuffer<Ubo, Std140DataLayout> ubo;

[shader("vertex")]
VSOut main(VSIn input) {
    VSOut o;
    float3 world_pos = input.inst_cr.xyz + input.inst_cr.w * input.unit_pos;
    o.pos = mul(ubo.mvp, float4(world_pos, 1.0));
    o.v_normal = input.normal;
    o.v_pos = world_pos;
    o.v_color = input.inst_col;
    return o;
}
