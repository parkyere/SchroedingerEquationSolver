// Std140 mirror of host MeshUbo (viz/src/vk_render.ixx); eye.xyz = world camera.
module mesh_ubo;

public struct MeshUbo {
    public float4x4 mvp;
    public float4 eye;
};
