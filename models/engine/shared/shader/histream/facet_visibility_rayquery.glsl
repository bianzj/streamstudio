// ==========================================================================
// 文件：shared/shader/histream/facet_visibility_rayquery.glsl（FacetRT / FacetEB，硬件光线查询可见性图）
// 功能：visibility.vert/frag + visibility_resolve.comp 的替代：每线程一个像素（一条沿视线的
//   射线），用 VK_KHR_ray_query 枚举全部交点（facet_rayquery.glsl），再用与
//   visibility_resolve.comp 完全相同的规则写入 edgeKeys/edgeCounts/denominators/skyCounts/
//   groundCounts，因此主机端 CSR 构造与求解着色器无需改动。
// 绑定：0/1（A-buffer）不使用；2 edgeKeys，3 edgeCounts，4 denominators，5 skyCounts，
//   6 statistics，7 groundCounts，8 顶层加速结构，9 顶点缓冲（读法向）。
// ==========================================================================

#define EMPTY_KEY 0xfffffffffffffffful

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(std430, set = 0, binding = 2) buffer EdgeKeys {
    uint64_t edgeKeys[];
};
layout(std430, set = 0, binding = 3) buffer EdgeCounts {
    uint edgeCounts[];
};
layout(std430, set = 0, binding = 4) buffer Denominators {
    uint denominators[];
};
layout(std430, set = 0, binding = 5) buffer SkyCounts {
    uint skyCounts[];
};
layout(std430, set = 0, binding = 7) buffer GroundCounts {
    uint groundCounts[];
};

#include "facet_visibility_edges.glsl"

// 按像素统计中心瓦片两侧分母和边界射线；相邻交点按中心成员数累计互易边。
void main()
{
    const uint pixel = (gl_GlobalInvocationID.y * gl_NumWorkGroups.x * gl_WorkGroupSize.x + gl_GlobalInvocationID.x);
    if (pixel >= pc.raster.x * pc.raster.y) {
        return;
    }
    const uint count = collectFragments(pixel);
    if (count == 0u) {
        return;
    }

    // 分母：只有中心瓦片片元是接收面，两侧各加权 2。
    for (uint i = 0u; i < count; ++i) {
        const uint weight = 2u * centralWeight(localRecords[i]);
        if (weight == 0u) continue;
        const uint cameraSide = sideOf(localRecords[i]);
        atomicAdd(denominators[cameraSide], weight);
        atomicAdd(denominators[cameraSide ^ 1u], weight);
    }
    // 最近片元朝向侧看到天空；最远片元背面看到下边界（地面）。
    if (centralWeight(localRecords[0]) != 0u)
        atomicAdd(skyCounts[sideOf(localRecords[0])], 2u);
    if (centralWeight(localRecords[count - 1u]) != 0u)
        atomicAdd(groundCounts[sideOf(localRecords[count - 1u]) ^ 1u], 2u);
    // 相邻片元对建边：近片元背面 <-> 远片元朝向侧。
    for (uint i = 0u; i + 1u < count; ++i) {
        addEdge(sideOf(localRecords[i]) ^ 1u, sideOf(localRecords[i + 1u]),
                centralWeight(localRecords[i]) + centralWeight(localRecords[i + 1u]));
    }
}
