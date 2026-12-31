// ==========================================================================
// 文件：shared/shader/histream/facet_direct_rayquery.glsl（FacetRT / FacetEB，硬件光线查询太阳可见比例）
// 功能：direct_resolve.comp 的替代：沿太阳方向每像素一条射线，枚举全部交点
//   （facet_rayquery.glsl），每个中心瓦片片元累加 totalCounts，最近片元累加 visibleCounts。
// 绑定（直射描述符集）：4 totalCounts，5 visibleCounts，6 statistics，8 加速结构，9 顶点缓冲。
// 约定：深度在主机给出的容差内时按侧编号定序，优先中心瓦片；光栅路径只对完全相等的深度这样做。
// ==========================================================================

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(std430, set = 0, binding = 4) buffer TotalCounts {
    uint totalCounts[];
};
layout(std430, set = 0, binding = 5) buffer VisibleCounts {
    uint visibleCounts[];
};

// 每线程追踪一个像素；副本参与遮挡但不计数，空射线及交点溢出的射线均跳过。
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
    for (uint i = 0u; i < count; ++i) {
        if ((localRecords[i].cameraSide & REPLICA_BIT) == 0u)
            atomicAdd(totalCounts[localRecords[i].cameraSide], 1u);
    }
    // 已按（深度, 侧编号）排序：第 0 条即最近片元。
    if ((localRecords[0].cameraSide & REPLICA_BIT) == 0u)
        atomicAdd(visibleCounts[localRecords[0].cameraSide], 1u);
}
