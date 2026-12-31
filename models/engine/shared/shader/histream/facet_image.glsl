// ==========================================================================
// 文件：facet_image.glsl
// 功能：面元引擎（FacetRT / FacetEB）传感器成像的 GPU 着色器主体（2026-12-11，成像从服务端 JS 迁入引擎）。
//   每个调用处理一个输出像元：视线（fvoOutputRay）→ 光线查询最近面元 → 被观测一侧 → 太阳阴影线判受光/阴影 →
//   逐波段取引擎表面状态，水面面元按观测方向换算（fvoWaterImageValue）→ 写输出。天空像元与大气校正由主机
//   （shared/physics/facet_image.cpp）完成。
//   facetrt/shader/image.comp 与 faceteb/shader/image.comp 只包含本文件；C++ 端布局见 facetrt_vulkan.cpp
//   renderFacetImage（FacetImagePush 与绑定 0–10）。CPU 回退走同一单源核 facet_view_optics.h，
//   遍历用 CPU BVH（raytracing/cpu_ray_bvh），语义相同：最近命中只计中心瓦片（instanceCustomIndex 0），
//   阴影线从命中点沿“朝太阳一侧”的法线偏移 shadowEps 出发。
// ==========================================================================
// 包含方（image.comp）先写 #version 460、GL_GOOGLE_include_directive 与 GL_EXT_ray_query。
#include "facet_view_optics.h"

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform accelerationStructureEXT scene;
layout(set = 0, binding = 1, std430) readonly buffer Vertices { float vertices[]; };   // 每顶点 6 float：位置 3 + 法向 3
layout(set = 0, binding = 2, std430) readonly buffer States { float states[]; };       // [band][facet*4]：正面亮、正面阴、背面亮、背面阴
layout(set = 0, binding = 3, std430) writeonly buffer Output { float outputs[]; };     // [band][pixel]，无命中写 NaN
layout(set = 0, binding = 4, std430) readonly buffer FacetSurface { int facetSurface[]; }; // 每面元方向性表面槽，-1 = 普通面元
layout(set = 0, binding = 5, std430) readonly buffer FacetTexture { float facetTexture[]; }; // 每面元反射率纹理因子
layout(set = 0, binding = 6, std430) readonly buffer SurfaceMaterials { float surfaceMaterials[]; }; // 每槽 4 + 2*bands：kind 码、参数 3 个、ρ[b]、τ[b]
layout(set = 0, binding = 7, std430) readonly buffer Bands { float bands[]; };         // 每波段 4：波长、热红外标志、beam、保留
layout(set = 0, binding = 8, std430) readonly buffer Params { float params[]; };       // 相机与太阳，布局见 loadCamera
layout(set = 0, binding = 9, std430) readonly buffer SideTemperature { float sideTemperature[]; }; // [facet*4]（方向性表面热红外用）
layout(set = 0, binding = 10, std430) readonly buffer HapkeTable { float hapkeTable[]; };      // directional[101×65]、bihemispherical[101]、thermal[101]

layout(push_constant) uniform FacetImagePush {
    uint width;
    uint height;
    uint bandCount;
    uint facetCount;
    uint temperatureOutput;   // 1：states 是受光/阴影温度（1 个波段），不做水面换算
    uint surfaceSlots;        // 方向性表面槽数（0 = 没有水面/Hapke 背景）
    uint materialStride;      // 4 + 2*bandCount
    uint sunUp;               // 太阳在地平线之上
} pc;

// 从参数缓冲按主机打包顺序恢复相机投影和朝向。
FvoCamera loadCamera()
{
    FvoCamera c;
    c.toSensor = vec3(params[0], params[1], params[2]);
    c.forward = vec3(params[3], params[4], params[5]);
    c.right = vec3(params[6], params[7], params[8]);
    c.up = vec3(params[9], params[10], params[11]);
    c.position = vec3(params[12], params[13], params[14]);
    c.viewMinX = params[15];
    c.viewMaxY = params[16];
    c.viewRangeX = params[17];
    c.viewRangeY = params[18];
    c.tanHalfFov = params[19];
    c.halfWidth = params[20];
    c.orthMaxX = params[21];
    c.orthMinZ = params[22];
    c.orthRangeNorth = params[23];
    c.orthRangeEast = params[24];
    c.sceneHalfWidth = params[25];
    c.sceneHalfDepth = params[26];
    c.rasterWidth = params[27];
    c.rasterHeight = params[28];
    c.rayFar = params[29];
    c.width = int(pc.width);
    c.height = int(pc.height);
    c.perspective = params[30] > 0.5 ? 1 : 0;
    return c;
}

// 从每顶点六个浮点数的交错布局中取出前三个位置分量。
vec3 vertexPosition(uint index)
{
    return vec3(vertices[index * 6u], vertices[index * 6u + 1u], vertices[index * 6u + 2u]);
}

// Hapke 反照率表取值（与 facet_image.cpp sampleHapke 相同的下标与权重）。
struct HapkeSamples { float bihemispherical; float directionalView; float directionalZenith; float thermal; };
// 按基准反照率和方向余弦查询 Hapke 方向表。
float hapkeDirectional(int b, int m) { return hapkeTable[b * FVO_HAPKE_MUS + m]; }
// 从共享预积分表提取方向、半球或热红外计算所需的值。
HapkeSamples sampleHapke(float base, float muView, float muZenith, float emissivity)
{
    const int bases = FVO_HAPKE_BASES;
    const int mus = FVO_HAPKE_MUS;
    int bihemiOffset = bases * mus;
    int thermalOffset = bihemiOffset + bases;
    float x = fvoHapkeBaseCoord(base);
    int b0 = fvoTableIndex(x, bases);
    float fx = x - float(b0);
    HapkeSamples s;
    s.bihemispherical = (1.0 - fx) * hapkeTable[bihemiOffset + b0] + fx * hapkeTable[bihemiOffset + b0 + 1];
    for (int k = 0; k < 2; ++k) {
        float y = fvoHapkeMuCoord(k == 0 ? muView : muZenith);
        int m0 = fvoTableIndex(y, mus);
        float fy = y - float(m0);
        float value = (1.0 - fx) * ((1.0 - fy) * hapkeDirectional(b0, m0) + fy * hapkeDirectional(b0, m0 + 1)) +
                      fx * ((1.0 - fy) * hapkeDirectional(b0 + 1, m0) + fy * hapkeDirectional(b0 + 1, m0 + 1));
        if (k == 0) s.directionalView = value; else s.directionalZenith = value;
    }
    float e = fvoHapkeEmissivityCoord(emissivity);
    int e0 = fvoTableIndex(e, bases);
    float fe = e - float(e0);
    s.thermal = (1.0 - fe) * hapkeTable[thermalOffset + e0] + fe * hapkeTable[thermalOffset + e0 + 1];
    return s;
}

// 最近命中（只计中心瓦片实例）；返回面元号，-1 为无命中。
int traceClosest(vec3 origin, vec3 direction, float tMax, out float tHit)
{
    rayQueryEXT query;
    rayQueryInitializeEXT(query, scene, gl_RayFlagsNoneEXT, 0xFF, origin, 0.0, direction, tMax);
    while (rayQueryProceedEXT(query)) {
        if (rayQueryGetIntersectionTypeEXT(query, false) == gl_RayQueryCandidateIntersectionTriangleEXT &&
            rayQueryGetIntersectionInstanceCustomIndexEXT(query, false) == 0)
            rayQueryConfirmIntersectionEXT(query);
    }
    tHit = 0.0;
    if (rayQueryGetIntersectionTypeEXT(query, true) != gl_RayQueryCommittedIntersectionTriangleEXT) return -1;
    tHit = rayQueryGetIntersectionTEXT(query, true);
    return rayQueryGetIntersectionPrimitiveIndexEXT(query, true);
}

// 遮挡查询（只计中心瓦片实例）。
bool occluded(vec3 origin, vec3 direction, float tMin, float tMax)
{
    rayQueryEXT query;
    rayQueryInitializeEXT(query, scene, gl_RayFlagsNoneEXT, 0xFF, origin, tMin, direction, tMax);
    while (rayQueryProceedEXT(query)) {
        if (rayQueryGetIntersectionTypeEXT(query, false) == gl_RayQueryCandidateIntersectionTriangleEXT &&
            rayQueryGetIntersectionInstanceCustomIndexEXT(query, false) == 0) {
            rayQueryConfirmIntersectionEXT(query);
            rayQueryTerminateEXT(query);
        }
    }
    return rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionTriangleEXT;
}

// 一个调用处理一条相机射线；判断可见侧和日照状态后逐波段写入像素。
void main()
{
    uvec2 pixelId = gl_GlobalInvocationID.xy;
    if (pixelId.x >= pc.width || pixelId.y >= pc.height) return;
    uint pixel = pixelId.y * pc.width + pixelId.x;
    uint pixels = pc.width * pc.height;
    const float nanValue = uintBitsToFloat(0x7fc00000u);
    for (uint band = 0u; band < pc.bandCount; ++band) outputs[band * pixels + pixel] = nanValue;

    FvoCamera camera = loadCamera();
    vec3 origin;
    vec3 direction;
    if (!fvoOutputRay(camera, int(pixelId.x), int(pixelId.y), origin, direction)) return;
    float tHit;
    int facet = traceClosest(origin, direction, 2.0 * camera.rayFar + 1.0e6, tHit);
    if (facet < 0) return;
    uint f = uint(facet);
    vec3 a = vertexPosition(f * 3u);
    vec3 b = vertexPosition(f * 3u + 1u);
    vec3 c = vertexPosition(f * 3u + 2u);
    vec3 geometric = cross(b - a, c - a);
    vec3 facetCenter = (a + b + c) * (1.0 / 3.0);
    int side = fvoObservedSide(camera, geometric, facetCenter);
    vec3 hit = origin + tHit * direction;
    vec3 sun = vec3(params[31], params[32], params[33]);
    float shadowEps = params[34];
    vec3 n = normalize(geometric);
    bool lit = false;
    if (pc.sunUp != 0u) {
        vec3 toward = dot(n, sun) >= 0.0 ? n : -n;
        lit = !occluded(hit + shadowEps * toward, sun, shadowEps, 1.0e7);
    }
    uint stateBase = f * 4u + uint(side) * 2u + (lit ? 0u : 1u);
    int slot = (pc.temperatureOutput == 0u && pc.surfaceSlots > 0u) ? facetSurface[f] : -1;
    vec3 sideNormal = side == 0 ? n : -n;
    vec3 view = -direction;
    float wind = params[35];
    for (uint band = 0u; band < pc.bandCount; ++band) {
        float value = states[band * pc.facetCount * 4u + stateBase];
        if (slot >= 0) {
            uint m = uint(slot) * pc.materialStride;
            float kind = surfaceMaterials[m];
            bool thermal = bands[band * 4u + 1u] > 0.5;
            float wavelength = bands[band * 4u];
            float beam = bands[band * 4u + 2u];
            float rawReflectance = surfaceMaterials[m + 4u + band] * (thermal ? 1.0 : facetTexture[f]);
            float transmittance = surfaceMaterials[m + 4u + pc.bandCount + band];
            float bbLit = 0.0;
            float bbShaded = 0.0;
            if (thermal) {
                bbLit = fvoPlanck(wavelength, sideTemperature[f * 4u + uint(side) * 2u]);
                bbShaded = fvoPlanck(wavelength, sideTemperature[f * 4u + uint(side) * 2u + 1u]);
            }
            if (kind == 1.0) {
                value = fvoWaterImageValue(value, lit, rawReflectance, transmittance, surfaceMaterials[m + 1u],
                    fvoWaterSlopeVariance(surfaceMaterials[m + 2u], wind), surfaceMaterials[m + 3u],
                    sideNormal, sun, view, beam, bbLit, bbShaded);
            } else if (kind == 2.0) {
                // Hapke 背景：光学 base = 反射率（已乘纹理），热红外 base = 1 − r − τ；表取值与 CPU sampleHapke 相同。
                float r = clamp(rawReflectance, 0.0, 1.0);
                float tau = clamp(transmittance, 0.0, 1.0 - r);
                float base = thermal ? max(0.0, 1.0 - r - tau) : r;
                HapkeSamples h = sampleHapke(clamp(r, 0.0, 0.999), fvoHapkeViewMu(n, view),
                    fvoHapkeViewMu(n, vec3(0.0, 1.0, 0.0)), base);
                value = fvoHapkeImageValue(value, lit, thermal, base, tau, surfaceMaterials[m + 1u], n, sideNormal,
                    sun, view, beam, bbLit, bbShaded, h.bihemispherical, h.directionalView, h.directionalZenith, h.thermal);
            }
        }
        outputs[band * pixels + pixel] = value;
    }
}