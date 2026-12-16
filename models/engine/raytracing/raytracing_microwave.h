// ==========================================================================
// 文件：raytracing_microwave.h
// 功能：RayTracing 模式的三维被动微波（*_mw.tif）与主动微波 SAR（*_sar.tif）CPU 正演成像
//   （配置级全波段能力，不在界面显式展示；缺省关闭，未启用时零开销）。
// 物理：全部复用 shared/physics/microwave_3d.h 与 shared/imaging/physics/{microwave,radar,microwave_atmosphere}.h，
//   与 VoxelRT/VoxelEB、FacetRT/FacetEB 同一套表面算子、极化基旋转、二面角权重、海面与大气；
//   本模块只负责在 RayTracing 的三角网格场景（与光学 CPU 路径同一 TriangleBvh）上做射线行进：
//   - 植被叶片三角面：半透明 τ–ω（被动）/ Water Cloud（主动）片，按 1/|n·d| 投影保持任意叶倾角下期望光深守恒；
//   - 不透明面（土壤/水面/建筑/木质/金属）：局地入射角 + 极化基旋转 + 一次镜面二次射线
//     （被动：冠层下行发射、相邻面二次发射、天空/大气下行；主动：二面角强回波）；
//   - 火焰/雾等介质对微波透明（射线穿过）。
// 输出：原始相机栅格（与 GPU/CPU 光学同一像元排布 [波段][行][列]），由 Raytracing 负责正射重采样与写盘。
// ==========================================================================

#pragma once

#include "../shared/histream/structs.h"

#include <memory>
#include <string>
#include <vector>

class RaytracingIO;

namespace histream::raytracing {

class TriangleBvh;

class MicrowaveRenderer {
public:
    // scene 须已完成 Scene::createObjScene（microwaveKindByMesh 等按 meshId 填写）。
    MicrowaveRenderer(const RaytracingIO& scene, const histream::mw3d::Config& passive,
                      const histream::mw3d::RadarConfig& radar);
    ~MicrowaveRenderer();

    // 被动微波：返回 [2*band][pixel]（H/V 亮温，K）；大气启用时为大气顶亮温。未命中场景的像元为 NaN，
    // 透视相机朝上看到的天空像元取天空亮温（大气下行亮温或 skyBrightnessK）。
    std::vector<float> renderPassive(const SensorMatrix& sensor, const LightSet& light, int threads) const;
    // 主动微波：返回 [3*band][pixel]（VV/VH/HH 后向散射，dB）；大气启用时含双程衰减。未命中为 NaN。
    std::vector<float> renderRadar(const SensorMatrix& sensor, int threads) const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

}  // namespace histream::raytracing
