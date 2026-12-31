// ==========================================================================
// 文件：compo.h
// 功能：声明 Compo 类——把工程配置中的光谱/热属性/冠层等整理进各模式的 meshio，
//       并提供 PROSPECT（fluspect）与 BSM 光谱模型（实现见 compo.cpp）。
// 主要模块：
//   1. createCompOptical / createCompProperty：按模式（RayTracing、VoxelRT、VoxelEB）准备材质属性
//   2. resolveSpectrals：叶片和土壤光谱解析
//   3. bsm：土壤 BSM 光谱
//   4. resolveSpectrals：任意光谱来源 → 目标波长上的反射率/透射率
// 调用关系：RayTracing 和 VoxelRT 调用 createCompOptical，VoxelEB 的 CPU/GPU 路径调用 createCompProperty；输入为 FileIO 解析的 *Xml，
//       结果写入 raytracingio.h / voxelebio.h / voxelrtio.h 中的 m_meshio。
// ==========================================================================

//
// Created by admin on 2024/1/24.
//

#ifndef FIELD_COMPO_H
#define FIELD_COMPO_H

#include "../../raytracing/raytracingio.h"
#include "../../voxeleb/voxelebio.h"
#include "../../voxelrt/voxelrtio.h"
#include "../io/fileio.h"
#include "utils.h"

// 类：Compo。无成员状态，所有函数都是对输入 IO 对象的“填表”操作。
class Compo {

public:
    // 创建组分处理对象，材质参数由后续工程读取流程提供。
    Compo(){};

    // 材质光谱 + 热属性（RayTracing / VoxelRT 重载，成功返回 true）。
    bool createCompOptical(std::shared_ptr<FileIO> &fileio, std::shared_ptr<RaytracingIO> &raytracingio);
    // VoxelEB 的光谱、热属性、冠层与叶/土/水属性（注意：成功路径当前返回 false）。
    bool createCompProperty(std::shared_ptr<FileIO> &fileio, std::shared_ptr<VoxelebIO> &voxelebio);
    bool createCompOptical(std::shared_ptr<FileIO> &fileio, std::shared_ptr<VoxelrtIO> &voxelrtio);

    // bsm model
    // 土壤 BSM 反射率（输出追加在 spectral 末尾，透射率为 0）。
    void bsm(const OptCoeff& bsmCoeff, BSMParam bsm, std::vector<Spectral> &spectral);

    // Resolve every source (model, panel values, imported TXT) onto requested wavelengths.
    std::vector<Spectral> resolveSpectrals(const SpectralXml& material,
                                           const std::vector<float>& outputWavelengths,
                                           const std::vector<float>& customWavelengths,
                                           const OptCoeff& coefficients);

};


#endif //FIELD_COMPO_H
