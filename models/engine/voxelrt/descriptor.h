// ==========================================================================
// 文件：descriptor.h
// 功能：VoxelRT 模式的描述符集布局（binding 序号枚举）及创建/销毁接口声明
// 主要模块：
//   1. VoxelrtbindingInd：描述符 binding 序号枚举（须与 VoxelRT 着色器中的 binding 一致）
//   2. Descriptor::createDescriptor / destroy：创建/销毁布局、描述符池与描述符集
// 数据流：buffer.cpp 创建的缓冲 → descriptor.cpp 写入描述符集 → 计算着色器读写
// 与其他文件的关系：实现在 descriptor.cpp；管线布局与推送常量见 command.cpp
// 注意：枚举项从 0 连续编号；变更时同步 shared/shader/histream/bindingLayout.h 的 VOXELRT 分支。
// ==========================================================================

//
// Created by admin on 2024/1/25.
//

#ifndef FIELD_DESCRIPTOR_H
#define FIELD_DESCRIPTOR_H

#include "voxelrtio.h"

class Descriptor {
public:

    // 模块：binding 序号。顺序与 descriptor.cpp 中 addBinding 的顺序一一对应，
    // 末两项分别对应逐体元光谱行和受光、背阴温度覆盖。
    enum VoxelrtbindingInd
    {
        spectral,  // for the specific band
        thermal,  // for the voxel with constant temperature;
        canopy,
        meshLink,
        instanceLink,
        voxelLink,
        nano,
        tlas,
        sensor,
        wave,
        light,
        dir,
        rads,
        netRad,
        storage,
        lad,
        hex,
        waterSet,
        voxelSpectral,  // 2026-12-15：逐体元光谱行（行号 + 1，0 = 网格光谱；三维栅格参数的逐列土壤光谱）
        voxelTemperature,  // 2026-12-16：逐体元组分温度覆盖（向阳、背阴 K；≤ 0 = 材质 thermals；三维栅格参数 componentTemperatures）
    };


    // 创建布局、池和描述符集，并把各缓冲/TLAS 写入；结果存于 VoxelrtIO。
    bool createDescriptor(std::shared_ptr<VoxelrtIO> &raytracingio);
    void destroy(std::shared_ptr<VoxelrtIO> &raytracingio);

};


#endif //FIELD_DESCRIPTOR_H
