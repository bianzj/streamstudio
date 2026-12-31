// ==========================================================================
// 文件：voxelrt.h
// 功能：VoxelRT（体元辐射）模式顶层类 Voxelrt 的声明，把场景、几何、组分光学、缓冲、描述符、
//   管线、命令等子模块组织在一起，对外提供 setup / upload / create / run / destroy 流程。
// 主要模块：
//   1. Vulkan 生命周期接口：setup → create → run → destroy
//   2. 设置接口：updateSetting（写 GPU 推送常量），宿主工程读取见 host_scene.h
//   3. 输出接口：output / outputPos（TIFF 影像）、outputRadiationProcess（三维辐射场）、
//      outputVoxel（已无实现内容）
//   4. 成员：各子模块的 shared_ptr（构造函数中创建）
// 数据流：FileIO（工程 XML）+ AppSetting（Vulkan 上下文）→ VoxelrtIO（运行时状态）→ 子模块 → GPU。
// 与其他文件的关系：实现在 voxelrt.cpp；状态在 voxelrtio.h；管线在 pipeline.h；
//   缓冲/描述符/命令分别在同目录 buffer.h、descriptor.h、command.h。
// 说明：include 路径统一写成与实际目录、文件名一致的小写 "src/voxelrt/..."（此前误写为 Voxelrt/Voxelrtio.h，
//   在大小写敏感的文件系统上会找不到头文件）。
// ==========================================================================

//
// Created by admin on 2024/1/26.
//

#ifndef FIELD_Voxelrt_H
#define FIELD_Voxelrt_H

#include <string>
#include <vector>
#include <map>
#include <iomanip>
#include "voxelrtio.h"
#include "../shared/histream/structs.h"
#include "../shared/geometry/geometry.h"
#include "pipeline.h"
#include "../shared/histream/virtualscreen.h"
#include "buffer.h"
#include "../shared/histream/accelstruct.h"
#include "descriptor.h"
#include "command.h"
#include "../shared/histream/utils.h"

// 模块：VoxelRT 模式入口类。所有运行时数据保存在 VoxelrtIO，本类只持有各子模块的实例。
class Voxelrt {
public:
    // 组装观测几何、虚拟屏幕及 Vulkan 资源管理组件，设备资源延后到 setup 和 create 建立。
    Voxelrt(){
        m_pGeometry = std::make_shared<Geometry>();

        m_pPipeline = std::make_shared<Pipeline>();
        m_pVirtual  = std::make_shared<VirtualScreen>();
        m_pBuffer = std::make_shared<Buffer>();
        m_pDescriptor = std::make_shared<Descriptor>();
        m_pCommand = std::make_shared<Command>();
    };


    // setup 初始化 Vulkan 资源，随后从准备好的宿主场景 create、run、destroy。
    bool setup(AppSetting &appsetting, std::shared_ptr<VoxelrtIO> &voxellstio);
    bool create(std::shared_ptr<VoxelrtIO> & modelio);
    bool run(std::shared_ptr<VoxelrtIO> &modelio, std::shared_ptr<FileIO> &fileio);
    bool destroy( std::shared_ptr<VoxelrtIO> &modelio);



    // 设置：由 VoxelrtIO 生成 GPU 推送常量。
    bool updateSetting(std::shared_ptr<VoxelrtIO> &voxellstio);

    // 输出：output 为正射/视角序列影像，outputPos 为透视或 UAV 航点影像，
    // outputRadiationProcess 为三维辐射场（voxelrt.bin/json）。
    void output(std::shared_ptr<VoxelrtIO> &modelio, std::shared_ptr<FileIO> &fileio, int knode, int kangle);
    void outputVoxel(std::shared_ptr<VoxelrtIO> &modelio, std::shared_ptr<FileIO> &fileio);
    void outputRadiationProcess(std::shared_ptr<VoxelrtIO> &modelio);
    void outputPos(std::shared_ptr<VoxelrtIO> &modelio, std::shared_ptr<FileIO> &fileio, int knode, int kangle);

    // 子模块：几何/管线/虚拟屏幕/缓冲/描述符/命令（均在构造函数中创建）。
    std::shared_ptr<Geometry> m_pGeometry;
    std::shared_ptr<Pipeline> m_pPipeline;
    std::shared_ptr<VirtualScreen> m_pVirtual;
    std::shared_ptr<Buffer>  m_pBuffer;
    std::shared_ptr<Descriptor> m_pDescriptor;
    std::shared_ptr<Command> m_pCommand;

};


#endif //FIELD_Voxelrt_H
