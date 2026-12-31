// ==========================================================================
// 文件：raytracing.h
// 功能：RayTracing 模式总控类 Raytracing 的声明；聚合几何、场景、光学参数、缓冲、描述符、
//       管线、命令等子模块（均以 shared_ptr 持有，构造时创建）。
// 主要模块：
//   1. 生命周期：setup → upload → create → run → destroy
//   2. 输出：output（透视）、outputOrth（正射）、outputAlbedo（平均反射率文本）
//   3. 设置：uploadSetting（XML → RaytracingIO）、updateSetting（→ 推送常量）
// 数据流：运行状态全部保存在 RaytracingIO（raytracingio.h）；本类只持有子模块对象。
// 关系：实现见 raytracing.cpp；模式调度见 shared/histream/engine.cpp，原生 CPU 支持范围见 cpu_raytracing.cpp。
// ==========================================================================

//
// Created by admin on 2024/1/24.
//

#ifndef FIELD_RAYTRACING_H
#define FIELD_RAYTRACING_H
#include <string>
#include <vector>
#include <map>
#include "raytracingio.h"
#include "../shared/histream/structs.h"
#include "../shared/geometry/geometry.h"
#include "../shared/histream/compo.h"
#include "../shared/geometry/scene.h"
#include "pipeline.h"
#include "../shared/histream/virtualscreen.h"
#include "buffer.h"
#include "../shared/histream/accelstruct.h"
#include "descriptor.h"
#include "command.h"
#include "../shared/histream/utils.h"

namespace histream::raytracing { class MicrowaveRenderer; }

// 类：Raytracing——RayTracing 模式的总控。调用顺序：setup（设备）→ upload（读场景）→
// create（GPU 资源）→ run（逐观测角追踪并输出）→ destroy。
class Raytracing {
public:
    // 创建几何、场景和渲染阶段的管理对象；此时尚未为场景分配设备缓冲。
    Raytracing(){
        m_pGeometry = std::make_shared<Geometry>();
        m_pScene = std::make_shared<Scene>();
        m_pCompo = std::make_shared<Compo>();

        m_pPipeline = std::make_shared<Pipeline>();
        m_pVirtual  = std::make_shared<VirtualScreen>();
        m_pBuffer = std::make_shared<Buffer>();
        m_pDescriptor = std::make_shared<Descriptor>();
        m_pCommand = std::make_shared<Command>();


    };

    // 生命周期接口（详见 raytracing.cpp 中各函数的说明）。
    bool setup(AppSetting &appsetting, std::shared_ptr<RaytracingIO> &raytracingio);
    bool upload(std::shared_ptr<FileIO> &fileio, std::shared_ptr<RaytracingIO> &raytracingio);
    bool create(std::shared_ptr<RaytracingIO> &raytracingio);
    bool run(std::shared_ptr<RaytracingIO> &raytracingio, std::shared_ptr<FileIO> &fileio);
    bool destroy( std::shared_ptr<RaytracingIO> &raytracingio);
    // 输出接口：kangle 为观测角序号；kpos 为 UAV 航点序号（-1 表示非航点观测）。
    void outputOrth(std::shared_ptr<RaytracingIO> &modelio, std::shared_ptr<FileIO> &fileio, int kangle, int kpos = -1);
    void output(std::shared_ptr<RaytracingIO> &modelio, std::shared_ptr<FileIO> &fileio, int kangle, int kpos = -1);
    void writeOrthImage(std::shared_ptr<RaytracingIO>& modelio, std::shared_ptr<FileIO>& fileio,
                        const float* image, int kangle, int kpos = -1);
    void writePerspectiveImage(std::shared_ptr<RaytracingIO>& modelio, std::shared_ptr<FileIO>& fileio,
                               float* image, int kangle, int kpos = -1);
   // bool recordCommandBuffer();
    void outputAlbedo(std::shared_ptr<RaytracingIO> &modelio, std::shared_ptr<FileIO> &fileio, int kangle);
    // 2026-12-15 配置级三维被动/主动微波（不在界面显式展示）：在光学/热红外影像之后，按同一视角或 UAV 航点
    // 写出 *_mw(_a).tif 与 *_sar(_a).tif。未启用时直接返回；失败只写 warning，不影响光学产品与退出码。
    void outputMicrowave(std::shared_ptr<RaytracingIO>& modelio, std::shared_ptr<FileIO>& fileio, int kangle, int kpos = -1);
    // 2026-12-15 配置级三维激光雷达（configuration.lidar，实现见 raytracing_lidar.cpp）：全部观测完成后运行一次，
    // 写出 <fileName>.las、<fileName>_summary.json（可选全波形与星载光斑指标）。未启用时直接返回；
    // 失败只写 warning，不影响光学产品与退出码。progressBase ≥ 0 时按 progressBase..99 打印 PROGRESS 行。
    void outputLidar(std::shared_ptr<RaytracingIO>& modelio, std::shared_ptr<FileIO>& fileio, int progressBase = -1);
    // 2026-12-15 配置级三维主动毫米波雷达点云（configuration.mmwave，实现见 raytracing_mmwave.cpp）：全部观测完成后运行一次，
    // 写出 <fileName>.las、_points.csv、_ra_fNNN.tif、_summary.json。未启用时直接返回；失败只写 warning。
    void outputMmwave(std::shared_ptr<RaytracingIO>& modelio, std::shared_ptr<FileIO>& fileio, int progressBase = -1);



    // 设置接口：uploadSetting 读 XML 到 RaytracingIO；updateSetting 写推送常量。
    bool uploadSetting(std::shared_ptr<FileIO> &fileio, std::shared_ptr<RaytracingIO> &raytracingio);
    bool updateSetting(std::shared_ptr<RaytracingIO> &raytracingio);

    // 一次完整追踪：常规为 Command::run；自适应采样时为“先导遍 → 读回 σ → 分配 → 细化遍”（见 raytracing.cpp）。
    void trace(std::shared_ptr<RaytracingIO> &raytracingio);

  //  bool defineOPO(std::shared_ptr<RaytracingIO> &raytracingio);

    // 子模块：几何（观测/光源）、场景、光学参数、管线、虚拟屏幕、缓冲、描述符、命令。
    std::shared_ptr<Geometry> m_pGeometry;
    std::shared_ptr<Scene> m_pScene;
    std::shared_ptr<Compo> m_pCompo;
    std::shared_ptr<Pipeline> m_pPipeline;
    std::shared_ptr<VirtualScreen> m_pVirtual;
    std::shared_ptr<Buffer>  m_pBuffer;
    std::shared_ptr<Descriptor> m_pDescriptor;
    std::shared_ptr<Command> m_pCommand;
    // 微波渲染器（首次需要时按场景构建 CPU BVH 与大气查找表，跨视角复用）。
    std::shared_ptr<histream::raytracing::MicrowaveRenderer> m_pMicrowave;
};


#endif //FIELD_RAYTRACING_H
