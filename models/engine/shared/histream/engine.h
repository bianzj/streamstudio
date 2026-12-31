// ==========================================================================
// 文件：engine.h
// 功能：声明 Engine——histream 可执行程序的顶层调度器，按模式（Mode）创建并驱动
//       RayTracing / VoxelEB / VoxelRT / FacetRT / FacetEB 五种后端。
// 主要模块：
//   1. 条件编译：STREAM_ENGINE_ENABLE_FACET（默认 1）决定是否编译 Facet 后端
//   2. Engine 公共接口：input（解析模式与工程）→ init（建立后端对象）→ create（建 Vulkan/CPU 资源）
//      → run（执行并返回退出码）→ destroy（释放）
//   3. 私有成员：当前模式、输入/输出路径、AppSetting（GPU/后端选择）、FileIO，
//      以及每种模式各一对 后端对象 + IO 数据对象
// 与其他文件关系：engine.cpp 实现；main 程序按命令行调用；各后端见 src/raytracing、src/voxeleb、
//       src/voxelrt、src/facetrt、src/faceteb。
// 约定：run() 返回进程退出码，0 成功，1 失败；FacetEB 额外用 2 表示“已完成但有节点未收敛”。
// ==========================================================================

//
// Created by admin on 2024/1/25.
//

#ifndef FIELD_ENGINE_H
#define FIELD_ENGINE_H

#include "../../raytracing/raytracingio.h"
#include "../../raytracing/raytracing.h"
#include "../../voxeleb/voxeleb.h"
#include "../../voxeleb/voxelebio.h"
#include "../../voxelrt/voxelrt.h"
#include "appsetting.h"
#include "../compute/run_options.h"
#include "../io/fileio.h"
// CMake defines STREAM_ENGINE_ENABLE_FACET=0 when the Facet backends are not compiled
// (option ENGINE_ENABLE_FACET=OFF); other build setups keep them enabled.
#ifndef STREAM_ENGINE_ENABLE_FACET
#define STREAM_ENGINE_ENABLE_FACET 1
#endif
#if STREAM_ENGINE_ENABLE_FACET
#include "../../facetrt/facetrt.h"
#include "../../faceteb/faceteb.h"
#endif

#include <filesystem>
#include <utility>




// 类：Engine。调用顺序为 input → create → run → destroy（init 由 input 内部调用）。
class Engine {
public:
    // 创建调度器实例；后端资源在初始化和建场阶段建立。
    Engine(){};

    // 解析模式字符串 V（eRaytracing/eVoxelEB/eVoxelRT/eFacetRT/eFacetEB）与工程 JSON 路径 path，
    // 校验与模式相关的限制、设置 CPU 线程环境变量，并创建/上传各后端数据；outputPath 可为空。
    void input(std::string path, std::string V, std::string outputPath = {}, int threadOverride = 0,
               std::optional<stream_engine::Backend> backendOverride = std::nullopt);
    // 按模式创建后端对象与 IO 对象；非 Facet 模式还会初始化 AppSetting（GPU 序号与计算后端）。
    void init(Mode mode);
    // 创建所选后端的运行资源（流水线、缓冲等）；返回 false 表示失败。
    bool create();
    // 执行仿真，返回进程退出码（0 成功，1 失败，FacetEB 另有 2 = 有节点未收敛）。
    int run();
    // 释放所选后端与 AppSetting 资源。
    void destroy();
    // 仅在已选择真实 GPU 的体元设备阶段允许重试。项目解析失败不在此范围内。
    bool voxelCanRetry() const { return !m_preparingHost && !m_voxelRequest.empty() && !appSetting.softwareDevice; }
    // 读取当前体元后端请求，供上层诊断重试路径。
    const std::string& voxelRequest() const { return m_voxelRequest; }
    // A8-3：RayTracing 在 auto/gpu 请求下、设备初始化或资源创建阶段失败时，允许入口改用软件 Vulkan（vk-cpu）重试一次。
    //       工程解析/场景读入（m_preparingHost）失败、或已在软件设备上失败时不重试。
    bool raytracingCanRetry() const { return !m_preparingHost && !m_raytracingRequest.empty() && !appSetting.softwareDevice; }
    // 读取当前光追后端请求，供上层诊断重试路径。
    const std::string& raytracingRequest() const { return m_raytracingRequest; }
    // 同时更新重试标志和原因，供调用方判断后续执行路径。
    void setRetry(const std::string& requested, const std::string& reason) {
        appSetting.retryRequested = requested;
        appSetting.retryReason = reason;
    }

private:
    // 按优先级查找 Facet 着色器目录：可执行文件旁 shader/<name>，当前目录 shader/<name>，
    // 编译期宏给出的目录。
    std::string facetShaderDirectory(const char* name) const;

    // 当前运行模式与输入/输出路径。
    Mode m_mode{};
    std::string m_inputPath;
    std::string m_outputPath;
    // GPU 序号与计算后端设置，由 init 初始化、destroy 释放。
    AppSetting appSetting;
    std::shared_ptr<FileIO>       m_pFileio;
    // 各模式的后端对象（m_pXxx）与数据对象（m_pXxxio）成对出现，仅当前模式对应的一对非空。
    std::shared_ptr<Raytracing>   m_pRaytracing;
    std::shared_ptr<RaytracingIO> m_pRaytracingio;
    std::shared_ptr<Voxeleb>    m_pVoxeleb;
    std::shared_ptr<VoxelebIO>  m_pVoxelebio;
    std::shared_ptr<Voxelrt>    m_pVoxelrt;
    std::shared_ptr<VoxelrtIO>  m_pVoxelrtio;
    std::string m_voxelRequest;
    std::string m_raytracingRequest;  // A8-3：非空 = RayTracing 请求了 auto/gpu 后端（见 raytracingCanRetry）
    bool m_preparingHost = false;
    bool m_nativeCpu = false;
    int m_nativeCpuThreads = 1;
    std::unique_ptr<Geometry> m_nativeCpuGeometry;
#if STREAM_ENGINE_ENABLE_FACET
    std::shared_ptr<Facetrt>    m_pFacetrt;
    std::shared_ptr<FacetrtIO>  m_pFacetrtio;
    std::shared_ptr<Faceteb>    m_pFaceteb;
    std::shared_ptr<FacetebIO>  m_pFacetebio;
#endif

};


#endif //FIELD_ENGINE_H
