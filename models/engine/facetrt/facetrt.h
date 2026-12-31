// ==========================================================================
// 文件：facetrt.h
// 功能：声明面元辐射传输模式的顶层模型类 Facetrt；能量平衡由 Faceteb 单独调度。
// 主要模块：
//   1. 前置声明 facetrt_model 命名空间下的 Buffer、Descriptor、Pipeline、Command
//   2. Facetrt 类：setup → upload → create → run → destroy 五个生命周期接口
// 数据流：所有接口共用同一个 FacetrtIO（facetrtio.h）：输入路径、着色器目录等由调用方填入，阶段标志
//   setupReady/uploadReady 由本类写回。
// 与其他文件：facetrt.cpp 实现本类；engine.cpp 在 Mode::eFacetRT 下创建并依次调用这些接口。
// ==========================================================================

#pragma once

#include <memory>

#include "facetrtio.h"

namespace facetrt_model {
class Buffer;
class Command;
class Descriptor;
class Pipeline;
}

// 类：FacetRT 模式门面。持有阶段对象而非 Vulkan 资源，状态通过 FacetrtIO 共享。
class Facetrt {
public:
    // 创建阶段对象，不触发求解器初始化。
    Facetrt();

    // 要求输入路径及着色器目录非空。
    bool setup(std::shared_ptr<FacetrtIO>& modelio);
    // 承接 setup 状态，不执行设备传输。
    bool upload(std::shared_ptr<FacetrtIO>& modelio);
    // 依次推进四个阶段，失败时保留已完成标志。
    bool create(std::shared_ptr<FacetrtIO>& modelio);
    // 命令就绪后执行辐射传输，仅返回成功与否。
    bool run(std::shared_ptr<FacetrtIO>& modelio);
    // 逆序复位 create 的标志，不清除输入路径。
    bool destroy(std::shared_ptr<FacetrtIO>& modelio);

private:
    std::shared_ptr<facetrt_model::Buffer> m_pBuffer;
    std::shared_ptr<facetrt_model::Descriptor> m_pDescriptor;
    std::shared_ptr<facetrt_model::Pipeline> m_pPipeline;
    std::shared_ptr<facetrt_model::Command> m_pCommand;
};
