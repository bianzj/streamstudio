// ==========================================================================
// 文件：faceteb.h
// 功能：FacetEB（面元能量平衡）后端的对外门面类 Faceteb 的声明。
// 主要模块：
//   1. 前置声明 faceteb_model::Buffer / Descriptor / Pipeline / Command
//   2. Faceteb：setup / upload / create / run / destroy 五个生命周期接口
// 数据流：Engine（shared/histream/engine.cpp）在 eFacetEB 模式下持有 Faceteb 与 FacetebIO，
//   init 阶段依次调用 setup → upload → create，run 阶段调用 run，结束时调用 destroy。
// 与其他文件的关系：实现见 faceteb.cpp；各阶段子对象见同目录 buffer/descriptor/pipeline/command；
//   物理求解入口在 shared/physics/facetrtcore.cpp（runFacetEBCore）。
// ==========================================================================

#pragma once

#include <memory>

#include "facetebio.h"

namespace faceteb_model {
class Buffer;
class Command;
class Descriptor;
class Pipeline;
}

// 类：Faceteb —— FacetEB 后端门面；沿用 VoxelEB/VoxelRT 等后端的阶段式接口，
//   以便 Engine 统一调度。所有接口接收共享的 FacetebIO 并返回是否成功。
class Faceteb {
public:
    // 创建阶段对象，不触发求解器初始化。
    Faceteb();

    // 要求输入路径及着色器目录非空。
    bool setup(std::shared_ptr<FacetebIO>& modelio);
    // 承接 setup 状态，不执行设备传输。
    bool upload(std::shared_ptr<FacetebIO>& modelio);
    // 依次推进四个阶段，失败时保留已完成标志。
    bool create(std::shared_ptr<FacetebIO>& modelio);
    // 命令就绪后执行求解；细分结果见 exitCode。
    bool run(std::shared_ptr<FacetebIO>& modelio);
    // 逆序复位 create 的标志，不清除退出码。
    bool destroy(std::shared_ptr<FacetebIO>& modelio);

private:
    std::shared_ptr<faceteb_model::Buffer> m_pBuffer;
    std::shared_ptr<faceteb_model::Descriptor> m_pDescriptor;
    std::shared_ptr<faceteb_model::Pipeline> m_pPipeline;
    std::shared_ptr<faceteb_model::Command> m_pCommand;
};
